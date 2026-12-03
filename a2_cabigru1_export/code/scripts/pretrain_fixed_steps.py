#!/usr/bin/env python
"""Fixed-budget CABiGRU pretraining for the controlled synthetic-volume study.

Unlike ``pretrain.py``, this program is governed by optimizer updates rather than
epochs.  Each update uses a full, class-balanced batch.  Each class is shuffled
independently and cycled (with a fresh permutation) when its pool is exhausted.
The final-step checkpoint is always the checkpoint consumed by fine-tuning.

The script writes resumable checkpoints, a fixed-interval real-validation MSE
trace, sampler/provenance diagnostics, and ``done.json``.  A completed output
directory is never overwritten.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from deo import io, norm, splits  # noqa: E402
from deo.utils import environment_info, set_seed, write_json  # noqa: E402


def sha256_file(path, chunk=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def weights_fingerprint(model):
    digest = hashlib.sha256()
    for weight in model.weights:
        value = np.ascontiguousarray(weight.numpy())
        digest.update(weight.name.encode("utf-8"))
        digest.update(str(value.shape).encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def indices_fingerprint(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=np.int64).tobytes()).hexdigest()


def atomic_json(path, payload):
    temporary = path + ".tmp"
    write_json(temporary, payload)
    os.replace(temporary, path)


class BalancedCyclingSampler:
    """Deterministic full-batch sampler with equal examples from two classes."""

    def __init__(self, labels, batch_size, seed):
        classes = np.unique(labels).astype(int)
        if len(classes) != 2:
            raise ValueError("controlled sampler needs exactly two classes, got %s" % classes.tolist())
        if batch_size % len(classes):
            raise ValueError("batch size %d is not divisible by %d classes" % (batch_size, len(classes)))
        self.classes = classes
        self.per_class = batch_size // len(classes)
        self.pools = [np.flatnonzero(labels == c).astype(np.int64) for c in classes]
        if len(set(map(len, self.pools))) != 1:
            raise ValueError("corpus is not class-balanced: %s" % [len(p) for p in self.pools])
        self.rng = np.random.default_rng(seed)
        self.orders = [self.rng.permutation(pool) for pool in self.pools]
        self.positions = np.zeros(len(classes), dtype=np.int64)
        self.completed_passes = np.zeros(len(classes), dtype=np.int64)
        self.presentations = np.zeros(len(classes), dtype=np.int64)

    def _take_class(self, class_slot):
        need = self.per_class
        pieces = []
        while need:
            order = self.orders[class_slot]
            position = int(self.positions[class_slot])
            available = len(order) - position
            take = min(need, available)
            if take:
                pieces.append(order[position:position + take])
                self.positions[class_slot] += take
                self.presentations[class_slot] += take
                need -= take
            if self.positions[class_slot] == len(order):
                self.completed_passes[class_slot] += 1
                self.orders[class_slot] = self.rng.permutation(self.pools[class_slot])
                self.positions[class_slot] = 0
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)

    def next_batch(self):
        batch = np.concatenate([self._take_class(i) for i in range(len(self.classes))])
        return batch[self.rng.permutation(len(batch))]

    def summary(self):
        return {
            "classes": self.classes.tolist(),
            "class_pool_sizes": {str(c): int(len(p)) for c, p in zip(self.classes, self.pools)},
            "presentations_per_class": {str(c): int(n) for c, n in zip(self.classes, self.presentations)},
            "completed_passes_per_class": {
                str(c): int(n) for c, n in zip(self.classes, self.completed_passes)
            },
            "position_in_current_pass": {str(c): int(n) for c, n in zip(self.classes, self.positions)},
        }

    def save(self, path):
        temporary = path + ".tmp"
        with open(temporary, "wb") as handle:
            np.savez_compressed(
                handle,
                classes=self.classes,
                positions=self.positions,
                completed_passes=self.completed_passes,
                presentations=self.presentations,
                rng_state=np.asarray(json.dumps(self.rng.bit_generator.state)),
                **{"order_%d" % i: order for i, order in enumerate(self.orders)},
            )
        os.replace(temporary, path)

    def load(self, path):
        with np.load(path, allow_pickle=False) as state:
            saved_classes = state["classes"].astype(int)
            if not np.array_equal(saved_classes, self.classes):
                raise ValueError("checkpoint classes do not match corpus labels")
            self.positions = state["positions"].astype(np.int64)
            self.completed_passes = state["completed_passes"].astype(np.int64)
            self.presentations = state["presentations"].astype(np.int64)
            self.orders = [state["order_%d" % i].astype(np.int64) for i in range(len(self.classes))]
            self.rng.bit_generator.state = json.loads(str(state["rng_state"]))


def write_history(path, rows):
    temporary = path + ".tmp"
    fields = ["update", "train_objective_mean", "real_val_reconstruction_mse", "elapsed_s"]
    with open(temporary, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def validation_mse(model, x_val, batch_size=256):
    total_squared_error = 0.0
    total_values = 0
    for start in range(0, len(x_val), batch_size):
        x = x_val[start:start + batch_size]
        pred = model(x, training=False)
        diff = np.asarray(pred) - x
        total_squared_error += float(np.square(diff, dtype=np.float64).sum())
        total_values += int(diff.size)
    return total_squared_error / total_values


def save_resume_checkpoint(model, sampler, checkpoint_root, step, payload):
    step_dir = os.path.join(checkpoint_root, "step_%08d" % step)
    os.makedirs(step_dir, exist_ok=True)
    model_path = os.path.join(step_dir, "model.keras")
    sampler_path = os.path.join(step_dir, "sampler.npz")
    state_path = os.path.join(step_dir, "state.json")
    if not os.path.exists(state_path):
        model.save(model_path)
        sampler.save(sampler_path)
        atomic_json(state_path, payload)
    atomic_json(os.path.join(checkpoint_root, "latest.json"), {
        "step": step,
        "directory": os.path.abspath(step_dir),
        "model": os.path.abspath(model_path),
        "sampler": os.path.abspath(sampler_path),
        "state": os.path.abspath(state_path),
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--corpus", required=True, help="directory containing corpus.npy and labels.npy")
    ap.add_argument("--norm-stats", required=True, help="one common normalization JSON (the x1 statistics)")
    ap.add_argument("--initial-weights", required=True,
                    help="canonical seed-specific .weights.h5 loaded before every volume run")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--updates", type=int, default=23500)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--output", choices=["linear", "sigmoid"], default="sigmoid")
    ap.add_argument("--val-interval", type=int, default=500)
    ap.add_argument("--checkpoint-interval", type=int, default=2500)
    ap.add_argument("--val-max-abs-acc", type=float, default=156.96)
    ap.add_argument("--max-val-windows", type=int, default=5000)
    ap.add_argument("--deterministic", action="store_true")
    args = ap.parse_args()

    if args.updates < 1 or args.batch_size < 1:
        raise SystemExit("--updates and --batch-size must be positive")
    if args.val_interval < 1 or args.checkpoint_interval < 1:
        raise SystemExit("validation/checkpoint intervals must be positive")
    done_flag = os.path.join(args.out_dir, "done.json")
    if os.path.exists(done_flag):
        print("[pretrain-fixed] %s already done" % args.out_dir)
        return
    os.makedirs(args.out_dir, exist_ok=True)
    checkpoint_root = os.path.join(args.out_dir, "checkpoints")
    os.makedirs(checkpoint_root, exist_ok=True)

    if args.deterministic:
        os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    import tensorflow as tf
    import keras
    from deo.models import build_autoencoder_legacy, build_autoencoder_s

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    set_seed(args.seed, args.deterministic)
    keras.utils.set_random_seed(args.seed)

    corpus_path = os.path.join(args.corpus, "corpus.npy")
    labels_path = os.path.join(args.corpus, "labels.npy")
    manifest_path = os.path.join(args.corpus, "manifest.json")
    for path in (corpus_path, labels_path, manifest_path, args.norm_stats, args.initial_weights):
        if not os.path.isfile(path):
            raise SystemExit("required input is missing: %s" % path)
    corpus = np.load(corpus_path, mmap_mode="r")
    labels = np.load(labels_path, mmap_mode="r")
    if len(corpus) != len(labels):
        raise SystemExit("corpus/label length mismatch: %d versus %d" % (len(corpus), len(labels)))
    with open(manifest_path) as handle:
        manifest = json.load(handle)
    if int(manifest["n_windows"]) != len(corpus):
        raise SystemExit("manifest says %s windows; corpus has %d" % (manifest["n_windows"], len(corpus)))

    stats = norm.load_stats(args.norm_stats)
    write_json(os.path.join(args.out_dir, "norm_used.json"), stats)
    norm_sha256 = sha256_file(args.norm_stats)

    # The real-validation monitor is subject-disjoint.  Its seed-dependent subset
    # is identical across volumes for a given seed and never selects a model.
    X, meta = io.load_dataset(args.data_dir)
    split = splits.load_split(os.path.join(args.data_dir, "split.json"))
    val_idx = splits.indices(meta, split, "val")
    n_val_dropped = 0
    if args.val_max_abs_acc:
        ok = np.abs(io.take(X, val_idx)[:, :, :3]).max(axis=(1, 2)) <= args.val_max_abs_acc
        n_val_dropped = int((~ok).sum())
        val_idx = val_idx[ok]
    val_rng = np.random.default_rng(args.seed)
    val_idx = np.sort(val_rng.choice(val_idx, min(args.max_val_windows, len(val_idx)), replace=False))
    x_val = norm.apply(io.take(X, val_idx), stats)
    np.save(os.path.join(args.out_dir, "validation_indices.npy"), val_idx)
    val_indices_sha256 = indices_fingerprint(val_idx)

    fresh_model = build_autoencoder_s() if args.output == "linear" else build_autoencoder_legacy()
    fresh_model.load_weights(args.initial_weights)
    initial_weights_sha256 = weights_fingerprint(fresh_model)
    initial_weights_file_sha256 = sha256_file(args.initial_weights)
    fresh_model.compile(optimizer=keras.optimizers.RMSprop(learning_rate=args.lr), loss="mse")
    sampler = BalancedCyclingSampler(labels, args.batch_size, args.seed)

    history_path = os.path.join(args.out_dir, "validation_history.csv")
    latest_path = os.path.join(checkpoint_root, "latest.json")
    history = []
    start_step = 0
    first_batch_indices_sha256 = None
    if os.path.exists(latest_path):
        with open(latest_path) as handle:
            latest = json.load(handle)
        with open(latest["state"]) as handle:
            state = json.load(handle)
        model = keras.models.load_model(latest["model"])
        sampler.load(latest["sampler"])
        start_step = int(state["step"])
        history = state["history"]
        first_batch_indices_sha256 = state["first_batch_indices_sha256"]
        if int(model.optimizer.iterations.numpy()) != start_step:
            raise RuntimeError("resume optimizer iteration does not equal checkpoint step")
        print("[pretrain-fixed] resuming %s at update %d" % (args.out_dir, start_step), flush=True)
    else:
        model = fresh_model

    if start_step > args.updates:
        raise RuntimeError("checkpoint step %d exceeds requested updates %d" % (start_step, args.updates))

    interval_losses = []
    started = time.time()
    for step in range(start_step + 1, args.updates + 1):
        selection = sampler.next_batch()
        if first_batch_indices_sha256 is None:
            first_batch_indices_sha256 = indices_fingerprint(selection)
        x_batch = norm.apply(corpus[selection], stats)
        loss = model.train_on_batch(x_batch, x_batch)
        interval_losses.append(float(loss[0] if isinstance(loss, (list, tuple)) else loss))

        evaluate_now = step % args.val_interval == 0 or step == args.updates
        if evaluate_now:
            real_val_mse = validation_mse(model, x_val, batch_size=args.batch_size)
            row = {
                "update": step,
                "train_objective_mean": float(np.mean(interval_losses)),
                "real_val_reconstruction_mse": float(real_val_mse),
                "elapsed_s": round(time.time() - started, 2),
            }
            history.append(row)
            interval_losses = []
            write_history(history_path, history)
            print("[pretrain-fixed] update %d/%d train %.6g real-val MSE %.6g" % (
                step, args.updates, row["train_objective_mean"], real_val_mse), flush=True)

        checkpoint_now = step % args.checkpoint_interval == 0 or step == args.updates
        if checkpoint_now:
            resume_payload = {
                "step": step,
                "optimizer_iterations": int(model.optimizer.iterations.numpy()),
                "history": history,
                "first_batch_indices_sha256": first_batch_indices_sha256,
                "sampler": sampler.summary(),
            }
            save_resume_checkpoint(model, sampler, checkpoint_root, step, resume_payload)

    optimizer_updates = int(model.optimizer.iterations.numpy())
    if optimizer_updates != args.updates:
        raise RuntimeError("executed %d optimizer updates, expected %d" % (optimizer_updates, args.updates))
    final_path = os.path.join(args.out_dir, "autoencoder.keras")
    model.save(final_path)
    final_weights_sha256 = weights_fingerprint(model)
    sampler_summary = sampler.summary()
    expected_presentations = args.updates * args.batch_size
    actual_presentations = sum(sampler_summary["presentations_per_class"].values())
    if actual_presentations != expected_presentations:
        raise RuntimeError("sampler produced %d windows, expected %d" % (
            actual_presentations, expected_presentations))

    done = {
        "protocol": "controlled_fixed_optimizer_updates_v1",
        "autoencoder": os.path.abspath(final_path),
        "corpus": os.path.abspath(args.corpus),
        "corpus_manifest": manifest,
        "n_windows": int(len(corpus)),
        "optimizer": "RMSprop",
        "optimizer_updates": optimizer_updates,
        "requested_updates": args.updates,
        "batch_size": args.batch_size,
        "synthetic_window_presentations": actual_presentations,
        "lr": args.lr,
        "output": args.output,
        "seed": args.seed,
        "deterministic_requested": args.deterministic,
        "early_stopping": False,
        "checkpoint_selection": "final_optimizer_step",
        "validation_interval_updates": args.val_interval,
        "checkpoint_interval_updates": args.checkpoint_interval,
        "real_validation_used_for_selection": False,
        "n_val_monitor_windows": int(len(val_idx)),
        "val_windows_dropped": n_val_dropped,
        "val_indices_sha256": val_indices_sha256,
        "normalization_source": os.path.abspath(args.norm_stats),
        "normalization_sha256": norm_sha256,
        "sampler": sampler_summary,
        "sampling_policy": "two balanced classes; independent shuffled cycles; full batches",
        "first_batch_indices_sha256": first_batch_indices_sha256,
        "initial_weights_source": os.path.abspath(args.initial_weights),
        "initial_weights_file_sha256": initial_weights_file_sha256,
        "initial_weights_sha256": initial_weights_sha256,
        "final_weights_sha256": final_weights_sha256,
        "final_real_val_reconstruction_mse": float(history[-1]["real_val_reconstruction_mse"]),
        "n_params": int(model.count_params()),
        "elapsed_s_this_invocation": round(time.time() - started, 2),
        "environment": environment_info(),
        "remaining_nondeterminism": (
            "TensorFlow/CUDA kernel determinism is requested and recorded, but exact bitwise reproducibility "
            "can still depend on the TensorFlow, CUDA, cuDNN, driver, and GPU versions."
        ),
    }
    atomic_json(done_flag, done)
    print("[pretrain-fixed] saved final-step model %s at exactly %d updates" % (
        final_path, optimizer_updates), flush=True)


if __name__ == "__main__":
    main()
