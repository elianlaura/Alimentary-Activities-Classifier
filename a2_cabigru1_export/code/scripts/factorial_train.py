#!/usr/bin/env python
"""Fixed-budget A01 stages using deo models, normalization, metrics and strong augmentation.

The ordinary finetune.py/pretrain.py remain available for historical reproduction.
Resume commits contain the optimizer, Keras dropout RNG, epoch, best model and history.
Only completed epochs are committed; an interrupted epoch is replayed.
"""
import argparse
import csv
import fcntl
import math
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "a01"))
from common import (HERE, PIPE, FACTORS, config, contract, fingerprint, read, sha,
                    validate_done, verify_audit, write)
import numpy as np
from deo import io, metrics, norm, splits
from deo.utils import environment_info
from finetune_aug import Augmenter


def dropout_state(model):
    return {str(i): layer.seed_generator.state.numpy().tolist()
            for i, layer in enumerate(model._flatten_layers())
            if hasattr(layer, "seed_generator")}


def restore_dropout(model, states):
    for i, layer in enumerate(model._flatten_layers()):
        if hasattr(layer, "seed_generator"):
            layer.seed_generator.state.assign(states[str(i)])


def predict(model, X, idx, stats, batch=256):
    return np.concatenate([np.asarray(model(norm.apply(X[idx[i:i+batch]], stats), training=False))
                           for i in range(0, len(idx), batch)])


def subset(meta, idx, n=3):
    return np.sort(np.concatenate([idx[np.flatnonzero(meta.label.to_numpy()[idx] == c)[:n]] for c in range(3)]))


def run(args):
    import tensorflow as tf
    import keras
    from deo.models import build_autoencoder_s, build_classifier, encoder_from_autoencoder, load_autoencoder
    cfg = config()
    audit = read(HERE / "audit.json")
    verify_audit(audit)
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    if not args.smoke and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("Full runs require a GPU; submit the Slurm launcher")
    keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    pretrain = args.condition == "pretrain"
    factors = {} if pretrain else FACTORS[args.condition]
    root = PIPE / ("runs_a01_smoke" if args.smoke else "runs_a01")
    if args.smoke_replica: root = PIPE / "runs_a01_smoke_replica"
    out = root / ("pretrain" if pretrain else "finetune/" + args.condition) / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    # A second submission must never race with a running writer.
    with open(out / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = contract(audit, args.condition, args.seed, args.smoke)
        pretrained = None
        if factors.get("synthetic_pretraining"):
            pre = root / "pretrain" / f"seed{args.seed}"
            validate_done(pre, contract(audit, "pretrain", args.seed, args.smoke))
            pretrained = pre / "autoencoder.keras"
            spec["pretrained_sha256"] = sha(pretrained)
        spec_id = fingerprint(spec)
        if (out / "done.json").exists():
            validate_done(out, spec)
            print(f"Validated completed run: {out}", flush=True)
            return
        if (out / "contract.json").exists() and read(out / "contract.json") != spec:
            raise ValueError(f"Refusing to resume changed configuration: {out}")
        write(out / "contract.json", spec)
        data_dir = PIPE / cfg["data_dir"]
        stats = norm.load_stats(data_dir / "norm_train.json")
        if pretrain:
            X = np.load(PIPE / cfg["corpus_dir"] / "corpus.npy", mmap_mode="r")
            train_idx = np.arange(len(X))
            if args.smoke: train_idx = train_idx[:4]
            params = cfg["pretraining"]
            epochs = 1 if args.smoke else params["epochs"]
            batch_size = 2 if args.smoke else params["batch_size"]
            model = build_autoencoder_s()
            model.compile(optimizer=keras.optimizers.RMSprop(learning_rate=params["lr"]), loss="mse")
            meta = None
        else:
            X, meta = io.load_dataset(data_dir)
            split = splits.load_split(data_dir / "split.json")
            train_idx, val_idx = [splits.indices(meta, split, p) for p in ("train", "val")]
            counts = np.bincount(meta.label.to_numpy()[train_idx], minlength=3)
            alpha = len(train_idx) / (3 * counts)
            if args.smoke:
                train_idx, val_idx = subset(meta, train_idx, 2), subset(meta, val_idx, 2)
            params = cfg["supervised"]
            epochs = params[factors["training_schedule"] + "_epochs"]
            if args.smoke: epochs = 2 if factors["training_schedule"] == "extended" else 1
            batch_size = 3 if args.smoke else params["batch_size"]
            ae = load_autoencoder(pretrained) if pretrained else build_autoencoder_s()
            encoder = encoder_from_autoencoder(ae)
            # Identical head initialization across P/no-P at a corresponding seed.
            keras.utils.set_random_seed(args.seed + 10000)
            model = build_classifier(encoder, head=cfg["head"])
            # Pretraining changes weights, not the supervised dropout stream.
            for i, layer in enumerate(model._flatten_layers()):
                if hasattr(layer, "seed_generator"):
                    layer.seed_generator.state.assign([args.seed + 25000 + 100 * i, 0])
            model.compile(optimizer=keras.optimizers.Adam(learning_rate=params["lr"]),
                          loss=keras.losses.CategoricalFocalCrossentropy(gamma=params["gamma"], alpha=alpha.tolist()),
                          metrics=["accuracy"])
        steps = math.ceil(len(train_idx) / batch_size)
        requested = epochs * steps
        augment = Augmenter(axis_std=stats["std"], **cfg["augmentation"])
        history, initial_epoch, best_score, best_epoch, previous_time = [], 0, -1.0, 0, 0.0
        latest = out / "latest.json"
        active_slot = None
        if latest.exists():
            active_slot = read(latest)["slot"]
            state = read(out / f"state_{active_slot}.json")
            if state["contract_sha256"] != spec_id: raise ValueError("Resume contract mismatch")
            for name, checksum in state["checksums"].items():
                if sha(out / name) != checksum: raise ValueError("Resume checksum mismatch")
            model = keras.models.load_model(out / f"resume_{active_slot}.keras")
            restore_dropout(model, state["dropout_rng"])
            initial_epoch, history = state["epoch"], state["history"]
            best_score, best_epoch, previous_time = state["best_score"], state["best_epoch"], state["training_seconds"]
            if int(model.optimizer.iterations.numpy()) != initial_epoch * steps:
                raise ValueError("Resume optimizer count mismatch")
            print(f"Resuming {args.condition}/{args.seed}: epoch {initial_epoch}, {initial_epoch*steps} updates", flush=True)
        started = time.monotonic()
        for epoch in range(initial_epoch, epochs):
            order = np.random.default_rng([args.seed, epoch, 101]).permutation(train_idx)
            model.reset_metrics()
            epoch_started = time.monotonic()
            for b in range(steps):
                idx = order[b*batch_size:(b+1)*batch_size]
                x = np.asarray(X[idx], dtype=np.float32)
                if factors.get("augmentation"):
                    x = augment(x, np.random.default_rng([args.seed, epoch, b, 202]))
                x = norm.apply(x, stats)
                y = x if pretrain else np.eye(3, dtype=np.float32)[meta.label.to_numpy()[idx]]
                logs = model.train_on_batch(x, y, return_dict=True)
                if not np.isfinite(float(logs["loss"])):
                    raise FloatingPointError("Nonfinite training objective; refusing to save a valid run")
            row = {"epoch": epoch + 1, "optimizer_updates": int(model.optimizer.iterations.numpy()),
                   "loss": float(logs["loss"]), "lr": float(model.optimizer.learning_rate.numpy()),
                   "epoch_seconds": time.monotonic() - epoch_started}
            improved = False
            if not pretrain:
                p = predict(model, X, val_idx, stats)
                score = metrics.classification_metrics(meta.label.to_numpy()[val_idx], p)["balanced_accuracy"]
                row["val_balanced_accuracy"] = score
                if score > best_score:
                    best_score, best_epoch, improved = score, epoch + 1, True
            history.append(row)
            slot = 0 if active_slot is None else 1 - active_slot
            model_path = out / f"resume_{slot}.keras"
            model.save(model_path)
            checksums = {model_path.name: sha(model_path)}
            if not pretrain:
                best_path = out / f"best_{slot}.keras"
                if improved: shutil.copyfile(model_path, best_path)
                else: shutil.copyfile(out / f"best_{active_slot}.keras", best_path)
                checksums[best_path.name] = sha(best_path)
            state = {"contract_sha256": spec_id, "epoch": epoch + 1,
                     "history": history, "best_score": best_score, "best_epoch": best_epoch,
                     "training_seconds": previous_time + time.monotonic() - started,
                     "dropout_rng": dropout_state(model), "checksums": checksums}
            write(out / f"state_{slot}.json", state)
            write(latest, {"slot": slot})
            active_slot = slot
            print(f"{args.condition} seed={args.seed} {row}", flush=True)
            if args.stop_after_epoch and epoch + 1 == args.stop_after_epoch:
                print("Intentional resume-test stop; no completion record", flush=True)
                return
        # No early stopping: verify the actual optimizer state before evaluation.
        actual = int(model.optimizer.iterations.numpy())
        if actual != requested: raise ValueError(f"Budget mismatch: {actual} != {requested}")
        state = read(out / f"state_{active_slot}.json")
        training_seconds = state["training_seconds"]
        with open(out / "history.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader(); w.writerows(history)
        artifacts = ["history.csv", "contract.json"]
        evaluation_started = time.monotonic()
        if pretrain:
            shutil.copyfile(out / f"resume_{active_slot}.keras", out / "autoencoder.keras")
            artifacts += ["autoencoder.keras"]
        else:
            shutil.copyfile(out / f"best_{active_slot}.keras", out / "best_model.keras")
            best = keras.models.load_model(out / "best_model.keras", compile=False)
            artifacts += ["best_model.keras"]
            # Smoke never reads test windows. Production evaluates test only after selection.
            eval_parts = {"val": val_idx} if args.smoke else {
                p: splits.indices(meta, split, p) for p in ("train", "val", "test")}
            for part, idx in eval_parts.items():
                probs = predict(best, X, idx, stats)
                labels = meta.label.to_numpy()[idx].astype(np.int8)
                result = metrics.classification_metrics(labels, probs)
                from sklearn.metrics import precision_score
                result["precision_per_class"] = precision_score(labels, probs.argmax(1), labels=[0, 1, 2], average=None, zero_division=0).tolist()
                write(out / f"metrics_{part}.json", result)
                np.savez_compressed(out / f"predictions_{part}.npz", y_true=labels, y_pred=probs.argmax(1),
                                    probs=probs, subject=meta.subject.to_numpy()[idx].astype(str),
                                    window_id=idx.astype(np.int64), timestamp=meta.timestamp.to_numpy()[idx],
                                    seed=np.full(len(idx), args.seed), dataset_id=np.asarray(audit["dataset_id"]))
                artifacts += [f"metrics_{part}.json", f"predictions_{part}.npz"]
        done = {"contract_sha256": spec_id, "condition": args.condition, "seed": args.seed,
                "smoke": args.smoke, "factors": factors, "epochs_run": epochs,
                "requested_updates": requested, "optimizer_updates": actual,
                "selected_epoch": epochs if pretrain else best_epoch,
                "training_seconds": training_seconds,
                "evaluation_seconds": time.monotonic() - evaluation_started,
                "supervised_window_presentations": None if pretrain else epochs * len(train_idx),
                "pretrained_checkpoint": str(pretrained) if pretrained else None,
                "pretrained_sha256": spec.get("pretrained_sha256"),
                "n_params": int(model.count_params()), "environment": environment_info(),
                "artifacts": {p: sha(out / p) for p in artifacts}}
        write(out / "done.json", done)
        validate_done(out, spec)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--condition", choices=["pretrain"] + list(FACTORS), required=True)
    ap.add_argument("--seed", type=int, choices=config()["seeds"], required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-replica", action="store_true", help="independent E4 resume validation")
    ap.add_argument("--stop-after-epoch", type=int, default=0, help="smoke resume test only")
    args = ap.parse_args()
    if args.stop_after_epoch and not args.smoke: ap.error("--stop-after-epoch requires --smoke")
    if args.smoke_replica and (not args.smoke or args.condition != "E4"):
        ap.error("--smoke-replica is only valid for smoke E4")
    run(args)


if __name__ == "__main__": main()
