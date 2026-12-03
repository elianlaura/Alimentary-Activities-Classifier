#!/usr/bin/env python
"""Create a canonical, CPU-generated CABiGRU initialization for one seed.

Every synthetic-volume run for a seed loads the same weights file.  Building the
initial model on CPU avoids the device/host-dependent GPU initializer behavior
observed during the first Phase-A attempt.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

# Must be set before TensorFlow is imported.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

CODE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")
sys.path.insert(0, CODE_DIR)
from deo.utils import environment_info, set_seed, write_json  # noqa: E402


def weights_fingerprint(model):
    digest = hashlib.sha256()
    for weight in model.weights:
        value = np.ascontiguousarray(weight.numpy())
        digest.update(weight.name.encode("utf-8"))
        digest.update(str(value.shape).encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def sha256_file(path, chunk=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--output", choices=["linear", "sigmoid"], default="sigmoid")
    args = ap.parse_args()

    done_path = os.path.join(args.out_dir, "done.json")
    if os.path.isfile(done_path):
        print("[initial-weights] %s already done" % args.out_dir)
        return
    os.makedirs(args.out_dir, exist_ok=True)

    import tensorflow as tf
    import keras
    from deo.models import build_autoencoder_legacy, build_autoencoder_s

    tf.config.set_visible_devices([], "GPU")
    tf.config.experimental.enable_op_determinism()
    set_seed(args.seed, deterministic=True)
    keras.utils.set_random_seed(args.seed)
    with tf.device("/CPU:0"):
        model = build_autoencoder_s() if args.output == "linear" else build_autoencoder_legacy()
        # Materialize all variables on CPU before writing the canonical file.
        model(np.zeros((1, 500, 9), dtype=np.float32), training=False)

    weights_path = os.path.join(args.out_dir, "autoencoder.weights.h5")
    model.save_weights(weights_path)
    record = {
        "protocol": "canonical_cpu_initialization_v1",
        "seed": args.seed,
        "output": args.output,
        "weights": os.path.abspath(weights_path),
        "weights_file_sha256": sha256_file(weights_path),
        "weights_fingerprint": weights_fingerprint(model),
        "n_params": int(model.count_params()),
        "device": "CPU",
        "environment": environment_info(),
    }
    write_json(done_path, record)
    print("[initial-weights] seed %d fingerprint %s" % (
        args.seed, record["weights_fingerprint"]), flush=True)


if __name__ == "__main__":
    main()
