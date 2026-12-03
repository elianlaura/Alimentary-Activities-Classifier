#!/usr/bin/env python
"""Run deo-classifier/scripts/finetune.py unchanged from scratch, with the encoder chosen by --variant.

    python finetune_variant.py --variant F2_meanreadout --pretrained none [finetune.py options]

Variants: cabigru (original code path, nothing replaced), cnnbigru (encoder of
cnnbigru_neighborhood/models.py), and the CABiGRU variants of screen_models.VARIANTS.
For every variant except cabigru, ``deo.models.build_autoencoder_s`` returns the encoder
itself and ``deo.models.encoder_from_autoencoder`` is the identity, so finetune.py attaches
the same head and runs the same training loop. The variant is recorded in done.json.
"""
import importlib.util
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEO_REPO = os.environ.get("DEO_REPO", "/mnt/beegfs/home/elian.riveros/deo-classifier")
CNNBIGRU_MODELS = os.path.join(HERE, "..", "cnnbigru_neighborhood", "models.py")
sys.path.insert(0, HERE)
sys.path.insert(0, DEO_REPO)

import deo.models  # noqa: E402
from screen_models import VARIANTS, build_cabigru_variant  # noqa: E402

ALL_VARIANTS = ["cabigru", "cnnbigru"] + list(VARIANTS)


def load_cnnbigru_encoder_builder():
    spec = importlib.util.spec_from_file_location("cnnbigru_models", CNNBIGRU_MODELS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_encoder


def encoder_builder(variant):
    if variant == "cnnbigru":
        build = load_cnnbigru_encoder_builder()
        return lambda shape: build(shape)
    return lambda shape: build_cabigru_variant(shape, **VARIANTS[variant])


def pop_option(argv, name):
    if name not in argv:
        raise SystemExit("%s is required" % name)
    i = argv.index(name)
    value = argv[i + 1]
    del argv[i:i + 2]
    return value


def main():
    argv = sys.argv[1:]
    variant = pop_option(argv, "--variant")
    if variant not in ALL_VARIANTS:
        raise SystemExit("unknown variant %r (expected one of %s)" % (variant, ", ".join(ALL_VARIANTS)))
    if argv[argv.index("--pretrained") + 1].lower() != "none":
        raise SystemExit("the screen trains from scratch: use --pretrained none")
    out_dir = argv[argv.index("--out-dir") + 1]

    if variant != "cabigru":
        build = encoder_builder(variant)
        deo.models.build_autoencoder_s = lambda input_shape=(500, 9), **kwargs: build(tuple(input_shape))
        deo.models.encoder_from_autoencoder = lambda model: model

    script = os.path.join(DEO_REPO, "scripts", "finetune.py")
    sys.argv = [script] + argv
    runpy.run_path(script, run_name="__main__")

    done = os.path.join(out_dir, "done.json")
    with open(done) as handle:
        info = json.load(handle)
    if "encoder_variant" not in info:
        import tensorflow as tf
        model = tf.keras.models.load_model(os.path.join(out_dir, "best_model.keras"), compile=False)
        encoder = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)][0]
        info["encoder_variant"] = variant
        info["encoder_config"] = VARIANTS.get(variant, {})
        info["encoder_params"] = int(encoder.count_params())
        with open(done, "w") as handle:
            json.dump(info, handle, indent=2)
    print("[finetune-variant] %s: encoder params %d" % (variant, info["encoder_params"]), flush=True)


if __name__ == "__main__":
    main()
