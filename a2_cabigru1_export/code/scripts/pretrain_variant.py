#!/usr/bin/env python
"""Run deo-classifier/scripts/pretrain.py unchanged, with a CABiGRU variant encoder (screen_models.VARIANTS).

    python pretrain_variant.py --variant F1_F5 [--decoder conv5bn] --data-dir ... --corpus ... --seed 30 \
        --out-dir ... [pretrain.py options]

--decoder cabigru (default): ``deo.models.build_autoencoder_s`` is replaced by
build_cabigru_variant_autoencoder (variant encoder + unchanged CABiGRU decoder); with --output
sigmoid, build_autoencoder_legacy wraps it as before.
--decoder conv5bn: both builders are replaced, so the k=5 output layer keeps the activation that
--output asks for (build_autoencoder_legacy would otherwise swap it for a per-sample Dense).
The variant and the decoder are recorded in done.json.
"""
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEO_REPO = os.environ.get("DEO_REPO", "/mnt/beegfs/home/elian.riveros/deo-classifier")
sys.path.insert(0, HERE)
sys.path.insert(0, DEO_REPO)

import deo.models  # noqa: E402
from screen_models import VARIANTS, build_cabigru_variant_autoencoder  # noqa: E402


def main():
    argv = sys.argv[1:]
    i = argv.index("--variant")
    variant = argv[i + 1]
    del argv[i:i + 2]
    decoder = "cabigru"
    if "--decoder" in argv:
        i = argv.index("--decoder")
        decoder = argv[i + 1]
        del argv[i:i + 2]
    if decoder not in ("cabigru", "conv5bn"):
        raise SystemExit("unknown decoder %r" % decoder)
    if variant not in VARIANTS:
        raise SystemExit("unknown variant %r" % variant)
    out_dir = argv[argv.index("--out-dir") + 1]
    config = VARIANTS[variant]
    deo.models.build_autoencoder_s = lambda input_shape=(500, 9), **kw: build_cabigru_variant_autoencoder(
        tuple(input_shape), decoder=decoder, output="linear", **config)
    if decoder != "cabigru":
        deo.models.build_autoencoder_legacy = lambda input_shape=(500, 9): build_cabigru_variant_autoencoder(
            tuple(input_shape), decoder=decoder, output="sigmoid", **config)

    script = os.path.join(DEO_REPO, "scripts", "pretrain.py")
    sys.argv = [script] + argv
    runpy.run_path(script, run_name="__main__")

    done = os.path.join(out_dir, "done.json")
    with open(done) as handle:
        info = json.load(handle)
    if info.get("encoder_variant") != variant or info.get("decoder") != decoder:
        info["encoder_variant"] = variant
        info["encoder_config"] = config
        info["decoder"] = decoder
        with open(done, "w") as handle:
            json.dump(info, handle, indent=2)
    print("[pretrain-variant] %s, decoder %s" % (variant, decoder), flush=True)


if __name__ == "__main__":
    main()
