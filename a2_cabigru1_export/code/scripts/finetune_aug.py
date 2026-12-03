#!/usr/bin/env python
"""Run deo-classifier/scripts/finetune.py unchanged, adding data augmentation and loss options.

    python finetune_aug.py [--aug noise,scale,rot] [--drink-alpha-mult 2] [--label-smoothing 0.1] \
        [finetune.py options, e.g. --gamma 0]

Augmentation (training windows only; validation and test are untouched). Each transform is applied
to each window independently with probability --aug-prob, on the inputs that finetune.py feeds
the model (raw units with --norm none, z-scores with --norm train):
  noise  additive Gaussian noise, per axis sigma = --noise-sigma x the training-subject std of that
         axis (norm_train.json, expressed in the input units)
  scale  one factor ~ N(1, --scale-sigma) per sensor (acc, gyr, mag); the three axes of a sensor
         share it, so the direction of each vector is kept
  rot    one random 3-D rotation per window (axis uniform on the sphere, angle uniform in
         [-rot-max-deg, +rot-max-deg]) applied to the acc, gyr and mag triads alike, as a change of
         the device orientation (only valid on raw inputs, where the axes are not rescaled)
With augmentation, keras.Model.fit receives a shuffled PyDataset with the same batch size instead of
the arrays; without it, fit is called exactly as in finetune.py.

--variant NAME (with --pretrained none) trains that encoder from scratch, as finetune_variant.py does
(e.g. F1_F5).

Loss: finetune.py builds CategoricalFocalCrossentropy(gamma=--gamma, alpha=inverse class frequency).
--drink-alpha-mult multiplies the DRINK weight; --label-smoothing is passed to the same loss.
--gamma 0 (a finetune.py option) turns it into class-weighted cross-entropy.
The options are recorded in done.json under "augmentation".
"""
import argparse
import json
import os
import runpy
import sys

import numpy as np

DEO_REPO = os.environ.get("DEO_REPO", "/mnt/beegfs/home/elian.riveros/deo-classifier")
sys.path.insert(0, DEO_REPO)

TRANSFORMS = ("noise", "scale", "rot")
DRINK = 0  # deo.CLASS_NAMES = ["DRINK", "EAT", "OTHER"]


def random_rotations(rng, n, max_deg):
    """n rotation matrices (Rodrigues): axis uniform on the sphere, angle uniform in [-max, max]."""
    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = np.deg2rad(rng.uniform(-max_deg, max_deg, size=n))
    k = np.zeros((n, 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    k = k - k.transpose(0, 2, 1)
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3)[None] + s * k + (1 - c) * (k @ k)


class Augmenter:
    def __init__(self, transforms, prob, noise_sigma, scale_sigma, rot_max_deg, axis_std):
        self.transforms, self.prob = transforms, prob
        self.noise_sigma, self.scale_sigma, self.rot_max_deg = noise_sigma, scale_sigma, rot_max_deg
        self.axis_std = np.asarray(axis_std, dtype=np.float32)

    def __call__(self, x, rng):
        x = x.copy()
        n = len(x)
        if "rot" in self.transforms:
            on = rng.random(n) < self.prob
            if on.any():
                rot = random_rotations(rng, int(on.sum()), self.rot_max_deg).astype(np.float32)
                for k in range(3):
                    x[on, :, 3 * k:3 * k + 3] = np.einsum("ntj,nij->nti", x[on, :, 3 * k:3 * k + 3], rot)
        if "scale" in self.transforms:
            on = (rng.random(n) < self.prob)[:, None]
            factor = np.where(on, rng.normal(1.0, self.scale_sigma, size=(n, 3)), 1.0).astype(np.float32)
            x *= np.repeat(factor, 3, axis=1)[:, None, :]
        if "noise" in self.transforms:
            on = (rng.random(n) < self.prob)[:, None, None]
            noise = rng.normal(size=x.shape).astype(np.float32) * (self.noise_sigma * self.axis_std)
            x += np.where(on, noise, 0.0).astype(np.float32)
        return x


def pop_value(argv, name, default):
    if name not in argv:
        return default
    i = argv.index(name)
    value = argv[i + 1]
    del argv[i:i + 2]
    return value


def main():
    argv = sys.argv[1:]
    aug = pop_value(argv, "--aug", "none")
    transforms = () if aug == "none" else tuple(aug.split(","))
    if any(t not in TRANSFORMS for t in transforms):
        raise SystemExit("unknown transform in --aug %r (expected a comma list of %s)" % (aug, ", ".join(TRANSFORMS)))
    cfg = {
        "transforms": list(transforms),
        "prob": float(pop_value(argv, "--aug-prob", 0.5)),
        "noise_sigma": float(pop_value(argv, "--noise-sigma", 0.05)),
        "scale_sigma": float(pop_value(argv, "--scale-sigma", 0.1)),
        "rot_max_deg": float(pop_value(argv, "--rot-max-deg", 15.0)),
        "drink_alpha_mult": float(pop_value(argv, "--drink-alpha-mult", 1.0)),
        "label_smoothing": float(pop_value(argv, "--label-smoothing", 0.0)),
    }
    variant = pop_value(argv, "--variant", None)
    if variant is not None and argv[argv.index("--pretrained") + 1].lower() != "none":
        raise SystemExit("--variant trains from scratch: use --pretrained none")
    data_dir = argv[argv.index("--data-dir") + 1]
    out_dir = argv[argv.index("--out-dir") + 1]
    seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 0
    input_norm = argv[argv.index("--norm") + 1] if "--norm" in argv else "train"
    if "rot" in transforms and input_norm != "none":
        raise SystemExit("rotation needs raw inputs (--norm none): z-scores rescale the axes separately")

    import keras
    from deo import norm

    stats = norm.load_stats(os.path.join(data_dir, "norm_train.json"))
    # noise sigma in the units the model sees: raw std for --norm none, 1 for z-scored inputs
    axis_std = stats["std"] if input_norm == "none" else [1.0] * len(stats["std"])
    augment = Augmenter(transforms, cfg["prob"], cfg["noise_sigma"], cfg["scale_sigma"], cfg["rot_max_deg"],
                        axis_std)

    class AugmentedWindows(keras.utils.PyDataset):
        def __init__(self, x, y, batch_size):
            super().__init__(workers=4, use_multiprocessing=False)
            self.x, self.y, self.batch_size = x, y, batch_size
            self.rng = np.random.default_rng(seed + 1000)
            self.epoch = 0
            self.order = self.rng.permutation(len(x))

        def __len__(self):
            return int(np.ceil(len(self.x) / self.batch_size))

        def __getitem__(self, i):
            sel = np.sort(self.order[i * self.batch_size:(i + 1) * self.batch_size])
            # one generator per batch and epoch: reproducible with several worker threads
            rng = np.random.default_rng([seed, self.epoch, i])
            return augment(self.x[sel], rng), self.y[sel]

        def on_epoch_end(self):
            self.epoch += 1
            self.order = self.rng.permutation(len(self.x))

    original_fit = keras.Model.fit

    def fit(model, x=None, y=None, batch_size=None, **kwargs):
        if not transforms:
            return original_fit(model, x, y, batch_size=batch_size, **kwargs)
        return original_fit(model, AugmentedWindows(x, y, batch_size or 32), **kwargs)

    keras.Model.fit = fit

    original_loss = keras.losses.CategoricalFocalCrossentropy

    def focal_loss(*args, alpha=0.25, **kwargs):
        if cfg["drink_alpha_mult"] != 1.0:
            alpha = list(alpha)
            alpha[DRINK] *= cfg["drink_alpha_mult"]
        if cfg["label_smoothing"]:
            kwargs["label_smoothing"] = cfg["label_smoothing"]
        return original_loss(*args, alpha=alpha, **kwargs)

    keras.losses.CategoricalFocalCrossentropy = focal_loss

    if variant is not None:  # same replacement as finetune_variant.py
        import deo.models
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from finetune_variant import ALL_VARIANTS, encoder_builder
        if variant not in ALL_VARIANTS or variant == "cabigru":
            raise SystemExit("unsupported --variant %r" % variant)
        build = encoder_builder(variant)
        deo.models.build_autoencoder_s = lambda input_shape=(500, 9), **kwargs: build(tuple(input_shape))
        deo.models.encoder_from_autoencoder = lambda model: model
        cfg["encoder_variant"] = variant

    script = os.path.join(DEO_REPO, "scripts", "finetune.py")
    sys.argv = [script] + argv
    runpy.run_path(script, run_name="__main__")

    done = os.path.join(out_dir, "done.json")
    with open(done) as handle:
        info = json.load(handle)
    if info.get("augmentation") != cfg:
        info["augmentation"] = cfg
        with open(done, "w") as handle:
            json.dump(info, handle, indent=2)
    print("[finetune-aug] %s" % json.dumps(cfg), flush=True)


if __name__ == "__main__":
    main()
