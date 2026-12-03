"""Methodological regression tests; no research outcomes or test data used."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from common import FACTORS, fingerprint, sha, validate_done, write
from factorial_stats import align, ba, bootstrap, contrasts, holm, subject_confusions
from finetune_aug import Augmenter, random_rotations
from deo import norm


class ProtocolTests(unittest.TestCase):
    def test_rotations_preserve_geometry_and_share_sensor_orientation(self):
        rng = np.random.default_rng(44)
        rotations = random_rotations(rng, 40, 30)
        np.testing.assert_allclose(rotations @ rotations.transpose(0, 2, 1), np.tile(np.eye(3), (40, 1, 1)), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-12)
        triad = rng.normal(size=(10, 30, 3)).astype(np.float32)
        raw = np.tile(triad, (1, 1, 3))
        augmenter = Augmenter(["rot"], 1, .1, .2, 30, np.ones(9))
        rotated = augmenter(raw, rng)
        np.testing.assert_array_equal(rotated[:, :, :3], rotated[:, :, 3:6])
        np.testing.assert_array_equal(rotated[:, :, :3], rotated[:, :, 6:])
        np.testing.assert_allclose(np.linalg.norm(rotated[:, :, :3], axis=-1), np.linalg.norm(triad, axis=-1), rtol=1e-6)
        np.testing.assert_array_equal(raw, np.tile(triad, (1, 1, 3)))

    def test_disabled_augmentation_is_identity(self):
        raw = np.random.default_rng(3).normal(size=(5, 500, 9)).astype(np.float32)
        no_aug = Augmenter([], .5, .1, .2, 30, np.ones(9))
        np.testing.assert_array_equal(no_aug(raw, np.random.default_rng(4)), raw)
        stats = {"mean": np.arange(9), "std": np.arange(9) + 1}
        np.testing.assert_allclose(norm.apply(raw, stats), (raw - np.arange(9))/(np.arange(9)+1), atol=1e-6)

    def test_factorial_contrast_scaling(self):
        bits = np.array([[int(f["synthetic_pretraining"]), int(f["augmentation"]), int(f["training_schedule"] == "extended")] for f in FACTORS.values()])
        p, a, t = bits.T
        score = 10 + 2*p + 3*a + 4*t + 5*p*a + 6*p*t + 7*a*t + 8*p*a*t
        c = contrasts()
        self.assertEqual(c["P:A:T"] @ score, 8)
        self.assertEqual(c["P:A"] @ score, 9)  # 5 + half of the triple interaction
        self.assertEqual(c["P"] @ score, 9.5)  # 2 + 5/2 + 6/2 + 8/4
        self.assertEqual(c["E8-E4"] @ score, 21)
        for weights in c.values(): self.assertEqual(weights.sum(), 0)

    def test_bootstrap_matches_explicit_whole_subject_resampling(self):
        y = np.tile([0, 1, 2], 4)
        subject = np.repeat(["a", "b", "c", "d"], 3)
        pred = y.copy(); pred[[0, 4, 8]] = 2
        probabilities = np.array([[np.eye(3)[pred], np.eye(3)[y]], [np.eye(3)[y], np.eye(3)[pred]]])
        cm = subject_confusions(y, probabilities, subject)
        samples = bootstrap(cm, 20000, 77)
        picks = np.random.default_rng(77).integers(4, size=(30, 4))
        for i, draw in enumerate(picks):
            np.testing.assert_allclose(samples[i], ba(cm[:, :, draw].sum(2)))
        # The paired seed-average difference is exactly zero in every resample.
        np.testing.assert_allclose((samples[:, 0] - samples[:, 1]).mean(1), 0, atol=1e-15)

    def test_alignment_and_label_guard(self):
        ref = {"window_id": np.array([1, 2, 3]), "subject": np.array(["a", "b", "b"]), "y_true": np.array([0, 1, 2])}
        candidate = {k: v[::-1] for k, v in ref.items()}
        candidate["probs"] = np.eye(3)[::-1]
        np.testing.assert_array_equal(align(ref, candidate)["probs"], np.eye(3))
        candidate["y_true"] = np.array([0, 0, 0])
        with self.assertRaisesRegex(ValueError, "y_true"): align(ref, candidate)

    def test_holm_and_completed_run_integrity(self):
        np.testing.assert_allclose(holm([.01, .04, .03]), [.03, .06, .06])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp); (p / "model").write_text("good")
            spec = {"seed": 30}
            write(p / "done.json", {"contract_sha256": fingerprint(spec), "optimizer_updates": 4,
                  "requested_updates": 4, "artifacts": {"model": sha(p / "model")}})
            validate_done(p, spec)
            (p / "model").write_text("bad")
            with self.assertRaisesRegex(ValueError, "Artifact mismatch"): validate_done(p, spec)


if __name__ == "__main__": unittest.main()
