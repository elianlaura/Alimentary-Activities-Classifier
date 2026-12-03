"""Paired subject-cluster bootstrap and explicitly scaled factorial contrasts."""
import numpy as np
from scipy.stats import ttest_1samp
from common import FACTORS

PAIRS = [("pretraining", a, b) for a, b in (("E5", "E1"), ("E6", "E2"), ("E7", "E3"), ("E8", "E4"))]
PAIRS += [("augmentation", a, b) for a, b in (("E2", "E1"), ("E4", "E3"), ("E6", "E5"), ("E8", "E7"))]
PAIRS += [("extension", a, b) for a, b in (("E3", "E1"), ("E4", "E2"), ("E7", "E5"), ("E8", "E6"))]


def contrasts():
    names = list(FACTORS)
    result = {}
    for family, a, b in PAIRS:
        v = np.zeros(8)
        v[names.index(a)], v[names.index(b)] = 1, -1
        result[f"{a}-{b}"] = v
    bits = np.array([[int(f["synthetic_pretraining"]), int(f["augmentation"]),
                      int(f["training_schedule"] == "extended")] for f in FACTORS.values()])
    # Main effects: mean high-low (1/4). Two-way: averaged difference-in-differences
    # (1/2). Three-way: difference of difference-in-differences (1).
    for label, axes in (("P", [0]), ("A", [1]), ("T", [2]),
                        ("P:A", [0, 1]), ("P:T", [0, 2]), ("A:T", [1, 2]), ("P:A:T", [0, 1, 2])):
        result[label] = np.prod(2 * bits[:, axes] - 1, axis=1) / (2 ** (3 - len(axes)))
    return result


def align(reference, candidate):
    """Reorder a run by immutable row IDs, then reject any mismatch in paired units."""
    order = np.argsort(candidate["window_id"])
    got = {k: candidate[k][order] for k in ("window_id", "subject", "y_true", "probs")}
    if len(np.unique(got["window_id"])) != len(got["window_id"]):
        raise ValueError("Duplicate window IDs")
    for k in ("window_id", "subject", "y_true"):
        if not np.array_equal(reference[k], got[k]): raise ValueError(f"Paired {k} mismatch")
    p = got["probs"]
    if p.shape != (len(got["y_true"]), 3) or not np.isfinite(p).all():
        raise ValueError("Invalid probability array")
    if np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError("Probabilities are not normalized")
    return got


def subject_confusions(y, probabilities, subjects):
    """probabilities shape: condition, seed, window, class."""
    unique, inv = np.unique(subjects, return_inverse=True)
    cm = np.zeros(probabilities.shape[:2] + (len(unique), 3, 3), dtype=np.int64)
    for e in range(cm.shape[0]):
        for seed in range(cm.shape[1]):
            np.add.at(cm[e, seed], (inv, y, probabilities[e, seed].argmax(-1)), 1)
    return cm


def ba(cm):
    support = cm.sum(-1)
    recalls = np.divide(np.diagonal(cm, axis1=-2, axis2=-1), support,
                        out=np.zeros_like(support, dtype=float), where=support > 0)
    return recalls.sum(-1) / (support > 0).sum(-1)


def bootstrap(cm, n=20000, seed=20270101):
    """Identical subject draws for every cell/seed; pooled-window BA within seed.

    Return n x condition x seed. Only subjects are resampled. Training seeds
    are kept fixed and averaged AFTER calculating each seed's paired contrast.
    """
    if n < 20000: raise ValueError("At least 20,000 subject bootstrap resamples required")
    rng = np.random.default_rng(seed)
    n_subjects = cm.shape[2]
    out = np.empty((n,) + cm.shape[:2])
    for start in range(0, n, 250):
        size = min(250, n - start)
        picks = rng.integers(n_subjects, size=(size, n_subjects))
        weights = np.zeros((size, n_subjects), dtype=np.int64)
        np.add.at(weights, (np.arange(size)[:, None], picks), 1)
        boot_cm = np.einsum("bs,ecsij->becij", weights, cm, optimize=True)
        out[start:start+size] = ba(boot_cm)
    return out


def holm(pvalues):
    pvalues = np.asarray(pvalues)
    order = np.argsort(pvalues)
    corrected = np.minimum(1, np.maximum.accumulate(pvalues[order] * (len(order) - np.arange(len(order)))))
    result = np.empty(len(order))
    result[order] = corrected
    return result


def comparisons(points, draws):
    rows = []
    for name, weights in contrasts().items():
        per_seed = weights @ points * 100
        boot = np.einsum("e,bes->bs", weights, draws).mean(1) * 100
        t, p = ttest_1samp(per_seed, popmean=0)
        if np.all(per_seed == 0): t, p = 0.0, 1.0
        rows.append({"comparison": name, "primary": name == "E8-E4",
                     "difference_pp": float(per_seed.mean()), "seed_sd_pp": float(per_seed.std(ddof=1)),
                     "ci95_low_pp": float(np.percentile(boot, 2.5)), "ci95_high_pp": float(np.percentile(boot, 97.5)),
                     "t": float(t) if np.isfinite(t) else None, "df": len(per_seed) - 1,
                     "p": float(p), "degenerate_seed_variance": bool(np.std(per_seed) < 1e-14)})
    for row, p in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm_19"] = float(p)
    return rows
