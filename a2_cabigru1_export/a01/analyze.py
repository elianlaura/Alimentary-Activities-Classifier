#!/usr/bin/env python
"""Require 40 certified runs, then produce paired statistics and paper artifacts."""
import csv
import os
from pathlib import Path
import numpy as np
from common import HERE, PIPE, FACTORS, config, read, validate_done, verify_audit, write
from plan import expected, manifest
from factorial_stats import align, ba, bootstrap, comparisons, subject_confusions


def table(path, rows):
    with open(path, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def plots(out, summary, rows, histories, confusion):
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(FACTORS)
    means = np.array([r["balanced_accuracy_mean"] * 100 for r in summary])
    low = np.array([r["ba_subject_ci95_low"] * 100 for r in summary])
    high = np.array([r["ba_subject_ci95_high"] * 100 for r in summary])
    fig, ax = plt.subplots(figsize=(8, 4))
    # Draw intervals independently of means: percentile CIs need not contain the point.
    ax.vlines(range(8), low, high, color="steelblue")
    ax.scatter(range(8), means, color="navy")
    ax.set(xticks=range(8), xticklabels=names, ylabel="Balanced accuracy (%)",
           title="95% subject-bootstrap CI; mean over five fixed training seeds")
    fig.tight_layout(); fig.savefig(out / "balanced_accuracy.pdf"); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, (a, b, hold) in zip(axes, (("synthetic_pretraining", "augmentation", "training_schedule"),
                                     ("synthetic_pretraining", "training_schedule", "augmentation"),
                                     ("augmentation", "training_schedule", "synthetic_pretraining"))):
        for state in (False, True):
            ys = []
            for x in (False, True):
                idx = [i for i, e in enumerate(names) if bool_value(FACTORS[e][a]) == x and bool_value(FACTORS[e][b]) == state]
                ys.append(means[idx].mean())
            ax.plot([0, 1], ys, "o-", label=f"{b}={state}")
        ax.set(xticks=[0, 1], xticklabels=["off", "on"], xlabel=a)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Balanced accuracy (%)")
    fig.tight_layout(); fig.savefig(out / "interactions.pdf"); plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharey=True)
    for ax, e in zip(axes.flat, names):
        for seed, h in histories[e]: ax.plot(h["optimizer_updates"], h["val_balanced_accuracy"], label=str(seed), alpha=.7)
        ax.set(title=e, xlabel="Supervised optimizer updates", ylabel="Validation BA")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "learning_curves.pdf"); plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, e, cm in zip(axes.flat, names, confusion):
        normalized = cm / cm.sum(1, keepdims=True)
        ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3): ax.text(j, i, f"{normalized[i,j]:.2f}", ha="center", va="center")
        ax.set(title=e, xlabel="Predicted", ylabel="True", xticks=[0, 1, 2], yticks=[0, 1, 2])
    fig.tight_layout(); fig.savefig(out / "confusion_matrices.pdf"); plt.close(fig)


def bool_value(value):
    return value == "extended" if isinstance(value, str) else value


def main():
    cfg, audit = config(), read(HERE / "audit.json")
    verify_audit(audit)
    m = manifest(audit)
    out = PIPE / "runs_a01/analysis"
    out.mkdir(parents=True, exist_ok=True)
    pending = [r for r in m["runs"] if r["status"] != "complete_validated"]
    write(out / "status.json", {"valid_runs": 40-len(pending), "required_runs": 40, "pending": pending})
    if pending:
        print(f"Analysis pending: {40-len(pending)}/40 valid runs. No results imputed.")
        raise SystemExit(2)
    all_probs, per_seed, histories, confusion = [], [], {}, []
    reference = None
    metric_keys = ["balanced_accuracy", "f1_macro", "f1_weighted", "mAP_score"]
    for e in FACTORS:
        probs, histories[e], cms = [], [], []
        for seed in cfg["seeds"]:
            d = PIPE / "runs_a01/finetune" / e / f"seed{seed}"
            done = validate_done(d, expected(audit, e, seed))
            with np.load(d / "predictions_test.npz", allow_pickle=False) as p:
                if str(p["dataset_id"]) != audit["dataset_id"]: raise ValueError("Dataset mismatch")
                assert np.all(p["seed"] == seed)
                if reference is None:
                    order = np.argsort(p["window_id"])
                    reference = {k: p[k][order] for k in ("window_id", "subject", "y_true")}
                aligned = align(reference, p)
                probs.append(aligned["probs"])
            metric = read(d / "metrics_test.json")
            row = {"condition": e, "seed": seed, **{k: metric[k] for k in metric_keys},
                   "training_seconds": done["training_seconds"], "evaluation_seconds": done["evaluation_seconds"],
                   "optimizer_updates": done["optimizer_updates"], "selected_epoch": done["selected_epoch"]}
            for k in ("precision_per_class", "sensitivity", "specificity", "f1_per_class"):
                for c, value in enumerate(metric[k]): row[f"{k}_{c}"] = value
            per_seed.append(row)
            cms.append(metric["confusion_matrix"])
            histories[e].append((seed, np.genfromtxt(d / "history.csv", delimiter=",", names=True)))
        all_probs.append(probs)
        confusion.append(np.sum(cms, axis=0))
    cm = subject_confusions(reference["y_true"], np.asarray(all_probs), reference["subject"])
    points = ba(cm.sum(2))
    reported = np.array([r["balanced_accuracy"] for r in per_seed]).reshape(8, 5)
    if not np.allclose(points, reported, atol=1e-10): raise ValueError("Saved metrics disagree with predictions")
    draws = bootstrap(cm, **{"n": cfg["bootstrap"]["resamples"], "seed": cfg["bootstrap"]["seed"]})
    summary = []
    for i, e in enumerate(FACTORS):
        r = {"condition": e}
        selected = [row for row in per_seed if row["condition"] == e]
        for k in selected[0]:
            if k in ("condition", "seed"): continue
            values = [s[k] for s in selected]
            r[k + "_mean"], r[k + "_sd"] = float(np.mean(values)), float(np.std(values, ddof=1))
        r["ba_subject_ci95_low"], r["ba_subject_ci95_high"] = np.percentile(draws[:, i].mean(1), [2.5, 97.5]).tolist()
        summary.append(r)
    comparisons_rows = comparisons(points, draws)
    table(out / "per_seed.csv", per_seed)
    table(out / "aggregate.csv", summary)
    table(out / "comparisons.csv", comparisons_rows)
    write(out / "comparisons.json", comparisons_rows)
    costs = [validate_done(PIPE / "runs_a01/pretrain" / f"seed{s}") for s in cfg["seeds"]]
    write(out / "compute_cost.json", {
        "supervised_gpu_hours": sum(r["training_seconds"] for r in per_seed)/3600,
        "pretraining_gpu_hours_once_per_seed": sum(r["training_seconds"] for r in costs)/3600,
        "generator_training_seconds_historical": {c: p["training"]["seconds_this_run"] for c, p in audit["generator_provenance"].items()},
        "generator_sampling_seconds_historical": {c: p["sampling"]["seconds_this_run"] for c, p in audit["generator_provenance"].items()},
        "cost_scope": "Allocated one-GPU training wall time including validation/checkpointing. Historical generator cost amortized across corpus reuse; energy not measured."})
    lines = [r"\begin{tabular}{lrrrr}", r"\hline", r"Config. & BA (\%) & Macro-F1 & Weighted-F1 & mAP \\", r"\hline"]
    for r in summary:
        values = [f"{100*r[k+'_mean']:.2f} $\\pm$ {100*r[k+'_sd']:.2f}" for k in metric_keys]
        lines.append(r["condition"] + " & " + " & ".join(values) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    (out / "results.tex").write_text("\n".join(lines) + "\n")
    lines = [r"\begin{tabular}{lrrr}", r"\hline", r"Contrast & $\Delta$ BA (pp) & 95\% CI & $p_{\rm Holm}$ \\", r"\hline"]
    for r in comparisons_rows:
        lines.append(f"{r['comparison']} & {r['difference_pp']:.2f} & [{r['ci95_low_pp']:.2f}, {r['ci95_high_pp']:.2f}] & {r['p_holm_19']:.3g}" + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    (out / "contrasts.tex").write_text("\n".join(lines) + "\n")
    plots(out, summary, comparisons_rows, histories, confusion)
    primary = next(r for r in comparisons_rows if r["primary"])
    evidence = ("The interval excludes zero." if primary["ci95_low_pp"] > 0 or primary["ci95_high_pp"] < 0
                else "The interval includes zero; this does not establish equivalence.")
    result_text = (f"E8 minus E4: {primary['difference_pp']:.2f} percentage points, paired subject-bootstrap 95% CI "
                   f"[{primary['ci95_low_pp']:.2f}, {primary['ci95_high_pp']:.2f}]; paired t({primary['df']})="
                   f"{primary['t']}, Holm-adjusted p={primary['p_holm_19']:.4g}. {evidence}")
    (out / "report.md").write_text(
        "# A01 completed factorial study\n\n" + result_text + "\n\n"
        "All 40 runs satisfy the frozen protocol. See a01/README.md and a01/AUDIT.md for methods and provenance. "
        "aggregate.csv reports mean and sample SD over five training seeds; comparisons.csv reports 19 planned contrasts. "
        "Twenty thousand paired resamples draw test subjects with replacement, retain every window, pool class counts within each seed, "
        "then average paired differences over the fixed five seeds. The same subject draw is used for every condition and seed. "
        "These intervals describe participant sampling uncertainty conditional on the trained seeds, not seed sampling uncertainty. "
        "The complementary t-tests have four degrees of freedom; Holm correction covers all 19 contrasts.\n\n"
        "Main effects are averaged high-minus-low differences. Two-way interactions are difference-in-differences averaged over the third "
        "factor; the three-way interaction is a difference of those differences. Positive or negative interactions describe departures "
        "from additivity on the BA percentage-point scale. They are not mechanisms or proof of equivalence.\n\n"
        "Limitations: one fixed subject split; five seeds; correlated repeated windows within participants; fixed generator and corpus; "
        "historical sample shards are unavailable for byte-for-byte corpus replay; no energy measurement. "
        "The attention generator and train-normalized linear reconstruction differ from historical recipes, so historical scores "
        "are not pooled. Inspect all confidence intervals and compute_cost.json when judging complementary benefits and additional cost.\n")
    (out / "reviewer_response.md").write_text(
        "We thank the reviewers for identifying the confounding of synthetic pretraining, supervised augmentation, and training duration. "
        "We conducted a full 2³ factorial study with five matched seeds (40 supervised runs), identical subject partitions (55/10/29), "
        "CABiGRU architecture, train-only normalization, optimizer and validation-based model selection. "
        "The standard and extended budgets were exactly 36,000 and 144,000 supervised updates. "
        "We applied the same rotation, scaling and noise settings whenever augmentation was enabled, and reused one synthetic-pretrained "
        "encoder per seed across the four corresponding conditions. " + result_text + " "
        "We report all main effects and interactions, 20,000-resample paired subject-bootstrap intervals, complementary seed-paired "
        "t-tests with Holm correction, and pretraining cost separately. Historical results are clearly separated from this corrected protocol.\n")
    print(result_text)


if __name__ == "__main__": main()
