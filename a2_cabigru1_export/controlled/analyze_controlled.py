#!/usr/bin/env python
"""Analyze the completed fixed-23,500-update CABiGRU volume experiment."""
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

VOLUMES = [
    ("x0p25", 0.25, "×0.25"), ("x0p5", 0.5, "×0.5"), ("x0p75", 0.75, "×0.75"),
    ("x1", 1.0, "×1"), ("x2", 2.0, "×2"), ("x5", 5.0, "×5"),
    ("x10", 10.0, "×10"), ("x20", 20.0, "×20"), ("x40", 40.0, "×40"),
]
SEEDS = [30, 31, 32, 33, 34]
APPROACHES = ("DPT", "DPT-AFT")


def read_json(path):
    with open(path) as handle:
        return json.load(handle)


def write_json(path, payload):
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def controlled_condition(slug, approach):
    base = "diff_attn_%s_fixed23500" % slug
    return base if approach == "DPT" else base + "_ep200bal_aug_strong"


def original_condition(slug, approach):
    if approach == "DPT":
        return "diff_attn_x1_es" if slug == "x1" else None
    return "diff_attn_%s_es_ep200bal_aug_strong" % slug


def controlled_run(root, slug, approach, seed):
    return os.path.join(root, "finetune", "deo_dedup", controlled_condition(slug, approach), "seed%d" % seed)


def original_run(attn_root, sweep_root, slug, approach, seed):
    condition = original_condition(slug, approach)
    if condition is None:
        return None
    root = attn_root if slug == "x1" else sweep_root
    return os.path.join(root, "finetune", "deo_dedup", condition, "seed%d" % seed)


def ba_from_confusions(cm):
    support = cm.sum(axis=-1)
    recall = np.divide(np.diagonal(cm, axis1=-2, axis2=-1), support,
                       out=np.zeros_like(support, dtype=float), where=support > 0)
    present = support > 0
    return (recall * present).sum(axis=-1) / np.maximum(present.sum(axis=-1), 1)


def subject_confusions(y_true, y_pred, subjects, ordered_subjects):
    subject_to_index = {subject: i for i, subject in enumerate(ordered_subjects)}
    cm = np.zeros((len(ordered_subjects), 3, 3), dtype=np.int64)
    subject_index = np.asarray([subject_to_index[str(value)] for value in subjects], dtype=int)
    np.add.at(cm, (subject_index, y_true.astype(int), y_pred.astype(int)), 1)
    return cm


def paired_subject_bootstrap(volume_predictions, baseline_predictions, n_boot, seed):
    """CI for mean-over-training-seeds BA difference, resampling paired subjects."""
    ordered_subjects = sorted({str(x) for x in volume_predictions[0][2]})
    volume_cm = []
    baseline_cm = []
    for volume, baseline in zip(volume_predictions, baseline_predictions):
        y_v, pred_v, subject_v = volume
        y_b, pred_b, subject_b = baseline
        if not (np.array_equal(y_v, y_b) and np.array_equal(subject_v.astype(str), subject_b.astype(str))):
            raise ValueError("paired predictions do not have identical test labels/subjects")
        if sorted({str(x) for x in subject_v}) != ordered_subjects:
            raise ValueError("test-subject set differs across seeds")
        volume_cm.append(subject_confusions(y_v, pred_v, subject_v.astype(str), ordered_subjects))
        baseline_cm.append(subject_confusions(y_b, pred_b, subject_b.astype(str), ordered_subjects))
    volume_cm = np.asarray(volume_cm)
    baseline_cm = np.asarray(baseline_cm)
    observed = float((ba_from_confusions(volume_cm.sum(axis=1)) -
                      ba_from_confusions(baseline_cm.sum(axis=1))).mean())
    rng = np.random.default_rng(seed)
    differences = np.empty(n_boot, dtype=float)
    chunk_size = 1000
    for start in range(0, n_boot, chunk_size):
        count = min(chunk_size, n_boot - start)
        picks = rng.integers(0, len(ordered_subjects), size=(count, len(ordered_subjects)))
        weights = np.zeros((count, len(ordered_subjects)), dtype=np.int16)
        np.add.at(weights, (np.arange(count)[:, None], picks), 1)
        v_boot = np.einsum("bs,ksij->bkij", weights, volume_cm, optimize=True)
        b_boot = np.einsum("bs,ksij->bkij", weights, baseline_cm, optimize=True)
        differences[start:start + count] = (
            ba_from_confusions(v_boot) - ba_from_confusions(b_boot)
        ).mean(axis=1)
    return {
        "observed_difference": observed,
        "ci95_low": float(np.percentile(differences, 2.5)),
        "ci95_high": float(np.percentile(differences, 97.5)),
        "bootstrap_sd": float(differences.std(ddof=1)),
        "n_test_subjects": len(ordered_subjects),
        "bootstrap_replicates": n_boot,
        "bootstrap_seed": seed,
        "definition": "paired subject resampling; BA difference computed per training seed then averaged",
    }


def holm_adjust(raw):
    ordered = sorted(raw.items(), key=lambda item: item[1])
    adjusted = {}
    running = 0.0
    m = len(ordered)
    for rank, (key, value) in enumerate(ordered):
        candidate = min(1.0, value * (m - rank))
        running = max(running, candidate)
        adjusted[key] = running
    return adjusted


def fmt_mean_sd(values):
    if len(values) != len(SEEDS):
        return "—"
    return "%.4f ± %.4f" % (np.mean(values), np.std(values, ddof=1))


def load_prediction(run_dir):
    with np.load(os.path.join(run_dir, "predictions_test.npz"), allow_pickle=False) as pred:
        return pred["y_true"].astype(int), pred["probs"].argmax(1), pred["subject"].astype(str)


def original_pretrain_dir(attn_root, sweep_root, slug, seed):
    root = attn_root if slug == "x1" else sweep_root
    return os.path.join(root, "pretrain", "diff_attn_%s_es" % slug, "seed%d" % seed)


def plot_results(out_dir, approach, controlled, original, aggregate, pretrain_mse):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    numbers = np.asarray([item[1] for item in VOLUMES])
    labels = [item[2] for item in VOLUMES]
    means = np.asarray([np.mean(controlled[slug]) for slug, _, _ in VOLUMES])
    sds = np.asarray([np.std(controlled[slug], ddof=1) for slug, _, _ in VOLUMES])
    original_means = np.asarray([
        np.mean(original[slug]) if len(original[slug]) == len(SEEDS) else np.nan
        for slug, _, _ in VOLUMES
    ])
    original_sds = np.asarray([
        np.std(original[slug], ddof=1) if len(original[slug]) == len(SEEDS) else np.nan
        for slug, _, _ in VOLUMES
    ])
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.errorbar(numbers, means, yerr=sds, marker="o", capsize=4, linewidth=2,
                label="Controlled: 23,500 updates")
    valid = np.isfinite(original_means)
    if valid.any():
        ax.errorbar(numbers[valid], original_means[valid], yerr=original_sds[valid], marker="s",
                    capsize=4, linestyle="--", label="Original: unequal updates")
    ax.set_xscale("log", base=2)
    ax.set_xticks(numbers, labels)
    ax.set_xlabel("Synthetic corpus volume")
    ax.set_ylabel("Test balanced accuracy")
    ax.set_title(approach)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    stem = approach.lower().replace("-", "_") + "_balanced_accuracy"
    fig.savefig(os.path.join(out_dir, stem + ".png"), dpi=180)
    fig.savefig(os.path.join(out_dir, stem + ".pdf"))
    plt.close(fig)

    mse_means = np.asarray([np.mean(pretrain_mse[slug]) for slug, _, _ in VOLUMES])
    fig, ax1 = plt.subplots(figsize=(8.2, 4.8))
    ax1.errorbar(numbers, means, yerr=sds, marker="o", capsize=4, color="tab:blue",
                 label="Test BA")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(numbers, labels)
    ax1.set_xlabel("Synthetic corpus volume")
    ax1.set_ylabel("Test balanced accuracy", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(numbers, mse_means, marker="D", color="tab:orange", label="Validation reconstruction MSE")
    ax2.set_ylabel("Real-validation reconstruction MSE", color="tab:orange")
    ax1.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, approach.lower().replace("-", "_") + "_ba_vs_reconstruction.png"), dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--controlled-runs", required=True)
    ap.add_argument("--original-attn-runs", required=True)
    ap.add_argument("--original-sweep-runs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    missing = []
    controlled = {approach: defaultdict(list) for approach in APPROACHES}
    original = {approach: defaultdict(list) for approach in APPROACHES}
    predictions = {approach: defaultdict(list) for approach in APPROACHES}
    per_seed_rows = []
    pretrain_mse = defaultdict(list)
    budget_rows = []

    for slug, number, label in VOLUMES:
        for seed in SEEDS:
            pre_dir = os.path.join(args.controlled_runs, "pretrain",
                                   "diff_attn_%s_fixed23500" % slug, "seed%d" % seed)
            pre_done_path = os.path.join(pre_dir, "done.json")
            if not os.path.isfile(pre_done_path):
                missing.append(pre_done_path)
            else:
                pre_done = read_json(pre_done_path)
                pretrain_mse[slug].append(float(pre_done["final_real_val_reconstruction_mse"]))
                budget_rows.append({
                    "protocol": "controlled", "volume": label, "seed": seed,
                    "n_windows": pre_done["n_windows"], "batch_size": pre_done["batch_size"],
                    "optimizer_updates": pre_done["optimizer_updates"],
                    "selected_checkpoint_updates": pre_done["optimizer_updates"],
                    "early_stopping": pre_done["early_stopping"],
                    "normalization_sha256": pre_done["normalization_sha256"],
                })
            old_pre = original_pretrain_dir(args.original_attn_runs, args.original_sweep_runs, slug, seed)
            old_done_path = os.path.join(old_pre, "done.json")
            if os.path.isfile(old_done_path):
                old = read_json(old_done_path)
                steps_per_epoch = int(math.ceil(int(old["n_windows"]) / int(old["batch_size"])))
                budget_rows.append({
                    "protocol": "original", "volume": label, "seed": seed,
                    "n_windows": old["n_windows"], "batch_size": old["batch_size"],
                    "optimizer_updates": int(old["epochs_run"]) * steps_per_epoch,
                    "selected_checkpoint_updates": int(old["selected_epoch"]) * steps_per_epoch,
                    "early_stopping": bool(old.get("early_stop_patience", 0)),
                    "normalization_sha256": "per-volume corpus statistics",
                })

            for approach in APPROACHES:
                run_dir = controlled_run(args.controlled_runs, slug, approach, seed)
                metrics_path = os.path.join(run_dir, "metrics_test.json")
                prediction_path = os.path.join(run_dir, "predictions_test.npz")
                if not (os.path.isfile(metrics_path) and os.path.isfile(prediction_path)):
                    missing.extend(path for path in (metrics_path, prediction_path) if not os.path.isfile(path))
                    continue
                ba = float(read_json(metrics_path)["balanced_accuracy"])
                controlled[approach][slug].append(ba)
                predictions[approach][slug].append(load_prediction(run_dir))
                old_dir = original_run(args.original_attn_runs, args.original_sweep_runs,
                                       slug, approach, seed)
                old_ba = None
                if old_dir is not None:
                    old_metrics = os.path.join(old_dir, "metrics_test.json")
                    if os.path.isfile(old_metrics):
                        old_ba = float(read_json(old_metrics)["balanced_accuracy"])
                        original[approach][slug].append(old_ba)
                per_seed_rows.append({
                    "approach": approach, "volume": label, "volume_numeric": number, "seed": seed,
                    "controlled_test_ba": ba,
                    "original_test_ba": "" if old_ba is None else old_ba,
                    "controlled_final_real_val_reconstruction_mse": pre_done.get(
                        "final_real_val_reconstruction_mse", "") if os.path.isfile(pre_done_path) else "",
                })

    completion = {
        "expected_pretraining_runs": len(VOLUMES) * len(SEEDS),
        "expected_finetuning_runs": len(VOLUMES) * len(SEEDS) * len(APPROACHES),
        "missing_files": sorted(set(missing)),
        "status": "complete" if not missing else "incomplete",
    }
    write_json(os.path.join(args.out_dir, "completion.json"), completion)
    if missing:
        with open(os.path.join(args.out_dir, "INCOMPLETE.md"), "w") as handle:
            handle.write("# Incomplete controlled experiment\n\n")
            handle.write("The following required files were missing; no metrics were estimated or substituted:\n\n")
            handle.writelines("- `%s`\n" % path for path in sorted(set(missing)))
        raise SystemExit("controlled analysis is incomplete; see %s" % os.path.join(args.out_dir, "INCOMPLETE.md"))

    write_csv(os.path.join(args.out_dir, "controlled_per_seed.csv"), per_seed_rows,
              ["approach", "volume", "volume_numeric", "seed", "controlled_test_ba",
               "original_test_ba", "controlled_final_real_val_reconstruction_mse"])
    write_csv(os.path.join(args.out_dir, "pretraining_budget.csv"), budget_rows,
              ["protocol", "volume", "seed", "n_windows", "batch_size", "optimizer_updates",
               "selected_checkpoint_updates", "early_stopping", "normalization_sha256"])

    from scipy import stats
    all_aggregate = {}
    all_statistics = []
    report_sections = []
    scientific = ["# Controlled synthetic-volume experiment", "",
                  "All controlled runs used exactly 23,500 CABiGRU optimizer updates, full batches of 256, "
                  "and the final-step checkpoint. Validation reconstruction MSE was diagnostic only and did not "
                  "select the pretrained checkpoint.", ""]

    for approach_index, approach in enumerate(APPROACHES):
        raw_p = {}
        for slug, _, _ in VOLUMES:
            if slug == "x1":
                continue
            difference = np.asarray(controlled[approach][slug]) - np.asarray(controlled[approach]["x1"])
            if np.allclose(difference, 0):
                raw_p[slug] = 1.0
            else:
                raw_p[slug] = float(stats.wilcoxon(difference, alternative="two-sided", method="auto").pvalue)
        adjusted = holm_adjust(raw_p)
        aggregate_rows = []
        markdown_rows = []
        for volume_index, (slug, number, label) in enumerate(VOLUMES):
            values = np.asarray(controlled[approach][slug])
            baseline = np.asarray(controlled[approach]["x1"])
            delta = values - baseline
            bootstrap = paired_subject_bootstrap(
                predictions[approach][slug], predictions[approach]["x1"], args.n_boot,
                seed=20261016 + 100 * approach_index + volume_index,
            )
            row = {
                "approach": approach, "volume": label, "volume_numeric": number,
                "original_mean": float(np.mean(original[approach][slug])) if len(original[approach][slug]) == 5 else "",
                "original_sd": float(np.std(original[approach][slug], ddof=1)) if len(original[approach][slug]) == 5 else "",
                "controlled_mean": float(values.mean()), "controlled_sd": float(values.std(ddof=1)),
                "difference_vs_controlled_x1": float(delta.mean()),
                "wilcoxon_p_raw": 1.0 if slug == "x1" else raw_p[slug],
                "wilcoxon_p_holm": 1.0 if slug == "x1" else adjusted[slug],
                "paired_subject_bootstrap_ci95_low": bootstrap["ci95_low"],
                "paired_subject_bootstrap_ci95_high": bootstrap["ci95_high"],
                "n_test_subjects": bootstrap["n_test_subjects"],
                "bootstrap_replicates": bootstrap["bootstrap_replicates"],
            }
            aggregate_rows.append(row)
            all_statistics.append(row)
            markdown_rows.append(
                "| %s | %s | %.4f ± %.4f | %+.4f | [%.4f, %.4f] | %.4g |" % (
                    label, fmt_mean_sd(original[approach][slug]), row["controlled_mean"],
                    row["controlled_sd"], row["difference_vs_controlled_x1"],
                    row["paired_subject_bootstrap_ci95_low"],
                    row["paired_subject_bootstrap_ci95_high"], row["wilcoxon_p_holm"])
            )
        all_aggregate[approach] = aggregate_rows
        csv_name = approach.lower().replace("-", "_") + "_comparison.csv"
        write_csv(os.path.join(args.out_dir, csv_name), aggregate_rows, list(aggregate_rows[0]))

        matrix = [controlled[approach][slug] for slug, _, _ in VOLUMES]
        friedman = stats.friedmanchisquare(*matrix)
        means = np.asarray([np.mean(controlled[approach][slug]) for slug, _, _ in VOLUMES])
        numeric = np.asarray([number for _, number, _ in VOLUMES])
        trend = stats.spearmanr(np.log2(numeric), means)
        mse_means = np.asarray([np.mean(pretrain_mse[slug]) for slug, _, _ in VOLUMES])
        mse_relation = stats.spearmanr(mse_means, means)
        best_index = int(np.argmax(means))
        best_label = VOLUMES[best_index][2]
        successive = np.diff(means)
        sign_changes = int(np.sum(np.sign(successive[:-1]) != np.sign(successive[1:])))
        significant = [row["volume"] for row in aggregate_rows
                       if row["volume"] != "×1" and row["wilcoxon_p_holm"] < 0.05]
        diagnostics = {
            "friedman_statistic": float(friedman.statistic), "friedman_p": float(friedman.pvalue),
            "spearman_log_volume_rho": float(trend.statistic), "spearman_log_volume_p": float(trend.pvalue),
            "spearman_reconstruction_mse_vs_ba_rho": float(mse_relation.statistic),
            "spearman_reconstruction_mse_vs_ba_p": float(mse_relation.pvalue),
            "best_controlled_mean_volume": best_label, "successive_mean_sign_changes": sign_changes,
            "holm_significant_vs_x1": significant,
        }
        write_json(os.path.join(args.out_dir, approach.lower().replace("-", "_") + "_diagnostics.json"), diagnostics)
        report_sections.extend([
            "## %s" % approach, "",
            "| Volume | Original BA ± SD | Controlled BA ± SD | Δ vs controlled ×1 | Paired subject-bootstrap 95% CI | Holm p |",
            "|---|---:|---:|---:|---:|---:|", *markdown_rows, "",
            "Friedman p = %.4g; Spearman trend with log2(volume): ρ = %.3f, p = %.4g. "
            "The highest controlled mean was %s. The sequence of means changed direction %d time(s)." % (
                diagnostics["friedman_p"], diagnostics["spearman_log_volume_rho"],
                diagnostics["spearman_log_volume_p"], best_label, sign_changes), "",
        ])
        if significant:
            inference = "%s had Holm-adjusted paired differences from ×1 at α=0.05: %s." % (
                approach, ", ".join(significant))
        else:
            inference = "%s had no volume with a Holm-adjusted paired difference from ×1 at α=0.05." % approach
        pattern = (
            "The controlled means fluctuate across volume rather than forming a strictly increasing sequence. "
            if sign_changes else "The controlled means are ordered monotonically across the tested volumes. "
        )
        scientific.extend([
            "## %s" % approach, "", pattern + inference,
            "The global repeated-measures Friedman test gave p = %.4g, and the rank trend with log-volume gave "
            "p = %.4g. These tests quantify the observed pattern but do not establish a mechanism." % (
                diagnostics["friedman_p"], diagnostics["spearman_log_volume_p"]), "",
            "Real-validation reconstruction MSE and downstream mean BA had Spearman ρ = %.3f (p = %.4g) across "
            "the nine volumes. This association is descriptive and does not imply that reconstruction quality "
            "causes classification performance." % (
                diagnostics["spearman_reconstruction_mse_vs_ba_rho"],
                diagnostics["spearman_reconstruction_mse_vs_ba_p"]), "",
        ])
        plot_results(args.out_dir, approach, controlled[approach], original[approach], aggregate_rows, pretrain_mse)

    write_csv(os.path.join(args.out_dir, "paired_statistics.csv"), all_statistics, list(all_statistics[0]))
    with open(os.path.join(args.out_dir, "statistical_analysis.md"), "w") as handle:
        handle.write("# Statistical analysis\n\n")
        handle.write("Paired seed comparisons use two-sided Wilcoxon signed-rank tests (five seed pairs) with "
                     "Holm correction across the eight non-baseline volumes, separately for DPT and DPT-AFT. "
                     "Because n=5 gives low power and coarse exact p-values, effect sizes and confidence "
                     "intervals are emphasized. Subject-bootstrap intervals use 10,000 paired resamples of the "
                     "same 29 test subjects; each replicate computes the BA difference within each seed pair and "
                     "then averages across the five seeds. Training-seed uncertainty is summarized separately by "
                     "the sample SD.\n\n")
        handle.write("\n".join(report_sections) + "\n")

    scientific.extend([
        "## Interpretation boundaries", "",
        "Holding the optimizer-update count fixed removes additional CABiGRU training as an explanation for "
        "differences among the controlled volumes. Any remaining differences are conditional on the sampled "
        "corpora, common ×1 normalization, balanced cycling sampler, five training seeds, and this downstream "
        "protocol.", "",
        "Diminishing returns or representation saturation are consistent with a plateau only if larger volumes "
        "fail to show reliable gains. Limited generator diversity and synthetic-to-real mismatch remain plausible "
        "hypotheses, but this volume sweep alone does not measure either mechanism. Seed SDs, paired tests, and "
        "subject-bootstrap intervals quantify stochastic-training and test-subject variability; they do not prove "
        "that stochasticity is the sole cause of non-monotonicity.", "",
    ])
    with open(os.path.join(args.out_dir, "results_and_discussion.md"), "w") as handle:
        handle.write("\n".join(scientific) + "\n")
    write_json(os.path.join(args.out_dir, "aggregate_results.json"), all_aggregate)
    print("[analyze-controlled] complete: %s" % args.out_dir, flush=True)


if __name__ == "__main__":
    main()
