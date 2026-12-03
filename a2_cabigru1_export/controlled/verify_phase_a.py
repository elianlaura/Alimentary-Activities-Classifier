#!/usr/bin/env python
"""Fail-fast verification gate for controlled fixed-update pretraining runs."""
import argparse
import json
import os
import sys


def read_json(path):
    with open(path) as handle:
        return json.load(handle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[30])
    ap.add_argument("--volumes", nargs="+", default=["x0p25", "x1", "x40"])
    ap.add_argument("--updates", type=int, default=23500)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--name", default="phase_a")
    args = ap.parse_args()

    errors = []
    rows = []
    records = []
    for seed in args.seeds:
        for volume in args.volumes:
            run_dir = os.path.join(args.runs, "pretrain", "diff_attn_%s_fixed23500" % volume,
                                   "seed%d" % seed)
            done_path = os.path.join(run_dir, "done.json")
            if not os.path.isfile(done_path):
                errors.append("%s seed%d: missing %s" % (volume, seed, done_path))
                continue
            record = read_json(done_path)
            records.append((volume, seed, record))
            expected_presentations = args.updates * args.batch_size
            checks = {
                "updates": record.get("optimizer_updates") == args.updates,
                "batch": record.get("batch_size") == args.batch_size,
                "presentations": record.get("synthetic_window_presentations") == expected_presentations,
                "final_step": record.get("checkpoint_selection") == "final_optimizer_step",
                "no_early_stop": record.get("early_stopping") is False,
                "model_exists": os.path.isfile(record.get("autoencoder", "")),
                "history_exists": os.path.isfile(os.path.join(run_dir, "validation_history.csv")),
            }
            for name, ok in checks.items():
                if not ok:
                    errors.append("%s seed%d: failed %s check" % (volume, seed, name))
            per_class = record.get("sampler", {}).get("presentations_per_class", {})
            if sorted(per_class.values()) != [expected_presentations // 2] * 2:
                errors.append("%s seed%d: class presentations are not exactly balanced: %s" % (
                    volume, seed, per_class))
            rows.append({
                "volume": volume,
                "seed": seed,
                "n_windows": record.get("n_windows"),
                "updates": record.get("optimizer_updates"),
                "presentations": record.get("synthetic_window_presentations"),
                "initial_weights_sha256": record.get("initial_weights_sha256"),
                "initial_weights_file_sha256": record.get("initial_weights_file_sha256"),
                "normalization_sha256": record.get("normalization_sha256"),
                "val_indices_sha256": record.get("val_indices_sha256"),
                "first_batch_indices_sha256": record.get("first_batch_indices_sha256"),
                "final_real_val_reconstruction_mse": record.get("final_real_val_reconstruction_mse"),
            })

    normalization_values = {record.get("normalization_sha256") for _, _, record in records}
    if len(normalization_values) != 1:
        errors.append("runs do not share one normalization_sha256: %s" % sorted(normalization_values))
    for seed in args.seeds:
        seed_records = [record for _, record_seed, record in records if record_seed == seed]
        for key in ("initial_weights_sha256", "initial_weights_file_sha256", "val_indices_sha256"):
            values = {record.get(key) for record in seed_records}
            if len(values) != 1:
                errors.append("seed%d runs do not share one %s: %s" % (seed, key, sorted(values)))

    report = {
        "status": "failed" if errors else "passed",
        "seeds": args.seeds,
        "volumes": args.volumes,
        "required_updates": args.updates,
        "required_presentations": args.updates * args.batch_size,
        "runs": rows,
        "errors": errors,
    }
    out_dir = os.path.join(args.runs, "verification")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, args.name + ".json"), "w") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    lines = ["# Phase A verification", "", "Status: **%s**" % report["status"], "",
             "| volume | seed | windows | updates | presentations | final validation MSE |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append("| {volume} | {seed} | {n_windows} | {updates} | {presentations} | {final_real_val_reconstruction_mse:.8g} |".format(**row))
    if errors:
        lines.extend(["", "## Errors", ""] + ["- " + error for error in errors])
    with open(os.path.join(out_dir, args.name + ".md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("[verify-phase-a] %s" % report["status"], flush=True)
    if errors:
        for error in errors:
            print("ERROR: " + error, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
