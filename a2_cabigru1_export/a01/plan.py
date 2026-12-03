#!/usr/bin/env python
"""Validate and launch A01 locally or as a resumable five-seed Slurm array."""
import argparse
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from common import (HERE, PIPE, FACTORS, config, contract, read, sha,
                    source_hashes, validate_done, verify_audit, write)

TRAIN = PIPE / "code/scripts/factorial_train.py"


def command(condition, seed, smoke=False):
    cmd = [sys.executable, "-u", str(TRAIN), "--condition", condition, "--seed", str(seed)]
    return cmd + (["--smoke"] if smoke else [])


def expected(audit, condition, seed, smoke=False):
    spec = contract(audit, condition, seed, smoke)
    if FACTORS[condition]["synthetic_pretraining"]:
        root = PIPE / ("runs_a01_smoke" if smoke else "runs_a01")
        pre = root / "pretrain" / f"seed{seed}"
        validate_done(pre, contract(audit, "pretrain", seed, smoke))
        spec["pretrained_sha256"] = sha(pre / "autoencoder.keras")
    return spec


def manifest(audit):
    cfg = config()
    rows = []
    for e in cfg["priority"]:
        for seed in cfg["seeds"]:
            d = PIPE / "runs_a01/finetune" / e / f"seed{seed}"
            status = "pending"
            if (d / "done.json").exists():
                validate_done(d, expected(audit, e, seed))
                status = "complete_validated"
            elif (d / "latest.json").exists(): status = "resumable"
            rows.append({"condition": e, "seed": seed, **FACTORS[e], "status": status,
                         "updates": audit["supervised_budgets"][FACTORS[e]["training_schedule"]],
                         "directory": str(d), "command": command(e, seed)})
    value = {"generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
             "git_sha": audit["git_sha"], "dataset_id": audit["dataset_id"],
             "source_hashes": source_hashes(), "inputs": audit["inputs"], "runs": rows}
    write(HERE / "manifest.json", value)
    return value


def worker(seed, smoke, audit):
    cfg = config()
    pre_done = False
    for e in cfg["priority"]:
        if FACTORS[e]["synthetic_pretraining"] and not pre_done:
            subprocess.run(command("pretrain", seed, smoke), check=True)
            pre_done = True
        if smoke and e == "E4":
            subprocess.run(command(e, seed, True) + ["--stop-after-epoch", "1"], check=True)
        subprocess.run(command(e, seed, smoke), check=True)
    if smoke:
        subprocess.run(command("E4", seed, True) + ["--smoke-replica"], check=True)
        # Compare interrupted and uninterrupted training, including final model predictions.
        import numpy as np
        resumed = PIPE / "runs_a01_smoke/finetune/E4" / f"seed{seed}"
        replica = PIPE / "runs_a01_smoke_replica/finetune/E4" / f"seed{seed}"
        h1 = np.genfromtxt(resumed / "history.csv", delimiter=",", names=True)
        h2 = np.genfromtxt(replica / "history.csv", delimiter=",", names=True)
        for key in ("loss", "optimizer_updates", "val_balanced_accuracy"):
            np.testing.assert_allclose(h1[key], h2[key], rtol=1e-6, atol=1e-7)
        with np.load(resumed / "predictions_val.npz") as p1, np.load(replica / "predictions_val.npz") as p2:
            np.testing.assert_allclose(p1["probs"], p2["probs"], rtol=1e-6, atol=1e-7)
        records = {}
        for e in FACTORS:
            out = PIPE / "runs_a01_smoke/finetune" / e / f"seed{seed}"
            records[e] = validate_done(out, expected(audit, e, seed, True))
            assert records[e]["optimizer_updates"] == (4 if FACTORS[e]["training_schedule"] == "extended" else 2)
            assert not (out / "predictions_test.npz").exists()
        assert len({records[e]["pretrained_sha256"] for e in ("E5", "E6", "E7", "E8")}) == 1
        assert len({r["n_params"] for r in records.values()}) == 1
        write(HERE / "smoke_verified.json", {"sources": source_hashes(),
              "config_sha256": sha(HERE / "config.json"), "dataset_id": audit["dataset_id"],
              "conditions": list(records), "resume_test": "E4 interrupted/resumed matches uninterrupted loss, updates, validation BA and probabilities (rtol=1e-6, atol=1e-7)",
              "test_set_accessed": False})
    else:
        # Each worker writes only its own status; the global manifest is refreshed by analysis.
        write(PIPE / "runs_a01" / f"seed{seed}_complete.json", {"seed": seed, "conditions": cfg["priority"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--local", action="store_true")
    mode.add_argument("--worker", type=int, choices=config()["seeds"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--partition", default="l40s")
    ap.add_argument("--max-parallel", type=int, default=5)
    args = ap.parse_args()
    audit = read(HERE / "audit.json")
    verify_audit(audit)
    if args.worker is not None:
        worker(args.worker, args.smoke, audit)
        return
    m = manifest(audit)
    if args.local:
        for seed in ([30] if args.smoke else config()["seeds"]): worker(seed, args.smoke, audit)
        return
    if args.submit and not args.smoke:
        smoke = read(HERE / "smoke_verified.json")
        assert smoke["sources"] == source_hashes(), "Code changed after smoke test"
        assert smoke["config_sha256"] == sha(HERE / "config.json")
        assert smoke["dataset_id"] == audit["dataset_id"]
    root = PIPE / ("runs_a01_smoke" if args.smoke else "runs_a01")
    (root / "logs").mkdir(parents=True, exist_ok=True)
    job = ["sbatch", "--parsable", f"--partition={args.partition}", "--gres=gpu:1",
           "--cpus-per-task=8", "--mem=48G", "--time=" + ("01:00:00" if args.smoke else "48:00:00"),
           "--array=" + ("0" if args.smoke else f"0-4%{args.max_parallel}"),
           "--job-name=a01-smoke" if args.smoke else "--job-name=a01-factorial",
           f"--output={root}/logs/%x_%A_%a.out", str(HERE / "run.sbatch"),
           "smoke" if args.smoke else "full", str(PIPE)]
    if not args.submit:
        print(shlex.join(job))
        for row in m["runs"]: print(row["status"], shlex.join(row["command"]))
        return
    # Avoid accidentally duplicating an active submission; resume after it finishes/fails.
    receipt = root / "submission.json"
    if receipt.exists():
        previous = read(receipt)
        active = subprocess.check_output(["squeue", "-h", "-j", previous["job_id"], "-o", "%i"], text=True).strip()
        if active: raise SystemExit(f"Existing A01 submission still active: {active}")
    jid = subprocess.check_output(job, text=True).strip().split(";")[0]
    assert jid.isdigit(), jid
    submission = {"job_id": jid, "command": job, "sources": source_hashes(),
                  "submitted_utc": datetime.now(timezone.utc).isoformat()}
    write(receipt, submission)
    print(f"Submitted {jid}", flush=True)
    if not args.smoke:
        analysis = ["sbatch", "--parsable", f"--partition={args.partition}", "--cpus-per-task=4",
                    "--mem=16G", "--time=02:00:00", f"--dependency=afterok:{jid}",
                    "--job-name=a01-analysis", f"--output={root}/logs/%x_%j.out",
                    str(HERE / "run.sbatch"), "analysis", str(PIPE)]
        aid = subprocess.check_output(analysis, text=True).strip().split(";")[0]
        submission["analysis_job_id"] = aid
        write(receipt, submission)
        print(f"Analysis dependency: {aid}", flush=True)


if __name__ == "__main__": main()
