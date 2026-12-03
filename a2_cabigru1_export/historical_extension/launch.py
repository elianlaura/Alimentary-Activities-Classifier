"""Extend the archived attention experiment with the five missing conditions."""
import argparse
import csv
import fcntl
import getpass
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
ROOT = PIPE / "runs_historical_extension"
DATA = PIPE / "data/deo_dedup"
SEEDS = range(30, 35)
CELLS = {"E2": (False, True, False), "E3": (False, False, True),
         "E4": (False, True, True), "E6": (True, True, False), "E7": (True, False, True)}
FAMILIES = {"dpt": ["E6", "E7"], "scr": ["E4", "E2", "E3"]}
ARCHIVE = PIPE / "runs_attn/finetune/deo_dedup"
REFERENCES = {"E1": PIPE / "reference_results/scr_cabigru1",
              "E5": ARCHIVE / "diff_attn_x1_es",
              "E8": ARCHIVE / "diff_attn_x1_es_ep200bal_aug_strong"}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def command(cell, seed):
    pretrained, augmentation, extended = CELLS[cell]
    checkpoint = PIPE / "runs_attn/pretrain/diff_attn_x1_es" / f"seed{seed}/autoencoder.keras"
    if pretrained and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    options = ["--data-dir", str(DATA), "--pretrained", str(checkpoint) if pretrained else "none",
               "--norm", "none", "--lr", "1e-4", "--gamma", "3", "--batch-size", "128",
               "--head", "deep", "--activation", "gelu", "--n-dense", "200", "--patience", "20",
               "--early-stop-monitor", "val_balanced_accuracy" if extended else "val_accuracy",
               "--epochs", "200" if extended else "50", "--seed", str(seed),
               "--out-dir", str(ROOT / cell / f"seed{seed}")]
    if augmentation:
        options += ["--aug", "noise,scale,rot", "--aug-prob", "0.5",
                    "--noise-sigma", "0.1", "--scale-sigma", "0.2", "--rot-max-deg", "30"]
    script = PIPE / "code/scripts" / ("finetune_aug.py" if augmentation else "finetune.py")
    return [sys.executable, "-u", str(script), *options]


def summarize():
    rows = []
    for cell in sorted(set(CELLS) | set(REFERENCES)):
        for seed in SEEDS:
            run = REFERENCES.get(cell, ROOT / cell) / f"seed{seed}"
            record = {"cell": cell, "seed": seed, "source": "archived" if cell in REFERENCES else "extension",
                      "status": "pending", "gpu": "", "epochs_run": "", "best_epoch": "",
                      "balanced_accuracy": "", "path": str(run)}
            if (run / "done.json").exists() and (cell in REFERENCES or (run / "verified.json").exists()):
                done = read(run / "done.json")
                record.update(status="complete", gpu=",".join(done["environment"]["gpu_names"]),
                              epochs_run=done["epochs_run"], best_epoch=done["best_epoch"],
                              balanced_accuracy=read(run / "metrics_test.json")["balanced_accuracy"])
            rows.append(record)
    for filename, records in [("per_seed.csv", rows), ("summary.csv", list(aggregate(rows)))]:
        tmp = ROOT / (filename + ".tmp")
        with tmp.open("w", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
        tmp.replace(ROOT / filename)


def aggregate(rows):
    for cell in sorted({r["cell"] for r in rows}):
        group = [r for r in rows if r["cell"] == cell and r["status"] == "complete"]
        scores = [r["balanced_accuracy"] for r in group]
        yield {"cell": cell, "complete": len(group), "required": 5,
               "ba_mean": statistics.mean(scores) if len(group) == 5 else "",
               "ba_sd": statistics.stdev(scores) if len(group) == 5 else ""}


def worker(cell, seed, gpu):
    import tensorflow as tf
    import keras
    devices = [tf.config.experimental.get_device_details(g).get("device_name", "")
               for g in tf.config.list_physical_devices("GPU")]
    if not any(gpu.lower() in device.lower() for device in devices):
        raise SystemExit(f"Expected {gpu}, found {devices}")
    if (tf.__version__, keras.__version__) != ("2.20.0", "3.12.1"):
        raise SystemExit(f"Unexpected historical software versions: {tf.__version__}, {keras.__version__}")
    out = ROOT / cell / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = command(cell, seed)
    checkpoint = cmd[cmd.index("--pretrained") + 1]
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if checkpoint != "none" else None
    spec = {"command": cmd, "gpu": gpu, "pretrained_sha256": digest}
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "recipe.json").exists() and read(out / "recipe.json") != spec:
            raise ValueError(f"Run configuration changed: {out}")
        write(out / "recipe.json", spec)
        if not (out / "done.json").exists():
            subprocess.run(cmd, check=True)
        from numpy import load, array_equal
        reference = REFERENCES["E1"] / f"seed{seed}/predictions_test.npz"
        with load(reference, allow_pickle=True) as expected, load(out / "predictions_test.npz") as actual:
            for col in ("subject", "y_true"):
                if not array_equal(expected[col], actual[col]):
                    raise ValueError(f"Test {col} does not align with archive")
        write(out / "verified.json", {"test_windows": 48452, "aligned_to_historical_scr": True})
    with (ROOT / ".summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summarize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dry-run", "submit", "worker", "status"])
    parser.add_argument("family", choices=FAMILIES, nargs="?", default="dpt")
    parser.add_argument("index", type=int, nargs="?")
    parser.add_argument("gpu", nargs="?")
    parser.add_argument("--partition")
    parser.add_argument("--exclude", help="Slurm node list to exclude")
    parser.add_argument("--retry", action="store_true", help="submit only tasks without verified results")
    args = parser.parse_args()
    cells = FAMILIES[args.family]
    gpu = args.gpu or ("L40S" if args.family == "dpt" else "H200")
    partition = args.partition or ("l40s" if gpu == "L40S" else "h200")
    tasks = [(cell, seed) for cell in cells for seed in SEEDS]
    if args.mode == "worker":
        worker(*tasks[args.index], gpu)
        return
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    if args.mode == "status":
        with (ROOT / ".summary.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            summarize()
        return
    for cell, seed in tasks:
        command(cell, seed)
    indices = [i for i, (cell, seed) in enumerate(tasks)
               if not args.retry or not (ROOT / cell / f"seed{seed}/verified.json").is_file()]
    if not indices:
        print("All tasks already verified.")
        return
    array = ",".join(str(i) for i in indices) + "%5" if args.retry else f"0-{len(tasks)-1}%5"
    job = ["sbatch", "--parsable", f"--partition={partition}", f"--gres=gpu:{gpu}:1",
           "--cpus-per-task=8", "--mem=48G", "--time=06:00:00", f"--array={array}",
           f"--job-name=historical-{args.family}", f"--output={ROOT}/logs/%x_%A_%a.out",
           *([f"--exclude={args.exclude}"] if args.exclude else []),
           str(HERE / "run.sbatch"), str(PIPE), args.family, gpu]
    if args.mode == "dry-run":
        import shlex
        print(shlex.join(job))
        for i in indices:
            cell, seed = tasks[i]
            print(cell, seed, shlex.join(command(cell, seed)))
        return
    receipt = ROOT / f"submission_{args.family}.json"
    if args.retry:
        receipts = [receipt, *ROOT.glob(f"retry_{args.family}_*.json")]
        existing_ids = [read(p)["job_id"] for p in receipts if p.exists()]
        if not existing_ids:
            raise SystemExit("No prior submission recorded for this family.")
        active = subprocess.check_output(["squeue", "-h", "-u", getpass.getuser(), "-o", "%F"],
                                         text=True).split()
        if set(existing_ids).intersection(active):
            raise SystemExit("A previous submission for this family is still active.")
    elif receipt.exists():
        raise SystemExit(f"Submission already recorded: {receipt}")
    job_id = subprocess.check_output(job, text=True).strip().split(";")[0]
    if args.retry:
        receipt = ROOT / f"retry_{args.family}_{job_id}.json"
    write(receipt, {"job_id": job_id, "gpu": gpu, "partition": partition, "excluded_nodes": args.exclude,
                   "tasks": [{"index": i, "cell": tasks[i][0], "seed": tasks[i][1],
                              "command": command(*tasks[i])} for i in indices]})
    print(job_id, flush=True)


if __name__ == "__main__":
    main()
