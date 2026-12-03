"""Audit real inputs, generator provenance and every archived done.json."""
import argparse
from collections import Counter
import csv
import math
import subprocess

import numpy as np
from common import CODE, HERE, PIPE, FACTORS, config, fingerprint, read, sha, write
from deo import io, norm, splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=str, default=str(HERE / "audit.json"))
    args = ap.parse_args()
    cfg = config()
    data = PIPE / cfg["data_dir"]
    corpus_dir = PIPE / cfg["corpus_dir"]
    X, meta = io.load_dataset(data)
    split = splits.load_split(data / "split.json")
    blockers = []
    assert X.shape[1:] == (500, 9)
    assert set(meta.subject) == set().union(*(set(split[p]) for p in ("train", "val", "test")))
    partitions = {}
    for p in ("train", "val", "test"):
        assert len(set(split[p])) == len(split[p])
        m = meta.iloc[splits.indices(meta, split, p)]
        assert set(m.label) == {0, 1, 2}
        partitions[p] = {"subjects": sorted(m.subject.unique().tolist()),
                         "n_subjects": m.subject.nunique(), "windows": len(m),
                         "class_counts": {str(k): int(v) for k, v in m.label.value_counts().items()}}
    stored = norm.load_stats(data / "norm_train.json")
    recomputed = norm.fit_stats(X, splits.indices(meta, split, "train"), chunk=512)
    for k in ("mean", "std"):
        assert np.allclose(stored[k], recomputed[k], rtol=1e-6, atol=1e-6), k
    assert stored["n_values_per_axis"] == recomputed["n_values_per_axis"]
    for start in range(0, len(X), 512):
        assert np.isfinite(X[start:start+512]).all(), "Nonfinite dataset"
    corp = np.load(corpus_dir / "corpus.npy", mmap_mode="r")
    labels = np.load(corpus_dir / "labels.npy")
    assert corp.shape == (13096, 500, 9)
    assert Counter(labels.tolist()) == {0: 6548, 1: 6548}
    assert np.isfinite(corp).all()
    inputs = list(data.glob("*.json")) + [data / "X.npy", data / "meta.csv"]
    inputs += [corpus_dir / name for name in ("corpus.npy", "labels.npy", "manifest.json")]
    provenance = {}
    for c, label in (("drink", 0), ("eat", 1)):
        gd = PIPE / cfg["generator_dir"]
        record = read(gd / f"generator_data/{c}_w24.json")
        gen = gd / f"generators/attn_{c}_w24"
        gen_cfg = read(gen / "config.json")
        assert set(record["subjects_used"]) <= set(split["train"])
        assert record["val_or_test_subjects_used"] == []
        assert gen_cfg["arch"] == "attn" and gen_cfg["window"] == 24
        assert gen_cfg["n_train_segments"] == record["n_segments"]
        arr = np.load(gd / f"generator_data/{c}_w24.npy", mmap_mode="r")
        assert arr.shape == (record["n_segments"], 24, 9)
        source_idx = np.flatnonzero(meta.subject.isin(split["train"]) & (meta.label == label))
        assert len(source_idx) == record["n_source_windows"]
        # Verify every exported training segment against the declared real train windows.
        offsets = range(0, 500 - 24 + 1, record["stride"])
        position = 0
        for start in range(0, len(source_idx), 128):
            raw = np.asarray(X[source_idx[start:start+128]])
            keep = np.abs(raw[:, :, :3]).max(axis=(1, 2)) <= record["max_abs_acc"]
            raw = raw[keep]
            expected = np.stack([raw[:, o:o+24] for o in offsets], axis=1).reshape(-1, 24, 9)
            if not np.allclose(arr[position:position+len(expected)], expected, rtol=1e-3, atol=1e-3):
                blockers.append(f"{c}: exported segments differ from train-window reconstruction")
                break
            position += len(expected)
        if position != len(arr):
            blockers.append(f"{c}: segment provenance verification incomplete")
        inputs += list(gen.glob("*.json")) + [gen / "model_100000.pt",
                  gd / f"generator_data/{c}_w24.json", gd / f"generator_data/{c}_w24.npy"]
        provenance[c] = {"data": record, "generator": gen_cfg,
                         "training": read(gen / "train_done.json"),
                         "sampling": read(gen / "samples_shard0.json"),
                         "all_segments_match_real_train": position == len(arr)}
    signatures = {str(p.relative_to(PIPE)): {"sha256": sha(p), "bytes": p.stat().st_size,
                                            "mtime_ns": p.stat().st_mtime_ns}
                  for p in sorted(set(inputs))}
    export_checks = {}
    for line in (PIPE / "attn_gen/SHA256SUMS").read_text().splitlines():
        checksum, rel = line.split(maxsplit=1)
        key = "attn_gen/" + rel.removeprefix("./")
        if key in signatures:
            export_checks[key] = signatures[key]["sha256"] == checksum
            if not export_checks[key]: blockers.append(f"Export checksum mismatch: {key}")
    inventory = []
    for p in sorted(PIPE.glob("**/done.json")):
        if "a01" in p.parts or "runs_a01" in p.parts or "runs_a01_smoke" in p.parts:
            continue
        d = read(p)
        c = d.get("config", {})
        reasons = []
        if "finetune" in p.parts or "reference_results" in p.parts:
            if c.get("norm") != "train": reasons.append("not real-train normalization")
            if c.get("lr") != cfg["supervised"]["lr"]: reasons.append("different learning rate")
            if "optimizer_updates" not in d: reasons.append("no certified fixed update budget")
            reasons.append("no A01 contract/window identifiers; historical adaptive LR/early stopping")
        else:
            if d.get("norm") != "train": reasons.append("no certified real-train normalization")
            if d.get("output") != "linear": reasons.append("sigmoid or unspecified reconstruction output")
            if d.get("n_val_monitor_windows", 0): reasons.append("real-validation reconstruction exposure")
            reasons.append("no matching A01 pretraining contract")
        inventory.append({"record": str(p.relative_to(PIPE)), "seed": c.get("seed", d.get("seed")),
                          "epochs": d.get("epochs_run"), "reusable": False,
                          "reasons": "; ".join(reasons),
                          "artifacts": "; ".join(x.name for x in sorted(p.parent.iterdir()) if x.is_file())})
    with open(HERE / "inventory.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(inventory[0]))
        w.writeheader(); w.writerows(inventory)
    steps = math.ceil(partitions["train"]["windows"] / cfg["supervised"]["batch_size"])
    audit = {"config_sha256": sha(HERE / "config.json"), "inputs": signatures,
             "dataset_id": fingerprint({k: v["sha256"] for k, v in signatures.items() if k.startswith(cfg["data_dir"])}),
             "dataset_info": read(data / "info.json"), "partitions": partitions,
             "normalization_recomputed": recomputed, "generator_provenance": provenance,
             "original_export_checksums": export_checks,
             "corpus_provenance_basis": "Export attn.sh --start corpus, generator records and SHA256SUMS. Original sample shards are not exported; full generation replay has not been performed.",
             "steps_per_epoch": steps,
             "supervised_budgets": {s: steps * cfg["supervised"][s + "_epochs"] for s in ("standard", "extended")},
             "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PIPE, text=True).strip(),
             "git_status": subprocess.check_output(["git", "status", "--short"], cwd=PIPE, text=True),
             "archive_records": len(inventory), "reusable_runs": 0,
             "blockers": blockers}
    write(args.output, audit)
    print(json_summary(audit))
    if blockers: raise SystemExit(2)


def json_summary(audit):
    import json
    return json.dumps({k: audit[k] for k in ("steps_per_epoch", "supervised_budgets", "archive_records", "reusable_runs", "blockers")}, indent=2)


if __name__ == "__main__": main()
