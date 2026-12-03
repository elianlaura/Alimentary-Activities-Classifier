"""Shared, content-addressed experiment contracts (no TensorFlow import)."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
CODE = PIPE / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

FACTORS = {f"E{i+1}": {"synthetic_pretraining": bool(i & 4),
                      "augmentation": bool(i & 1),
                      "training_schedule": "extended" if i & 2 else "standard"}
           for i in range(8)}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def config():
    return read(HERE / "config.json")


def source_hashes():
    paths = list(HERE.glob("*.py")) + list(CODE.glob("deo/*.py"))
    paths += [CODE / "scripts/finetune_aug.py", CODE / "scripts/factorial_train.py", HERE / "run.sbatch"]
    return {str(p.relative_to(PIPE)): sha(p) for p in sorted(paths) if p.exists()}


def verify_audit(audit):
    if audit["config_sha256"] != sha(HERE / "config.json"):
        raise ValueError("Configuration changed: rerun audit before launching")
    for rel, signature in audit["inputs"].items():
        p = PIPE / rel
        if not p.is_file() or p.stat().st_size != signature["bytes"] or p.stat().st_mtime_ns != signature["mtime_ns"]:
            raise ValueError(f"Input changed since content-hashed audit: {p}")
    if audit["blockers"]:
        raise ValueError("Audit blocked: " + "; ".join(audit["blockers"]))


def contract(audit, condition, seed, smoke=False):
    cfg = config()
    value = {"config": cfg, "condition": condition, "seed": seed, "smoke": smoke,
             "dataset_id": audit["dataset_id"], "inputs": audit["inputs"],
             "sources": source_hashes(), "git_sha": audit["git_sha"]}
    if condition != "pretrain":
        value["factors"] = FACTORS[condition]
    return value


def validate_done(directory, expected=None):
    directory = Path(directory)
    done = read(directory / "done.json")
    if expected and done["contract_sha256"] != fingerprint(expected):
        raise ValueError(f"Completed run has a different contract: {directory}")
    if done["optimizer_updates"] != done["requested_updates"]:
        raise ValueError(f"Incomplete update budget: {directory}")
    for name, checksum in done["artifacts"].items():
        if sha(directory / name) != checksum:
            raise ValueError(f"Artifact mismatch: {directory / name}")
    return done
