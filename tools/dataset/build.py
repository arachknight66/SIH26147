"""Build, verify, or summarise the synthetic dataset.

    python -m tools.dataset.build plan
    python -m tools.dataset.build build --out data/dataset --layer generated
    python -m tools.dataset.build verify --out data/dataset

Samples are written outside git as little-endian complex64.  Truth lives in a
separate tree so that analysis code cannot pick it up by accident.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from signal_analysis.gnuradio import gnuradio_runtime

from .generate import SPAN, draw_symbols, synthesise
from .recipes import LAYERS, PLAN_VERSION, SPLITS, iter_plan, plan_digest

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "corpus" / "dataset_lock.json"
BATCH = 100


def sample_path(out: Path, recipe: dict) -> Path:
    return out / "samples" / recipe["layer"] / recipe["split"] / f"{recipe['case_id']}.cf32"


def truth_path(out: Path, recipe: dict) -> Path:
    return out / "truth" / recipe["layer"] / recipe["split"] / f"{recipe['case_id']}.npz"


def _save_truth(out: Path, recipe: dict, truth: dict) -> None:
    path = truth_path(out, recipe)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, recipe=json.dumps(recipe, sort_keys=True), **truth)


def simulate(recipes: list[dict], outputs: list[Path], python: str | None = None) -> list[dict]:
    """Run one GNU Radio process over several cases and return their truth arrays."""
    runtime = python or gnuradio_runtime().python_executable
    if runtime is None:
        raise RuntimeError("the simulated layer needs GNU Radio; set SIH_GNURADIO_PYTHON")
    truths, jobs = [], []
    with tempfile.TemporaryDirectory(prefix="sih26147-dataset-") as folder:
        for number, (recipe, output) in enumerate(zip(recipes, outputs)):
            bits, drive = draw_symbols(recipe)
            truths.append({"bits": bits, "drive": drive})
            np.save(Path(folder) / f"{number}.npy", drive)
            skip = SPAN + recipe["timing_offset"] + (10 if recipe["pulse"] == "rrc" else 0)
            jobs.append({**recipe, "drive": str(Path(folder) / f"{number}.npy"), "output": str(output), "skip_symbols": skip})
        job_file = Path(folder) / "jobs.json"
        job_file.write_text(json.dumps(jobs), encoding="utf-8")
        result = subprocess.run([runtime, str(Path(__file__).with_name("gr_simulate.py")), str(job_file)], capture_output=True, text=True, timeout=1800, check=False)
        if result.returncode:
            raise RuntimeError(f"GNU Radio simulation failed: {result.stderr[-2000:]}")
    for recipe, output in zip(recipes, outputs):
        if output.stat().st_size != 8 * recipe["samples"]:
            raise RuntimeError(f"{recipe['case_id']}: wrong length from GNU Radio")
    return truths


def build_batch(out: Path, recipes: list[dict]) -> list[tuple[str, str]]:
    paths = [sample_path(out, recipe) for recipe in recipes]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    if recipes[0]["layer"] == "simulated":
        truths = simulate(recipes, paths)
    else:
        truths = []
        for recipe, path in zip(recipes, paths):
            samples, truth = synthesise(recipe)
            samples.astype("<c8").tofile(path)
            truths.append(truth)
    for recipe, truth in zip(recipes, truths):
        _save_truth(out, recipe, truth)
    return [(recipe["case_id"], hashlib.sha256(path.read_bytes()).hexdigest()) for recipe, path in zip(recipes, paths)]


def build(out: Path, layer: str | None, split: str | None, workers: int) -> dict[str, str]:
    batches = []
    for current in LAYERS if layer is None else (layer,):
        plan = list(iter_plan(current, split))
        batches += [plan[k : k + BATCH] for k in range(0, len(plan), BATCH)]
    hashes: dict[str, str] = {}
    with ProcessPoolExecutor(workers) as pool:
        for part in pool.map(build_batch, [out] * len(batches), batches):
            hashes.update(part)
    index = out / "checksums.json"
    known = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
    index.write_text(json.dumps({**known, **hashes}, indent=0, sort_keys=True), encoding="utf-8")
    return hashes


def verify(out: Path) -> dict:
    """Check every file on disk against the checksums and the plan against the lock."""
    known = json.loads((out / "checksums.json").read_text(encoding="utf-8"))
    bad, missing = [], []
    for recipe in iter_plan():
        path = sample_path(out, recipe)
        if recipe["case_id"] not in known or not path.is_file():
            missing.append(recipe["case_id"])
        elif hashlib.sha256(path.read_bytes()).hexdigest() != known[recipe["case_id"]]:
            bad.append(recipe["case_id"])
    return {"checked": len(known), "missing": len(missing), "corrupt": bad, "plan_matches_lock": plan_matches_lock()}


def plan_matches_lock() -> bool:
    return json.loads(LOCK.read_text(encoding="utf-8"))["plan_sha256"] == plan_digest()


def summary() -> dict:
    counts = collections.Counter((r["layer"], r["split"], r["label"]) for r in iter_plan())
    table = {f"{layer}/{split}": {label: n for (a, b, label), n in counts.items() if (a, b) == (layer, split)} for layer in LAYERS for split in SPLITS}
    return {"plan_version": PLAN_VERSION, "plan_sha256": plan_digest(), "cases": sum(counts.values()), "counts": table}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("plan", "build", "verify"))
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "dataset")
    parser.add_argument("--layer", choices=LAYERS)
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(summary(), indent=2))
        return 0
    if args.command == "build":
        print(json.dumps({"built": len(build(args.out, args.layer, args.split, args.workers)), "out": str(args.out)}))
        return 0
    report = verify(args.out)
    print(json.dumps(report, indent=2))
    return 0 if not report["corrupt"] and not report["missing"] and report["plan_matches_lock"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
