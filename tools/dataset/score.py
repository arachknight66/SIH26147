"""Score today's analyzer on the synthetic dataset.

    python -m tools.dataset.score --out data/dataset

Only the calibration split is read by default.  Opening the held-out split needs
an explicit flag and is recorded, because every look at it spends some of its
value as an independent test.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np

from signal_analysis.analysis import analyze_modulation
from signal_analysis.models import MetadataStatus, MetadataValue, SignalRecording, SourceFormat
from tools.corpus.evaluate import clopper_pearson

from .build import ROOT, sample_path
from .recipes import UNSUPPORTED, family_of, iter_plan, plan_digest

HIGH_CONFIDENCE = 0.8
# A constellation cannot reveal how bits were mapped onto phase steps.
EQUIVALENT = {"DBPSK": "BPSK", "DQPSK": "QPSK", "GMSK": "MSK"}


def predict(samples: np.ndarray) -> dict:
    """Run the production estimator.  Only samples go in; no recipe or truth."""
    missing = MetadataValue(None, "dataset", MetadataStatus.MISSING)
    recording = SignalRecording(samples, SourceFormat.RAW_IQ, "complex64", "complex_iq", missing, missing, {}, [])
    hypotheses, _, ambiguous, unknown, analysis = analyze_modulation(recording, {})
    top = hypotheses[0] if hypotheses and not unknown else None
    rate = analysis.symbol_rate.value
    return {"label": top.label if top else "UNKNOWN", "score": top.score if top else 0.0, "ambiguous": bool(ambiguous), "sps": 1 / rate if rate else None}


def score_case(job: tuple[str, dict]) -> dict:
    path, recipe = job
    answer = predict(np.fromfile(path, "<c8"))
    label, truth = answer["label"], recipe["label"]
    family = "UNKNOWN" if label == "UNKNOWN" else family_of(label)
    row = {k: recipe[k] for k in ("case_id", "layer", "label", "family", "condition", "esn0_db", "samples", "samples_per_symbol")}
    row.update(pulse=recipe.get("pulse"), answer=label, score=answer["score"], answer_sps=answer["sps"])
    row["family_ok"] = family == recipe["family"]
    row["label_ok"] = label in (truth, EQUIVALENT.get(truth))
    row["confident"] = label != "UNKNOWN" and not answer["ambiguous"] and answer["score"] >= HIGH_CONFIDENCE
    if recipe["samples_per_symbol"]:
        row["rate_ok"] = bool(answer["sps"]) and abs(recipe["samples_per_symbol"] / answer["sps"] - 1) <= 0.02
    return row


def rate(rows: list[dict], key: str) -> dict:
    hits = sum(bool(row[key]) for row in rows)
    return {"n": len(rows), "value": hits / len(rows) if rows else None, "interval_95": clopper_pearson(hits, len(rows))}


def report(rows: list[dict]) -> dict:
    known = [r for r in rows if r["label"] not in UNSUPPORTED]
    strong = [r for r in known if r["esn0_db"] >= 15]
    foreign = [r for r in rows if r["label"] in UNSUPPORTED]
    group = lambda key, metric: {str(v): rate([r for r in strong if r[key] == v], metric) for v in sorted({str(r[key]) for r in strong}, key=str)}
    by_length = {str(n): rate([r for r in strong if r["samples"] == n], "rate_ok") for n in sorted({r["samples"] for r in strong})}
    return {
        "snr_convention": "Es/N0 in dB, equal to SNR in one symbol rate of bandwidth",
        "at_or_above_15_db": {"family": rate(strong, "family_ok"), "label": rate(strong, "label_ok"), "symbol_rate_within_2_percent": rate(strong, "rate_ok")},
        "unsupported_confident_answer": rate(foreign, "confident"),
        "family_by_label": group("label", "family_ok"), "family_by_pulse": group("pulse", "family_ok"),
        "family_by_condition": group("condition", "family_ok"), "family_by_layer": group("layer", "family_ok"),
        "symbol_rate_by_length": by_length, "symbol_rate_by_pulse": group("pulse", "rate_ok"),
        "answers": {label: dict(collections.Counter(r["answer"] for r in rows if r["label"] == label).most_common(4)) for label in sorted({r["label"] for r in rows})},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "dataset")
    parser.add_argument("--open-heldout", action="store_true", help="score the held-out split instead; logged")
    parser.add_argument("--reason", default="", help="required with --open-heldout")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    split = "heldout" if args.open_heldout else "calibration"
    if args.open_heldout:
        if not args.reason.strip():
            parser.error("--open-heldout needs --reason")
        with (ROOT / "corpus" / "heldout_openings.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"time": time.time(), "reason": args.reason, "plan_sha256": plan_digest()}) + "\n")
    # Longest first keeps the workers evenly loaded.
    plan = sorted(iter_plan(split=split), key=lambda r: -r["samples"])
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(score_case, [(str(sample_path(args.out, r)), r) for r in plan], chunksize=4))
    result = {"split": split, "plan_sha256": plan_digest(), **report(rows)}
    target = args.report or args.out / f"score_{split}.json"
    target.write_text(json.dumps({**result, "rows": rows}, indent=1), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("split", "at_or_above_15_db", "unsupported_confident_answer")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
