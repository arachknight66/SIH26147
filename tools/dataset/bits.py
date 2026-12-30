"""Score the receiver bit by bit against the transmitted bits.

The receiver is given the true type, and either the true or the estimated symbol
rate. A constant phase ambiguity is not an error here, because only a frame marker
can remove it: the best rotation is taken, once for the whole window. A cycle or
symbol slip in the middle of a window therefore does count as errors.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import erfc

from signal_analysis.native import analyze_window, demodulate, require_native

from .generate import SPAN, constellation, synthesise
from .recipes import BITS, CPM, SUPPORTED, make_recipe

GOOD_BIT_ERROR_RATE = 0.01


def rotations(label: str) -> list[np.ndarray]:
    """Maps from bit-pattern value to bits, one for each phase the receiver cannot exclude."""
    width = BITS[label]
    if label in CPM or label in ("DBPSK", "DQPSK"):
        return [np.arange(2**width)]
    points, bits = constellation(label)
    value = bits @ (1 << np.arange(width)[::-1])
    order = {"BPSK": 2, "8PSK": 8}.get(label, 4)
    maps = []
    for turn in range(order):
        target = np.argmin(np.abs(points[:, None] * np.exp(2j * np.pi * turn / order) - points[None, :]), axis=1)
        table = np.empty(2**width, int)
        table[value] = value[target]
        maps.append(table)
    return maps


def bit_error_rate(recipe: dict, truth_bits: np.ndarray, result) -> float:
    """Share of wrong bits; bits the receiver never returned count as half wrong."""
    width = BITS[recipe["label"]]
    if result.bits_per_symbol != width or not len(result.hard_bits):
        return 0.5
    weights = 1 << np.arange(width)[::-1]
    sent = truth_bits @ weights
    got = np.asarray(result.hard_bits).reshape(-1, width) @ weights
    offsets = np.asarray(result.sample_offsets)
    clock = (1 + recipe["clock_ppm"] * 1e-6) / recipe["samples_per_symbol"]
    index = np.floor(SPAN + recipe["timing_offset"] + offsets * clock + 0.25).astype(int)
    ones = np.array([bin(v).count("1") for v in range(2**width)])
    best = 0.5
    for shift in (-1, 0, 1):
        reference = sent[np.clip(index + shift, 0, sent.size - 1)]
        for table in rotations(recipe["label"]):
            best = min(best, float(ones[table[reference] ^ got].mean()) / width)
    if recipe["label"] == "OQPSK":
        # A quarter turn also swaps which rail comes first, so compare the two rails
        # as one stream at twice the rate and allow each rail its own sign.
        stream = np.asarray(result.hard_bits)
        clocked = np.repeat(np.floor(SPAN + recipe["timing_offset"] + offsets * clock + 0.25).astype(int) * 2, 2) + np.tile([0, 1], got.size)
        for shift in range(-2, 3):
            wrong = truth_bits.reshape(-1)[np.clip(clocked + shift, 0, truth_bits.size - 1)] ^ stream
            best = min(best, float(np.mean([min(rail.mean(), 1 - rail.mean()) for rail in (wrong[::2], wrong[1::2])])))
    expected = recipe["samples"] / recipe["samples_per_symbol"]
    coverage = min(1.0, got.size / max(expected - 40, 1))
    return best * coverage + 0.5 * (1 - coverage)


def ideal_bit_error_rate(label: str, esn0_db: float) -> float:
    """Coherent detection in plain noise, for comparison."""
    snr = 10 ** (esn0_db / 10)
    q = lambda x: 0.5 * erfc(x / math.sqrt(2))
    if label in ("BPSK", "DBPSK"):
        return q(math.sqrt(2 * snr)) * (2 if label[0] == "D" else 1)
    if label in ("QPSK", "OQPSK", "DQPSK"):
        return q(math.sqrt(snr)) * (2 if label[0] == "D" else 1)
    if label == "8PSK":
        return 2 / 3 * q(math.sqrt(2 * snr) * math.sin(math.pi / 8))
    if label.endswith("QAM"):
        size = 2 ** BITS[label]
        return 4 / BITS[label] * (1 - 1 / math.sqrt(size)) * q(math.sqrt(3 * snr / (size - 1)))
    return float("nan")


def score_case(job: tuple[str, int, str]) -> dict:
    label, index, rate_source = job
    recipe = make_recipe("generated", label, index)
    samples, truth = synthesise(recipe)
    row = {k: recipe.get(k) for k in ("case_id", "label", "condition", "esn0_db", "samples", "samples_per_symbol", "pulse", "rolloff")}
    sps = recipe["samples_per_symbol"]
    if rate_source == "estimated":
        config = require_native().AnalysisConfig()
        config.temporal_windows = 1
        rate = analyze_window(samples, config=config).symbol_rate.value
        sps = 1 / rate if rate else None
    config = require_native().ReceiverConfig()
    config.modulation = label
    row.update(ideal=ideal_bit_error_rate(label, recipe["esn0_db"]), ber=0.5, status="NO_RATE", rate_ratio=None)
    if sps and sps >= 2:
        config.samples_per_symbol = sps
        result = demodulate(samples, config=config)
        row.update(ber=bit_error_rate(recipe, truth["bits"], result), status=result.acquisition_status.name,
                   rate_ratio=sps / recipe["samples_per_symbol"])
    return row


def summary(rows: list[dict]) -> dict:
    strong = [r for r in rows if r["esn0_db"] >= 15]

    def good(selected: list[dict]) -> dict:
        return {"n": len(selected), "below_1_percent": round(float(np.mean([r["ber"] < GOOD_BIT_ERROR_RATE for r in selected])), 4) if selected else None}

    def group(key: str) -> dict:
        found = collections.defaultdict(list)
        for row in strong:
            found[str(row[key])].append(row)
        return {name: good(found[name]) for name in sorted(found)}

    locked = [r for r in rows if r["status"] == "LOCKED"]
    possible = [r for r in rows if r["ideal"] == r["ideal"] and r["ideal"] < 0.001]
    return {"at_or_above_15_db": good(strong), "where_ideal_is_below_0.1_percent": good(possible), "by_label": group("label"), "by_pulse": group("pulse"),
            "by_condition": group("condition"), "by_length": group("samples"),
            "locked_but_above_10_percent_wrong": {"n": len(locked), "value": round(float(np.mean([r["ber"] > 0.1 for r in locked])), 4) if locked else None}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, required=True, help="first recipe index; use 1000000 or more, outside the frozen plan")
    parser.add_argument("--count", type=int, default=30, help="signals per type")
    parser.add_argument("--rate", choices=("true", "estimated"), default="estimated")
    parser.add_argument("--labels", nargs="*", default=list(SUPPORTED))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    jobs = [(label, args.first + k, args.rate) for k in range(args.count) for label in args.labels]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(score_case, jobs, chunksize=2))
    out = summary(rows)
    print(json.dumps(out, indent=1))
    if args.report:
        args.report.write_text(json.dumps({**out, "rows": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
