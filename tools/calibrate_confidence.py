"""Fit and check the confidence shown next to the best signal type.

The score only ranks the candidates. This turns it into a probability: of all signals shown
with 90%, about 90 in 100 should be named rightly. Fitted on generated signals of every
supported and unsupported type in equal numbers, so it holds for that mix.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from signal_analysis.analysis import analyze_modulation
from signal_analysis.confidence import PATH, SAME_WAVEFORM, features, probability
from signal_analysis.models import MetadataStatus, MetadataValue, SignalRecording, SourceFormat

from .dataset.generate import synthesise
from .dataset.recipes import SUPPORTED, UNSUPPORTED, make_recipe


def _case(job: tuple) -> tuple | None:
    label, index = job
    samples, _ = synthesise(make_recipe("generated", label, index))
    known = MetadataValue(1.0, "generated", MetadataStatus.KNOWN)
    recording = SignalRecording(
        samples=samples, source_format=SourceFormat.RAW_IQ, original_dtype="complex64", semantic_type="complex_iq",
        sample_rate_hz=known, center_frequency_hz=known, provenance={}, diagnostics=[])
    hypotheses = analyze_modulation(recording, {})[0]
    if not hypotheses:
        return None
    same = SAME_WAVEFORM.get
    top = hypotheses[0].label
    return features(hypotheses, samples.size), float(same(top, top) == same(label, label))


def collect(first: int, count: int, workers: int) -> tuple[np.ndarray, np.ndarray]:
    jobs = [(label, first + k) for k in range(count) for label in (*SUPPORTED, *UNSUPPORTED)]
    with ProcessPoolExecutor(workers) as pool:
        rows = [row for row in pool.map(_case, jobs, chunksize=8) if row is not None]
    return np.array([row[0] for row in rows]), np.array([row[1] for row in rows])


def fit(x: np.ndarray, right: np.ndarray) -> np.ndarray:
    def loss(weights: np.ndarray) -> tuple[float, np.ndarray]:
        chance = probability(x, weights)
        value = -np.sum(np.log(np.where(right > 0, chance, 1 - chance) + 1e-12)) + 0.5 * np.sum(weights[1:] ** 2)
        gradient = x.T @ (chance - right)
        gradient[1:] += weights[1:]
        return value, gradient
    # More score, more lead, more signal and more symbols can only help.
    bounds = [(0, None) if 1 <= index <= 4 else (None, None) for index in range(x.shape[1])]
    return minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", bounds=bounds).x


def reliability(chance: np.ndarray, right: np.ndarray) -> list[dict]:
    rows = []
    for low, high in ((0, 0.3), (0.3, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 0.97), (0.97, 1.001)):
        chosen = (chance >= low) & (chance < high)
        if chosen.any():
            rows.append({"from": low, "to": min(high, 1.0), "n": int(chosen.sum()),
                         "shown": round(float(chance[chosen].mean()), 3), "right": round(float(right[chosen].mean()), 3)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=int, metavar="FIRST", help="fit on signals from this recipe index on")
    parser.add_argument("--check", type=int, metavar="FIRST", help="check on signals from this recipe index on")
    parser.add_argument("--count", type=int, default=50, help="signals of each type")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.fit is not None:
        weights = fit(*collect(args.fit, args.count, args.workers))
        Path(PATH).write_text(json.dumps({"weights": [round(float(w), 5) for w in weights]}) + "\n", encoding="utf-8")
    if args.check is not None:
        weights = np.array(json.loads(Path(PATH).read_text(encoding="utf-8"))["weights"])
        x, right = collect(args.check, args.count, args.workers)
        print(json.dumps(reliability(probability(x, weights), right), indent=1))


if __name__ == "__main__":
    main()
