"""The probability that the best-ranked signal type is right. Fitted by `tools/calibrate_confidence.py`."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import List

import numpy as np

from .models import HypothesisStatus, ModulationHypothesis

PATH = Path(__file__).with_name("confidence.json")
# Types that look the same until the bits are read. Naming one of them counts as naming the other.
SAME_WAVEFORM = {"DBPSK": "BPSK", "DQPSK": "QPSK", "GMSK": "MSK", "GFSK": "MSK"}
_GROUPS = (("BPSK", "QPSK", "DBPSK", "DQPSK"), ("8PSK",), ("16-QAM",), ("64-QAM", "256-QAM"), ("OQPSK",), ("2-FSK", "MSK", "GMSK", "GFSK"))


def features(hypotheses: List[ModulationHypothesis], samples: int) -> np.ndarray:
    top = hypotheses[0]
    gap = top.score - (hypotheses[1].score if len(hypotheses) > 1 else 0.0)
    snr = top.candidate_parameters.snr_db
    sps = top.candidate_parameters.samples_per_symbol or 8.0
    return np.array([
        1.0, 4.0 * (top.score - 0.8), 2.0 * gap, (min(max(snr if snr is not None else 0.0, -10.0), 30.0) - 10.0) / 10.0,
        math.log10(max(samples / sps, 1.0)) - 3.0,
        float(top.status is HypothesisStatus.AMBIGUOUS), float(top.status is HypothesisStatus.UNKNOWN),
        *(float(top.label in group) for group in _GROUPS)])


def probability(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x @ weights, -30, 30)))


@lru_cache(maxsize=1)
def _weights() -> np.ndarray:
    return np.array(json.loads(PATH.read_text(encoding="utf-8"))["weights"])


def confidence(hypotheses: List[ModulationHypothesis], samples: int) -> float:
    """Chance that the first hypothesis names the right type, for a signal of a type seen in the dataset."""
    return round(float(probability(features(hypotheses, samples), _weights())), 3)
