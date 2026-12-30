"""Deterministic plan of every synthetic case in the dataset.

A case is fully described by its recipe, so the repository stores the plan and
not the samples.  Each case is its own recording session: it has its own
oscillator, channel, and noise.  The calibration/held-out split is therefore a
split by session, and a held-out answer cannot leak through a shared channel.

SNR convention: ``esn0_db`` is symbol energy over noise density, which equals
the SNR measured in a bandwidth of one symbol rate.  The SNR per *sample* is
lower by ``10*log10(samples_per_symbol)``.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Iterator

import numpy as np

PLAN_VERSION = 1
SPLIT_SALT = "sih26147-dataset-split-v1-frozen"
LAYERS = ("generated", "simulated")
SPLITS = ("calibration", "heldout")

LINEAR = ("BPSK", "QPSK", "8PSK", "16-QAM", "64-QAM", "256-QAM", "DBPSK", "DQPSK", "OQPSK")
CPM = ("2-FSK", "4-FSK", "8-FSK", "MSK", "GMSK", "GFSK")
SUPPORTED = LINEAR + CPM
UNSUPPORTED = ("noise", "tone", "multitone", "ofdm", "ofdm-repeated", "chirp", "am", "fm")

BITS = {"BPSK": 1, "QPSK": 2, "8PSK": 3, "16-QAM": 4, "64-QAM": 6, "256-QAM": 8,
        "DBPSK": 1, "DQPSK": 2, "OQPSK": 2, "2-FSK": 1, "4-FSK": 2, "8-FSK": 3,
        "MSK": 1, "GMSK": 1, "GFSK": 1}

# Cases per label.  Unsupported signals exist only in the generated layer.
QUOTA = {
    ("generated", "calibration"): 60, ("generated", "heldout"): 200,
    ("simulated", "calibration"): 20, ("simulated", "heldout"): 60,
}
UNSUPPORTED_QUOTA = {"calibration": 25, "heldout": 50}


def family_of(label: str) -> str:
    if label in UNSUPPORTED:
        return "UNSUPPORTED"
    if label in CPM:
        return "FSK"
    return "QAM" if "QAM" in label else "PSK"


def split_of(case_id: str) -> str:
    digest = hashlib.sha256(f"{SPLIT_SALT}:{case_id}".encode()).hexdigest()
    return "calibration" if int(digest[0], 16) < 8 else "heldout"


def _rng(case_id: str) -> np.random.Generator:
    digest = hashlib.sha256(f"recipe:{PLAN_VERSION}:{case_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def make_recipe(layer: str, label: str, index: int) -> dict:
    """Draw one recipe.  The same arguments always give the same recipe."""
    case_id = f"{layer}-{label.lower()}-{index:05d}"
    rng = _rng(case_id)

    def uniform(low: float, high: float) -> float:
        # Rounding keeps the committed plan identical across platforms.
        return round(float(rng.uniform(low, high)), 9)

    recipe: dict = {
        "case_id": case_id, "layer": layer, "label": label, "family": family_of(label),
        "split": split_of(case_id), "seed": int(rng.integers(1, 2**31 - 1)),
        "samples": int(rng.choice([4096, 16384, 65536], p=[0.4, 0.4, 0.2])),
        "esn0_db": uniform(5.0, 30.0),
        "gain": uniform(0.05, 1.0),
    }
    if label in UNSUPPORTED:
        recipe.update(samples_per_symbol=None, condition="clean", cfo=uniform(-0.05, 0.05))
        return recipe

    minimum = 2.6
    if label in CPM:
        order = 2 ** BITS[label]
        if label in ("MSK", "GMSK"):
            index_h = 0.5
        elif label == "GFSK":
            index_h = float(rng.choice([0.5, 1.0]))
        else:
            index_h = float(rng.choice([0.5, 1.0, 1.5]))
        recipe["modulation_index"] = index_h
        recipe["bt"] = float(rng.choice([0.3, 0.5] if label == "GMSK" else [0.3, 0.5, 1.0])) if label in ("GMSK", "GFSK") else None
        # Carson bandwidth must fit comfortably inside the sampled band.
        minimum = max(minimum, ((order - 1) * index_h + 2.0) / 0.7)
        recipe["pulse"] = "cpm"
    else:
        # Rectangular pulses stay as a regression group; the simulated layer is all RRC.
        recipe["pulse"] = "rrc" if layer == "simulated" else str(rng.choice(["rrc", "rc", "rect"], p=[0.75, 0.10, 0.15]))
        recipe["rolloff"] = None if recipe["pulse"] == "rect" else uniform(0.20, 0.50)
    maximum = max(16.0, 1.5 * minimum)
    recipe["samples_per_symbol"] = round(math.exp(uniform(math.log(minimum), math.log(maximum))), 6)
    sps = recipe["samples_per_symbol"]
    recipe["timing_offset"] = uniform(0.0, 1.0)
    recipe["phase"] = uniform(0.0, 2.0 * math.pi)
    recipe["cfo"] = round(uniform(-0.15, 0.15) / sps, 9)
    # Impairments are added in steps so that a failure can be traced to a cause.
    recipe["condition"] = str(rng.choice(["clean", "oscillator", "channel"]))
    recipe.update(clock_ppm=0.0, cfo_drift=0.0, phase_noise=0.0, multipath=[], iq_gain_db=0.0, iq_phase_deg=0.0, dc=[0.0, 0.0], bits=None)
    if recipe["condition"] != "clean":
        recipe["clock_ppm"] = uniform(-50.0, 50.0)
        # Total frequency change over the window, as a fraction of the symbol rate.
        recipe["cfo_drift"] = round(uniform(-0.01, 0.01) / sps / recipe["samples"], 15)
        recipe["phase_noise"] = round(uniform(0.0, 0.03) / math.sqrt(sps), 9)
    if recipe["condition"] == "channel":
        for _ in range(2):
            delay = max(1, int(round(uniform(0.2, 1.5) * sps)))
            recipe["multipath"].append([delay, uniform(-20.0, -12.0), uniform(0.0, 2.0 * math.pi)])
        recipe["iq_gain_db"] = uniform(-0.5, 0.5)
        recipe["iq_phase_deg"] = uniform(-3.0, 3.0)
        recipe["dc"] = [uniform(-0.02, 0.02), uniform(-0.02, 0.02)]
        recipe["bits"] = int(rng.choice([8, 12, 16]))
    recipe["drift_model"] = "none" if recipe["condition"] == "clean" else "smooth"
    if layer == "simulated":
        # GNU Radio's own drift models replace the smooth ones; converter faults are not simulated there.
        recipe.update(cfo_drift=0.0, phase_noise=0.0, iq_gain_db=0.0, iq_phase_deg=0.0, dc=[0.0, 0.0], bits=None)
        if recipe["condition"] != "clean":
            recipe["drift_model"] = "gnuradio_random_walk"
    return recipe


def iter_plan(layer: str | None = None, split: str | None = None) -> Iterator[dict]:
    """Yield every case.  Indices are walked in order until each split is full."""
    for current in LAYERS if layer is None else (layer,):
        for label in SUPPORTED + (UNSUPPORTED if current == "generated" else ()):
            quota = dict(UNSUPPORTED_QUOTA) if label in UNSUPPORTED else {s: QUOTA[current, s] for s in SPLITS}
            index = 0
            while any(quota.values()):
                case_id = f"{current}-{label.lower()}-{index:05d}"
                assigned = split_of(case_id)
                if quota[assigned]:
                    quota[assigned] -= 1
                    if split in (None, assigned):
                        yield make_recipe(current, label, index)
                index += 1


def plan_digest() -> str:
    digest = hashlib.sha256()
    for recipe in iter_plan():
        digest.update(json.dumps(recipe, sort_keys=True).encode())
    return digest.hexdigest()
