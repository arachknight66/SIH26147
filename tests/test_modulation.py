"""The signal type must follow from measured structure, or stay unnamed."""
from __future__ import annotations

import numpy as np
import pytest

from signal_analysis.native import analyze_window, require_native
from tools.dataset.generate import synthesise
from tools.dataset.recipes import UNSUPPORTED, family_of, make_recipe


def _signal(label: str, *, samples: int = 16384, sps: float = 5.3, esn0_db: float = 22.0, pulse: str = "rrc") -> np.ndarray:
    recipe = make_recipe("generated", label, 970_000)
    recipe.update(condition="clean", samples=samples, samples_per_symbol=sps, esn0_db=esn0_db, cfo=0.011 / sps,
                  clock_ppm=0.0, cfo_drift=0.0, phase_noise=0.0, multipath=[], iq_gain_db=0.0, iq_phase_deg=0.0,
                  dc=[0.0, 0.0], bits=None, drift_model="none")
    if recipe["pulse"] != "cpm":
        recipe.update(pulse=pulse, rolloff=0.3)
    return np.ascontiguousarray(synthesise(recipe)[0], np.complex64)


def _analyze(samples: np.ndarray, windows: int = 1):
    config = require_native().AnalysisConfig()
    config.temporal_windows = windows
    return analyze_window(np.ascontiguousarray(samples, np.complex64), config=config)


@pytest.mark.parametrize("pulse", ["rect", "rrc"])
@pytest.mark.parametrize("label", ["BPSK", "QPSK", "8PSK", "16-QAM"])
def test_linear_types_are_named_whatever_the_pulse(label, pulse):
    # Shaped PSK used to be called 8-FSK or QAM.
    assert _analyze(_signal(label, pulse=pulse)).modulation_candidates[0].label == label


@pytest.mark.parametrize("label", ["64-QAM", "256-QAM", "OQPSK", "2-FSK", "4-FSK", "8-FSK", "MSK", "GMSK"])
def test_other_types_get_the_right_family(label):
    # Eight tones 1.5 symbol rates apart need more than 12 samples per symbol.
    top = _analyze(_signal(label, sps=22.0 if "FSK" in label else 5.3, samples=32768)).modulation_candidates[0]
    assert top.family == family_of(label)
    if label in ("OQPSK", "4-FSK", "8-FSK"):
        assert top.label == label


@pytest.mark.parametrize("label", UNSUPPORTED)
def test_unsupported_signals_stay_unnamed(label):
    for index in range(970_000, 970_003):
        result = _analyze(synthesise(make_recipe("generated", label, index))[0])
        assert result.status.name in ("UNKNOWN", "UNSUPPORTED"), (index, result.modulation_candidates[0].label)


def test_noisy_psk_is_never_a_confident_qam():
    # Noise smears one amplitude ring until it resembles many.
    for esn0_db in (6.0, 8.0, 10.0):
        for label in ("BPSK", "QPSK", "8PSK"):
            result = _analyze(_signal(label, esn0_db=esn0_db))
            if result.status.name == "CANDIDATE":
                assert result.modulation_candidates[0].family == "PSK", (label, esn0_db)


def test_gaps_between_bursts_do_not_turn_qpsk_into_qam():
    # The Intelsat 37e recording is QPSK sent in bursts with noise between them.
    sps = 4.0
    samples = _signal("QPSK", sps=sps, esn0_db=60.0)
    on = np.arange(samples.size) // int(150 * sps) % 4 != 3
    rng = np.random.default_rng(3)
    noise = (rng.standard_normal(samples.size) + 1j * rng.standard_normal(samples.size)) * np.sqrt(np.mean(np.abs(samples) ** 2) * sps / 2)
    assert _analyze(samples * on + noise * 10 ** (-13 / 20)).modulation_candidates[0].label == "QPSK"


def test_a_drifting_carrier_does_not_hide_the_psk_order():
    samples = _signal("QPSK", sps=4.0, esn0_db=14.0)
    symbol = np.arange(samples.size) / 4.0
    assert _analyze(samples * np.exp(1j * np.pi * 3e-5 * symbol**2)).modulation_candidates[0].label == "QPSK"


def test_a_rate_without_a_type_is_reported_as_such():
    result = _analyze(synthesise(make_recipe("generated", "ofdm-repeated", 970_001))[0])
    assert not result.modulation_candidates
    assert {"SYMBOL_RATE_UNRESOLVED", "MODULATION_UNRESOLVED"} & set(result.diagnostics)
