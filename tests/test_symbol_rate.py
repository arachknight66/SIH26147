"""The symbol rate must sharpen with observation time and stay silent on noise."""
from __future__ import annotations

import numpy as np
import pytest

from signal_analysis.native import analyze_window, require_native
from tools.dataset.generate import synthesise
from tools.dataset.recipes import make_recipe


def _signal(label: str, *, samples: int, sps: float, esn0_db: float = 20.0) -> np.ndarray:
    recipe = make_recipe("generated", label, 900_000)
    recipe.update(condition="clean", samples=samples, samples_per_symbol=sps, esn0_db=esn0_db, cfo=0.013 / sps,
                  clock_ppm=0.0, cfo_drift=0.0, phase_noise=0.0, multipath=[], iq_gain_db=0.0, iq_phase_deg=0.0,
                  dc=[0.0, 0.0], bits=None, drift_model="none")
    if recipe["pulse"] != "cpm":
        recipe.update(pulse="rrc", rolloff=0.35)
    return np.ascontiguousarray(synthesise(recipe)[0], np.complex64)


def _analyze(samples: np.ndarray, **options):
    config = require_native().AnalysisConfig()
    config.temporal_windows = 1
    for name, value in options.items():
        setattr(config, name, value)
    return analyze_window(samples, config=config)


@pytest.mark.parametrize("samples", [4096, 16384, 65536, 200_000])
def test_longer_windows_give_finer_rates(samples):
    # 5.0237 lies between the 0.05-sample steps of the old grid, which failed on long windows.
    result = _analyze(_signal("QPSK", samples=samples, sps=5.0237))
    error = abs(result.symbol_rate.value - 1 / 5.0237)
    assert error <= 0.25 / samples
    assert error <= result.symbol_rate.uncertainty


@pytest.mark.parametrize("label", ["BPSK", "8PSK", "64-QAM", "OQPSK", "2-FSK", "MSK", "GMSK"])
def test_every_kind_of_signal_reports_its_own_rate_and_not_a_harmonic(label):
    result = _analyze(_signal(label, samples=16384, sps=9.317))
    assert result.symbol_rate.value * 9.317 == pytest.approx(1.0, abs=0.001)


def test_noise_and_a_plain_tone_have_no_symbol_rate():
    rng = np.random.default_rng(20)
    for _ in range(40):
        noise = rng.standard_normal(8192) + 1j * rng.standard_normal(8192)
        assert _analyze(noise.astype(np.complex64)).symbol_rate.value is None
    tone = np.exp(2j * np.pi * 0.0371 * np.arange(8192)) + 0.05 * noise
    assert _analyze(tone.astype(np.complex64)).symbol_rate.value is None


def test_real_passband_input_reports_its_rate():
    baseband = _signal("QPSK", samples=32768, sps=12.41)
    real = (baseband * np.exp(2j * np.pi * 0.21 * np.arange(baseband.size))).real
    result = _analyze(real.astype(np.complex64), complex_input=False, sample_rate_hz=48_000.0)
    assert result.symbol_rate.unit == "Hz"
    assert result.symbol_rate.value == pytest.approx(48_000.0 / 12.41, rel=0.001)


def test_configured_range_limits_the_answer():
    result = _analyze(_signal("QPSK", samples=16384, sps=5.0237), minimum_samples_per_symbol=8.0)
    assert result.symbol_rate.value is None or 1 / result.symbol_rate.value >= 7.8
