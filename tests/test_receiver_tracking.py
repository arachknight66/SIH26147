"""The receiver must return the transmitted bits under drift, clock error and echoes."""
from __future__ import annotations

import numpy as np
import pytest

from signal_analysis.native import demodulate, require_native
from tools.dataset.bits import bit_error_rate
from tools.dataset.generate import synthesise
from tools.dataset.recipes import make_recipe


def _signal(label, **changes):
    """A clean 30 dB recording with no impairment except the ones named in `changes`."""
    recipe = make_recipe("generated", label, 2_000_000)
    recipe.update(samples=16384, samples_per_symbol=5.37, condition="clean", esn0_db=30.0, bits=None,
                  clock_ppm=0.0, cfo=0.01, cfo_drift=0.0, phase_noise=0.0, multipath=[], drift_model="none",
                  iq_gain_db=0.0, iq_phase_deg=0.0, dc=[0.0, 0.0])
    if recipe["pulse"] == "cpm":
        # Eight tones must fit into the sampled band.
        recipe.update(modulation_index=0.5 if label in ("8-FSK", "MSK") else 0.7)
    else:
        recipe.update(pulse="rrc", rolloff=0.3)
    recipe.update(changes)
    return recipe, *synthesise(recipe)


def _receive(recipe, samples, truth, rate_factor=1.0):
    config = require_native().ReceiverConfig()
    config.modulation = recipe["label"]
    config.samples_per_symbol = recipe["samples_per_symbol"] * rate_factor
    result = demodulate(np.ascontiguousarray(samples, np.complex64), config=config)
    return bit_error_rate(recipe, truth["bits"], result), result


@pytest.mark.parametrize("label", ["BPSK", "QPSK", "8PSK", "16-QAM", "64-QAM", "OQPSK", "DBPSK", "DQPSK",
                                   "2-FSK", "4-FSK", "8-FSK", "MSK", "GMSK", "GFSK"])
def test_bits_survive_a_clock_error(label):
    wrong, result = _receive(*_signal(label, clock_ppm=60.0))
    assert result.acquisition_status.name == "LOCKED"
    assert wrong < 0.01


@pytest.mark.parametrize("label", ["BPSK", "QPSK", "8PSK", "16-QAM", "OQPSK"])
def test_bits_survive_a_slow_carrier_drift(label):
    recipe, samples, truth = _signal(label)
    time = np.arange(samples.size) / samples.size
    # Several turns of extra phase, far beyond what one constant carrier can absorb.
    samples = samples * np.exp(2j * np.pi * (4.0 * time**2 + 0.6 * np.sin(2 * np.pi * 2 * time)))
    wrong, result = _receive(recipe, samples, truth)
    assert result.acquisition_status.name == "LOCKED"
    assert wrong < 0.01


@pytest.mark.parametrize("label", ["QPSK", "8PSK", "16-QAM"])
def test_bits_survive_an_echo(label):
    recipe, samples, truth = _signal(label)
    echoed = samples.copy()
    echoed[6:] += 0.3 * np.exp(1.1j) * samples[:-6]
    wrong, result = _receive(recipe, echoed, truth)
    assert result.acquisition_status.name == "LOCKED"
    assert wrong < 0.01


def test_oqpsk_recovers_from_a_doubled_symbol_rate():
    wrong, result = _receive(*_signal("OQPSK"), rate_factor=0.5)
    assert wrong < 0.01
    assert "OQPSK_RATE_HALVED" in [item.code for item in result.diagnostics]


@pytest.mark.parametrize("label", ["BPSK", "QPSK", "8PSK", "16-QAM", "64-QAM", "256-QAM", "OQPSK", "2-FSK", "8-FSK"])
def test_noise_never_locks(label):
    rng = np.random.default_rng(77)
    config = require_native().ReceiverConfig()
    config.modulation = label
    config.samples_per_symbol = 5.0
    for _ in range(3):
        noise = (rng.normal(size=8192) + 1j * rng.normal(size=8192)).astype(np.complex64)
        assert demodulate(noise, config=config).acquisition_status.name != "LOCKED"


def test_noise_that_falls_off_at_the_recording_edges_is_not_the_signal():
    # A recorder's own filter does this. It hid the signal in the Blue Ghost recording of CAMRAS.
    from scipy.signal import filtfilt, firwin

    recipe, samples, truth = _signal("GMSK", samples_per_symbol=6.4, esn0_db=11.0, samples=65536)
    samples = filtfilt(firwin(63, 0.84), 1, samples).astype(np.complex64)
    wrong, result = _receive(recipe, samples, truth)
    assert result.acquisition_status.name == "LOCKED"
    assert wrong < 0.01
