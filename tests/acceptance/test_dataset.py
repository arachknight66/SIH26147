"""Checks that the dataset's answers are right, independently of the analyzer."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from signal_analysis.gnuradio import gnuradio_runtime
from signal_analysis.native import demodulate, require_native
from tools.dataset.build import LOCK, plan_matches_lock, simulate, summary
from tools.dataset.crosscheck import crosscheck, ideal, similarity
from tools.dataset.generate import SPAN, constellation, draw_symbols, modulate, rrc, synthesise
from tools.dataset.recipes import CPM, LINEAR, QUOTA, SUPPORTED, UNSUPPORTED, iter_plan, make_recipe, split_of

needs_gnuradio = pytest.mark.skipif(not gnuradio_runtime().available, reason="GNU Radio is not installed")


def matched_filter(samples: np.ndarray, recipe: dict, count: int) -> np.ndarray:
    """Textbook receiver told every parameter; it shares no code with the analyzer."""
    n = np.arange(samples.size)
    sps = recipe["samples_per_symbol"]
    baseband = samples * np.exp(-1j * (recipe["phase"] + 2 * np.pi * recipe["cfo"] * n))
    time = SPAN + recipe["timing_offset"] + n / sps
    return np.array([np.sum(baseband * rrc(time - k, recipe["rolloff"])) / sps for k in range(count)])


def test_plan_is_frozen_and_complete():
    lock = json.loads(LOCK.read_text())
    assert plan_matches_lock(), "the plan changed: bump PLAN_VERSION and rewrite corpus/dataset_lock.json"
    assert lock == json.loads(json.dumps(summary()))
    for label in SUPPORTED:
        assert sum(lock["counts"][f"{layer}/heldout"][label] for layer in ("generated", "simulated")) >= 200
    assert sum(lock["counts"]["generated/heldout"][kind] for kind in UNSUPPORTED) >= 368


def test_splits_do_not_share_a_session():
    plan = list(iter_plan())
    seeds = {split: {r["seed"] for r in plan if r["split"] == split} for split in ("calibration", "heldout")}
    assert not seeds["calibration"] & seeds["heldout"]
    assert len({r["case_id"] for r in plan}) == len(plan)
    assert all(r["split"] == split_of(r["case_id"]) for r in plan)


def test_generation_is_repeatable():
    recipe = make_recipe("generated", "QPSK", 3)
    first, second = synthesise(recipe), synthesise(recipe)
    assert first[0].tobytes() == second[0].tobytes()
    assert np.array_equal(first[1]["bits"], second[1]["bits"])


@pytest.mark.parametrize("label", ["BPSK", "QPSK", "8PSK", "16-QAM", "64-QAM", "256-QAM"])
def test_truth_bits_are_recovered_and_noise_level_is_right(label):
    recipe = make_recipe("generated", label, 0)
    recipe.update(pulse="rrc", rolloff=0.35, condition="clean", samples=32768, samples_per_symbol=4.37, esn0_db=30.0, gain=1.0,
                  clock_ppm=0.0, cfo_drift=0.0, phase_noise=0.0, multipath=[], bits=None)
    samples, truth = synthesise(recipe)
    count = int(recipe["samples"] / recipe["samples_per_symbol"])
    inner = slice(2 * SPAN, count - SPAN)
    received = matched_filter(samples, recipe, count)[inner]
    sent = truth["drive"][:count][inner]
    received *= np.vdot(received, sent).real / np.vdot(received, received).real
    points, labels = constellation(label)
    decided = np.argmin(np.abs(received[:, None] - points[None]), axis=1)
    errors = np.mean(labels[decided] != truth["bits"][:count][inner])
    assert errors <= (0.01 if label == "256-QAM" else 0.0)
    measured = 10 * np.log10(np.mean(np.abs(sent) ** 2) / np.mean(np.abs(received - sent) ** 2))
    assert measured == pytest.approx(30.0, abs=0.4)


@pytest.mark.parametrize("label", ["BPSK", "QPSK", "8PSK", "16-QAM", "64-QAM", "2-FSK", "4-FSK", "DBPSK", "DQPSK"])
def test_bit_labels_match_the_receivers_documented_mapping(label):
    recipe = make_recipe("generated", label, 0)
    recipe.update(samples=4096, samples_per_symbol=8.0, timing_offset=0.0, clock_ppm=0.0, pulse="cpm" if label in CPM else "rect", rolloff=None, modulation_index=1.0)
    bits, drive = draw_symbols(recipe)
    waveform = modulate(recipe, drive).astype(np.complex64)
    config = require_native().ReceiverConfig()
    config.modulation, config.samples_per_symbol, config.pulse_shape = label, 8.0, "rectangular"
    if label not in CPM:
        config.carrier_reference_cycles_per_sample = 0.0
        config.coarse_cfo_cycles_per_sample = 0.0
        config.phase_reference_radians = 0.0 if label != "DQPSK" else None
    result = demodulate(waveform, config=config)
    received = np.asarray(result.hard_bits)
    width = result.bits_per_symbol
    sent = bits.ravel()
    window = received[40 * width : 340 * width]
    rates = [np.mean(sent[k : k + window.size] != window) for k in range(0, sent.size - window.size, width)]
    assert min(rates) == 0.0


@needs_gnuradio
def test_generator_agrees_with_gnuradio():
    scores = crosscheck()
    assert set(scores) == set(SUPPORTED)
    assert min(scores.values()) > 0.999, scores


@needs_gnuradio
def test_simulated_noise_level_is_right(tmp_path):
    clean, noisy = ideal("QPSK", 1, 32768), ideal("QPSK", 1, 32768)
    noisy["esn0_db"] = 12.0
    simulate([clean, noisy], [tmp_path / "clean", tmp_path / "noisy"])
    a, b = (np.fromfile(tmp_path / name, "<c8") for name in ("clean", "noisy"))
    per_sample = np.mean(np.abs(a) ** 2) / np.mean(np.abs(b - a) ** 2)
    assert 10 * np.log10(per_sample * clean["samples_per_symbol"]) == pytest.approx(12.0, abs=0.2)


def test_similarity_detects_a_wrong_pulse():
    """The cross-check must be able to fail: a 10-point roll-off error is visible."""
    recipe = ideal("QPSK")
    drive = draw_symbols(recipe)[1]
    right = modulate({**recipe, "rolloff": 0.25}, drive)
    wrong = modulate({**recipe, "rolloff": 0.35}, drive)
    assert similarity(right, wrong)[0] < 0.999
