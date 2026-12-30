"""Frames settle the carrier-phase ambiguity; without frames it stays open."""
from __future__ import annotations

import numpy as np
import pytest

from signal_analysis.correlation import BUILTIN_SYNC_WORDS, correlate_sync_words, marker_pattern
from signal_analysis.crc_search import compute_crc_bitwise, crc_algorithm
from signal_analysis.demodulation import attempt_synchronization
from signal_analysis.fec_concatenated import decode_concatenated
from signal_analysis.framing import assemble_frames
from signal_analysis.mapping import resolve_mapping, rotate_mapping
from signal_analysis.models import HypothesisStatus, MetadataStatus, MetadataValue, SignalRecording, SourceFormat
from signal_analysis.native import require_native
from signal_analysis.pipeline import run_full_pipeline
from tools.dataset.generate import constellation, rrc

MARKER = next(p for p in BUILTIN_SYNC_WORDS if p.name == "CCSDS_ASM_32").bit_pattern
PROFILE = {"header_name": "CCSDS_ASM_32", "payload_bits": 480, "crc_name": "CRC-16/CCITT-FALSE"}


def _framed_bits(rng, frames=12, checksum=True, marker=MARKER):
    algorithm = crc_algorithm(PROFILE["crc_name"])
    out = []
    for _ in range(frames):
        payload = rng.integers(0, 2, PROFILE["payload_bits"], dtype=np.uint8)
        value = compute_crc_bitwise(payload, algorithm)
        crc = np.array([value >> (15 - k) & 1 for k in range(16)], np.uint8)
        out += [marker, payload, crc if checksum else rng.integers(0, 2, 16, dtype=np.uint8)]
    return np.concatenate(out)


def _recording(label, bits, phase, rng, sps=5.3, esn0_db=24.0, cfo=0.004):
    base = {"DBPSK": "BPSK", "DQPSK": "QPSK", "OQPSK": "QPSK"}.get(label, label)
    points, labels = constellation(base)
    width = labels.shape[1]
    weights = 1 << np.arange(width)[::-1]
    table = np.empty(2**width, int)
    table[labels @ weights] = np.arange(2**width)
    bits = bits[: bits.size // width * width]
    # Random symbols on either side, so that no frame is lost to the acquisition.
    values = np.concatenate([rng.integers(0, 2**width, 64), bits.reshape(-1, width) @ weights, rng.integers(0, 2**width, 64)])
    if label in ("DBPSK", "DQPSK"):
        change = np.array([0, 1, 3, 2])[values] if width == 2 else values
        symbols = points[np.cumsum(change) % 2**width]
    else:
        symbols = points[table[values]]
    count = int(symbols.size * sps)
    time = np.arange(count) / sps

    def rail(drive, delay):
        out = np.zeros(count, complex)
        near = np.round(time - delay).astype(int)
        for shift in range(-8, 9):
            at = near + shift
            good = (at >= 0) & (at < drive.size)
            out[good] += drive[at[good]] * rrc((time - delay - at)[good], 0.3)
        return out

    samples = rail(symbols.real, 0.0) + 1j * rail(symbols.imag, 0.5) if label == "OQPSK" else rail(symbols, 0.0)
    samples *= np.exp(1j * phase + 2j * np.pi * cfo * np.arange(count))
    sigma = np.sqrt(np.mean(np.abs(samples) ** 2) * sps * 10 ** (-esn0_db / 10) / 2)
    samples += sigma * (rng.normal(size=count) + 1j * rng.normal(size=count))
    known = MetadataValue(1000.0, "test", MetadataStatus.KNOWN)
    return SignalRecording(
        samples=samples.astype(np.complex64), source_format=SourceFormat.RAW_IQ, original_dtype="complex64",
        semantic_type="complex_iq", sample_rate_hz=known, center_frequency_hz=known, provenance={}, diagnostics=[])


@pytest.mark.parametrize("label", ["BPSK", "QPSK", "8PSK", "16-QAM", "OQPSK", "DBPSK", "DQPSK"])
@pytest.mark.parametrize("phase", [0.4, 2.5, 4.4])
def test_declared_frames_confirm_the_payload_at_any_carrier_phase(label, phase):
    rng = np.random.default_rng(5)
    result = run_full_pipeline(_recording(label, _framed_bits(rng), phase, rng), {"frame_profiles": [PROFILE]})
    assert result.demod_result.source_hypothesis_label == label
    assert "PHASE_RESOLVED_BY_FRAMES" in [d.code for d in result.diagnostics]
    assert result.demod_result.mapping_verified
    assert result.frame_structure.status is HypothesisStatus.CONFIRMED


def test_a_wrong_checksum_never_confirms():
    rng = np.random.default_rng(6)
    result = run_full_pipeline(_recording("QPSK", _framed_bits(rng, checksum=False), 2.5, rng), {"frame_profiles": [PROFILE]})
    assert not result.demod_result.mapping_verified
    assert result.frame_structure.status is not HypothesisStatus.CONFIRMED


def test_a_repeating_marker_suggests_but_does_not_verify():
    rng = np.random.default_rng(7)
    result = run_full_pipeline(_recording("QPSK", _framed_bits(rng), 2.5, rng), {})
    assert "PHASE_SUGGESTED_BY_MARKER" in [d.code for d in result.diagnostics]
    assert not result.demod_result.mapping_verified
    assert len(result.demod_result.sync_result.unresolved_phase_rotations) == 4
    assert result.frame_structure.header_match.pattern.name == "CCSDS_ASM_32"


def test_random_bits_leave_the_phase_open_and_keep_their_order():
    rng = np.random.default_rng(8)
    bits = rng.integers(0, 2, 12000, dtype=np.uint8)
    result = run_full_pipeline(_recording("QPSK", bits, 1.0, rng), {"frame_profiles": [PROFILE]})
    assert not [d.code for d in result.diagnostics if d.code.startswith("PHASE_")]
    assert not result.demod_result.mapping_verified
    np.testing.assert_array_equal(result.fec_result.decoded_bits, result.demod_result.hard_bits)


@pytest.mark.parametrize("label", ["BPSK", "QPSK", "8PSK", "16-QAM", "64-QAM", "256-QAM"])
def test_native_map_matches_the_generator(label):
    points, bits = require_native().constellation_map(label)
    expected_points, expected_bits = constellation(label)
    np.testing.assert_allclose(points, expected_points, atol=1e-12)
    np.testing.assert_array_equal(bits, expected_bits)


def test_a_marker_of_your_own_confirms_frames():
    rng = np.random.default_rng(9)
    marker = np.unpackbits(np.frombuffer(bytes.fromhex("EB90"), np.uint8))
    profile = {**PROFILE, "header_name": "OWN_MARKER", "header_hex": "0xEB 90"}
    result = run_full_pipeline(_recording("QPSK", _framed_bits(rng, marker=marker), 2.5, rng), {"frame_profiles": [profile]})
    assert result.frame_structure.status is HypothesisStatus.CONFIRMED
    assert result.confirmed_frames == 12


@pytest.mark.parametrize("text", ["EB9", "XY90", "EB", "00" * 33])
def test_a_malformed_marker_is_refused(text):
    with pytest.raises(ValueError):
        marker_pattern({"header_name": "OWN_MARKER", "header_hex": text})


def test_short_marker_and_checksum_do_not_confirm_noise():
    profile = {"header_name": "HDLC_FLAG", "payload_bytes": 8, "crc_name": "CRC-8", "strict_next_header_boundary": False}
    algorithm_hits = 0
    for seed in range(40):
        bits = np.random.default_rng(seed).integers(0, 2, 8000, dtype=np.uint8)
        matches = correlate_sync_words(bits, np.zeros(0, np.float32), BUILTIN_SYNC_WORDS)
        frames = assemble_frames(bits, matches, frame_profiles=[profile], allow_confirmation=True)
        algorithm_hits += sum(bool(frame.crc_candidate) for frame in frames) >= 2
        assert not any(frame.status is HypothesisStatus.CONFIRMED for frame in frames)
    # The checksum does fit by accident in many of these, which is why two frames are not enough.
    assert algorithm_hits > 0


@pytest.mark.parametrize(("label", "order"), [("BPSK", 2), ("DBPSK", 2), ("QPSK", 4), ("DQPSK", 4), ("8PSK", 8), ("16-QAM", 4)])
def test_frames_reveal_a_lock_on_the_wrong_carrier_line(label, order):
    """Turn every symbol a little more than the last, as such a lock does."""
    rng = np.random.default_rng(12)
    recording = _recording(label, _framed_bits(rng), 1.0, rng)
    base = label[1:] if label in ("DBPSK", "DQPSK") else label
    hypothesis = next(h for h in run_full_pipeline(recording, {}).all_hypotheses if h.label == base)
    demod = attempt_synchronization(recording, hypothesis, {})
    wrong = rotate_mapping(demod, 0.0, 2 * np.pi * (order - 1) / order)
    fixed, _, diagnostics = resolve_mapping(wrong, {"frame_profiles": [PROFILE]}, BUILTIN_SYNC_WORDS, decode_concatenated)
    assert [d.code for d in diagnostics] == ["PHASE_RESOLVED_BY_FRAMES"]
    assert "carrier_line" in diagnostics[0].evidence
    assert fixed.source_hypothesis_label == label


def _tone_recording(label, bits, rng, esn0_db=14.0, sps=5.3):
    """The bits as frequency steps, through the dataset's independent phase model."""
    from tools.dataset.generate import modulate

    width = 2 if label == "4-FSK" else 1
    values = bits[: bits.size // width * width].reshape(-1, width) @ (1 << np.arange(width)[::-1])
    natural = np.array([0, 1, 3, 2])[values] if width == 2 else values
    drive = np.concatenate([2 * rng.integers(0, 2**width, 70), 2 * natural, 2 * rng.integers(0, 2**width, 70)]) - (2**width - 1)
    recipe = {"samples": int((drive.size - 30) * sps), "timing_offset": 0.3, "clock_ppm": 20.0, "samples_per_symbol": sps, "label": label,
              "modulation_index": 0.5 if label in ("GMSK", "MSK") else 0.8, "bt": {"GMSK": 0.3, "GFSK": 0.5}.get(label)}
    samples = modulate(recipe, drive.astype(np.int8))
    sigma = np.sqrt(sps * 10 ** (-esn0_db / 10) / 2)
    samples = samples * np.exp(0.02j * np.arange(samples.size)) + sigma * (rng.normal(size=(samples.size, 2)) @ [1, 1j])
    known = MetadataValue(1000.0, "test", MetadataStatus.KNOWN)
    return SignalRecording(
        samples=samples.astype(np.complex64), source_format=SourceFormat.RAW_IQ, original_dtype="complex64",
        semantic_type="complex_iq", sample_rate_hz=known, center_frequency_hz=known, provenance={}, diagnostics=[])


@pytest.mark.parametrize("label", ["GMSK", "GFSK", "MSK", "2-FSK", "4-FSK"])
@pytest.mark.parametrize("sent", ["as is", "inverted", "changes", "precoded"])
def test_frames_settle_the_tone_convention(label, sent):
    if label == "4-FSK" and sent in ("changes", "precoded"):
        pytest.skip("changes of a two-level signal only")
    rng = np.random.default_rng(8)
    bits = _framed_bits(rng, frames=16)
    on_air = {"as is": bits, "inverted": bits ^ 1, "changes": np.cumsum(bits) % 2,
              "precoded": bits ^ np.concatenate([[0], bits[:-1]]) ^ (np.arange(bits.size) & 1)}[sent].astype(np.uint8)
    result = run_full_pipeline(_tone_recording(label, on_air, rng, 20.0 if label == "4-FSK" else 14.0), {"frame_profiles": [PROFILE]})
    assert result.demod_result.mapping_verified
    assert result.frame_structure.status is HypothesisStatus.CONFIRMED
    assert result.confirmed_frames >= 14


def test_tones_without_valid_checksums_stay_open():
    rng = np.random.default_rng(9)
    result = run_full_pipeline(
        _tone_recording("GMSK", _framed_bits(rng, frames=16, checksum=False), rng), {"frame_profiles": [PROFILE]})
    assert not result.demod_result.mapping_verified
    assert result.confirmed_frames == 0
