"""CCSDS frames: the code against an independent implementation, then whole recordings."""
import binascii

import numpy as np
import pytest

from signal_analysis import ccsds
from signal_analysis.models import HypothesisStatus
from signal_analysis.pipeline import run_full_pipeline
from tests.test_mapping import _recording

# Parity of the message 0, 1, 2, ... from Phil Karn's libfec (roots a^(11 j), field 0x187, dual basis).
LIBFEC_PARITY = {
    223: "4ffb92dd557ec67f27fb8982cf58f8fd028ad117fcef6b2793d0418826578651",
    239: "9755133f2714a3fbe0101e8f0e0ac1d2",
}


def convolve(bits, inverted=True):
    """K=7 rate 1/2 encoder, generators 171 and 133, second output inverted as the standard says."""
    state = np.convolve(np.asarray(bits, int), [1, 1, 1, 1, 0, 0, 1])[: len(bits)] % 2
    other = np.convolve(np.asarray(bits, int), [1, 0, 1, 1, 0, 1, 1])[: len(bits)] % 2
    return np.stack([state, other ^ int(inverted)], axis=1).ravel().astype(np.uint8)


def stream(rng, k=223, depth=1, frames=4, used=None, checksum=True, **options):
    """Random transfer frames that end in the standard's checksum, and their coded bits."""
    messages = [rng.integers(0, 256, (used or k) * depth, dtype=np.uint8) for _ in range(frames)]
    for message in messages if checksum else []:
        message[-2:] = np.frombuffer(binascii.crc_hqx(message[:-2].tobytes(), 0xFFFF).to_bytes(2, "big"), np.uint8)
    return messages, np.unpackbits(np.concatenate([ccsds.encode_frame(m, k, depth, **options) for m in messages]))


@pytest.mark.parametrize("k", [223, 239])
def test_encoder_matches_an_independent_implementation(k):
    frame = ccsds.encode_frame(np.arange(k, dtype=np.uint8), k, 1, scrambling="NONE")
    assert frame[:4].tobytes().hex() == "1acffc1d"
    assert frame[4 + k:].tobytes().hex() == LIBFEC_PARITY[k]


def test_scrambler_starts_as_the_standard_prints_it():
    assert ccsds.scrambler(8).tobytes().hex() == "ff480ec09a0d70bc"
    assert np.array_equal(ccsds.scrambler(510)[:255], ccsds.scrambler(510)[255:])


@pytest.mark.parametrize("k", [223, 239])
@pytest.mark.parametrize("depth", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("scrambling", ["CCSDS_8", "CCSDS_17", "NONE"])
@pytest.mark.parametrize("dual_basis", [True, False])
def test_layout_is_found_and_errors_are_corrected(k, depth, scrambling, dual_basis):
    rng = np.random.default_rng(depth)
    messages, bits = stream(rng, k, depth, 3, scrambling=scrambling, dual_basis=dual_basis)
    data = np.packbits(bits).reshape(3, -1)
    for frame in data:
        for word in range(depth):  # as many wrong bytes as each codeword can correct
            places = 4 + word + depth * rng.choice(255, (255 - k) // 2, replace=False)
            frame[places] ^= rng.integers(1, 256, places.size, dtype=np.uint8)
    bits = np.concatenate([rng.integers(0, 2, 77, dtype=np.uint8), np.unpackbits(data), rng.integers(0, 2, 50, dtype=np.uint8)])
    layout, frames, corrected, failed, scrambler_open, _ = ccsds.decode_frames(bits, k, {})
    assert not scrambler_open
    assert layout == (255 * depth, depth, scrambling, dual_basis)
    assert [f.tobytes() for f in frames] == [m.tobytes() for m in messages]
    assert (corrected, failed) == (3 * depth * ((255 - k) // 2), 0)


def test_shortened_code_is_found_from_the_marker_spacing():
    messages, bits = stream(np.random.default_rng(1), 223, 2, 4, used=100)
    layout, frames, *_ = ccsds.decode_frames(bits, 223, {})
    assert (layout.frame_bytes, layout.depth) == (264, 2)
    assert [f.tobytes() for f in frames] == [m.tobytes() for m in messages]


def test_a_frame_beyond_repair_is_reported_and_left_out():
    rng = np.random.default_rng(2)
    messages, bits = stream(rng, frames=4)
    data = np.packbits(bits).reshape(4, -1)
    data[1, 10:40] ^= 255
    _, frames, _, failed, *_ = ccsds.decode_frames(np.unpackbits(data), 223, {})
    assert failed == 1 and [f.tobytes() for f in frames] == [messages[i].tobytes() for i in (0, 2, 3)]


@pytest.mark.parametrize("k", [223, 239])
def test_random_bits_behind_markers_never_pass(k):
    rng = np.random.default_rng(3)
    for _ in range(10):
        data = rng.integers(0, 256, (6, 259), dtype=np.uint8)
        data[:, :4] = np.packbits(ccsds.MARKER)
        assert ccsds.decode_frames(np.unpackbits(data), k, {}).messages == ()


@pytest.mark.parametrize("pattern", [[0], [0x55], [1, 2, 3], [9, 8, 7, 6, 5]])
def test_repeating_fill_is_not_evidence(pattern):
    """Such words satisfy the code by its structure, whoever sent them."""
    frame = np.concatenate([np.packbits(ccsds.MARKER), np.resize(np.array(pattern, np.uint8), 255)])
    assert ccsds.decode_frames(np.unpackbits(np.tile(frame, 5)), 223, {}).messages == ()


@pytest.mark.parametrize("inner", [False, True])
@pytest.mark.parametrize("label", ["BPSK", "QPSK", "8PSK", "OQPSK", "DQPSK"])
def test_recording_gives_confirmed_frames(label, inner):
    rng = np.random.default_rng(4)
    messages, bits = stream(rng, frames=3)
    recording = _recording(label, convolve(bits) if inner else bits, 2.2, rng, esn0_db=20.0)
    result = run_full_pipeline(recording, {"fec_profile": "CCSDS_K7_RS_255_223" if inner else "CCSDS_RS_255_223"})
    assert result.frame_structure.status is HypothesisStatus.CONFIRMED
    assert result.confirmed_frames == result.fec_result.verified_frames >= 2
    got = result.fec_result.decoded_bits.reshape(result.confirmed_frames, -1)[:, 32:]
    assert {np.packbits(g).tobytes() for g in got} <= {m.tobytes() for m in messages}


def test_wrong_profile_confirms_nothing():
    rng = np.random.default_rng(5)
    _, bits = stream(rng, k=239, frames=3)
    result = run_full_pipeline(_recording("QPSK", bits, 0.3, rng), {"fec_profile": "CCSDS_RS_255_223"})
    assert result.confirmed_frames == 0 and not result.fec_result.decode_success
    assert "CCSDS_NO_FRAMES" in [d.code for d in result.fec_result.diagnostics]


@pytest.mark.parametrize("scrambled", [True, False])
def test_scrambler_stays_open_without_a_checksum_or_a_setting(scrambled):
    """The scrambling sequence is itself a codeword, so the code accepts both readings."""
    messages, bits = stream(np.random.default_rng(6), scrambling="CCSDS_8" if scrambled else "NONE", checksum=False)
    assert ccsds.decode_frames(bits, 223, {}).scrambler_open
    declared = ccsds.decode_frames(bits, 223, {"scrambled": scrambled})
    assert not declared.scrambler_open
    assert [m.tobytes() for m in declared.messages] == [m.tobytes() for m in messages]


def test_open_scrambler_is_not_called_confirmed():
    rng = np.random.default_rng(7)
    _, bits = stream(rng, frames=3, checksum=False)
    recording = _recording("QPSK", bits, 1.1, rng)
    result = run_full_pipeline(recording, {"fec_profile": "CCSDS_RS_255_223"})
    assert result.confirmed_frames == 0 and result.demod_result.mapping_verified
    assert "CCSDS_SCRAMBLER_OPEN" in [d.code for d in result.fec_result.diagnostics]
    told = run_full_pipeline(recording, {"fec_profile": "CCSDS_RS_255_223", "ccsds": {"scrambled": True}})
    assert told.confirmed_frames >= 2
