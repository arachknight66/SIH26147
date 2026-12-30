"""The convolutional decoder must recognize its code, at every rate, and nothing else."""
from __future__ import annotations

import json
import subprocess
from statistics import NormalDist

import numpy as np
import pytest

from signal_analysis.fec_concatenated import decode_concatenated
from signal_analysis.fec_convolutional import PUNCTURING, Alignment, encode, position_in_stream
from signal_analysis.gnuradio import gnuradio_runtime
from signal_analysis.models import DemodulationResult, SynchronizationResult


def _demod(bits, rng, flips=0.0):
    """Two levels in Gaussian noise that turns the given share of them around."""
    values = 2.0 * np.asarray(bits) - 1 + rng.normal(size=len(bits)) / (NormalDist().inv_cdf(1 - flips) if flips else 10)
    bits, llrs = values > 0, (4 * values).astype(np.float32)
    sync = SynchronizationResult(0.0, "cycles/sample", 0.0, True, True, 0.0, 0.0, [])
    return DemodulationResult(bits.astype(np.uint8), llrs, 1, np.zeros(0), sync, "BPSK", True)


def _decode(demod, rate="detect"):
    return decode_concatenated(demod, {"fec_profile": "CONVOLUTIONAL_K7_R12", "convolutional_rate": rate})[0]


@pytest.mark.parametrize("rate,flips", [("1/2", 0.05), ("2/3", 0.02), ("3/4", 0.01), ("5/6", 0.007), ("7/8", 0.004)])
def test_every_rate_is_found_from_the_middle_of_a_stream(rate, flips):
    rng = np.random.default_rng(1)
    message = rng.integers(0, 2, 12_000, dtype=np.uint8)
    lost = 7
    result = _decode(_demod(encode(message, rate)[lost:], rng, flips))
    assert result.decode_success and f"R={rate};" in result.codec_name
    window = result.decoded_bits[1000:1064]
    at = next(i for i in range(message.size - 64) if np.array_equal(message[i:i + 64], window)) - 1000
    count = min(result.decoded_bits.size, message.size - at) - 100
    assert np.mean(result.decoded_bits[100:count] != message[at + 100: at + count]) < 0.002
    assert result.corrected_bit_fraction == pytest.approx(flips, rel=0.4)


@pytest.mark.parametrize("rate", [*PUNCTURING, "detect"])
def test_random_bits_are_never_a_code(rate):
    for seed in range(15):
        rng = np.random.default_rng([2, seed])
        assert not _decode(_demod(rng.integers(0, 2, 6000), rng), rate).decode_success


def test_repeating_and_short_input_proves_nothing():
    rng = np.random.default_rng(3)
    for bits in (np.zeros(6000), np.ones(6000), np.tile([0, 1], 3000), np.resize(rng.integers(0, 2, 40), 6000), np.zeros(60)):
        assert not _decode(_demod(bits, rng)).decode_success


def test_positions_in_the_received_stream():
    for rate, (first, _) in PUNCTURING.items():
        sent = encode(np.zeros(len(first), np.uint8), rate).size
        assert position_in_stream(3 * len(first), Alignment(rate, 5)) == 5 + 3 * sent


@pytest.mark.skipif(not gnuradio_runtime().available, reason="needs GNU Radio as the independent encoder")
@pytest.mark.parametrize("rate", list(PUNCTURING))
def test_encoder_agrees_with_gnu_radio(rate):
    script = """
import json, sys
from gnuradio import gr, blocks, fec
bits, first, second = json.load(sys.stdin)
pattern = "".join(a + b for a, b in zip(first, second))
top = gr.top_block()
source = blocks.vector_source_b(bits, False)
encoder = fec.extended_encoder(fec.cc_encoder_make(len(bits), 7, 2, [79, 109], 0, fec.CC_STREAMING, False), threading=None, puncpat=pattern)
sink = blocks.vector_sink_b()
top.connect(source, encoder, sink)
top.run()
print(json.dumps(list(sink.data())))
"""
    rng = np.random.default_rng(4)
    bits = rng.integers(0, 2, 210 * 8)
    out = subprocess.run([gnuradio_runtime().python_executable, "-c", script], input=json.dumps([bits.tolist(), *PUNCTURING[rate]]),
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-800:]
    theirs = np.array(json.loads(out.stdout.splitlines()[-1]), np.uint8)
    ours = encode(bits, rate)
    assert theirs.size > 1000
    assert np.array_equal(ours[: theirs.size], theirs)
