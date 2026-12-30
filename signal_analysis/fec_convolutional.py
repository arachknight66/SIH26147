"""The K=7 convolutional code (171, 133), plain and punctured.

A Viterbi decoder always returns some bits, also for noise. So the decoded bits are encoded
again and compared with what was received: a real code word differs in few places, and noise
differs in about as many places as chance allows, whatever the decoder did.
"""
from __future__ import annotations

import math
from typing import Iterator, NamedTuple, Optional, Tuple

import numpy as np

from .models import DeinterleavingResult, Diagnostic, FECDecodeResult, Severity
from .native import decode_viterbi_k7_r12

POLY_1 = 0o171
POLY_2 = 0o133
K = 7
# Kept bits of the first and second output, over one period (ETSI EN 300 421, CCSDS 131.0-B).
PUNCTURING = {
    "1/2": ("1", "1"),
    "2/3": ("10", "11"),
    "3/4": ("101", "110"),
    "5/6": ("10101", "11010"),
    "7/8": ("1000101", "1111010"),
}
# Share of received bits that differ from the best code word when the input is random, and its
# spread over 4,096 bits, both for hard decisions and measured with `tools/convolutional_chance.py`.
# A real signal must stay clearly below it.
CHANCE_MISMATCH = {"1/2": 0.1250, "2/3": 0.0718, "3/4": 0.0506, "5/6": 0.0315, "7/8": 0.0226}
CHANCE_SPREAD = {"1/2": 0.0012, "2/3": 0.0009, "3/4": 0.0007, "5/6": 0.0006, "7/8": 0.0005}
PROBE_BITS = 4096
TEST_BITS = 32768


class Alignment(NamedTuple):
    rate: str = "1/2"
    start: int = 0           # received bits before the first full period
    second_inverted: bool = False


def _kept(rate: str) -> np.ndarray:
    """One period of the interleaved output pair, true where a bit is sent."""
    first, second = PUNCTURING[rate]
    return np.array([[a == "1", b == "1"] for a, b in zip(first, second)]).ravel()


def encode(bits: np.ndarray, rate: str = "1/2") -> np.ndarray:
    """Encode from the zero state. The first output of each pair comes first."""
    padded = np.concatenate([np.zeros(K - 1, np.uint8), np.asarray(bits, np.uint8)])
    count = padded.size - (K - 1)
    out = np.zeros((count, 2), np.uint8)
    for column, poly in enumerate((POLY_1, POLY_2)):
        for delay in range(K):
            if poly >> (K - 1 - delay) & 1:
                out[:, column] ^= padded[K - 1 - delay: K - 1 - delay + count]
    kept = _kept(rate)
    return out.ravel()[np.resize(kept, 2 * count)]


def expand(llrs: np.ndarray, alignment: Alignment) -> np.ndarray:
    """Put the received values back into output pairs, with 0 (no knowledge) where a bit was not sent."""
    kept = _kept(alignment.rate)
    sent = int(kept.sum())
    part = np.asarray(llrs, np.float32)[alignment.start:]
    periods = part.size // sent
    full = np.zeros((periods, kept.size), np.float32)
    full[:, kept] = part[: periods * sent].reshape(periods, sent)
    full = full.ravel()
    if alignment.second_inverted:
        full[1::2] *= -1
    return full


def mismatch(decoded: np.ndarray, full: np.ndarray) -> Tuple[float, int]:
    """Share of received bits that differ from the decoded code word, and how many were compared."""
    word = encode(decoded)[2 * K:]
    values = full[2 * K:]
    known = values != 0
    compared = int(known.sum())
    return (float(np.mean((values[known] > 0) != word[known])) if compared else 1.0), compared


def _repeats(bits: np.ndarray) -> bool:
    """Whether the bits are mostly one short pattern. Constant and periodic input can be a code word by itself."""
    part = np.asarray(bits[:8192], np.uint8)
    return any(np.mean(part[lag:] == part[:-lag]) > 0.95 for lag in range(1, min(257, part.size)))


def fit_to_code(llrs: np.ndarray, alignment: Alignment, bits: int = TEST_BITS) -> Tuple[float, int]:
    """Mismatch of the hard decisions. Their chance level is known, unlike that of soft values."""
    full = np.ascontiguousarray(np.sign(expand(np.asarray(llrs[:bits], np.float32), alignment)))
    if full.size < 4 * K:
        return 1.0, 0
    return mismatch(np.asarray(decode_viterbi_k7_r12(full).decoded_bits), full)


def is_a_code_word(share: float, compared: int, rate: str) -> bool:
    """Whether so few differences are beyond chance, also after trying every alignment."""
    margin = max(8.0 * CHANCE_SPREAD[rate] * math.sqrt(4096 / max(compared, 1)), 0.1 * CHANCE_MISMATCH[rate])
    return compared >= 200 and share < CHANCE_MISMATCH[rate] - margin


def find_alignment(llrs: np.ndarray, rates: Tuple[str, ...], both_signs: bool = True) -> Iterator[Tuple[Alignment, float]]:
    """Every way to cut the stream into code pairs, the best fitting first."""
    found = []
    for rate in rates:
        for start in range(int(_kept(rate).sum())):
            for inverted in (False, True) if both_signs else (False,):
                alignment = Alignment(rate, start, inverted)
                share, compared = fit_to_code(llrs, alignment, PROBE_BITS)
                if compared:
                    found.append((alignment, share / CHANCE_MISMATCH[rate]))
    if found:
        # At rates 3/4 and 5/6 a stream with the second output inverted is a code word too, of
        # another message. Nothing in the code tells them apart, so the plain form comes first.
        best = min(fit for _, fit in found)
        found.sort(key=lambda item: (max(item[1], best + 0.1), item[0].second_inverted, item[1]))
    yield from found


def position_in_stream(bit: int, alignment: Alignment) -> int:
    """Received position of a decoded bit."""
    kept = _kept(alignment.rate)
    period, inside = divmod(2 * bit, kept.size)
    return alignment.start + period * int(kept.sum()) + int(kept[:inside].sum())


def viterbi_decode_soft(
    deint: DeinterleavingResult, *, backend: str = "cpu", alignment: Optional[Alignment] = None,
) -> FECDecodeResult:
    """Decode soft values (positive for a 1). Success means that the result explains the input beyond chance."""
    alignment = alignment or Alignment()
    llrs = np.ascontiguousarray(deint.llrs_reordered, dtype=np.float32)
    name = f"Convolutional(K=7, R={alignment.rate}; 171,133)"
    if alignment == Alignment() and llrs.size % 2:
        return FECDecodeResult(
            decoded_bits=np.zeros(0, dtype=np.uint8), corrected_bit_count=0, corrected_bit_fraction=0.0,
            decode_success=False, codec_name=name, pre_correction_metric=0.0,
            diagnostics=[Diagnostic(Severity.WARNING, "VITERBI_RESIDUAL_LLR", "Input contains one residual coded LLR; no padding was applied.", "residual_llrs=1")])
    full = np.ascontiguousarray(expand(llrs, alignment))

    from .acceleration import should_use_gpu
    if should_use_gpu(backend):
        from .gpu_dsp import gpu_viterbi_k7_r12
        decoded, margin = gpu_viterbi_k7_r12(full)
        completed, name = True, name[:-1] + "; CUDA)"
        diagnostics = [Diagnostic(
            Severity.INFO, "GPU_VITERBI_K7_R12",
            "CUDA executed the K=7 rate-1/2 add-compare-select and traceback kernel.", f"symbols={full.size // 2}")]
    else:
        native = decode_viterbi_k7_r12(full)
        decoded, margin = np.asarray(native.decoded_bits), float(native.path_metric_margin)
        completed = native.execution_status.name == "COMPLETED"
        diagnostics = [Diagnostic(getattr(Severity, item.severity.name), item.code, item.message, item.evidence)
                       for item in getattr(native, "diagnostics", [])]
    share, compared = fit_to_code(llrs, alignment)
    fits = completed and is_a_code_word(share, compared, alignment.rate) and not _repeats(llrs > 0)
    if margin < 1.0:
        diagnostics.append(Diagnostic(Severity.WARNING, "VITERBI_LOW_MARGIN", "Path metric margin is dangerously low", f"margin={margin:.2f}"))
    evidence = f"differs={share:.4f}; chance={CHANCE_MISMATCH[alignment.rate]:.3f}; compared={compared}; start={alignment.start}; second_bit_inverted={alignment.second_inverted}"
    diagnostics.append(
        Diagnostic(Severity.INFO, "CONVOLUTIONAL_CODE_CONFIRMED", "The decoded bits, encoded again, match the received ones far better than chance.", evidence)
        if fits else Diagnostic(Severity.WARNING, "CONVOLUTIONAL_CODE_NOT_FOUND", "The received bits fit this code no better than random or repeating bits would, or are too few to tell.", evidence))
    twin = alignment._replace(second_inverted=not alignment.second_inverted)
    if fits and is_a_code_word(*fit_to_code(llrs, twin), alignment.rate):
        diagnostics.append(Diagnostic(
            Severity.WARNING, "CONVOLUTIONAL_SIGN_OPEN",
            "The bits are a code word with and without an inverted second output, and give a different message each way.",
            f"shown_with_second_bit_inverted={alignment.second_inverted}"))
    return FECDecodeResult(
        decoded_bits=decoded, corrected_bit_count=round(share * np.count_nonzero(full)) if fits else 0,
        corrected_bit_fraction=share if fits else 0.0, decode_success=fits,
        codec_name=name, pre_correction_metric=margin, diagnostics=diagnostics)
