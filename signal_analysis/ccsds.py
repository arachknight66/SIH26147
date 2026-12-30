"""Frames of the satellite telemetry standard, CCSDS 131.0-B (TM synchronization and channel coding).

A frame is the 32-bit marker 1ACFFC1D followed by one to eight interleaved Reed-Solomon
codewords, usually scrambled with a fixed sequence. With 16 or 32 parity bytes in each
codeword, a successful correction is itself strong evidence that marker, phase, scrambler
and code were all read correctly, much as a checksum is.

One thing the code cannot show: at most depths the scrambling sequence is itself a codeword,
so a full-length frame corrects equally well with and without it. The frame's own checksum
(the standard's frame error control field) decides, or the user does.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, Iterable, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np

from .crc_search import crc_algorithm, verify_crc_at_boundary
from .framing import ACCEPTED_CHANCE
from .models import (
    DeinterleaverFamily, DeinterleaverHypothesis, DeinterleavingResult, DemodulationResult, Diagnostic,
    FECDecodeResult, HypothesisStatus, Severity,
)
from .native import require_native
from .scrambling import scrambling_bits

MARKER = np.unpackbits(np.array([0x1A, 0xCF, 0xFC, 0x1D], dtype=np.uint8))
MARKER_ERRORS = 4
NONE = "NONE"
# The 8-bit sequence is the classic one. Issue 5 of the standard (2023) added the 17-bit one.
SCRAMBLERS = ("CCSDS_8", "CCSDS_17", NONE)
DEPTHS = (1, 2, 3, 4, 5, 8)
# Profile name: (message bytes per codeword, convolutional inner code)
PROFILES = {
    "CCSDS_RS_255_223": (223, False),
    "CCSDS_RS_255_239": (239, False),
    "CCSDS_K7_RS_255_223": (223, True),
    "CCSDS_K7_RS_255_239": (239, True),
}
# Every bit reading of the signal is another chance for a codeword to fit by accident.
READINGS = 160
# Frames used to find the layout, before all of them are decoded with it.
PROBES = 4


class Layout(NamedTuple):
    frame_bytes: int
    depth: int
    scrambler: str
    dual_basis: bool


class Frames(NamedTuple):
    layout: Optional[Layout] = None
    messages: Tuple[np.ndarray, ...] = ()
    corrected_bytes: int = 0
    failed: int = 0
    scrambler_open: bool = False
    offsets: Tuple[int, ...] = ()  # where each frame's marker starts in the given bits


@lru_cache(maxsize=None)
def basis_tables() -> Tuple[np.ndarray, np.ndarray]:
    """Conventional to dual-basis byte values, and back. The standard transmits the dual basis."""
    columns = (0x8D, 0xEF, 0xEC, 0x86, 0xFA, 0x99, 0xAF, 0x7B)
    to_dual = np.zeros(256, dtype=np.uint8)
    for value in range(256):
        for bit in range(8):
            if value >> bit & 1:
                to_dual[value] ^= columns[7 - bit]
    from_dual = np.zeros(256, dtype=np.uint8)
    from_dual[to_dual] = np.arange(256)
    return to_dual, from_dual


def scrambler(count: int, name: str = "CCSDS_8") -> np.ndarray:
    """The start of a scrambling sequence, as bytes."""
    return np.zeros(count, dtype=np.uint8) if name == NONE else np.packbits(scrambling_bits(name, count * 8))


def _code(n: int, k: int) -> Any:
    config = require_native().ReedSolomonConfig()
    config.n, config.k, config.ccsds = n, k, True
    return config


def encode_frame(message: np.ndarray, k: int, depth: int, scrambling: str = "CCSDS_8", dual_basis: bool = True) -> np.ndarray:
    """One coded frame as bytes, marker included. A message shorter than depth * k gives a shortened code."""
    message = np.asarray(message, dtype=np.uint8)
    if message.size % depth or not 0 < message.size <= depth * k:
        raise ValueError("the message must split evenly over the interleaved codewords")
    to_dual, from_dual = basis_tables()
    used = message.size // depth
    config = _code(used + 255 - k, used)
    columns = message.reshape(used, depth).T
    words = [require_native().encode_reed_solomon(np.ascontiguousarray(from_dual[c] if dual_basis else c), config) for c in columns]
    block = np.array(words, dtype=np.uint8)
    block = (to_dual[block] if dual_basis else block).T.ravel()
    return np.concatenate([np.packbits(MARKER), block ^ scrambler(block.size, scrambling)])


def _decode_block(block: np.ndarray, layout: Layout, k: int) -> Tuple[List[Optional[np.ndarray]], int]:
    """The message of each interleaved codeword, or None where it could not be corrected."""
    to_dual, from_dual = basis_tables()
    n = layout.frame_bytes // layout.depth
    block = block ^ scrambler(block.size, layout.scrambler)
    words = block.reshape(n, layout.depth).T
    if layout.dual_basis:
        words = from_dual[words]
    config, messages, corrected = _code(n, k - 255 + n), [], 0
    for word in words:
        result = require_native().decode_reed_solomon(np.ascontiguousarray(word), config)
        if not result.success:
            messages.append(None)
            continue
        corrected += result.corrected_symbols
        message = np.array(result.decoded_bytes, dtype=np.uint8)
        messages.append(to_dual[message] if layout.dual_basis else message)
    return messages, corrected


def _evidence(messages: List[Optional[np.ndarray]]) -> List[np.ndarray]:
    """Codewords that only a sender of this code would produce.

    Constant words, words of period 3 or 5, and the scrambling sequence satisfy the code by
    its structure, so plain fill passes too, with or without the scrambler.
    """
    depth, found = len(messages), []
    for column, message in enumerate(messages):
        if message is None:
            continue
        views = (message, message ^ scrambler(message.size * depth)[column::depth])
        if not any(np.array_equal(view[p:], view[:-p]) for view in views for p in (1, 3, 5)):
            found.append(message)
    return found


def _chance(k: int, n: int, layouts: int, codewords: int, valid: int) -> float:
    """Upper bound on the chance of `valid` codewords by accident, over everything that was tried."""
    errors, parity = (255 - k) // 2, 255 - k
    accepted = sum(math.comb(n, e) * 255 ** e for e in range(errors + 1))
    log_expected = math.log(accepted) - 8 * parity * math.log(2) + math.log(codewords)
    return min(1.0, math.exp(min(0.0, valid * log_expected - math.lgamma(valid + 1) + math.log(READINGS * layouts)))) if valid else 1.0


def _marker_offsets(bits: np.ndarray) -> np.ndarray:
    if bits.size < MARKER.size:
        return np.zeros(0, dtype=int)
    agreement = np.correlate(2.0 * bits - 1.0, 2.0 * MARKER - 1.0, mode="valid")
    return np.flatnonzero(agreement >= MARKER.size - 2 * MARKER_ERRORS)


def _layouts(offsets: np.ndarray, available: int, k: int, options: Dict[str, Any]) -> Iterator[Layout]:
    """Frame lengths suggested by the marker spacing first, then the full-length codes."""
    depths = [int(options["depth"])] if options.get("depth") else list(DEPTHS)
    if options.get("frame_bytes"):
        lengths = [int(options["frame_bytes"])]
    else:
        gaps: Dict[int, int] = {}
        for step in range(1, 4):
            for gap in (offsets[step:] - offsets[:-step]).tolist():
                gaps[gap] = gaps.get(gap, 0) + 1
        ranked = sorted((g for g in gaps if g % 8 == 0), key=lambda g: (-gaps[g], g))[:4]
        lengths = list(dict.fromkeys([g // 8 - 4 for g in ranked] + [255 * depth for depth in depths]))
    on = options.get("scrambled")
    choices = SCRAMBLERS if on is None else SCRAMBLERS[:2] if on else (NONE,)
    for length in lengths:
        for depth in depths:
            n, rest = divmod(length, depth)
            if rest or not 255 - k < n <= 255 or length * 8 > available:
                continue
            for scrambling in choices:
                for dual_basis in (True, False):
                    yield Layout(length, depth, scrambling, dual_basis)


def _checksums(messages: Iterable[np.ndarray]) -> int:
    """Different frames that end in a valid frame error control field."""
    crc = crc_algorithm("CRC-16/CCITT-FALSE")
    return sum(
        verify_crc_at_boundary(np.unpackbits(np.frombuffer(message, np.uint8)), 0, 8 * len(message) - 16, crc) is not None
        for message in {message.tobytes() for message in messages} if len(message) > 2)


def _settle_scrambler(found: Frames, k: int) -> Frames:
    """Compare both readings of the scrambler where the code accepts either."""
    layout = found.layout
    if layout.scrambler == "CCSDS_17":  # not a codeword, so the code has already decided
        return found
    sequence = scrambler(layout.frame_bytes)
    accepts_both = all(message is not None for message in _decode_block(
        sequence, layout._replace(scrambler=NONE), k)[0])
    if not accepts_both:
        return found
    other = tuple(message ^ sequence[: message.size] for message in found.messages)
    here, there = _checksums(found.messages), _checksums(other)
    if min(here, there) == 0 and max(here, there) >= 2:
        return found if here else found._replace(layout=layout._replace(scrambler=NONE if layout.scrambler != NONE else "CCSDS_8"), messages=other)
    return found._replace(scrambler_open=True)


def decode_frames(bits: np.ndarray, k: int, options: Dict[str, Any]) -> Frames:
    """Find the layout, then correct every frame that it can."""
    bits = np.asarray(bits, dtype=np.uint8)
    offsets = _marker_offsets(bits)
    if not offsets.size:
        return Frames()
    layouts = list(_layouts(offsets, bits.size - int(offsets[0]) - 32, k, options))

    def block(offset: int, layout: Layout) -> Optional[np.ndarray]:
        part = bits[offset + 32: offset + 32 + 8 * layout.frame_bytes]
        return np.packbits(part) if part.size == 8 * layout.frame_bytes else None

    best, best_valid = None, 0
    for layout in layouts:
        # Spread the probes, since a payload can resemble the marker or a frame can be damaged.
        valid = 0
        for offset in offsets[np.unique(np.linspace(0, offsets.size - 1, PROBES).astype(int))]:
            data = block(int(offset), layout)
            if data is not None:
                valid += len(_evidence(_decode_block(data, layout, k)[0]))
        if valid > best_valid:
            best, best_valid = layout, valid
    if best is None:
        return Frames()

    frames, starts, corrected, failed, words, evidence, end = [], [], 0, 0, 0, set(), 0
    for offset in offsets.tolist():
        data = block(offset, best)
        if offset < end or data is None:
            continue
        messages, count = _decode_block(data, best, k)
        words += best.depth
        evidence.update(message.tobytes() for message in _evidence(messages))
        if any(message is None for message in messages):
            failed += 1
            continue
        frames.append(np.array(messages).T.ravel())
        starts.append(offset)
        corrected += count
        end = offset + 32 + 8 * best.frame_bytes
    if _chance(k, best.frame_bytes // best.depth, len(layouts), max(words, 1), len(evidence)) > ACCEPTED_CHANCE:
        return Frames()
    found = Frames(best, tuple(frames), corrected, failed, offsets=tuple(starts))
    return found if options.get("scrambled") is not None or not frames else _settle_scrambler(found, k)


def _inner_streams(demod: DemodulationResult, config: Dict[str, Any]) -> Iterator[Tuple[str, Any, np.ndarray]]:
    """Convolutional code: any received bit can start a pair, and the standard inverts the second output."""
    from .fec_concatenated import inner_rates
    from .fec_convolutional import find_alignment, viterbi_decode_soft
    llrs = np.asarray(demod.soft_llrs, dtype=np.float32)
    stream = DeinterleavingResult(np.zeros(0, np.uint8), llrs, _NO_INTERLEAVER, 0.0)
    ranked = list(find_alignment(llrs, inner_rates(config)))
    # Only alignments close to the best fit can be right.
    for alignment, fit in [item for item in ranked if item[1] < ranked[0][1] + 0.3][:4]:
        decoded = viterbi_decode_soft(stream, backend=str(config.get("compute_backend", "cpu")), alignment=alignment)
        yield (f"inner_rate={alignment.rate}; pair_start={alignment.start}; second_bit_inverted={alignment.second_inverted}",
               alignment, decoded.decoded_bits)


_NO_INTERLEAVER = DeinterleaverHypothesis(DeinterleaverFamily.NONE, {}, 0.0, [], HypothesisStatus.HYPOTHESIS_UNVERIFIED)


def decode_ccsds(demod: DemodulationResult, config: Dict[str, Any]) -> Tuple[FECDecodeResult, FECDecodeResult, DeinterleavingResult]:
    """Decode a declared CCSDS profile. The output is each corrected frame behind its marker, without parity."""
    profile = str(config["fec_profile"]).upper()
    k, inner = PROFILES[profile]
    raw = np.asarray(demod.hard_bits, dtype=np.uint8)
    from .fec_convolutional import position_in_stream
    streams = _inner_streams(demod, config) if inner else [("", None, raw)]
    name = f"CCSDS RS(255,{k}){' + K=7' if inner else ''}"
    for note, first, bits in streams:
        layout, frames, corrected, failed, scrambler_open, starts = decode_frames(bits, k, config.get("ccsds") or {})
        if layout is None or not frames:
            continue
        output = np.concatenate([np.concatenate([MARKER, np.unpackbits(frame)]) for frame in frames])
        n = layout.frame_bytes // layout.depth
        evidence = "; ".join(filter(None, [
            f"frames={len(frames)}; uncorrectable={failed}; depth={layout.depth}; code=({n},{k - 255 + n}); "
            f"scrambler={layout.scrambler}; dual_basis={layout.dual_basis}; corrected_bytes={corrected}", note]))
        result = FECDecodeResult(
            decoded_bits=output, corrected_bit_count=corrected * 8,
            corrected_bit_fraction=corrected / (len(frames) * layout.frame_bytes), decode_success=True, codec_name=name,
            pre_correction_metric=0.0, verified_frames=len(frames),
            frame_offsets=tuple(position_in_stream(offset, first) if inner else offset for offset in starts),
            diagnostics=[Diagnostic(Severity.INFO, "CCSDS_FRAMES_DECODED",
                                    "Reed-Solomon codewords of the satellite standard were found and corrected.", evidence)] + [Diagnostic(
                Severity.WARNING, "CCSDS_SCRAMBLER_OPEN",
                "The code fits equally well with and without the scrambler, and no frame checksum decides it. "
                "Choose the scrambler setting if you know it.", f"shown_with={layout.scrambler}")] * scrambler_open)
        return result, result, DeinterleavingResult(output, np.zeros(0, np.float32), _NO_INTERLEAVER, 0.0)
    result = FECDecodeResult(
        decoded_bits=raw, corrected_bit_count=0, corrected_bit_fraction=0.0, decode_success=False, codec_name=name,
        pre_correction_metric=0.0,
        diagnostics=[Diagnostic(Severity.WARNING, "CCSDS_NO_FRAMES",
                                "No correctable CCSDS frame was found. The bits are shown as received.", profile)])
    return result, result, DeinterleavingResult(raw, np.asarray(demod.soft_llrs), _NO_INTERLEAVER, 0.0)
