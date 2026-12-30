"""Settle how a locked signal maps to bits, with evidence from its frames.

A constellation looks the same after some rotations, so the carrier alone can never
say which rotation was sent. It also cannot tell a phase-modulated signal from one
that carries its bits in the phase changes, and a lock on a neighboring carrier line
turns every symbol a little further than the last. The message can tell all of these
apart: only the right reading turns a known marker and its checksum into sense.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Tuple

import numpy as np

from .ccsds import PROFILES as CCSDS_PROFILES
from .correlation import correlate_sync_words
from .framing import confirmed_profile_frames
from .models import DemodulationResult, Diagnostic, Severity
from .native import require_native

# A marker shorter than this turns up by chance in any long stretch of bits.
MINIMUM_MARKER_BITS = 24
SINGLE_CLOCK_TYPES = {"BPSK", "QPSK", "8PSK", "16-QAM", "64-QAM", "256-QAM"}
TONE_TYPES = {"2-FSK", "4-FSK", "8-FSK", "MSK", "GMSK", "GFSK"}
DIFFERENTIAL = {"BPSK": "DBPSK", "QPSK": "DQPSK"}
# Codes quick enough to decode in every reading of every neighboring carrier line.
ALIAS_PROFILES = {"UNCODED"} | {name for name, (_, inner) in CCSDS_PROFILES.items() if not inner}
# All readings of one signal, used to judge what chance could produce: up to 8 carrier
# lines times 8 rotations, their differential forms, and a second pass with an interleaver.
ALL_READINGS = 160

Decoder = Callable[[DemodulationResult, Dict[str, Any]], tuple]


class Reading(NamedTuple):
    description: str
    demod: DemodulationResult


def rotate_mapping(demod: DemodulationResult, angle: float, step: float = 0.0) -> DemodulationResult:
    """The same symbols, turned by `angle` and by `step` more with every symbol."""
    points, labels = require_native().constellation_map(demod.source_hypothesis_label)
    points, labels = np.asarray(points), np.asarray(labels, dtype=np.uint8)
    symbols = np.asarray(demod.symbol_decisions)
    symbols = symbols * np.exp(1j * (angle + step * np.arange(symbols.size)))
    noise = max((demod.sync_result.evm_percent / 100.0) ** 2, 1e-8)
    bits = np.empty((symbols.size, labels.shape[1]), dtype=np.uint8)
    llrs = np.empty(bits.shape, dtype=np.float32)
    for start in range(0, symbols.size, 8192):
        part = slice(start, start + 8192)
        distance = np.abs(symbols[part, None] - points[None, :]) ** 2
        bits[part] = labels[np.argmin(distance, axis=1)]
        for bit in range(labels.shape[1]):
            one = labels[:, bit] == 1
            llrs[part, bit] = (distance[:, ~one].min(axis=1) - distance[:, one].min(axis=1)) / noise
    return dataclasses.replace(
        demod, hard_bits=bits.ravel(), soft_llrs=llrs.ravel(), symbol_decisions=symbols.astype(np.complex64))


def read_differentially(demod: DemodulationResult, turns: int = 0) -> DemodulationResult:
    """Bits from the change between neighboring symbols, less `turns` steps per symbol."""
    order = 2 if demod.source_hypothesis_label == "BPSK" else 4
    offset = 0.0 if order == 2 else np.pi / 4
    symbols = np.asarray(demod.symbol_decisions)
    # Decide each symbol first. A noisy product of two symbols would lose sensitivity.
    state = np.round((np.angle(symbols) - offset) * order / (2 * np.pi)).astype(int)
    change = (np.diff(state) - turns) % order
    distance = np.abs(symbols) if order == 2 else np.sqrt(2) * np.minimum(np.abs(symbols.real), np.abs(symbols.imag))
    strength = np.minimum(distance[1:], distance[:-1]) / max((demod.sync_result.evm_percent / 100.0) ** 2, 1e-8)
    gray = change ^ (change >> 1)
    bits = (gray[:, None] >> np.arange(order // 2)[::-1] & 1).astype(np.uint8)
    llrs = (2.0 * bits - 1.0) * strength[:, None]
    return dataclasses.replace(
        demod, hard_bits=bits.ravel(), soft_llrs=llrs.astype(np.float32).ravel(),
        source_hypothesis_label=DIFFERENTIAL[demod.source_hypothesis_label],
        symbol_decisions=symbols[1:], sample_offsets=demod.sample_offsets[1:])


def _flip_rails(demod: DemodulationResult, first: int, second: int) -> DemodulationResult:
    """OQPSK bits alternate between two rails in time, and each rail has an open sign.

    A quarter turn swaps the rails and moves the stream by one bit. The bit order in time
    stays the same, so the two signs are all that is left to choose.
    """
    flip = np.tile(np.array([first, second], np.uint8), len(demod.hard_bits) // 2)
    return dataclasses.replace(
        demod, hard_bits=np.asarray(demod.hard_bits) ^ flip,
        soft_llrs=np.asarray(demod.soft_llrs) * (1.0 - 2.0 * flip.astype(np.float32)))


def _tone_readings(demod: DemodulationResult) -> List[Reading]:
    """Which tone means which bits is a convention, and conventions differ."""
    bits, llrs = np.asarray(demod.hard_bits), np.asarray(demod.soft_llrs)
    width = demod.bits_per_symbol

    def reading(name: str, chosen: np.ndarray, strength: np.ndarray) -> Reading:
        chosen = chosen.astype(np.uint8)
        return Reading(name, dataclasses.replace(
            demod, hard_bits=chosen, soft_llrs=((2.0 * chosen - 1.0) * strength).astype(np.float32)))

    strength = np.abs(llrs)
    if width > 1:
        found = []
        for swap in (False, True) if width == 2 else (False,):
            rows, sure = bits.reshape(-1, width), strength.reshape(-1, width)
            if swap:
                rows, sure = rows[:, ::-1], sure[:, ::-1]
            for mask in range(2**width):
                flip = (mask >> np.arange(width)[::-1]) & 1
                found.append(reading(f"tone_mask={mask:0{width}b}; swapped={swap}", (rows ^ flip).ravel(), sure.ravel()))
        return found
    change = np.concatenate([[0], bits[1:] ^ bits[:-1]])
    weaker = np.concatenate([[0.0], np.minimum(strength[1:], strength[:-1])])
    found = [reading("high_tone=1", bits, strength), reading("high_tone=0", bits ^ 1, strength),
             reading("tone_change=1", change, weaker), reading("tone_change=0", change ^ 1, weaker)]
    # MSK built from two staggered rails carries its bits in the running sum of the steps.
    for step in (0, 1):
        total = np.cumsum(bits ^ step) % 2
        found += [reading(f"running_sum_of={'high' if step == 0 else 'low'}; start={start}", total ^ start, strength) for start in (0, 1)]
    # The precoder of CCSDS 401.0-B for GMSK also turns the step around at every second symbol.
    for phase in (0, 1):
        total = np.cumsum(bits ^ ((np.arange(bits.size) + phase) & 1)) % 2
        found += [reading(f"precoded; phase={phase}; start={start}", total ^ start, strength) for start in (0, 1)]
    return found


def _rotations(demod: DemodulationResult) -> List[Reading]:
    if demod.source_hypothesis_label in TONE_TYPES:
        return _tone_readings(demod)
    if demod.source_hypothesis_label == "OQPSK":
        return [Reading(f"rail_signs={'-' if a else '+'}{'-' if b else '+'}", _flip_rails(demod, a, b) if a or b else demod)
                for a in (0, 1) for b in (0, 1)]
    return [Reading(f"rotation_degrees={np.degrees(angle):.0f}", rotate_mapping(demod, angle) if angle else demod)
            for angle in demod.sync_result.unresolved_phase_rotations]


def _neighboring_carriers(demod: DemodulationResult) -> List[Reading]:
    """Readings for a lock on another line of the symbols' power, 1/order of the rate away."""
    label = demod.source_hypothesis_label
    order = len(demod.sync_result.unresolved_phase_rotations)
    readings = []
    for line in range(1, order):
        step = -2 * np.pi * line / order
        for angle in demod.sync_result.unresolved_phase_rotations:
            readings.append(Reading(f"rotation_degrees={np.degrees(angle):.0f}; carrier_line={line}/{order}",
                                    rotate_mapping(demod, angle, step)))
        if label in DIFFERENTIAL:
            readings.append(Reading(f"differential; carrier_line={line}/{order}", read_differentially(demod, line)))
    return readings


def _attempts(demod: DemodulationResult, config: Dict[str, Any], decode: Decoder) -> Iterator[List[Tuple[Reading, tuple]]]:
    """Groups of readings, the likely and cheap ones first, each with its decoded bits."""
    explicit = bool(config.get("interleaver_profile"))
    plain = config if explicit else {**config, "interleaver_profile": {"family": "NONE"}}
    label = demod.source_hypothesis_label
    rotations = _rotations(demod)
    yield [(reading, decode(reading.demod, plain)) for reading in rotations]
    if label in DIFFERENTIAL:
        reading = Reading("differential", read_differentially(demod))
        yield [(reading, decode(reading.demod, plain))]
    if label in SINGLE_CLOCK_TYPES and str(config.get("fec_profile", "UNCODED")).upper() in ALIAS_PROFILES:
        yield [(reading, decode(reading.demod, plain)) for reading in _neighboring_carriers(demod)]
    if not explicit:
        yield [(reading, decode(reading.demod, config)) for reading in rotations]


def _bits(decoded: tuple) -> Tuple[np.ndarray, np.ndarray]:
    _, final, deinterleaved = decoded
    llrs = deinterleaved.llrs_reordered
    return final.decoded_bits, llrs if len(llrs) == len(final.decoded_bits) else np.zeros(0, dtype=np.float32)


def _regular_markers(decoded: tuple, patterns: List[Any], backend: str) -> int:
    matches = correlate_sync_words(*_bits(decoded), patterns, max_hamming_fraction=0.1, backend=backend)
    return sum(match.periodicity_consistent for match in matches)


def _same_frames(valid: List[tuple]) -> bool:
    """Put the fullest reading first, and say whether the others hold only frames of it.

    A sign on one OQPSK rail and the sign of one convolutional output undo each other, so two
    readings can lead to the same message. Then nothing is left to decide.
    """
    valid.sort(key=lambda item: -item[2])
    messages = [{row.tobytes() for row in decoded[1].decoded_bits.reshape(count, -1)} for _, decoded, count in valid]
    return all(other <= messages[0] for other in messages[1:])


def resolve_mapping(
    demod: DemodulationResult, config: Dict[str, Any], patterns: List[Any], decode: Decoder, backend: str = "cpu",
) -> Tuple[DemodulationResult, tuple | None, List[Diagnostic]]:
    """Return the demodulation in the right reading, its decoded bits, and what was learned.

    Declared frame profiles can verify the mapping: at least two different frames with a
    valid checksum, in one reading only. A long marker that repeats regularly only
    suggests it, so the mapping then stays unverified. No evidence changes nothing.
    """
    known = SINGLE_CLOCK_TYPES | {"OQPSK"} | TONE_TYPES
    if demod.mapping_verified or demod.source_hypothesis_label not in known:
        return demod, None, []
    if demod.source_hypothesis_label not in TONE_TYPES and len(demod.sync_result.unresolved_phase_rotations) < 2:
        return demod, None, []
    profiles = config.get("frame_profiles") or []
    long_patterns = [pattern for pattern in patterns if len(pattern.bit_pattern) >= MINIMUM_MARKER_BITS]
    if not profiles and not long_patterns:
        return demod, None, []
    names = {str(profile.get("header_name", "")) for profile in profiles}
    headers = [pattern for pattern in patterns if pattern.name in names]

    coded = str(config.get("fec_profile", "")).upper() in CCSDS_PROFILES
    suggestion = None
    for attempt in _attempts(demod, config, decode):
        valid = [(reading, decoded, decoded[1].verified_frames) for reading, decoded in attempt if decoded[1].verified_frames]
        if headers or valid:
            for reading, decoded in attempt if headers and not valid else []:
                bits, llrs = _bits(decoded)
                matches = correlate_sync_words(bits, llrs, headers, backend=backend)
                frames = confirmed_profile_frames(bits, matches, profiles, ALL_READINGS)
                if frames:
                    valid.append((reading, decoded, len(frames)))
            if coded and len(valid) > 1 and _same_frames(valid):
                valid = valid[:1]
            if len(valid) == 1:
                (description, candidate), decoded, count = valid[0]
                sync = dataclasses.replace(candidate.sync_result, mapping_status="VERIFIED", unresolved_phase_rotations=[])
                return dataclasses.replace(candidate, sync_result=sync, mapping_verified=True), decoded, [Diagnostic(
                    Severity.INFO, "PHASE_RESOLVED_BY_FRAMES",
                    "Valid frames appear in one reading of the symbols only, which settles the bit mapping.",
                    f"{description}; valid_frames={count}")]
            if valid:
                return demod, None, [Diagnostic(
                    Severity.WARNING, "PHASE_CONFLICTING_FRAMES",
                    "Valid frames appear in more than one reading, so the bit mapping stays open.",
                    " | ".join(item[0].description for item in valid))]
        if long_patterns and suggestion is None:
            counts = [_regular_markers(decoded, long_patterns, backend) for _, decoded in attempt]
            best = int(np.argmax(counts))
            if counts[best] >= 3 and sum(count > 0 for count in counts) == 1:
                suggestion = (*attempt[best], counts[best])
        if suggestion is not None and not headers and not coded:
            break
    if suggestion is None:
        return demod, None, []
    (description, candidate), decoded, count = suggestion
    return candidate, decoded, [Diagnostic(
        Severity.INFO, "PHASE_SUGGESTED_BY_MARKER",
        "A known marker repeats regularly in one reading only. The bits are shown in that reading, still unverified.",
        f"{description}; markers={count}")]
