import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
import numpy as np
from typing import Any, Dict, List, Optional
from .models import HeaderMatch, CRCMatch, FrameStructure, HypothesisStatus, SyncWordPattern
from .crc_search import crc_algorithm, verify_crc_at_boundary
from .correlation import BUILTIN_SYNC_WORDS, marker_pattern
from .scrambling import scrambling_bits

# Readings of the same bits that may be tried: up to 8 rotations, with and without an
# interleaver. Each is another chance for a checksum to fit by accident.
READINGS = 16
ACCEPTED_CHANCE = 1e-4


def chance_of_accident(markers: int, valid: int, checksum_bits: int, readings: int = READINGS) -> float:
    """Upper bound on the chance that `valid` checksums fit behind `markers` random matches."""
    expected = readings * markers * 2.0 ** -checksum_bits
    return min(1.0, math.exp(valid * math.log(expected) - math.lgamma(valid + 1))) if markers and valid else 1.0


def _unknown_frame() -> FrameStructure:
    return FrameStructure(
        header_match=HeaderMatch(pattern=None, bit_offset=0, hamming_distance=0, match_confidence=0.0, periodicity_consistent=False),
        header_length_bits=0,
        payload_start_bit=0,
        payload_length_bits=None,
        crc_candidate=None,
        status=HypothesisStatus.UNKNOWN,
    )


def _profile_payload_bits(profile: Dict[str, Any]) -> int:
    if "payload_bits" in profile:
        value = int(profile["payload_bits"])
    elif "payload_bytes" in profile:
        value = int(profile["payload_bytes"]) * 8
    else:
        raise ValueError("frame profile requires payload_bits or payload_bytes")
    if value <= 0:
        raise ValueError("frame profile payload length must be positive")
    return value


def read_frame_profiles(path: str | Path) -> List[Dict[str, Any]]:
    """A JSON list of frame profiles, checked as far as possible before any analysis starts."""
    profiles = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(profiles, list) or not profiles or not all(isinstance(item, dict) for item in profiles):
        raise ValueError("the file must contain a JSON list of profile objects")
    names = {pattern.name for pattern in BUILTIN_SYNC_WORDS}
    for number, profile in enumerate(profiles, 1):
        try:
            _profile_payload_bits(profile)
            if marker_pattern(profile) is None and profile.get("header_name") not in names:
                raise ValueError(f"unknown marker {profile.get('header_name')!r}; give your own marker as header_hex")
            crc_algorithm(str(profile.get("crc_name", "")))
            if profile.get("scrambler"):
                scrambling_bits(str(profile["scrambler"]), 8, int(profile.get("scrambler_skip_bits", 0)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"profile {number}: {exc}") from exc
    return profiles


def _next_same_header(match: HeaderMatch, matches: List[HeaderMatch]) -> Optional[int]:
    offsets = [
        candidate.bit_offset for candidate in matches
        if candidate.pattern.name == match.pattern.name and candidate.bit_offset > match.bit_offset
        # Payload bits resemble a short marker by chance. Only a match at least as good
        # as this one counts as the start of another frame.
        and candidate.hamming_distance <= match.hamming_distance
    ]
    return min(offsets) if offsets else None


def _profile_structures(
    bits: np.ndarray, matches: List[HeaderMatch], profiles: List[Dict[str, Any]], allow_confirmation: bool,
    readings: int = READINGS,
) -> List[FrameStructure]:
    """Apply only predeclared frame profiles; never infer a CRC span by sweep."""
    structures: List[FrameStructure] = []
    for profile in profiles:
        header_name = str(profile.get("header_name", ""))
        if not header_name:
            raise ValueError("frame profile requires header_name")
        payload_bits = _profile_payload_bits(profile)
        algorithm = crc_algorithm(str(profile.get("crc_name", "")))
        required = max(2, int(profile.get("minimum_valid_frames", 2)))
        sequence = scrambling_bits(
            profile["scrambler"], payload_bits + algorithm.width, int(profile.get("scrambler_skip_bits", 0)),
        ) if profile.get("scrambler") else None
        profile_matches = [item for item in matches if item.pattern.name == header_name]
        valid: List[tuple[HeaderMatch, CRCMatch, np.ndarray]] = []
        for match in profile_matches:
            payload_start = match.bit_offset + len(match.pattern.bit_pattern)
            word = bits[payload_start:payload_start + payload_bits + algorithm.width]
            if sequence is not None and len(word) == len(sequence):
                word = word ^ sequence
            crc = verify_crc_at_boundary(word, 0, payload_bits, algorithm)
            if crc is None:
                continue
            crc = replace(crc, bit_range_checked=(payload_start, payload_start + len(word)))
            next_header = _next_same_header(match, profile_matches)
            # A CRC span that consumes another same-pattern marker is not a
            # protocol boundary.  This rejects broad-sweep coincidences.
            if profile.get("strict_next_header_boundary", True) and next_header is not None and crc.bit_range_checked[1] > next_header:
                continue
            valid.append((match, crc, word))

        word_hashes = {hashlib.sha256(np.packbits(word).tobytes()).digest() for _, _, word in valid}
        # In one piece of a longer recording a single frame is only noted. The caller then
        # judges the frames of all pieces together.
        independently_observed = len(valid) >= 1 if profile.get("_piece") else (
            len(valid) >= required and len(word_hashes) >= required
            and chance_of_accident(len(profile_matches), len(word_hashes), algorithm.width, readings) < ACCEPTED_CHANCE)
        for match, crc, word in valid:
            structures.append(FrameStructure(
                header_match=match,
                header_length_bits=len(match.pattern.bit_pattern),
                payload_start_bit=match.bit_offset + len(match.pattern.bit_pattern),
                payload_length_bits=payload_bits,
                crc_candidate=crc,
                status=(HypothesisStatus.CONFIRMED if allow_confirmation and independently_observed
                        else HypothesisStatus.HYPOTHESIS_UNVERIFIED),
                payload=word[:payload_bits],
            ))
    return structures


def confirmed_profile_frames(
    bits: np.ndarray, matches: List[HeaderMatch], profiles: List[Dict[str, Any]], readings: int = READINGS
) -> List[FrameStructure]:
    """Frames whose declared profile holds in enough independent places."""
    return [frame for frame in _profile_structures(bits, _profile_matches(matches, profiles), profiles, True, readings)
            if frame.status is HypothesisStatus.CONFIRMED]


def coded_frames(count: int, frame_bits: int, marker: SyncWordPattern, status: HypothesisStatus) -> List[FrameStructure]:
    """Frames that an error-correcting code has already found, one after another in the bits."""
    width = len(marker.bit_pattern)
    return [FrameStructure(
        header_match=HeaderMatch(marker, index * frame_bits, 0, 1.0, count > 1),
        header_length_bits=width, payload_start_bit=index * frame_bits + width, payload_length_bits=frame_bits - width,
        crc_candidate=None, status=status) for index in range(count)]


def _profile_matches(matches: List[HeaderMatch], profiles: List[Dict[str, Any]], limit: int = 200) -> List[HeaderMatch]:
    """Markers that a profile names, so that unrelated short markers cannot crowd them out."""
    names = {str(profile.get("header_name", "")) for profile in profiles}
    named = [match for match in matches if match.pattern.name in names]
    return sorted(named, key=lambda match: match.match_confidence, reverse=True)[:limit]


def assemble_frames(
    bits: np.ndarray,
    header_matches: List[HeaderMatch],
    max_header_matches: int = 10,
    *,
    frame_profiles: Optional[List[Dict[str, Any]]] = None,
    allow_confirmation: bool = False,
) -> List[FrameStructure]:
    """
    Combines headers with either configured frame verification or exploratory
    header-only hypotheses.  CRC discovery is intentionally separate: broad
    polynomial/length sweeps cannot confirm a payload in production.
    """
    if not header_matches:
        return [_unknown_frame()]
        
    structures = []
    profile_matches = _profile_matches(header_matches, frame_profiles or [])

    # Cap to prevent pathological hang on noisy bitstreams with short false-positive sync words
    header_matches = sorted(header_matches, key=lambda m: m.match_confidence, reverse=True)
    if len(header_matches) > max_header_matches:
        header_matches = header_matches[:max_header_matches]
    
    if frame_profiles:
        structures.extend(_profile_structures(bits, profile_matches, frame_profiles, allow_confirmation))

    # Always retain header-only observations. They are useful exploration
    # output but do not elevate a frame to confirmed payload data.
    for match in header_matches:
        structures.append(FrameStructure(
            header_match=match,
            header_length_bits=len(match.pattern.bit_pattern),
            payload_start_bit=match.bit_offset + len(match.pattern.bit_pattern),
            payload_length_bits=None,
            crc_candidate=None,
            status=HypothesisStatus.HYPOTHESIS_UNVERIFIED,
        ))
            
    # Rank and evaluate ambiguity
    def score_frame(fs: FrameStructure) -> float:
        score = fs.header_match.match_confidence
        if fs.header_match.periodicity_consistent:
            score += 0.3
        if fs.crc_candidate and fs.crc_candidate.verified:
            score += 0.4
        if fs.status is HypothesisStatus.CONFIRMED:
            score += 0.5
        return score
        
    structures.sort(key=score_frame, reverse=True)
    
    if len(structures) > 1:
        top_score = score_frame(structures[0])
        runner_up_score = score_frame(structures[1])
        if (structures[0].status is not HypothesisStatus.CONFIRMED
                and top_score - runner_up_score < 0.15):
            # Ambiguous
            for i in range(len(structures)):
                if top_score - score_frame(structures[i]) < 0.15:
                    structures[i] = FrameStructure(
                        header_match=structures[i].header_match,
                        header_length_bits=structures[i].header_length_bits,
                        payload_start_bit=structures[i].payload_start_bit,
                        payload_length_bits=structures[i].payload_length_bits,
                        crc_candidate=structures[i].crc_candidate,
                        status=HypothesisStatus.AMBIGUOUS
                    )
                    
    return structures or [_unknown_frame()]
