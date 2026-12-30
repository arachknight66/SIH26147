"""Analyze a whole recording: find where the signal is, decode every piece, and judge the frames together.

A single window answers "what is this signal?". A recording holds many windows, which share
one transmitter, so they also share one signal type and rate. Each piece votes on those,
and then every piece is decoded with the outcome. A frame found once is a hint; frames that
keep appearing through the recording, with valid checksums, are proof.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from .correlation import marker_pattern
from .crc_search import crc_algorithm
from .framing import ACCEPTED_CHANCE, chance_of_accident
from .mapping import ALL_READINGS
from .models import HypothesisStatus, MetadataStatus, MetadataValue, SignalRecording, SourceFormat
from .pipeline import run_full_pipeline
from .sources import RecordingSource
from .workflow import WorkflowStatus

BLOCK = 64  # samples per power value
WINDOW = 262_144
SHORTEST = 256
# Pieces that vote on the signal type before anything is decoded.
VOTERS = 24
VOTE_SAMPLES = 65_536
REPORT_VERSION = 1


@dataclass(frozen=True)
class Piece:
    """What was found between two samples of the recording."""

    start: int
    end: int
    label: Optional[str] = None
    symbol_rate_hz: Optional[float] = None
    locked: bool = False
    marker_matches: int = 0
    # Each frame: first sample, profile name, payload as hex, checksum width (0: proven by its code)
    frames: List[Dict[str, Any]] = field(default_factory=list)
    diagnostics: List[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass(frozen=True)
class WholeFileResult:
    execution_status: WorkflowStatus
    report: Dict[str, Any]


def _cancelled(cancellation: Any) -> bool:
    return cancellation is not None and cancellation.is_cancelled


def _powers(values: np.ndarray) -> np.ndarray:
    square = values.real.astype(np.float64) ** 2 + values.imag.astype(np.float64) ** 2
    edges = np.arange(0, square.size, BLOCK)
    return np.add.reduceat(square, edges) / np.diff(np.append(edges, square.size))


def activity_of(samples: np.ndarray) -> np.ndarray:
    """Blocks of samples in memory that hold a signal."""
    return find_activity(_powers(np.asarray(samples)))


def _block_power(source: RecordingSource, start: int, end: int, cancellation: Any) -> np.ndarray:
    """Mean power of each block. Reads one bounded chunk at a time."""
    powers = []
    for chunk in source.iter_chunks(start=start, count=end - start, chunk_samples=WINDOW):
        if _cancelled(cancellation):
            break
        powers.append(_powers(np.asarray(chunk)))
    return np.concatenate(powers) if powers else np.zeros(0)


def find_activity(power: np.ndarray) -> np.ndarray:
    """Blocks that hold a signal. All of them, unless the power clearly has two levels."""
    if power.size < 8:
        return np.ones(power.size, dtype=bool)
    smooth = np.convolve(np.pad(power, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    level = 10 * np.log10(np.maximum(smooth, max(float(smooth.max()) * 1e-12, 1e-300)))
    counts, edges = np.histogram(level, bins=max(8, int(np.ptp(level) / 0.25) + 1))
    centers = (edges[1:] + edges[:-1]) / 2
    # Otsu's split: the threshold that leaves the least spread inside the two groups.
    below = np.cumsum(counts)[:-1]
    above = counts.sum() - below
    total = np.cumsum(counts * centers)
    low = total[:-1] / np.maximum(below, 1)
    high = (total[-1] - total[:-1]) / np.maximum(above, 1)
    split = int(np.argmax(below * above * (high - low) ** 2.0))
    threshold = edges[split + 1]
    active = level > threshold
    if not active.any() or active.all():
        return np.ones(power.size, dtype=bool)
    spread = max(float(np.std(level[active])), float(np.std(level[~active])))
    if high[split] - low[split] < max(3.0, 2.5 * spread):
        return np.ones(power.size, dtype=bool)
    return active


def find_pieces(active: np.ndarray, start: int, end: int, window: int, overlap: int) -> List[Tuple[int, int]]:
    """Runs of activity as sample ranges. Long runs become overlapping windows."""
    steps = np.flatnonzero(np.diff(np.concatenate([[0], active.astype(np.int8), [0]])))
    pieces = []
    for first, last in zip(steps[::2], steps[1::2]):
        a, b = start + int(first) * BLOCK, min(end, start + int(last) * BLOCK)
        if b - a < SHORTEST:
            continue
        a, b = max(start, a - BLOCK), min(end, b + BLOCK)
        while b - a > window:
            pieces.append((a, a + window))
            a += window - overlap
        pieces.append((a, b))
    return pieces


def recording_between(source: RecordingSource, start: int, end: int) -> SignalRecording:
    """The samples between two positions as an ordinary recording."""
    info = source.description
    samples = np.concatenate([np.asarray(c, dtype=np.complex64) for c in source.iter_chunks(start=start, count=end - start)])

    def known(value: Any, origin: str) -> MetadataValue:
        return MetadataValue(value, origin, MetadataStatus.KNOWN if value is not None else MetadataStatus.MISSING)

    return SignalRecording(
        samples=samples, source_format=SourceFormat[info.source_format], original_dtype=info.scalar_format,
        semantic_type=info.semantic_type, sample_rate_hz=known(info.sample_rate_hz, info.sample_rate_source),
        center_frequency_hz=known(info.center_frequency_hz, info.center_frequency_source),
        provenance={"source_path": str(info.path), "samples": [start, end]}, diagnostics=[])


def _frames(result: Any, start: int, profiles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    demod = result.demod_result
    if demod is None:
        return []
    offsets, width = np.asarray(demod.sample_offsets), max(1, demod.bits_per_symbol)

    def at(bit: int) -> Optional[int]:
        return start + int(offsets[min(bit // width, offsets.size - 1)]) if offsets.size else None

    names = {str(p.get("header_name", "")): crc_algorithm(str(p.get("crc_name", ""))).width for p in profiles}
    found = []
    for frame in result.frames:
        if frame.status is not HypothesisStatus.CONFIRMED or frame.payload is None:
            continue
        name = frame.header_match.pattern.name
        plain = result.fec_result is None or result.fec_result.codec_name == "Uncoded"
        found.append({"sample": at(frame.header_match.bit_offset) if plain else None, "profile": name,
                      "payload_hex": np.packbits(frame.payload).tobytes().hex(), "checksum_bits": names.get(name, 0)})
    coded = result.fec_result
    if not found and coded is not None and coded.verified_frames and demod.mapping_verified:
        marker = 32
        for row, bit in zip(coded.decoded_bits.reshape(coded.verified_frames, -1), coded.frame_offsets):
            found.append({"sample": at(bit), "profile": coded.codec_name,
                          "payload_hex": np.packbits(row[marker:]).tobytes().hex(), "checksum_bits": 0})
    return found


def _analyze_piece(source: RecordingSource, bounds: Tuple[int, int], config: Dict[str, Any]) -> Piece:
    start, end = bounds
    try:
        result = run_full_pipeline(recording_between(source, start, end), config)
    except Exception as exc:  # One damaged piece must not end a long job.
        return Piece(start, end, error=f"{type(exc).__name__}: {exc}")
    top = result.top_hypothesis
    if result.demod_result is not None and result.demod_result.mapping_verified:
        label = result.demod_result.source_hypothesis_label
    else:
        label = top.label if top else None
    frames = _frames(result, start, config.get("frame_profiles") or [])
    codes = [d.code for d in result.diagnostics] + [d.code for d in (result.fec_result.diagnostics if result.fec_result else [])]
    return Piece(
        start, end, label=label, symbol_rate_hz=top.candidate_parameters.symbol_rate if top else None,
        locked=bool(frames) or (result.demod_result is not None and result.demod_result.sync_result.symbol_clock_locked),
        marker_matches=result.marker_matches,
        frames=frames, diagnostics=codes)


def _vote(pieces: List[Piece]) -> List[Dict[str, Any]]:
    """Signal types and rates that pieces agree on, strongest first. A lock counts far more than a guess."""
    groups: List[Dict[str, Any]] = []
    for piece in pieces:
        if piece.label is None or not piece.symbol_rate_hz:
            continue
        weight = math.sqrt(piece.end - piece.start) * (1.0 if piece.locked else 0.1)
        # One receiver serves each of these groups, so its members do not compete.
        base = {"DBPSK": "BPSK", "DQPSK": "QPSK", "MSK": "GMSK", "GFSK": "GMSK"}.get(piece.label, piece.label)
        for group in groups:
            if group["label"] == base and abs(piece.symbol_rate_hz / group["rates"][0] - 1) < 0.02:
                break
        else:
            group = {"label": base, "rates": [], "weights": [], "pieces": 0, "locked": 0}
            groups.append(group)
        group["rates"].append(piece.symbol_rate_hz)
        group["weights"].append(weight)
        group["pieces"] += 1
        group["locked"] += piece.locked
    total = sum(sum(group["weights"]) for group in groups)
    return sorted(({
        "label": group["label"], "symbol_rate_hz": float(np.median(group["rates"])), "pieces": group["pieces"],
        "locked": group["locked"], "share": sum(group["weights"]) / total} for group in groups), key=lambda g: -g["share"])


def _merge_frames(pieces: List[Piece], tolerance: float) -> List[Dict[str, Any]]:
    """All frames in order. Overlapping windows see the same frame twice, at the same place."""
    merged: List[Dict[str, Any]] = []
    recent: Dict[Tuple[str, str], int] = {}
    for piece in pieces:
        for frame in piece.frames:
            key = (frame["profile"], frame["payload_hex"])
            before = recent.get(key)
            if before is not None and frame["sample"] is not None and abs(frame["sample"] - before) <= tolerance:
                continue
            if frame["sample"] is not None:
                recent[key] = frame["sample"]
            merged.append(dict(frame))
    return sorted(merged, key=lambda frame: (frame["sample"] is None, frame["sample"] or 0))


def _judge(frames: List[Dict[str, Any]], pieces: List[Piece], profiles: List[Dict[str, Any]]) -> None:
    """Mark each frame confirmed or not, from all frames of its profile in the recording."""
    needed = {str(p.get("header_name", "")): max(2, int(p.get("minimum_valid_frames", 2))) for p in profiles}
    groups = defaultdict(list)
    for frame in frames:
        groups[frame["profile"]].append(frame)
    markers = sum(piece.marker_matches for piece in pieces)
    for name, group in groups.items():
        width = group[0]["checksum_bits"]
        distinct = len({frame["payload_hex"] for frame in group})
        confirmed = width == 0 or (
            distinct >= needed.get(name, 2)
            and chance_of_accident(max(markers, 1), distinct, width, ALL_READINGS) < ACCEPTED_CHANCE)
        for frame in group:
            frame["status"] = "CONFIRMED" if confirmed else "HYPOTHESIS_UNVERIFIED"


def _frame_span(config: Dict[str, Any], samples_per_symbol: float, bits_per_symbol: int) -> int:
    """Samples of the longest declared frame, so that windows overlap by at least one frame."""
    bits = 0
    for profile in config.get("frame_profiles") or []:
        payload = int(profile.get("payload_bits") or int(profile.get("payload_bytes", 0)) * 8)
        marker = marker_pattern(profile)
        bits = max(bits, payload + (len(marker.bit_pattern) if marker else 64) + 64)
    code = str(config.get("fec_profile", "")).upper()
    if code.startswith("CCSDS_"):
        depth = int((config.get("ccsds") or {}).get("depth") or 8)
        bits = max(bits, (255 * depth + 8) * 8 * (2 if "K7" in code else 1))
    return int(1.05 * bits / bits_per_symbol * samples_per_symbol)


def _fingerprint(source: RecordingSource, config: Dict[str, Any], start: int, end: int) -> str:
    stat = os.stat(source.description.path)
    text = json.dumps([str(Path(source.description.path).resolve()), stat.st_size, stat.st_mtime_ns, start, end,
                       REPORT_VERSION, source.description.sample_rate_hz, source.description.semantic_type, config],
                      sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


class _Journal:
    """Finished pieces, one JSON line each, so that a stopped job can go on where it was."""

    def __init__(self, path: Optional[Path], fingerprint: str) -> None:
        self.path, self.done = path, {}
        if path is None:
            return
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        if lines:
            try:
                matches = json.loads(lines[0]).get("fingerprint") == fingerprint
            except (json.JSONDecodeError, AttributeError):
                matches = False
            if not matches:
                raise ValueError(f"{path} belongs to another recording or other settings; choose a new file")
            for line in lines[1:]:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    break  # the job stopped while writing this line
                self.done[entry["key"]] = Piece(**entry["piece"])
        with path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"fingerprint": fingerprint}) + "\n")
            for key, piece in self.done.items():
                handle.write(json.dumps({"key": key, "piece": asdict(piece)}) + "\n")

    def add(self, key: str, piece: Piece) -> None:
        self.done[key] = piece
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "piece": asdict(piece)}) + "\n")


def analyze_whole_file(
    source: RecordingSource, config: Optional[Dict[str, Any]] = None, *, start: int = 0, end: Optional[int] = None,
    window: int = WINDOW, workers: Optional[int] = None, resume: Optional[Path] = None,
    cancellation: Any = None, progress: Any = None,
) -> WholeFileResult:
    """Decode every active part of the recording between two samples and report exactly what was covered."""
    from .release import application_version

    size = source.description.sample_count
    end = size if end is None else min(end, size)
    if not 0 <= start < end:
        raise ValueError("the selected range holds no samples")
    if window > WINDOW or window < 4096:
        raise ValueError(f"window must be between 4096 and {WINDOW} samples")
    config = dict(config or {})
    workers = workers or min(4, os.cpu_count() or 1)
    journal = _Journal(Path(resume) if resume else None, _fingerprint(source, {**config, "window": window}, start, end))
    # Pieces hold too few frames to be sure of one. The verdict comes after all of them.
    per_piece = {**config, "frame_profiles": [{**p, "_piece": True} for p in config.get("frame_profiles") or []]}

    active = find_activity(_block_power(source, start, end, cancellation))
    total = [1]

    def run(name: str, bounds: List[Tuple[int, int]], settings: Dict[str, Any]) -> Iterator[Piece]:
        """Results in the order of the recording, a few pieces in memory at a time."""
        def one(item: Tuple[int, int]) -> Optional[Piece]:
            key = f"{name}:{item[0]}:{item[1]}"
            if key in journal.done:
                return journal.done[key]
            return None if _cancelled(cancellation) else _analyze_piece(source, item, settings)

        pool = ThreadPoolExecutor(workers, thread_name_prefix="sih-piece")
        try:
            for first in range(0, len(bounds), 2 * workers):
                batch = bounds[first:first + 2 * workers]
                for item, future in zip(batch, [pool.submit(one, item) for item in batch]):
                    while not wait([future], timeout=0.1).done:
                        if _cancelled(cancellation):
                            return
                    piece = future.result()
                    if piece is None:
                        return
                    key = f"{name}:{item[0]}:{item[1]}"
                    if key not in journal.done:
                        journal.add(key, piece)
                    total[0] += 1
                    if progress is not None:
                        progress.update(min(total[0], planned), planned)
                    yield piece
        finally:
            # After a cancellation, pieces still being computed finish unseen instead of holding up the caller.
            pool.shutdown(wait=False, cancel_futures=True)

    bounds = find_pieces(active, start, end, window, 0)
    planned = 1 + min(VOTERS, len(bounds)) + len(bounds)
    if progress is not None:
        progress.update(1, planned)
    # The longest pieces say most about the type, but take them from the whole recording.
    ranked = sorted(range(len(bounds)), key=lambda i: (-(bounds[i][1] - bounds[i][0]) // 1024, i))[:4 * VOTERS]
    chosen = sorted(ranked[i] for i in np.unique(np.linspace(0, len(ranked) - 1, min(VOTERS, len(ranked))).astype(int))) if ranked else []
    votes = _vote(list(run("vote", [_middle(bounds[i], VOTE_SAMPLES) for i in chosen], {**config, "frame_profiles": []})))
    # Only a type that locked somewhere is worth forcing on the other pieces.
    signal = next((vote for vote in votes if vote["locked"]), None)

    tolerance, pieces = 0.0, []
    if signal is not None:
        rate = source.description.sample_rate_hz or 1.0
        sps = rate / signal["symbol_rate_hz"]
        bits = {"BPSK": 1, "2-FSK": 1, "MSK": 1, "GMSK": 1, "GFSK": 1, "8PSK": 3, "8-FSK": 3, "16-QAM": 4, "64-QAM": 6, "256-QAM": 8}
        overlap = min(window // 2, max(1024, _frame_span(config, sps, bits.get(signal["label"], 2))))
        bounds = find_pieces(active, start, end, window, overlap)
        planned = 1 + len(chosen) + len(bounds)
        tolerance = 4 * sps
        provable = bool(config.get("frame_profiles")) or str(config.get("fec_profile", "")).upper().startswith("CCSDS_")
        settings = {**per_piece, "frames_decide": provable, "analysis_sample_limit": VOTE_SAMPLES,
                    "known_signal": {"label": signal["label"], "samples_per_symbol": sps}}
        pieces = list(run("decode", bounds, settings))
    else:
        planned = 1 + len(chosen)

    frames = _merge_frames(pieces, tolerance)
    _judge(frames, pieces, config.get("frame_profiles") or [])
    covered = _covered([(p.start, p.end) for p in pieces if p.error is None])
    quiet = end - start - _covered(bounds)
    stopped = _cancelled(cancellation)
    if progress is not None and not stopped:
        progress.update(planned, planned)
    return WholeFileResult(WorkflowStatus.CANCELLED if stopped else WorkflowStatus.COMPLETED, {
        "report_version": REPORT_VERSION,
        "application_version": application_version(),
        "settings": {key: value for key, value in config.items()},
        "file": str(source.description.path),
        "sample_rate_hz": source.description.sample_rate_hz,
        "coverage": {
            "samples_in_file": size, "selected": [start, end], "without_signal": quiet,
            "decoded": covered, "decoded_share": covered / (end - start), "pieces": len(bounds),
            "pieces_finished": len(pieces), "pieces_locked": sum(p.locked for p in pieces),
            "pieces_failed": sum(p.error is not None for p in pieces),
            "complete": not stopped and (signal is None or len(pieces) == len(bounds)) and all(p.error is None for p in pieces),
        },
        "signal": signal, "other_votes": [vote for vote in votes if vote is not signal],
        "confirmed_frames": sum(frame["status"] == "CONFIRMED" for frame in frames),
        "frames": frames, "pieces": [asdict(replace(piece, frames=[])) for piece in pieces],
    })


def _middle(bounds: Tuple[int, int], length: int) -> Tuple[int, int]:
    start, end = bounds
    spare = max(0, end - start - length) // 2
    return start + spare, min(end, start + spare + length)


def _covered(ranges: List[Tuple[int, int]]) -> int:
    total, reached = 0, -1
    for a, b in sorted(ranges):
        total += max(0, b - max(a, reached))
        reached = max(reached, b)
    return total


def describe(report: Dict[str, Any]) -> str:
    """The report in plain words, for the terminal and the app."""
    cover, signal = report["coverage"], report["signal"]
    first, last = cover["selected"]
    lines = []
    if signal is None:
        lines.append("No signal type locked anywhere in the recording, so nothing was decoded.")
    else:
        lines.append(f"Signal: {signal['label']} at {signal['symbol_rate_hz']:.6g} symbols per second "
                     f"(locked in {signal['locked']} of {signal['pieces']} test pieces)")
    lines.append(f"Covered: samples {first:,} to {last:,} of {cover['samples_in_file']:,}; "
                 f"{cover['decoded']:,} decoded in {cover['pieces_finished']} pieces, {cover['without_signal']:,} without a signal")
    if not cover["complete"]:
        lines.append(f"Not complete: {cover['pieces'] - cover['pieces_finished']} pieces were not reached, {cover['pieces_failed']} failed")
    unproven = len(report["frames"]) - report["confirmed_frames"]
    lines.append(f"Frames: {report['confirmed_frames']} confirmed" + (f", {unproven} not proven" if unproven else ""))
    for frame in report["frames"][:20]:
        sample = "at an unknown place" if frame["sample"] is None else f"at sample {frame['sample']:,}"
        lines.append(f"  {frame['profile']} {sample}: {frame['payload_hex'][:64]}{'...' if len(frame['payload_hex']) > 64 else ''}")
    if len(report["frames"]) > 20:
        lines.append(f"  and {len(report['frames']) - 20} more in the report")
    return "\n".join(lines)
