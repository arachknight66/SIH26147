"""Shared production loading and analysis workflow for GUI, CLI, and Demo Mode."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from .loaders import RawIQConfig, RawIQReader, WavReader, read_sigmf
from .models import Diagnostic, MetadataStatus, MetadataValue, Severity, SignalRecording
from .models import PipelineStageStatus
from .pipeline import run_full_pipeline
from .sources import RecordingSource, open_raw_iq_source, open_sigmf_source, open_wav_source
from .gnuradio import GNUradioPreprocessConfig, gnuradio_runtime, preprocess_direct_raw_iq, preprocess_recording


class WorkflowStatus(Enum):
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class AnalysisRequest:
    """User-visible import and processing choices; no demo truth is carried here."""

    path: Path
    wav_stereo_mode: str = "unresolved"
    raw_iq_config: RawIQConfig | None = None
    gnuradio_preprocess: GNUradioPreprocessConfig | None = None
    use_gnuradio: bool = True
    pipeline_config: dict[str, Any] = field(default_factory=dict)
    origin: str = "file"


@dataclass(frozen=True)
class ProductionAnalysisResult:
    request: AnalysisRequest
    recording: SignalRecording | None
    pipeline_result: Any | None
    execution_status: WorkflowStatus
    processed_stages: int
    total_stages: int


# One analysis reads at most the first 262,144 samples, so a larger file need not be loaded for it.
PREVIEW_SAMPLES = 1_048_576


def open_recording_source(request: AnalysisRequest) -> RecordingSource:
    """The recording as a source that is read in pieces, for files larger than memory."""
    path = request.path
    if path.suffix.lower() == ".wav":
        if request.wav_stereo_mode == "stereo_iq":
            return open_wav_source(path, "stereo_iq")
        if request.wav_stereo_mode == "stereo_real":
            return open_wav_source(path, "channel_0")
        try:
            return open_wav_source(path)
        except Exception as exc:
            raise ValueError(f"cannot read {path.name} as one channel; for two channels say whether they are I/Q or two real signals ({exc})") from exc
    if str(path).lower().endswith(".sigmf-meta"):
        return open_sigmf_source(path)
    if request.raw_iq_config is None:
        raise ValueError("raw IQ input requires explicit import parameters")
    return open_raw_iq_source(path, request.raw_iq_config)


def _load_start(request: AnalysisRequest) -> SignalRecording | None:
    """The first part of a large recording. None if the file is small or needs GNU Radio settings."""
    if request.gnuradio_preprocess is not None:
        return None
    data = Path(str(request.path)[:-len("-meta")] + "-data") if str(request.path).lower().endswith(".sigmf-meta") else request.path
    if not data.exists() or data.stat().st_size <= 8 * PREVIEW_SAMPLES:
        return None
    try:
        source = open_recording_source(request)
    except ValueError:
        return None
    if source.description.sample_count <= PREVIEW_SAMPLES:
        return None
    from .whole_file import recording_between

    recording = recording_between(source, 0, PREVIEW_SAMPLES)
    if request.raw_iq_config is not None:
        recording = replace(recording, sample_rate_hz=replace(
            recording.sample_rate_hz, source=request.raw_iq_config.sample_rate_source, status=request.raw_iq_config.sample_rate_status))
    elif recording.sample_rate_hz.value is None:
        recording = replace(recording, sample_rate_hz=MetadataValue(
            10_000.0, "default_10ksps", MetadataStatus.ASSUMED, evidence="No rate was given."))
    return replace(recording, diagnostics=[*recording.diagnostics, Diagnostic(
        Severity.INFO, "START_OF_FILE_ONLY",
        f"This recording has {source.description.sample_count:,} samples; the first {PREVIEW_SAMPLES:,} were loaded. "
        "Use the whole-file analysis for the rest.", "")])


def _gnuradio_needed(request: AnalysisRequest) -> tuple[bool, bool]:
    """Whether to use GNU Radio, and whether a plain pass-through is skipped for lack of it.

    Without filter, shift or resampling settings GNU Radio only copies the samples, so an
    analysis can do without it. With such settings a missing GNU Radio stays an error.
    """
    if not request.use_gnuradio:
        return False, False
    if request.gnuradio_preprocess is None and not gnuradio_runtime().available:
        return False, True
    return True, False


def _without_gnuradio(recording: SignalRecording) -> SignalRecording:
    """The same samples and assumptions as the pass-through gives, with a note that it was skipped."""
    rate = recording.sample_rate_hz
    if rate.value is None:
        rate = MetadataValue(10_000.0, "default_10ksps", MetadataStatus.ASSUMED, evidence="No rate was given.")
    samples = recording.samples if recording.samples.ndim == 1 else recording.samples[:, 0]
    return replace(recording, samples=np.ascontiguousarray(samples, dtype=np.complex64), sample_rate_hz=rate, diagnostics=[
        *recording.diagnostics, Diagnostic(
            Severity.INFO, "GNU_RADIO_NOT_USED",
            "GNU Radio is not installed. The recording was read directly, which gives the same samples.", "")])


def load_recording(request: AnalysisRequest) -> SignalRecording:
    """The sole import adapter used by CLI, GUI, and Demo Mode."""
    start = _load_start(request)
    if start is not None:
        return start
    use_gnuradio, skipped = _gnuradio_needed(request)
    path = request.path
    suffix = path.suffix.lower()
    if suffix == ".wav":
        recording = WavReader(str(path), mode=request.wav_stereo_mode).read()
    elif str(path).lower().endswith(".sigmf-meta"):
        recording = read_sigmf(str(path))
    else:
        if request.raw_iq_config is None:
            raise ValueError("raw IQ input requires explicit import parameters")
        if (
            use_gnuradio
            and request.raw_iq_config.dtype in {"complex64", "int16"}
            and request.raw_iq_config.iq_order.upper() == "IQ"
            and request.raw_iq_config.endian == "little"
        ):
            return preprocess_direct_raw_iq(path, request.raw_iq_config, request.gnuradio_preprocess)
        recording = RawIQReader(str(path), request.raw_iq_config).read()
    if use_gnuradio:
        return preprocess_recording(recording, request.gnuradio_preprocess)
    return _without_gnuradio(recording) if skipped else recording


def _one_burst(recording: SignalRecording, config: dict[str, Any]) -> Any | None:
    """The analysis of one of the longest bursts, if the recording has pauses and the receiver locks on it.

    Bursts of one transmitter differ in phase and frequency, so together they look like no known signal.
    """
    from .whole_file import WINDOW, activity_of, find_pieces

    samples = recording.samples
    if samples.ndim != 1 or recording.semantic_type != "complex_iq":
        return None
    active = activity_of(samples)
    if active.all():
        return None
    pieces = find_pieces(active, 0, len(samples), WINDOW, 0)
    for start, end in sorted(pieces, key=lambda piece: piece[0] - piece[1])[:3]:
        result = run_full_pipeline(replace(recording, samples=samples[start:end]), dict(config))
        if result.sync_status is PipelineStageStatus.COMPLETED:
            return replace(result, recording=recording, diagnostics=[*result.diagnostics, Diagnostic(
                Severity.INFO, "ONE_BURST_ANALYZED",
                "The recording has pauses. This is the result for one long burst; the whole-file analysis covers all of them.",
                f"samples={start}..{end}; bursts={len(pieces)}")])
    return None


def run_production_analysis(
    request: AnalysisRequest,
    cancellation: Any | None = None,
    progress: Any | None = None,
) -> ProductionAnalysisResult:
    """Execute one ordinary analysis request with coarse cancellation boundaries."""
    total = 3
    if progress is not None:
        progress.update(0, total)
    if cancellation is not None and cancellation.is_cancelled:
        return ProductionAnalysisResult(request, None, None, WorkflowStatus.CANCELLED, 0, total)
    recording = load_recording(request)
    if progress is not None:
        progress.update(1, total)
    if cancellation is not None and cancellation.is_cancelled:
        return ProductionAnalysisResult(request, recording, None, WorkflowStatus.CANCELLED, 1, total)
    pipeline_result = run_full_pipeline(recording, dict(request.pipeline_config))
    if pipeline_result.sync_status is not PipelineStageStatus.COMPLETED:
        pipeline_result = _one_burst(recording, request.pipeline_config) or pipeline_result
    if progress is not None:
        progress.update(3, total)
    status = WorkflowStatus.CANCELLED if cancellation is not None and cancellation.is_cancelled else WorkflowStatus.COMPLETED
    return ProductionAnalysisResult(request, recording, pipeline_result, status, 3, total)
