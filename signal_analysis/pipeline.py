from dataclasses import replace
from typing import Optional, Dict, Any
from .models import (
    SignalRecording,
    PipelineResult,
    PipelineStageStatus,
    HypothesisStatus,
    ModulationHypothesis,
    CandidateParameters,
    DemodulationResult,
    DeinterleavingResult,
    FECDecodeResult,
    FrameStructure
)
from .analysis import analyze_modulation, analysis_summary
from .demodulation import attempt_synchronization_multi_hypothesis
from .fec_concatenated import decode_concatenated
from .correlation import correlate_sync_words, marker_pattern, BUILTIN_SYNC_WORDS
from .framing import assemble_frames, coded_frames
from .mapping import resolve_mapping

def _known_hypothesis(recording, hyps, analysis, known: Dict[str, Any]) -> ModulationHypothesis:
    """The signal type and rate settled elsewhere, with the carrier measured in this piece."""
    rate = recording.sample_rate_hz.value or 1.0
    sps = float(known["samples_per_symbol"])
    base = hyps[0].candidate_parameters if hyps else CandidateParameters(
        symbol_rate=None, symbol_rate_unit="Hz", samples_per_symbol=None,
        center_frequency_hz=recording.center_frequency_hz.value, bandwidth_hz=None,
        carrier_offset=analysis.carrier_offset.value, carrier_offset_unit=analysis.carrier_offset.unit)
    own = next((hyp for hyp in hyps if hyp.label == known["label"]), None)
    return ModulationHypothesis(
        label=known["label"], status=HypothesisStatus.HYPOTHESIS_UNVERIFIED, score=float(known.get("score", 1.0)),
        quality_tier=own.quality_tier if own else "LOW",
        candidate_parameters=replace(base, symbol_rate=rate / sps, samples_per_symbol=sps,
                                     symbol_rate_unit="Hz" if recording.sample_rate_hz.value else "symbols/sample"),
        evidence={"known_from_whole_recording": 1.0}, contradictions=[])


def run_full_pipeline(recording: SignalRecording, config: Dict[str, Any] = None) -> PipelineResult:
    """
    Executes the full pipeline explicitly tracking boundaries and epistemic status.
    Early-terminates cleanly if upstream stages fail or return UNKNOWN.
    """
    if config is None:
        config = {}

    requested_backend = str(config.get("compute_backend", "cpu")).lower()
    if requested_backend != "cpu":
        from .acceleration import require_supported_backend
        from .models import Diagnostic, Severity
        capability = require_supported_backend(requested_backend)
        
    # Default Result State
    res = PipelineResult(
        recording=recording,
        hypothesis_status=PipelineStageStatus.NOT_ATTEMPTED,
        top_hypothesis=None,
        all_hypotheses=[],
        sync_status=PipelineStageStatus.NOT_ATTEMPTED,
        demod_result=None,
        fec_status=PipelineStageStatus.NOT_ATTEMPTED,
        deint_result=None,
        fec_result=None,
        framing_status=PipelineStageStatus.NOT_ATTEMPTED,
        frame_structure=None
    )
    if requested_backend == "auto":
        res = PipelineResult(**{**res.__dict__, 'diagnostics': [Diagnostic(
            Severity.INFO,
            'GPU_ACCELERATION_AUTO',
            'GPU capability was probed; CUDA is used for supported decision, FEC, and correlation kernels while unsupported stages remain native CPU.',
            capability.reason,
        )]})
    
    # --- Stage 2: Hypothesis ---
    res = PipelineResult(**{**res.__dict__, 'hypothesis_status': PipelineStageStatus.COMPLETED})
    
    if recording.semantic_type != "complex_iq":
        from .models import Diagnostic, Severity
        diag = Diagnostic(Severity.WARNING, "NON_COMPLEX_PIPELINE", f"Pipeline ran on {recording.semantic_type}. Phase/cumulant metrics are compromised.", "")
        res = PipelineResult(**{**res.__dict__, 'diagnostics': res.diagnostics + [diag]})

    
    if recording.samples.ndim > 1:
        import dataclasses
        rec_1d = dataclasses.replace(recording, samples=recording.samples[:, 0])
    else:
        rec_1d = recording
        
    hyps, selected, is_ambig, is_unk, parameter_analysis = analyze_modulation(rec_1d, config)
    if config.get("known_signal"):
        hyps = [_known_hypothesis(rec_1d, hyps, parameter_analysis, config["known_signal"])]

    res = PipelineResult(**{
        **res.__dict__,
        'all_hypotheses': hyps,
        'parameter_analysis': analysis_summary(parameter_analysis),
    })
    if parameter_analysis.processed_samples < len(rec_1d.samples):
        from .models import Diagnostic, Severity
        res = PipelineResult(**{
            **res.__dict__,
            'diagnostics': res.diagnostics + [Diagnostic(
                Severity.INFO,
                'ANALYSIS_WINDOW_LIMITED',
                'Parameter/modulation analysis used a bounded leading window; full recording coverage is not implied.',
                f"processed={parameter_analysis.processed_samples}; source={len(rec_1d.samples)}",
            )],
        })
    
    unresolved = {
        'SYMBOL_RATE_UNRESOLVED': 'No symbol rate stands out above the noise, so no modulation is proposed.',
        'MODULATION_UNRESOLVED': 'A symbol rate was found, but no supported modulation explains the signal.',
    }
    reason = next((code for code in unresolved if code in parameter_analysis.diagnostics), None)
    if not hyps and reason:
        # The analysis ran and found nothing it can name. That is an answer, not a failure.
        from .models import Diagnostic, Severity
        return PipelineResult(**{
            **res.__dict__,
            'diagnostics': res.diagnostics + [Diagnostic(
                Severity.INFO, reason, unresolved[reason], parameter_analysis.symbol_rate.evidence,
            )],
        })
    if not hyps:
        res = PipelineResult(**{**res.__dict__, 'hypothesis_status': PipelineStageStatus.FAILED})
        return res
        
    top_hyp = hyps[0]
    res = PipelineResult(**{**res.__dict__, 'top_hypothesis': top_hyp})
    
    if top_hyp.status in [HypothesisStatus.UNKNOWN, HypothesisStatus.INSUFFICIENT_EVIDENCE]:
        # Early termination boundary. Do not force downstream sync on unclassifiable signals.
        return res
        
    # --- Stage 3: Sync & Demod ---
    sync_results = attempt_synchronization_multi_hypothesis(rec_1d, hyps, config)
    if not sync_results or not sync_results[0].hypothesis_confirmed:
        res = PipelineResult(**{**res.__dict__, 'sync_status': PipelineStageStatus.FAILED})
        return res
        
    demod = sync_results[0]
    if demod.source_hypothesis_label != top_hyp.label:
        from .models import Diagnostic, Severity
        top_hyp = next(hyp for hyp in hyps if hyp.label == demod.source_hypothesis_label)
        res = PipelineResult(**{**res.__dict__, 'top_hypothesis': top_hyp, 'diagnostics': res.diagnostics + [Diagnostic(
            Severity.WARNING, 'LOWER_RANKED_TYPE_LOCKED',
            'The receiver could not lock on the best-ranked signal type, but it locked on this one.',
            f"best_ranked={hyps[0].label}; used={top_hyp.label}")]})
    res = PipelineResult(**{**res.__dict__, 'sync_status': PipelineStageStatus.COMPLETED, 'demod_result': demod})
    
    # --- Stage 4: Deinterleave & FEC ---
    # The carrier leaves a choice of rotations. Frames in the decoded bits can settle it.
    own_markers = [marker_pattern(profile) for profile in config.get("frame_profiles") or []]
    patterns = list(config.get("sync_patterns", BUILTIN_SYNC_WORDS)) + [marker for marker in own_markers if marker]
    demod, decoded, mapping_diagnostics = resolve_mapping(
        demod, config, patterns, decode_concatenated, requested_backend)
    vit_res, rs_res, deint_res = decoded or decode_concatenated(demod, config)
    res = PipelineResult(**{
        **res.__dict__, 'demod_result': demod, 'diagnostics': res.diagnostics + mapping_diagnostics,
    })
    res = PipelineResult(**{
        **res.__dict__,
        'fec_status': PipelineStageStatus.COMPLETED if rs_res.decode_success else PipelineStageStatus.FAILED,
        'deint_result': deint_res,
        'fec_result': rs_res,
    })
    
    # Check FEC boundary exception: "If FECDecodeResult.decode_success is False, correlation may still be attempted"
    final_bits = rs_res.decoded_bits
    final_llrs = deint_res.llrs_reordered[:len(final_bits)] if len(deint_res.llrs_reordered) >= len(final_bits) else deint_res.llrs_reordered
    
    # --- Stage 5: Correlation & Framing ---
    matches = correlate_sync_words(final_bits, final_llrs, patterns, backend=requested_backend)
    
    frame_structures = assemble_frames(
        final_bits,
        matches,
        frame_profiles=config.get("frame_profiles"),
        # A carrier lock alone cannot prove constellation bit mapping.  A
        # configured framing profile may be verified only after mapping is.
        allow_confirmation=bool(demod.mapping_verified),
    )
    if rs_res.verified_frames and demod.mapping_verified:
        confirmed = [frame for frame in frame_structures if frame.status is HypothesisStatus.CONFIRMED]
        marker = next(pattern for pattern in BUILTIN_SYNC_WORDS if pattern.name == "CCSDS_ASM_32")
        # A declared checksum inside the frame is stronger evidence, so it stays first.
        frame_structures = confirmed or coded_frames(
            rs_res.verified_frames, len(final_bits) // rs_res.verified_frames, marker,
            # The code settles where the frames are, but not always whether they were scrambled.
            HypothesisStatus.HYPOTHESIS_UNVERIFIED if any(d.code == "CCSDS_SCRAMBLER_OPEN" for d in rs_res.diagnostics)
            else HypothesisStatus.CONFIRMED)
    top_frame = frame_structures[0] if frame_structures else None
    
    # Mark framing status
    status = PipelineStageStatus.COMPLETED
    if not frame_structures or top_frame.status == HypothesisStatus.UNKNOWN:
        status = PipelineStageStatus.FAILED
        
    names = {str(profile.get("header_name", "")) for profile in config.get("frame_profiles") or []}
    res = PipelineResult(**{**res.__dict__, 'framing_status': status, 'frame_structure': top_frame,
                            'frames': [f for f in frame_structures if f.status is HypothesisStatus.CONFIRMED or f.payload is not None],
                            'marker_matches': sum(match.pattern.name in names for match in matches),
                            'confirmed_frames': sum(f.status is HypothesisStatus.CONFIRMED for f in frame_structures)})
    
    return res
