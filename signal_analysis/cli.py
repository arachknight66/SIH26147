import sys
import json
import argparse
from pathlib import Path
from dataclasses import asdict
from typing import Any

def _enum_to_str(obj: Any) -> Any:
    if hasattr(obj, 'value') and hasattr(obj, 'name'):
        return obj.value
    if isinstance(obj, dict):
        return {k: _enum_to_str(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_enum_to_str(v) for v in obj]
    if hasattr(obj, '__dataclass_fields__'):
        return _enum_to_str(asdict(obj))
    if isinstance(obj, float):
        return round(obj, 6)
    if hasattr(obj, 'tolist'): # NumPy arrays
        arr = obj.tolist()
        if len(arr) > 100:
            return arr[:100] + ["..."]
        return arr
    return obj

class _ProgressLine:
    """Progress of a long job on one line of the terminal."""

    def update(self, done: int, total: int) -> None:
        print(f"\r{done}/{total} pieces", end="\n" if done >= total else "", file=sys.stderr, flush=True)


def run_cli():
    """
        Entry point for the CLI.

        Parses arguments, loads the signal, and runs the pipeline.
        """
    # Defensive check against GUI imports in headless mode
    for mod in sys.modules:
        if 'PySide6' in mod or 'pyqtgraph' in mod:
            print("ERROR: GUI modules imported in CLI mode!", file=sys.stderr)
            sys.exit(1)
            
    from .release import SAMPLE, application_version

    parser = argparse.ArgumentParser(description="Find the signal in a recording, demodulate it, and decode its frames")
    parser.add_argument("input", nargs="?", help="Path to input file or directory")
    parser.add_argument("--sample", action="store_true", help="Decode the sample recording that comes with the application")
    parser.add_argument("--version", action="version", version=f"%(prog)s {application_version()}")
    parser.add_argument("--output", choices=["json", "text"], default="json", help="Output format")
    parser.add_argument("--wav-stereo-mode", choices=["unresolved", "stereo_real", "stereo_iq"], default="unresolved", help="Stereo interpretation for WAV files")
    parser.add_argument("--raw-dtype", help="Raw IQ dtype (required for a raw input)")
    parser.add_argument("--raw-iq-order", choices=["iq", "qi"], default="iq", help="Raw real-pair order")
    parser.add_argument("--raw-endian", choices=["little", "big"], default="little", help="Raw IQ byte order")
    parser.add_argument("--sample-rate-hz", type=float, default=10_000.0, help="Raw IQ sample rate in Hz (default: 10000; recorded as an assumption)")
    parser.add_argument("--sample-rate-status", choices=["assumed", "known"], default="assumed", help="Whether the supplied raw sample rate is an assumption or acquisition metadata")
    parser.add_argument("--gnuradio-preprocess", action="store_true", help="Shift, filter or resample with GNU Radio before the analysis (needs GNU Radio)")
    parser.add_argument("--gnuradio-output-rate-hz", type=float, default=10_000.0, help="GNU Radio output sample rate in Hz (default: 10000)")
    parser.add_argument("--gnuradio-frequency-shift-hz", type=float, default=0.0, help="GNU Radio frequency translation in Hz before analysis")
    parser.add_argument("--gnuradio-lowpass-cutoff-hz", type=float, help="Optional GNU Radio low-pass cutoff in Hz before resampling")
    parser.add_argument("--center-frequency-hz", type=float, default=0.0, help="Raw IQ center frequency in Hz")
    parser.add_argument("--fec-profile", default="UNCODED", help="Explicit FEC profile, such as UNCODED, CONVOLUTIONAL_K7_R12 or CCSDS_K7_RS_255_223")
    parser.add_argument("--ccsds-scrambler", choices=["detect", "on", "off"], default="detect", help="Scrambler of a CCSDS profile, when it is known")
    parser.add_argument("--convolutional-rate", choices=["1/2", "2/3", "3/4", "5/6", "7/8", "detect"], default="1/2", help="Rate of the K=7 code, for profiles that contain it")
    parser.add_argument("--compute-backend", choices=["cpu", "auto", "gpu"], default="cpu", help="GPU uses implemented CUDA stages; unavailable profiles remain explicit and GPU never silently downgrades")
    parser.add_argument(
        "--frame-profiles",
        type=Path,
        help="JSON file containing explicit frame profiles for fixed-boundary CRC verification",
    )
    whole = parser.add_argument_group("whole-file analysis")
    whole.add_argument("--whole-file", action="store_true", help="Decode every active part of the recording, not only its start")
    whole.add_argument("--start", type=int, default=0, help="First sample of the part to analyze")
    whole.add_argument("--end", type=int, help="Sample after the last one to analyze (default: end of file)")
    whole.add_argument("--resume", type=Path, help="Progress file. A stopped job started again with the same file and settings goes on where it was")
    whole.add_argument("--workers", type=int, help="Pieces to analyze at the same time (default: up to 4)")
    args = parser.parse_args()
    if args.sample:
        args.input, args.wav_stereo_mode, args.whole_file = str(SAMPLE), "stereo_iq", True
        args.frame_profiles = SAMPLE.with_name("sample_profiles.json")
    if args.input is None:
        parser.error("give a recording, or --sample")
    
    # We defer these imports so we don't accidentally import GUI stuff at module load
    from .framing import read_frame_profiles
    from .loaders import RawIQConfig
    from .models import MetadataStatus
    from .gnuradio import GNUradioPreprocessConfig
    from .release import build_run_metadata
    from .workflow import AnalysisRequest, open_recording_source, run_production_analysis
    
    input_path = Path(args.input)
    frame_profiles = None
    if args.frame_profiles is not None:
        try:
            frame_profiles = read_frame_profiles(args.frame_profiles)
        except (OSError, ValueError) as exc:
            parser.error(f"cannot read --frame-profiles: {exc}")
    files_to_process = []
    
    if input_path.is_dir():
        files_to_process = list(input_path.glob("*"))
    else:
        files_to_process = [input_path]
        
    results = {}
    
    for fpath in files_to_process:
        if not fpath.is_file():
            continue
            
        try:
            raw_config = None
            if fpath.suffix.lower() not in {".wav"} and not str(fpath).lower().endswith(".sigmf-meta"):
                if args.raw_dtype is None:
                    raise ValueError("raw IQ input requires --raw-dtype")
                raw_config = RawIQConfig(
                    dtype=args.raw_dtype,
                    sample_rate_hz=args.sample_rate_hz,
                    center_frequency_hz=args.center_frequency_hz,
                    iq_order=args.raw_iq_order.upper(),
                    endian=args.raw_endian,
                    sample_rate_source="cli_argument" if args.sample_rate_status == "known" else "cli_default_10ksps",
                    sample_rate_status=MetadataStatus.KNOWN if args.sample_rate_status == "known" else MetadataStatus.ASSUMED,
                )
            gnuradio_preprocess = None
            if args.gnuradio_preprocess:
                if raw_config is None:
                    raise ValueError("--gnuradio-preprocess frequency/filter/resampling options are available only for raw IQ input")
                gnuradio_preprocess = GNUradioPreprocessConfig(
                    input_sample_rate_hz=args.sample_rate_hz,
                    output_sample_rate_hz=args.gnuradio_output_rate_hz,
                    frequency_shift_hz=args.gnuradio_frequency_shift_hz,
                    lowpass_cutoff_hz=args.gnuradio_lowpass_cutoff_hz,
                )
            request = AnalysisRequest(
                path=fpath,
                wav_stereo_mode=args.wav_stereo_mode,
                raw_iq_config=raw_config,
                gnuradio_preprocess=gnuradio_preprocess,
                pipeline_config={
                    "fec_profile": args.fec_profile,
                    "ccsds": {"scrambled": {"on": True, "off": False}.get(args.ccsds_scrambler)},
                    "convolutional_rate": args.convolutional_rate,
                    "compute_backend": args.compute_backend,
                    **({"frame_profiles": frame_profiles} if frame_profiles is not None else {}),
                },
                origin="cli",
            )
            if args.whole_file:
                from .whole_file import analyze_whole_file

                if gnuradio_preprocess is not None:
                    raise ValueError("--whole-file reads the recording directly and cannot use --gnuradio-preprocess")
                results[str(fpath)] = analyze_whole_file(
                    open_recording_source(request), request.pipeline_config, start=args.start, end=args.end,
                    resume=args.resume, workers=args.workers, progress=_ProgressLine() if sys.stderr.isatty() else None).report
                continue
            outcome = run_production_analysis(request)
            pipe_res = outcome.pipeline_result
            if pipe_res is None:
                raise RuntimeError(f"analysis did not complete: {outcome.execution_status.value}")
            
            # Serialize
            res_dict = _enum_to_str(pipe_res)
            res_dict["run_metadata"] = build_run_metadata(outcome)
            
            # Remove giant arrays from the output explicitly
            if 'recording' in res_dict:
                res_dict['recording'].pop('samples', None)
            if 'demod_result' in res_dict and res_dict['demod_result']:
                res_dict['demod_result'].pop('hard_bits', None)
                res_dict['demod_result'].pop('soft_llrs', None)
                res_dict['demod_result'].pop('symbol_decisions', None)
            if 'deint_result' in res_dict and res_dict['deint_result']:
                res_dict['deint_result'].pop('bits', None)
                res_dict['deint_result'].pop('llrs_reordered', None)
            if 'fec_result' in res_dict and res_dict['fec_result']:
                res_dict['fec_result'].pop('decoded_bits', None)
                
            results[str(fpath)] = res_dict
        except Exception as e:
            results[str(fpath)] = {"error": str(e)}
            
    if args.output == "json":
        print(json.dumps(results, indent=2))
    else:
        for f, res in results.items():
            print(f"--- {f} ---")
            if "error" in res:
                print(f"Error: {res['error']}")
            elif "coverage" in res:
                from .whole_file import describe

                print(describe(res))
            else:
                print(f"Hypothesis: {res.get('hypothesis_status')}")
                if res.get('top_hypothesis'):
                    print(f"  Top: {res['top_hypothesis'].get('label')} - {res['top_hypothesis'].get('status')}")
                print(f"Sync: {res.get('sync_status')}")
                print(f"FEC: {res.get('fec_status')}")
                print(f"Framing: {res.get('framing_status')}")
                if res.get('frame_structure'):
                    fs = res['frame_structure']
                    print(f"  Frame Status: {fs.get('status')}")
                    
if __name__ == "__main__":
    run_cli()
