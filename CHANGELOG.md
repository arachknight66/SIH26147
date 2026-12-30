# Changelog

All notable changes to the SIH26147 Signal Analysis project will be documented in this file.

## [Unreleased] - 2026-09-30

### Added

* Whole-file analysis (`signal_analysis/whole_file.py`, `--whole-file`, and a window). It
  finds the active parts, agrees on one signal type and rate, decodes every part, reports
  exact coverage, and can be cancelled and resumed.
* The Intelsat 37e recording is decoded: 90 packets with a valid CRC-32
  (`fixtures/intelsat37e_profiles.json`). This is the first real recording read to the payload.
* Telemetry of the Blue Ghost Moon lander is decoded from a CAMRAS recording: 939 frames, 929 of
  them identical to independently published ones. This needed two changes: the GMSK precoder of
  CCSDS 401.0-B, and a band finder that is not misled when a recorder's filter makes the noise fall
  off at the edges.
* GMSK and GFSK, and a sequence detector for them and MSK (`track_phase_path`). Frames can now
  confirm 2-FSK, 4-FSK, MSK, GMSK and GFSK as well.
* Convolutional code rates 2/3, 3/4, 5/6 and 7/8, found or given (`--convolutional-rate`).
  A decoded stream is encoded again and compared, so random bits are no longer called decoded.
* A confidence for each signal type, fitted on generated signals and checked on fresh ones
  (`tools/calibrate_confidence.py`).
* Frame profiles can name a scrambler (`scrambler`, `scrambler_skip_bits`) and
  `CRC-32/IEEE-MSB`. Profiles load from a file in the window, and mistakes are explained.
* A sample recording (`--sample`, "Open the sample recording"), `--version`, and the version and
  settings in every report.
* [User guide](docs/user_guide.md), [supported signals](docs/supported_signals.md),
  [status labels](docs/status_labels.md), and a form for reporting a wrong result.
* App folder and wheel builds for Linux and Windows (`packaging/`, `.github/workflows/packages.yml`).
* Frames now settle the carrier-phase ambiguity (`signal_analysis/mapping.py`). With a
  declared frame profile, each rotation is decoded, and the one whose frames have valid
  checksums verifies the bit mapping. A regular 24-bit or longer marker without a
  profile only suggests the rotation. `CONFIRMED` is now reachable from the
  frame profile window and the CLI option `--frame-profiles`. Before, it also needed a carrier and phase reference.
* Frames also settle OQPSK rail signs, tell differential encoding (DBPSK, DQPSK) from
  plain BPSK and QPSK, and correct a lock on a neighboring carrier line.
* Satellite telemetry frames (CCSDS 131.0-B, `signal_analysis/ccsds.py`): Reed-Solomon
  (255,223) and (255,239) with interleaving 1 to 5 and 8, shortened codes, the 255-bit
  scrambler, and the optional K=7 rate-1/2 inner code. Choose a `CCSDS_...` FEC profile in the
  window or with `--fec-profile`. Layout and phase are found from the frames themselves,
  and corrected codewords count as proof of a frame.
* `--ccsds-scrambler` and a matching menu, for frames without a checksum. The scrambling
  sequence is a codeword itself at most depths, so the code alone cannot tell
  (`CCSDS_SCRAMBLER_OPEN`, shown as unverified).
* A frame profile can name its own marker (`header_hex`, 2 to 32 bytes). The frame
  profile window has a field for it and a button to remove the profile, and the result
  panel shows how many frames were confirmed.
* `CONFIRMED` now also needs enough valid frames to rule out accident. A short marker
  with an 8-bit checksum needs more frames than a long marker with a 32-bit one.
* A look-alike of the marker inside a payload no longer rejects a valid frame, unless it
  matches the marker at least as well as the start of that frame does.
* The blind block-interleaver search no longer reorders bits unless a reordering
  clearly beats the received order (`DEINTERLEAVER_NOT_APPLIED`).
* New receiver tracking (`cpp/src/receiver/tracking.cpp`). It follows a wandering
  clock and carrier along the whole window, picks the receive filter from the signal,
  and removes echoes with an equalizer trained on its own decisions. FSK and MSK use
  tone correlation. It replaces one constant timing and carrier per window, except
  when both carrier and phase are declared. Lock now needs a decision error well
  below what random symbols give.
* Bit-by-bit receiver scorer (`python -m tools.dataset.bits`).
* New signal-type decision (`cpp/src/estimation/modulation.cpp`). It asks in turn
  whether the envelope is steady, whether the phase stands still in mid-symbol,
  which amplitude rings the symbols lie on, and which power of them gives a carrier
  line. It measures inside one burst and can answer "unknown", reported as
  `MODULATION_UNRESOLVED`. It replaces the constellation and FSK-cluster scores.
* New symbol-rate estimator (`cpp/src/estimation/symbol_rate.cpp`). It looks for
  spectral lines in nonlinear functions of the band-limited signal, on a grid that
  gets finer with signal length. It replaces a fixed 0.05-sample grid. Rate
  candidate scores are now line heights over the local noise, not values up to 1.
* Known-answer signal dataset (`tools/dataset`, [guide](docs/dataset.md)): an
  exact generator, an independent GNU Radio simulation, a frozen calibration and
  held-out plan, checksums, and a scorer for the current analyzer.
* Sourced QPSK / 125 symbols/s truth label for the Intelsat 37e recording. Its
  manifest entry now points to the WAV file that is in the project folder.
* Shared ordinary GUI/CLI/Demo preprocessing through an external GNU Radio
  sidecar, with pass-through, frequency translation, low-pass filtering, and
  rational resampling. The 10 kS/s raw-IQ default is explicitly `ASSUMED`.
* Optional CUDA kernels for selected PSD/STFT, post-lock receiver decisions,
  fixed K=7 Viterbi, RS zero-syndrome screening, and bitstream correlation.
* Standalone experimental ExtraTrees training for six modulation classes,
  with a committed model and synthetic holdout report. It is not connected to
  the production classifier.
* WAV I/Q assets, a raw complex-float `.iq` copy, and
  [dataset provenance and encoding notes](docs/dataset_assets.md).
* Phase 3 fractional timing interpolation and low-offset robustness changes;
  the source-labeled BPSK segment now ranks BPSK first but remains an
  unverified, single-segment result.

### Validation limits

* Synthetic ML holdout balanced accuracy is 0.8389. The real-data check covers
  one source-labeled BPSK recording only; it is not representative multi-class
  accuracy. See [the complete report](data/dataset_batches/ml/training_report.json).
* Focused GPU vectors passed, but the local single-stream Viterbi timing did
  not beat CPU. The frozen v1 negative suite's two L5 events remain a failed
  PRD gate until its S6 and full-suite post-mitigation reruns complete.
* GNU Radio is installed in a separate runtime. Windows execution, representative
  real-RF evidence, and full ordinary-workflow 1-GB processing remain open.

## [0.2.0.dev1 / Native Phase 7] - 2026-09-18

### Added

* Versioned JSON run metadata for CLI reports, including engine/API version, selected profile configuration, source semantics, execution status, and processing coverage.
* Repeatable native spectral/Viterbi microbenchmark output and a JSON-producing validation runner.
* Native sanitizer CMake preset and Linux CI gate, plus focused release integration tests and a small deterministic negative-noise smoke corpus.

### Limits

* These tools record local evidence; they do not establish the plan's 10,000-window negative corpus, reference-laptop performance thresholds, 1-GiB ordinary workflow, representative RF corpus, or both-platform clean-machine installation.

## [0.2.0.dev1 / Native Phase 6] - 2026-09-18

### Added

* A shared `AnalysisRequest` and production workflow for GUI, CLI, and Demo Mode, including explicit raw-IQ CLI import options.
* Qt-polled background analysis with coarse progress and cooperative cancellation; plotting and metadata rendering remain on the Qt main thread.
* A deterministic Demo Mode catalog and an explicit Reveal Ground Truth action backed by evaluation-only metadata stored separately from analysis requests.

### Changed

* GNU Radio is now optional. It is used only for the preprocessing options.
* A full window is analyzed in 6.6 s instead of 34 s. The search stops at the first type that
  locks, and says so (`LOWER_RANKED_TYPE_LOCKED`).
* A large file opens with its first 1,048,576 samples (`START_OF_FILE_ONLY`), and a bursty one is
  read at its longest burst (`ONE_BURST_ANALYZED`).
* Demo labels no longer claim that legacy structured recordings demonstrate validated concatenated FEC.

### Limits

* Windows packages have not been built or tried yet, and only one real transmitter has been decoded.

## [0.2.0.dev1 / Native Phase 5] - 2026-09-17

### Added

* Native configured block, convolutional, diagonal, and seeded pseudo-random bit transforms with hard-bit/LLR provenance and incomplete-block diagnostics.
* Native RS encoder/decoder, correlation, CRC, normalized-min-sum LDPC, sparse matrix input, and `.alist` import through API version 5.
* Native Phase 5 C++ and Python tests covering transform round-trips, RS correction/failure bounds, LDPC syndrome behavior, CRC, and correlation.

### Changed

* Production Viterbi, RS, CRC, and correlation adapters now call C++; uncoded input is explicit by default rather than forcing a speculative concatenated FEC chain.
* Incomplete Viterbi/RS input is rejected with diagnostics instead of padded.
* A lone CRC-8 match no longer outranks repeated header evidence during frame ranking.

### Limits

* No validated bundled `MACKAY_504_1008` matrix, punctured Viterbi catalogue, erasure-aware RS, or genuine concatenated capture is available yet; Phase 5 remains in progress.

## [0.2.0.dev1 / Native Phases 3–4] - 2026-09-15

### Added

* Native SNR, occupied-bandwidth, carrier-offset, symbol-rate candidate, temporal-consistency, and modulation-ranking contracts.
* CFO-tolerant PSK/QAM constellation fitting, FSK tone/persistence evidence, explicit unknown/ambiguous/unsupported results, and JSON-safe pipeline summaries.
* Native configured BPSK/QPSK/8PSK, square 16/64/256-QAM, 2/4/8-FSK, DBPSK/DQPSK, OQPSK, and MSK receiver paths.
* Bounded `ReceiverSession`, matched filtering, fractional timing search, carrier-line refinement, max-log LLRs, sample offsets, and phase/frequency ambiguity reporting.

### Changed

* The production pipeline now uses native estimation and receiver adapters instead of the hard-coded 20 dB SNR and legacy Python synchronization path.
* The GUI displays measured parameters, acquisition state, mapping state, and unresolved phase count.
* Native API version is 4.

### Validation

* Standalone Linux CTest covers Phases 1–4, including exact noiseless QPSK and receiver chunk equivalence.
* Native Python tests cover held-out family/rate estimates, mapped noiseless recovery, independent QPSK reference BER, FSK/differential/continuous-phase profiles, ambiguity, low-SNR, and negative inputs.
* Representative-capture calibration, Windows execution, continuous tracking, channel equalization, and complete specialized-profile gates remain open.

## [0.2.0.dev1 / Native Phase 2] - 2026-09-14

### Added

* C++20 chunked raw-IQ and RIFF/WAVE PCM/float readers with explicit conversion metadata.
* Stateful DC blocking, AGC, mixing, FIR design/filtering, rational resampling, and streaming statistics.
* Native Welch PSD, bounded STFT, normalized axes, and spectral-band grouping.
* Python recording-source preview/full orchestration with offsets, coverage, cancellation, and progress.

### Changed

* Existing PSD and waterfall providers now use the native API version 2 spectral core.
* GUI plots display frequency/time/power units and processed sample coverage.
* The stereo hint reuses the samples it actually read instead of checking an exhausted WAV stream.

### Validation

* Linux Release CTest passed; the Qt-enabled Python suite passed 108 tests.
* A logical sparse 1-GiB source completed a bounded preview at 45,488 KiB maximum RSS.
* Windows and complete 1-GiB full-mode execution remain pending gates.

## [MVP / Phase 5 Verification Pass] - 2026-08-31

This release marks the unification of the 6-layer pipeline and extensive GUI/pipeline stability hardening.

### Fixed
*   **Real-Valued Feature Gating:** Added strict structural gating in Phase 2 (`features.py`) to prevent cumulant and phase discriminant extraction on real-valued signals (e.g., `stereo_real` WAV files). Attempting to extract angle-based features from real arrays previously yielded statistically invalid confidences; the pipeline now cleanly detects non-complex domains, emits `COMPROMISED` warnings, and gracefully halts downstream single-carrier processing.
*   **RS Re-encode Verification:** Reinforced the Reed-Solomon root generation logic and fixed Chien search diagnostic mismatches inside `fec_reed_solomon.py` to ensure block decoding degrades gracefully on out-of-scope parity structures.
*   **OFDM Plausibility Diagnostic:** Implemented `check_ofdm_plausibility` to explicitly catch and warn on cyclic-prefix periodicity, cleanly marking multicarrier waveforms (like DAB) as `UNKNOWN` rather than forcing false positive single-carrier categorizations.
*   **Truncation Transparency:** Enforced explicit warning indicators when files exceed `DEFAULT_MAX_ANALYSIS_SAMPLES`, ensuring the user is visually notified that deep-file anomalies are being truncated for performance.
*   **Stereo-Dialog Event Loop Bug (Multiple Passes):** Addressed a deeply hidden race condition in `gui.py` where a native Windows `QFileDialog` event was instantly closing the subsequent static `QInputDialog.getItem` prompt. This bug survived two earlier validation passes because it failed silently by defaulting the signal to `stereo_real` under the hood. Fixed by explicitly instantiating a `QInputDialog`, making it `ApplicationModal`, and flushing the event loop with `QApplication.processEvents()` before execution.
*   **Phase 4/5 GUI Wiring Divergence:** Traced and fixed a silent GUI failure where `gui.py`'s `update_metadata` method was calling outdated `PipelineResult` attributes (`fec.scheme_name` instead of `codec_name`, `fec.success` instead of `decode_success`, etc.). The resulting `AttributeError` was swallowed by a general exception handler, leaving the UI permanently rendering `NOT_ATTEMPTED` or `N/A`. The exact attribute paths were re-mapped to match the hardened dataclasses.

### Added
*   **Comprehensive Test Artifacts:** Consolidated `test_gui_pipeline_integration.py` containing end-to-end regression tests verifying that the exact visual state of the GUI updates correctly against real, disk-backed WAV files. 
