# Known Limitations and Explicit Non-Goals

Current as of 2026-12-30. The following are architectural non-goals and observed
limitations of the implementation. A stage completing, lock being reported,
or frame candidate appearing is not proof that the inferred signal family or
payload is correct.

## 1. OFDM and Multicarrier Signals
**Limitation:** Signals such as DAB, DVB-T, LTE, and Wi-Fi are **unsupported**.
**Behavior:** The legacy feature extractor has a coarse cyclic-prefix plausibility diagnostic, but it is not a reliable hard gate on the production native classifier/receiver. In the OFDM-like part of the frozen negative suite (1,250 windows, rerun on 2026-12-30), none got a signal type, a receiver lock or a frame candidate. Its repeated-symbol 64-point generator is not representative real RF. No specific OFDM mapping is decoded or validated.

## 2. Magic Metadata Inference
**Limitation:** Sample rate, center frequency, and timestamp are underdetermined from a flat array of complex IQ samples without external acquisition information.
**Behavior:** Raw IQ requires an explicit `RawIQConfig`; the application does not infer the byte format. The GUI/CLI 10 kS/s default is an `ASSUMED` value, not measured or source metadata. For other absent values, metadata is `MISSING`; calculations must not present guessed absolute units as known. A malformed WAV header is an import error.

## 3. Blind Pseudo-Random De-interleaving
**Limitation:** Seeded pseudo-random, diagonal, and convolutional transforms require an explicit profile or permutation; block dimensions may also be searched within a bounded grid as described below.
**Behavior:** The native engine applies a supplied seed/permutation deterministically but does not brute-force arbitrary pseudo-random permutations or unknown convolutional delay-line state.

## 4. Bounded Block Interleaver Search
**Limitation:** Blind block-interleaver discovery uses a finite default dimension grid (`8, 12, 16, 32, 64, 128, 255`), which callers may override through `deinterleaver_test_dims`; explicit profiles are a separate native path.
**Behavior:** Dimensions outside the *configured* search grid are not discovered automatically. If none beats the no-interleaver baseline, the Python candidate path emits `DEINTERLEAVER_SEARCH_EXHAUSTED` and retains a `NONE` candidate; it does not necessarily halt the whole pipeline. With the default grid, a block interleaver is applied only when it beats the received order by 15% and passes the perturbation check; a real interleaver with a weaker signature is reported as `DEINTERLEAVER_NOT_APPLIED` and must be declared.

## 5. LDPC Profiles and Systematic Extraction
**Limitation:** The native normalized min-sum decoder accepts supplied sparse matrices and `.alist` files, but no validated bundled `MACKAY_504_1008` matrix is present in this repository.
**Behavior:** An LDPC profile without an explicit matrix returns `LDPC_MATRIX_REQUIRED`; the engine does not invent systematic information-bit positions or claim a successful decode merely because iterations finished.

## 6. Whole Files and Single Windows
**Limitation:** The ordinary window analysis reads one window. For a large file it loads the first 1,048,576 samples and says so (`START_OF_FILE_ONLY`).
**Behavior:** The whole-file analysis (`--whole-file`, or "Analyze whole file…") reads everything in pieces and reports exact coverage. A generated file of 1 GB (134,366,592 complex64 samples) took 660 s on 4 cores with 199 MiB of extra memory, and all 96,000 frames were found. It assumes one signal type and one symbol rate per file. Two signals side by side in the band are not separated.

## 7. Demo Fixture Scope
**Limitation:** The legacy structured BPSK and 16-QAM fixtures do not contain validated advertised concatenated FEC chains.
**Behavior:** Demo Mode labels them as structured fixtures, keeps evaluation metadata separate from production requests, and never uses ground truth to select an analysis outcome. A genuine end-to-end FEC fixture corpus remains required before beta validation.

## 8. GUI/Pipeline Field Wiring
The 2026-09-29 [field audit](docs/gui_pipeline_field_audit.md) found **0 missing/renamed dataclass accesses** in the audited GUI render paths. A pre-render contract guard prevents partial sidebar mutation on field drift, and the actual asynchronous `AnalysisJob` completion path surfaces `GUI_PIPELINE_CONTRACT` distinctly; seven focused GUI tests passed. This is structural regression evidence, not exhaustive interactive GUI or Windows evidence. The audit also notes a low-severity `HeaderMatch.pattern` annotation/runtime discrepancy that the GUI currently handles safely.

## 9. Negative-Suite Scope and False Confirmation
The frozen version-1 synthetic release suite (10,000 windows without a decodable signal) was rerun on 2026-12-30 with the current rules: **0 confirmed frames**, so its zero-confirmation gate passes. In September it had 2, both from repeated OFDM blocks; the [root cause](docs/negative_suite_s6_l5_root_cause.md) was fixed since. Weaker claims still occur: signal type 2,494, receiver lock 2,018, code 0, unconfirmed frame candidate 1,956.

Limits of this evidence: the suite is generated, and only that. No real recording without a signal is in the collection, so nothing is claimed about real noise and interference. The v1 generator also has known defects: S7 and S8 contain a stronger signal than their names say, and S6 uses one repeated 64-point OFDM symbol. The suite declares no frame profile, and confirming a frame needs one or a CCSDS code, so its zero is partly built in. For that reason 505 of the 2,018 windows with a receiver lock were run again with declared profiles, once with long markers (32 or 256 bits) and strong checksums and once with a 16-bit marker and CRC-8: 0 confirmed frames in both. The September [findings](docs/negative_suite_findings.md) remain as a record.

## 10. Windows Execution
The workflows build, test and package on Windows, but they have not run yet. No Windows build, wheel, app folder or window has been checked by anyone. The Linux wheel and app folder were built and used once in a clean environment. See the [risk review](docs/windows_known_risks.md) and [CI runbook](docs/windows_ci_runbook.md).

## 11. GNU Radio runtime

GNU Radio is optional. Without it, recordings are read directly and the result
says `GNU_RADIO_NOT_USED`. It is needed only for the preprocessing options
(frequency translation, low-pass filter, resampling) and for the independent
simulation in `tools/dataset`. Asking for one of these without GNU Radio is an
error, not a silent bypass.

## 12. Experimental ML model

**Limitation:** The ExtraTrees model was trained on generated signals, not a
representative measured dataset, and is not used by the production classifier.
**Evidence:** A seeded synthetic holdout scored 0.8389 balanced accuracy across
six classes. The separate real-data check predicted BPSK for 32 windows from a
single source-labeled capture. This does not establish real multi-class
accuracy or independent capture performance. The training script, model, and
report are under `tools/train_modulation_ml.py` and
`data/dataset_batches/ml/`.

## 13. IQ WAV assets

The dataset WAV files in `data/` store I and Q as separate channels and are
intended for signal-processing tools, not audio playback. The BPSK source rate
is unknown; its WAV uses a 10 kS/s container placeholder documented in its
sidecar. Use the accompanying raw `.iq` file when the consumer can accept
complex float32 samples and an externally supplied rate. Source attribution
and formats are listed in [dataset assets](docs/dataset_assets.md).

### Native estimation and receiver limitations

1. Phase 3 family classification and rate/CFO calibration has deterministic synthetic coverage plus a corpus manifest, hash-checked ingestion, T1 impairment instrument, and split/firewall evaluator. The committed T2 over-the-air corpus is **PARTIAL (1 capture)**: a checksum-verified CC-BY-4.0 Zenodo downlink recording, labeled QPSK at 125 symbols/s from its author's description. Its transmitted bits are not available, and one capture is not representative accuracy or a PRD gate. Exact 16/64/256-QAM order ranking can remain ambiguous even when the QAM family is correct.
   The symbol-rate search reports OQPSK with rectangular pulses at twice its rate, and finds only some shaped OQPSK signals in short windows. It also reports a line spacing as a symbol rate for several tones or OFDM. See [the dataset scores](docs/dataset.md).
   The type decision needs about 64 symbols and works best at 15 dB and above. Below 10 dB most signals stay unnamed and about 3% get the wrong family. It confuses 64-QAM with 256-QAM, and GFSK with MSK or GMSK. In a bursty recording it looks only at the longest burst. DBPSK/DQPSK are reported as BPSK/QPSK. These figures come from generated signals; one real recording has been checked.
2. The PSD-floor SNR estimate is marked unreliable when the recording does not expose a separable noise-only band. Wideband FSK and multicarrier captures are particularly difficult.
3. `ReceiverSession` gives the same result for any division into chunks, but buffers a bounded window and emits on `flush`. Whole files are handled as overlapping pieces, not by one continuous receiver.
4. BPSK, QPSK, 8PSK, OQPSK, DBPSK, DQPSK, 16/64/256-QAM, 2-FSK, 4-FSK, MSK, GMSK and GFSK are received. Generic CPM and pi/4-DQPSK are not. On fresh generated signals at 15 dB and above, all types except the two large QAMs came out below 1% wrong bits in every case (20 signals each); 64-QAM did in 62% and 256-QAM in 17%, mostly because the noise alone rules it out. About 1.4% of locks still had more than 10% wrong bits, so a lock is not proof of correct bits. OQPSK can slip: one of the test signals at 10 dB with a 50 ppm clock error had 25% wrong bits. The rate may drift by 2% over 262,144 samples; a drift of 30% fails.
5. Carrier acquisition explicitly reports rotational and nonlinear-frequency aliases. A lock does not verify absolute bit mapping unless a carrier/phase reference or later frame evidence resolves it. Frames resolve the rotation of BPSK, QPSK, 8PSK, 16-QAM, 64-QAM and 256-QAM when a frame profile is declared. They also resolve OQPSK, differential encoding, and, without an inner code, a carrier alias. Without a frame profile or a CCSDS profile, a DBPSK signal is still read as BPSK. A frame profile describes one fixed payload length.
6. CCSDS decoding covers the 32-bit marker, Reed-Solomon codes, the 255-bit scrambler and the K=7 inner code at rates 1/2, 2/3, 3/4, 5/6 and 7/8. Turbo and LDPC codes and the newer 131,071-bit scrambler are not supported. The encoders were compared with libfec and GNU Radio, and one real recording, Blue Ghost, has been decoded. The Danuri recording of 7 August 2022 cannot be: its data signal is about 12 dB below the noise per symbol, which no rate-1/2 code can recover, and the analyzer does not separate a subcarrier from its carrier. The older profiles `RS_255_223` and `CONCATENATED_K7_RS_255_223` use a different field and are not the satellite code.
7. The symbol-rate search needs changing data. A signal that repeats a short text without a scrambler can be read at a fraction of its symbol rate.
8. Two real transmitters have been decoded: Intelsat 37e (90 packets with valid CRC-32 out of about 222 bursts; the noise allows roughly 110) and the Blue Ghost Moon lander (939 of about 1,036 frames; most of the missing ones are where its speed changes fastest). When the code cannot tell whether a frame was scrambled, whole-file analysis can show single frames the wrong way; 2 of the 939 were. Set the scrambler if you know it.
9. The displayed confidence was fitted on generated signals. On fresh generated signals it matches how often the type is right; on real recordings this has not been measured.

### Reed--Solomon bounded-distance invariant

For `t=(n-k)/2`, RS minimum distance is `d=2t+1`, so radius-`t` decoding is unique: those Hamming balls are disjoint. The Python re-encode check is redundant after a correct zero-syndrome result and protects only against internal decoder inconsistency, not a reachable decode-time ambiguity; no native gap exists. Native and Python regressions instead protect the real dependency of this argument: the generator polynomial's consecutive BCH-root structure.
