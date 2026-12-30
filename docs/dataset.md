# Signal dataset

The dataset holds signals whose answers are known before the analyzer sees them.
It exists to measure the analyzer, not to train or tune it on the test half.

```
python -m tools.dataset.build plan      # check the plan against the committed lock
python -m tools.dataset.build build     # write data/dataset (about 1 GB, ignored by git)
python -m tools.dataset.build verify    # check every file against its checksum
python -m tools.dataset.score           # score the analyzer on the calibration half
python -m tools.dataset.bits --first 1200000 --count 30  # score the receiver bit by bit
```

## Two independent sources

| Layer | How it is made | What it is for |
| --- | --- | --- |
| Generated | `tools/dataset/generate.py` evaluates the pulse shape directly at each sample instant | Exact truth for any symbol rate, including fractional ones |
| Simulated | `tools/dataset/gr_simulate.py` runs GNU Radio's own modulators, clock, carrier and channel blocks; it imports nothing from this project | Catches mistakes that the generator and the analyzer might share |

A test compares both layers without noise, for all 15 supported types. The
waveforms must match with a similarity above 0.999. The noise level in each
layer and the transmitted bits are tested as well.

## Contents

- 15 supported types: BPSK, QPSK, 8PSK, 16/64/256-QAM, DBPSK, DQPSK, OQPSK,
  2/4/8-FSK, MSK, GMSK and GFSK. Each has 260 held-out and 80 calibration signals.
- 8 types the analyzer should refuse: noise, tone, several tones, OFDM, OFDM with
  repeated symbols, chirp, AM and FM. Each has 50 held-out and 25 calibration signals.
- Signals run from 5 to 30 dB Es/N0. This is the signal-to-noise ratio in a
  bandwidth equal to the symbol rate. Lengths are 4,096, 16,384 or 65,536 samples.
- One third each are clean, have oscillator errors, or also have a channel with echoes.

## Rules

- Each signal is its own session. A hash decides its half, so no session is in both.
- `corpus/dataset_lock.json` fixes the plan. If a recipe changes, raise
  `PLAN_VERSION` and write a new lock; old scores are then not comparable.
- Tune on the calibration half only. Scoring the held-out half needs
  `--open-heldout --reason "..."`, and each use is logged in
  `corpus/heldout_openings.jsonl`.
- Truth sits in a separate directory tree. The scorer passes only samples to the
  analyzer.

## Limits

- Every signal here is synthetic. Agreement between the two layers shows that the
  waveforms are correct, not that real receivers and channels behave like this.
- DBPSK and BPSK have the same waveform, as do DQPSK and QPSK. Only the bit
  mapping differs, so the scorer accepts either name. GMSK is also accepted as MSK.
- The older `tools/corpus/impair.py` interpolates linearly between symbols before
  its pulse filter. Its output has a similarity of 0.970 to a true root-raised-cosine
  waveform. It is unchanged, but it is not used here.

## First score, 2026-12-29

Current analyzer, calibration half, before any fix. The full table is in
`corpus/dataset_baseline.json`. Supported signals are counted at 15 dB and above;
brackets give 95% intervals.

| Measure | Result |
| --- | --- |
| Right family (PSK, QAM or FSK) | 33% of 690 (29 to 36%) |
| Exact type | 13% (11 to 16%) |
| Symbol rate within 2% | 22% (19 to 25%) |
| Symbol rate at 4,096 / 16,384 / 65,536 samples | 34% / 18% / 7% |
| Confident answer (score 0.8 or more) on an unsupported signal | 14.5% of 200 (10 to 20%) |

Longer signals should be easier, because timing resolution improves with length.
Here they get worse. This fits a search grid with a fixed step of 0.05 samples per
symbol, which steps over the narrow peak of a long signal.

## After the new symbol-rate search, 2026-12-29

Same signals, same rules. The full table is in `corpus/dataset_score_symbol_rate.json`.

| Measure | Before | After |
| --- | --- | --- |
| Symbol rate within 2% | 22% | 98.6% of 690 (97.4 to 99.3%) |
| Symbol rate at 4,096 / 16,384 / 65,536 samples | 34% / 18% / 7% | 97% / 100% / 98% |
| Right family | 33% | 57% (53 to 60%) |
| Exact type | 13% | 20% (17 to 24%) |
| Confident answer on an unsupported signal | 14.5% | 4.5% of 200 |

The search was tuned on these signals, so it was also run on 450 supported signals
that are in neither half. At 15 dB and above it was right for 98.2% of 280. On 1,000
windows of plain noise it reported a rate once. The held-out half is still unopened.

What it still gets wrong:

- OQPSK with rectangular pulses is reported at twice its rate. OQPSK with shaped
  pulses is often missed in short windows.
- Several tones and OFDM give strong lines at their tone spacing, and these are
  reported as a symbol rate.

## After the new signal-type decision, 2026-12-29

Same signals, same rules. The full table is in `corpus/dataset_score_modulation.json`.

| Measure (15 dB and above) | First baseline | After symbol rate | After signal type |
| --- | --- | --- | --- |
| Right family | 33% | 57% | 99.3% of 690 (98.3 to 99.8%) |
| Exact type | 13% | 20% | 89% (86 to 91%) |
| Confident answer on an unsupported signal | 14.5% | 4.5% | 0 of 200 |

The decision was tuned on half of these signals, so it was also run on batches that are
in neither half (`make_recipe` indexes, 40 per type). A batch at 980000 gave 96.7% and
exposed square-pulse PSK being read as FSK. After that fix an untouched batch at 990000
gave the right family for 99.7% of 358 signals at 15 dB and above. One of 320
unsupported signals got a name (several tones, called QAM and marked ambiguous). The
held-out half is still unopened.

On the fresh batch, with less signal: 90% right family at 10 to 15 dB (1.6% wrong, the
rest unnamed) and 41% at 5 to 10 dB (3.4% wrong, the rest unnamed).

Real signal: the Intelsat 37e recording, published as QPSK, was checked at 24 positions.
At 16,384 samples 20 read QPSK, 2 were left unnamed and 2 read QAM marked ambiguous. At
65,536 samples 18 read QPSK, 2 BPSK, 2 QAM (ambiguous) and 2 unnamed. This recording was
used to develop the burst and drift handling, so it is not independent evidence.

What it still gets wrong:

- 64-QAM and 256-QAM are often swapped, and 16-QAM is sometimes called 256-QAM.
- GFSK is mostly reported as MSK or GMSK. With a modulation index of one half these are
  nearly the same waveform. 2-FSK at that index is exactly MSK. The table counts both
  as wrong.
- Short, shaped OQPSK signals are missed or read as GMSK.
- DBPSK and DQPSK are reported as BPSK and QPSK. The waveforms are identical.

## Receiver, bit by bit, 2026-12-29

The receiver is given the true type and the symbol rate that the analyzer measured. A
constant phase ambiguity is not counted as an error, because only a frame marker can
remove it. Signals: `make_recipe` indexes 1200000 to 1200029 for the 13 types that the
receiver supports. They are in neither half and were not used for tuning. The full table
is in `corpus/dataset_score_bits.json`. All rows but the last are at 15 dB and above.

| Measure | Old receiver | New receiver |
| --- | --- | --- |
| Under 1% wrong bits | 50% of 230 (44 to 56%) | 87% (82 to 91%) |
| Same, where plain noise allows under 0.1% | 45% of 181 | 92% |
| 16-QAM / 8PSK / QPSK / OQPSK | 31 / 0 / 32 / 11% | 100 / 88 / 100 / 89% |
| 64-QAM / 256-QAM | 17 / 0% | 44 / 12% |
| Locks with more than 10% wrong bits (all levels) | 129 of 247 | 6 of 290 |

With less signal: 64% of 94 at 10 to 15 dB (was 20%) and 17% of 66 at 5 to 10 dB (was 6%).

Tuning used indexes 1000000 to 1000029 and 1100000 to 1100029. A first run on the second
batch exposed wrong carrier choices, so that batch is no longer independent. The held-out
half is still unopened.

What it still gets wrong:

- 64-QAM and 256-QAM, above all in short windows. In 4 of 18 and 11 of 17 cases plain
  noise already causes more than 1% errors in an ideal receiver.
- 8PSK with echoes in 4,096 samples: two cases locked onto a wrong carrier.
- One 8-FSK signal got twice its symbol rate, and one OQPSK signal got no rate.
- GMSK and GFSK are not supported and were not scored.
