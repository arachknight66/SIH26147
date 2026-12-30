# What the status words mean

The application separates what it has proven from what only looks likely.

| Word | Meaning |
|---|---|
| `CONFIRMED` | Proven by frames: at least two different frames with valid checksums, or corrected Reed-Solomon codewords, and less than 1 chance in 10,000 that random bits would do the same. |
| `HYPOTHESIS_UNVERIFIED` | The best explanation, without proof. A signal type stays here even when the receiver locks. |
| `AMBIGUOUS` | Two explanations fit about equally well. |
| `UNKNOWN` | Nothing supported fits. |
| `INSUFFICIENT_EVIDENCE` | Too few samples or too much noise to say. |
| `COMPLETED`, `FAILED`, `NOT_ATTEMPTED` | Whether a processing step ran. They say nothing about right or wrong. |

**Score** ranks the signal types against each other. It is not a probability.

**Confidence** is a probability, shown for the best-ranked type only: of all signals shown with
90%, about 90 in 100 are named rightly. It was fitted on generated signals of all supported and
several unsupported types in equal numbers, and checked on other generated signals. Real recordings
can differ. DBPSK counts as BPSK, DQPSK as QPSK, and GMSK and GFSK as MSK, because
they look the same until the bits are read.

**Locked** means that the receiver's symbols lie close to the points they should lie on. It does
not say which bits they stand for.

## Messages worth knowing

| Code | Meaning |
|---|---|
| `PHASE_RESOLVED_BY_FRAMES` | Valid frames appear in one reading of the symbols only. The bits are right. |
| `PHASE_SUGGESTED_BY_MARKER` | A marker repeats regularly in one reading. Likely, not proven. |
| `PHASE_CONFLICTING_FRAMES` | More than one reading gives valid frames, so nothing is confirmed. |
| `CONVOLUTIONAL_CODE_CONFIRMED` | The decoded bits, encoded again, match the received ones far better than chance. |
| `CONVOLUTIONAL_CODE_NOT_FOUND` | The bits fit the chosen code no better than random bits do. |
| `CONVOLUTIONAL_SIGN_OPEN` | At rates 3/4 and 5/6, two different messages fit equally well. |
| `CCSDS_SCRAMBLER_OPEN` | The frame corrects with and without the scrambler. Choose the setting if you know it. |
| `LOWER_RANKED_TYPE_LOCKED` | The receiver could not lock on the best-ranked type, but did on this one. |
| `START_OF_FILE_ONLY`, `ONE_BURST_ANALYZED` | Only a part was analyzed. Use the whole-file analysis for the rest. |
| `GNU_RADIO_NOT_USED` | GNU Radio is not installed. The result is the same without it. |
