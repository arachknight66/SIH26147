# User guide

The application takes a recording of a radio signal, finds out what kind of signal it is,
turns it back into bits, and looks for frames whose checksums prove that the bits are right.
It works offline, on files.

## Install

Installers and wheels are built for Linux and Windows by the *Packages* workflow.

* **Application folder:** unpack `sih26147-linux` or `sih26147-windows` and start
  `sih26147-gui`. Python is not needed.
* **Python wheel** (Python 3.11 or newer): `pip install "sih26147_signal_analysis-….whl[gui]"`,
  then run `sih26147-gui` or `sih26147`.
* **From source:** `uv sync --extra gui`, then `uv run sih26147-gui`. This needs a C++20 compiler.

GNU Radio is optional. It is needed only to filter, shift or resample a raw recording before
the analysis (`--gnuradio-preprocess`).

## First run: the sample

In the window, press **Open the sample recording**. After a moment the panel shows QPSK and
eight confirmed frames: the first view covers one burst. Press **Analyze whole file…**
and confirm the range. A table with 24 confirmed frames appears.

The same from the command line:

```bash
sih26147 --sample --output text
```

The last lines must say `Frames: 24 confirmed`. Each payload is the text
`Sample frame 01 of 24` and so on, in hexadecimal.

## Your own recording

| File | What to give |
|---|---|
| WAV with I and Q as left and right | choose *Complex I/Q pair*, or `--wav-stereo-mode stereo_iq` |
| SigMF | open the `.sigmf-meta` file; the data file must lie next to it |
| Raw samples | number format, byte order, I/Q order and sample rate; the file does not contain them |

A wrong sample rate scales every frequency and symbol rate, but does not hurt the decoding.

**Open File…** analyzes the start of a recording (262,144 samples), which is enough to name the
signal. **Analyze whole file…** or `--whole-file` decodes all of it: it skips pauses,
cuts the rest into pieces, and judges the frames of all pieces together. A stopped job goes on
where it was if you give it a progress file:

```bash
sih26147 capture.wav --wav-stereo-mode stereo_iq --whole-file \
  --frame-profiles profiles.json --resume job.jsonl > report.json
```

`--start` and `--end` select a part by sample number.

## Frame profiles

Without a declared frame the application can name the signal and show bits, but it cannot know
whether they are right: a phase-modulated signal looks the same after a turn, and each turn
gives other bits. A frame with a marker and a checksum settles that. Describe it in the window
with **Configure frame profile…**, or in a file:

```json
[
  {
    "header_name": "MY_FRAME",
    "header_hex": "1ACFFC1D",
    "payload_bytes": 32,
    "crc_name": "CRC-16/CCITT-FALSE",
    "scrambler": "CCSDS_8"
  }
]
```

| Key | Meaning |
|---|---|
| `header_name` | a name, or a built-in marker such as `CCSDS_ASM_32` |
| `header_hex` | your own marker, 2 to 32 bytes; not for built-in markers |
| `payload_bytes` or `payload_bits` | fixed length between marker and checksum |
| `crc_name` | `CRC-8`, `CRC-16/CCITT-FALSE`, `CRC-16/IBM`, `CRC-32/IEEE`, `CRC-32/IEEE-MSB` |
| `scrambler` | optional: `CCSDS_8` or `CCSDS_17`, starting right after the marker |
| `scrambler_skip_bits` | optional: how much of the sequence is used up before the payload |
| `minimum_valid_frames` | optional, at least 2 |

Frames of several lengths need one profile for each length. `fixtures/intelsat37e_profiles.json`
is a real example: packets from a satellite link.

For satellite telemetry (CCSDS), choose a *Satellite* code instead. It needs no profile,
because the error-correcting code itself proves the frame.

## Reading the result

See [what the status words mean](status_labels.md) and
[which signals are supported](supported_signals.md).

## When nothing is found

* **No signal type:** the signal may be weaker than about 8 dB, off the supported list, or share
  the recording with another one. Select a part with only this signal.
* **A type but no frames:** check marker, payload length and checksum. A payload length that
  is off by one byte gives no valid frame at all.
* **Confirmed in some places only:** expected in noise. One wrong bit spoils a checksum.
* **Unscrambled text or idle patterns:** strongly repeating data can hide the symbol rate.

## Report a wrong result

Use the *Wrong result* form of the issue tracker. Attach the saved report: it holds the
application version, the settings, and what was covered, but no samples. It does contain the
file's path and the decoded payloads, so read it before you share it. Say what the signal really
was and how you know.
