"""Write the sample recording that ships with the application, so that a first run has something to decode."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from signal_analysis.crc_search import compute_crc_bitwise, crc_algorithm
from signal_analysis.scrambling import scrambling_bits

from .dataset.generate import constellation, rrc

FOLDER = Path(__file__).resolve().parents[1] / "signal_analysis" / "samples"
PROFILE = {"header_name": "CCSDS_ASM_32", "payload_bytes": 32, "crc_name": "CRC-16/CCITT-FALSE", "scrambler": "CCSDS_8"}
MARKER = np.unpackbits(np.frombuffer(bytes.fromhex("1ACFFC1D"), np.uint8))


def main() -> None:
    rng = np.random.default_rng(26147)
    crc = crc_algorithm(PROFILE["crc_name"])
    sps, rate = 5.3, 48_000
    parts = [np.zeros(3000, complex)]
    for burst in range(3):
        bits = [rng.integers(0, 2, 160, dtype=np.uint8)]
        for frame in range(8):
            text = f"Sample frame {burst * 8 + frame + 1:02d} of 24".ljust(PROFILE["payload_bytes"]).encode()
            payload = np.unpackbits(np.frombuffer(text, np.uint8))
            check = np.unpackbits(np.frombuffer(int(compute_crc_bitwise(payload, crc)).to_bytes(2, "big"), np.uint8))
            sent = np.concatenate([payload, check])
            # Plain text repeats too much to look like a signal. Real links scramble it too.
            bits += [MARKER, sent ^ scrambling_bits(PROFILE["scrambler"], sent.size)]
        bits.append(rng.integers(0, 2, 160, dtype=np.uint8))
        points, labels = constellation("QPSK")
        order = np.empty(4, int)
        order[labels @ [2, 1]] = np.arange(4)
        symbols = points[order[np.concatenate(bits).reshape(-1, 2) @ [2, 1]]]
        time = np.arange(int((symbols.size + 16) * sps)) / sps - 8
        near, signal = np.round(time).astype(int), np.zeros(time.size, complex)
        for shift in range(-8, 9):
            at = near + shift
            good = (at >= 0) & (at < symbols.size)
            signal[good] += symbols[at[good]] * rrc(time[good] - at[good], 0.35)
        parts += [signal * np.exp(1j * (rng.uniform(0, 6) + 2 * np.pi * 0.004 * np.arange(time.size))), np.zeros(3000, complex)]
    samples = np.concatenate(parts)
    samples += np.sqrt(sps * 10**-1.6 / 2) * (rng.normal(size=(samples.size, 2)) @ [1, 1j])
    scaled = np.round(np.stack([samples.real, samples.imag], 1) / 4 * 32767).clip(-32768, 32767).astype("<i2")
    FOLDER.mkdir(exist_ok=True)
    wavfile.write(FOLDER / "sample.wav", rate, scaled)
    (FOLDER / "sample_profiles.json").write_text(json.dumps([PROFILE], indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
