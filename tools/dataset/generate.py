"""Generated layer: signals synthesised directly from their defining equations.

Pulses are evaluated at the exact, generally non-integer, sampling instants, so
no resampler is involved.  The simulated layer (``gr_simulate.py``) reaches the
same waveforms by a different route and is used to check this one.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import erf

from .recipes import BITS, CPM, LINEAR, UNSUPPORTED

SPAN = 10  # pulse half-length in symbols


def _gray(value: int) -> int:
    return value ^ (value >> 1)


def _bits_of(value: int, width: int) -> list[int]:
    return [(value >> (width - 1 - k)) & 1 for k in range(width)]


def constellation(label: str) -> tuple[np.ndarray, np.ndarray]:
    """Unit-power points and their bit labels, in the receiver's documented mapping."""
    if label in ("BPSK", "DBPSK"):
        return np.array([-1.0 + 0j, 1.0 + 0j]), np.array([[0], [1]])
    if label in ("QPSK", "OQPSK", "DQPSK"):
        return np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]) / math.sqrt(2), np.array([[1, 1], [0, 1], [0, 0], [1, 0]])
    if label == "8PSK":
        return np.exp(2j * np.pi * np.arange(8) / 8), np.array([_bits_of(_gray(k), 3) for k in range(8)])
    side = {"16-QAM": 4, "64-QAM": 8, "256-QAM": 16}[label]
    width = int(math.log2(side))
    points, labels = [], []
    for row in range(side):
        for column in range(side):
            points.append(complex(2 * column - side + 1, side - 1 - 2 * row))
            pair = zip(_bits_of(_gray(row), width), _bits_of(_gray(column), width))
            labels.append([bit for both in pair for bit in both])
    points = np.array(points)
    return points / np.sqrt(np.mean(np.abs(points) ** 2)), np.array(labels)


def symbol_count(recipe: dict) -> int:
    return int(math.ceil(recipe["samples"] / recipe["samples_per_symbol"] * 1.001)) + 4 * SPAN + 8


def draw_symbols(recipe: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(bits, drive)``.

    ``drive`` holds complex points for linear modulation and odd integers
    (+/-1, +/-3, ...) for continuous-phase modulation.  The first ``SPAN``
    symbols precede the recording.
    """
    label = recipe["label"]
    rng = np.random.default_rng([recipe["seed"], 1])
    width = BITS[label]
    index = rng.integers(0, 2**width, symbol_count(recipe))
    if label in CPM:
        labels = np.array([_bits_of(_gray(k), width) for k in range(2**width)])
        return labels[index].astype(np.uint8), (2 * index - (2**width - 1)).astype(np.int8)
    if label in ("DBPSK", "DQPSK"):
        # Information is carried by the phase step: Gray-coded multiples of pi or pi/2.
        labels = np.array([_bits_of(_gray(k), width) for k in range(2**width)])
        start = 1.0 if width == 1 else np.exp(1j * np.pi / 4)
        phase = np.cumsum(index) % 2**width
        return labels[index].astype(np.uint8), start * np.exp(2j * np.pi * phase / 2**width)
    points, labels = constellation(label)
    return labels[index].astype(np.uint8), points[index]


def rrc(t: np.ndarray, rolloff: float) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    out = np.empty_like(t)
    zero = np.abs(t) < 1e-9
    edge = np.abs(np.abs(4 * rolloff * t) - 1) < 1e-7
    rest = ~(zero | edge)
    out[zero] = 1 - rolloff + 4 * rolloff / np.pi
    out[edge] = rolloff / math.sqrt(2) * ((1 + 2 / np.pi) * math.sin(np.pi / (4 * rolloff)) + (1 - 2 / np.pi) * math.cos(np.pi / (4 * rolloff)))
    u = t[rest]
    out[rest] = (np.sin(np.pi * u * (1 - rolloff)) + 4 * rolloff * u * np.cos(np.pi * u * (1 + rolloff))) / (np.pi * u * (1 - (4 * rolloff * u) ** 2))
    return out


def raised_cosine(t: np.ndarray, rolloff: float) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    denominator = 1 - (2 * rolloff * t) ** 2
    edge = np.abs(denominator) < 1e-7
    safe = np.where(edge, 1.0, denominator)
    return np.where(edge, np.pi / 4 * np.sinc(1 / (2 * rolloff)), np.sinc(t) * np.cos(np.pi * rolloff * t) / safe)


def _linear(drive: np.ndarray, time: np.ndarray, pulse: str, rolloff: float | None) -> np.ndarray:
    base = np.floor(time).astype(int)
    if pulse == "rect":
        return drive[base]
    shape = rrc if pulse == "rrc" else raised_cosine
    out = np.zeros(time.size, complex)
    for offset in range(-SPAN + 1, SPAN + 1):
        position = base + offset
        out += drive[np.clip(position, 0, drive.size - 1)] * shape(time - position, rolloff)
    return out


def _cpm_phase(drive: np.ndarray, time: np.ndarray, index_h: float, bt: float | None) -> np.ndarray:
    """Phase of a continuous-phase signal; the phase pulse rises from 0 to 1/2."""
    if bt is None:
        base = np.floor(time).astype(int)
        total = np.concatenate([[0], np.cumsum(drive.astype(float))])
        return np.pi * index_h * (total[base] + drive[base] * (time - base))
    slope = 2 * np.pi * bt / math.sqrt(math.log(2))

    def ramp(x: np.ndarray) -> np.ndarray:  # integral of the Gaussian step response
        return x * 0.5 * (1 + erf(slope * x / math.sqrt(2))) + np.exp(-((slope * x) ** 2) / 2) / (slope * math.sqrt(2 * np.pi))

    reach = 4
    centre = time - 0.5  # symbol k occupies [k, k+1)
    base = np.floor(time).astype(int)
    total = np.concatenate([[0], np.cumsum(drive.astype(float))])
    phase = 0.5 * total[np.clip(base - reach, 0, drive.size)]
    for offset in range(-reach, reach + 1):
        position = base + offset
        valid = (position >= 0) & (position < drive.size)
        x = centre - position
        phase = phase + np.where(valid, drive[np.clip(position, 0, drive.size - 1)], 0) * 0.5 * (ramp(x + 0.5) - ramp(x - 0.5))
    return 2 * np.pi * index_h * phase


def modulate(recipe: dict, drive: np.ndarray) -> np.ndarray:
    """Noise-free waveform, including the transmitter/receiver clock mismatch."""
    n = np.arange(recipe["samples"], dtype=float)
    time = SPAN + recipe["timing_offset"] + n * (1 + recipe["clock_ppm"] * 1e-6) / recipe["samples_per_symbol"]
    if recipe["label"] in CPM:
        return np.exp(1j * _cpm_phase(drive, time, recipe["modulation_index"], recipe["bt"]))
    if recipe["label"] == "OQPSK":
        in_phase = _linear(drive.real, time, recipe["pulse"], recipe["rolloff"]).real
        return in_phase + 1j * _linear(drive.imag, time - 0.5, recipe["pulse"], recipe["rolloff"]).real
    return _linear(drive, time, recipe["pulse"], recipe["rolloff"])


def _unsupported(recipe: dict, rng: np.random.Generator) -> np.ndarray:
    n = np.arange(recipe["samples"])
    kind = recipe["label"]
    if kind == "noise":
        return np.zeros(n.size, complex)
    if kind == "tone":
        return np.exp(2j * np.pi * rng.uniform(-0.3, 0.3) * n)
    if kind == "multitone":
        tones = rng.uniform(-0.35, 0.35, int(rng.integers(3, 9)))
        return sum(np.exp(2j * np.pi * (f * n + rng.uniform())) for f in tones)
    if kind.startswith("ofdm"):
        size = int(rng.choice([64, 128, 256]))
        prefix = size // int(rng.choice([4, 8, 16]))
        used = np.arange(-int(size * 0.4), int(size * 0.4) + 1)
        used = used[used != 0]
        blocks = n.size // (size + prefix) + 2
        count = 1 if kind == "ofdm-repeated" else blocks
        grid = np.zeros((count, size), complex)
        grid[:, used % size] = constellation(str(rng.choice(["QPSK", "16-QAM"])))[0][rng.integers(0, 4, (count, used.size))]
        body = np.fft.ifft(grid, axis=1) * size
        frame = np.hstack([body[:, -prefix:], body])
        return np.tile(frame, (blocks // count, 1)).ravel()[: n.size]
    if kind == "chirp":  # LoRa-like: cyclically shifted linear chirps
        length = 2 ** int(rng.integers(7, 11)) * 2
        shifts = rng.integers(0, length, n.size // length + 1)
        position = (n % length + shifts[n // length]) % length
        return np.exp(2j * np.pi * np.cumsum(0.5 * (position / length - 0.5)))
    cutoff = rng.uniform(0.004, 0.02)
    message = np.convolve(rng.normal(size=n.size + 1024), np.hanning(int(2 / cutoff)), "same")[512 : 512 + n.size]
    message /= np.std(message)
    if kind == "am":
        return (1 + 0.3 * np.clip(message, -3, 3)).astype(complex)
    return np.exp(2j * np.pi * np.cumsum(rng.uniform(0.02, 0.08) * message))


def synthesise(recipe: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return ``complex64`` samples and the truth arrays for one generated case."""
    rng = np.random.default_rng([recipe["seed"], 2])
    n = np.arange(recipe["samples"], dtype=float)
    truth: dict[str, np.ndarray] = {}
    if recipe["label"] in UNSUPPORTED:
        signal = _unsupported(recipe, rng)
        per_sample = 10 ** (recipe["esn0_db"] / 10)
        power = float(np.mean(np.abs(signal) ** 2)) or 1.0
    else:
        bits, drive = draw_symbols(recipe)
        truth = {"bits": bits, "drive": drive}
        signal = modulate(recipe, drive)
        power = float(np.mean(np.abs(signal) ** 2))
        per_sample = 10 ** (recipe["esn0_db"] / 10) / recipe["samples_per_symbol"]
        direct = signal
        for delay, level_db, phase in recipe["multipath"]:
            signal = signal + 10 ** (level_db / 20) * np.exp(1j * phase) * np.concatenate([np.zeros(delay), direct[:-delay]])
        wander = np.cumsum(rng.normal(0, recipe["phase_noise"], n.size)) if recipe["phase_noise"] else 0.0
        signal = signal * np.exp(1j * (recipe["phase"] + np.pi * recipe["cfo_drift"] * n**2 + wander))
    signal = signal * np.exp(2j * np.pi * recipe["cfo"] * n)
    noise = rng.normal(size=n.size) + 1j * rng.normal(size=n.size)
    signal = signal / math.sqrt(power) + noise * math.sqrt(0.5 / per_sample)
    if recipe["condition"] == "channel" and recipe["bits"]:
        skew = math.radians(recipe["iq_phase_deg"])
        real = signal.real * 10 ** (recipe["iq_gain_db"] / 20)
        signal = real + 1j * (signal.imag * math.cos(skew) + signal.real * math.sin(skew)) + complex(*recipe["dc"])
        full_scale = 4 * math.sqrt(np.mean(np.abs(signal) ** 2) / 2)
        steps = 2 ** (recipe["bits"] - 1) - 1
        quantise = lambda v: np.clip(np.rint(v / full_scale * steps), -steps - 1, steps) / steps * full_scale
        signal = quantise(signal.real) + 1j * quantise(signal.imag)
    return np.ascontiguousarray(signal * recipe["gain"], dtype=np.complex64), truth


__all__ = ["constellation", "draw_symbols", "modulate", "synthesise", "LINEAR"]
