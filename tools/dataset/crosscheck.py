"""Compare the generator with GNU Radio on identical symbols.

Both routes are run without noise or impairments.  After removing delay, gain,
and phase, the two waveforms must agree.  Agreement means a mistake would have
to exist independently in both implementations.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np

from .build import simulate
from .generate import draw_symbols, modulate
from .recipes import SUPPORTED, make_recipe


def ideal(label: str, index: int = 0, samples: int = 8192) -> dict:
    recipe = make_recipe("simulated", label, index)
    recipe.update(samples=samples, condition="clean", esn0_db=None, gain=1.0, cfo=0.0, clock_ppm=0.0, multipath=[], timing_offset=0.0)
    return recipe


def similarity(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Best normalised correlation over sub-sample delay, and that delay."""
    size = 2 * a.size
    cross = np.fft.fft(a, size) * np.conj(np.fft.fft(b, size))
    coarse = int(np.argmax(np.abs(np.fft.ifft(cross))))
    coarse = coarse - size if coarse > size // 2 else coarse
    n = np.arange(200, a.size - 200)
    freq = np.fft.fftfreq(b.size)
    spectrum = np.fft.fft(b)
    best = (0.0, 0.0)
    centre, step = float(coarse), 0.25
    for _ in range(5):
        for delay in centre + step * np.arange(-5, 6):
            moved = np.fft.ifft(spectrum * np.exp(-2j * np.pi * freq * delay))[n]
            score = abs(np.vdot(moved, a[n])) / np.sqrt(np.vdot(moved, moved).real * np.vdot(a[n], a[n]).real)
            best = max(best, (float(score), float(delay)))
        centre, step = best[1], step / 5
    return best


def crosscheck(labels: tuple[str, ...] = SUPPORTED, cases: int = 1) -> dict[str, float]:
    recipes = [ideal(label, index) for label in labels for index in range(cases)]
    worst: dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="sih26147-crosscheck-") as folder:
        outputs = [Path(folder) / f"{k}.cf32" for k in range(len(recipes))]
        simulate(recipes, outputs)
        for recipe, output in zip(recipes, outputs):
            theirs = np.fromfile(output, "<c8").astype(complex)
            ours = modulate(recipe, draw_symbols(recipe)[1])
            worst[recipe["label"]] = min(worst.get(recipe["label"], 1.0), similarity(ours, theirs)[0])
    return worst


if __name__ == "__main__":
    print(json.dumps(crosscheck(cases=3), indent=2))
