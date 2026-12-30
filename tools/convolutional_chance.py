"""How well random bits fit the convolutional code. Source of CHANCE_MISMATCH in fec_convolutional.py."""
from __future__ import annotations

import numpy as np

from signal_analysis.fec_convolutional import PUNCTURING, Alignment, fit_to_code


def main() -> None:
    rng = np.random.default_rng(20261230)
    for rate in PUNCTURING:
        values = [fit_to_code(rng.normal(size=4096), Alignment(rate))[0] for _ in range(400)]
        print(f"{rate}: {np.mean(values):.4f} (spread {np.std(values):.4f})")


if __name__ == "__main__":
    main()
