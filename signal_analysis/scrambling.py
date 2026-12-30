"""Additive scramblers: fixed sequences that a transmitter adds to its bits, restarted with every frame."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

# Taps are the earlier output bits whose sum gives the next one. CCSDS 131.0-B-5 defines
# both sequences: h(x) = x^8 + x^7 + x^5 + x^3 + 1, and h(x) = x^17 + x^14 + 1.
_SEQUENCES = {
    "CCSDS_8": ((8, 5, 3, 1), (1,) * 8),
    "CCSDS_17": ((17, 3), tuple(0x18E38 >> i & 1 for i in range(17))),
}
NAMES = tuple(_SEQUENCES)


@lru_cache(maxsize=None)
def _period(name: str) -> np.ndarray:
    try:
        taps, start = _SEQUENCES[name]
    except KeyError as exc:
        raise ValueError(f"unknown scrambler {name}; choose one of {', '.join(NAMES)}") from exc
    order, bits = len(start), list(start)
    while len(bits) < 2**order - 1:
        value = 0
        for tap in taps:
            value ^= bits[-tap]
        bits.append(value)
    sequence = np.array(bits, dtype=np.uint8)
    sequence.setflags(write=False)
    return sequence


def scrambling_bits(name: str, count: int, skip: int = 0) -> np.ndarray:
    """`count` bits of the sequence, after the first `skip` bits of it."""
    period = _period(str(name).upper())
    return np.take(period, np.arange(skip, skip + count), mode="wrap")
