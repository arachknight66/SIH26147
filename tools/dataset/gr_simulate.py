"""Simulated layer: GNU Radio transmitter and channel blocks.  No radio needed.

Run with a Python that can import GNU Radio.  This file deliberately imports
nothing from this project: pulse shaping, frequency modulation, resampling,
clock drift, carrier drift, multipath, and noise all come from GNU Radio, so an
error in ``generate.py`` cannot repeat itself here.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
from gnuradio import analog, blocks, channels, digital, filter, gr
from gnuradio.filter import firdes, pfb


def waveform(job: dict):
    """Blocks that turn symbols into an oversampled waveform; returns (rails, rate, power)."""
    drive = np.load(job["drive"])
    if job["pulse"] == "cpm":
        rate = 8 if len(np.unique(drive)) == 2 else 32
        kind = analog.cpm.GAUSSIAN if job["bt"] else analog.cpm.LREC
        source = blocks.vector_source_b((drive.astype(np.int8).astype(np.uint8)).tolist(), False)
        return [[source, digital.cpmmod_bc(kind, job["modulation_index"], rate, 4 if job["bt"] else 1, job["bt"] or 0.3)]], rate, 1.0
    rate = 8
    taps = firdes.root_raised_cosine(float(rate), float(rate), 1.0, job["rolloff"], 20 * rate + 1)
    power = float(np.sum(np.square(taps)) / rate)
    if job["label"] != "OQPSK":
        return [[blocks.vector_source_c(drive.astype(complex).tolist(), False), filter.interp_fir_filter_ccf(rate, taps)]], rate, power
    rails = []
    for part, delay in ((drive.real, 0), (drive.imag, rate // 2)):
        rails.append([blocks.vector_source_f(part.astype(float).tolist(), False), filter.interp_fir_filter_fff(rate, taps), blocks.delay(gr.sizeof_float, delay)])
    return rails, rate, power


def run(job: dict) -> None:
    graph = gr.top_block("dataset_simulation")
    rails, rate, power = waveform(job)
    for rail in rails:
        graph.connect(*rail)
    tail = rails[0][-1]
    if len(rails) == 2:
        tail = blocks.float_to_complex()
        graph.connect(rails[0][-1], (tail, 0))
        graph.connect(rails[1][-1], (tail, 1))
    sps = job["samples_per_symbol"]
    # clock_ppm > 0 means the receiver clock runs slow, so symbols appear shorter.
    chain = [pfb.arb_resampler_ccf(sps / rate / (1 + job["clock_ppm"] * 1e-6))]
    seed = job["seed"]
    if job["condition"] != "clean":
        # Independent random walks for the sample clock and the carrier.
        chain.append(channels.sro_model(1.0, 1e-9, 5e-6, seed % 65521))
        chain.append(channels.cfo_model(1.0, 0.02 / sps / math.sqrt(job["samples"]) , 0.01 / sps, (seed + 1) % 65521))
    taps = [1.0 + 0j]
    if job["multipath"]:
        taps = [0j] * (1 + max(int(path[0]) for path in job["multipath"]))
        taps[0] = 1.0 + 0j
        for delay, level_db, phase in job["multipath"]:
            taps[int(delay)] += 10 ** (level_db / 20) * complex(math.cos(phase), math.sin(phase))
    noise = math.sqrt(power * sps / 10 ** (job["esn0_db"] / 10)) if job["esn0_db"] is not None else 0.0
    chain.append(channels.channel_model(noise, job["cfo"], 1.0, taps, (seed + 2) % 65521))
    skip = int(math.ceil(job["skip_symbols"] * sps))
    chain += [blocks.skiphead(gr.sizeof_gr_complex, skip), blocks.head(gr.sizeof_gr_complex, job["samples"]),
              blocks.multiply_const_cc(job["gain"])]
    sink = blocks.file_sink(gr.sizeof_gr_complex, job["output"], False)
    graph.connect(tail, *chain, sink)
    graph.run()


def main() -> int:
    with open(sys.argv[1], encoding="utf-8") as stream:
        jobs = json.load(stream)
    for job in jobs:
        run(job)
    print(json.dumps({"completed": len(jobs), "gnuradio": gr.version()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
