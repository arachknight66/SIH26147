"""Whole recordings: every frame found once, exact coverage, and jobs that stop and go on."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from signal_analysis.native import new_cancellation_token
from signal_analysis.loaders import RawIQConfig
from signal_analysis.sources import open_raw_iq_source, open_wav_source
from signal_analysis.whole_file import analyze_whole_file, find_activity, find_pieces
from signal_analysis.workflow import AnalysisRequest, load_recording
from tests.test_mapping import PROFILE, _framed_bits, _recording

INTELSAT = Path("data/zenodo-13371136-intelsat37e/gr4-packet-modem-intelsat37e-test.wav")
CONFIG = {"frame_profiles": [PROFILE]}


def _source(path, samples):
    np.asarray(samples, dtype=np.complex64).tofile(path)
    return open_raw_iq_source(path, RawIQConfig("complex64", "IQ", "little", 1000.0, 0.0))


@pytest.fixture(scope="module")
def continuous(tmp_path_factory):
    """150 frames without a pause: 60 thousand symbols need several windows of 65,536 samples."""
    rng = np.random.default_rng(3)
    recording = _recording("QPSK", _framed_bits(rng, frames=150), 0.7, rng, cfo=0.002)
    return _source(tmp_path_factory.mktemp("whole") / "continuous.iq", recording.samples)


@pytest.fixture(scope="module")
def bursts(tmp_path_factory):
    """Six bursts of three frames, each at its own phase and frequency, in a quiet recording."""
    rng = np.random.default_rng(4)
    parts = []
    for _ in range(6):
        parts += [np.zeros(4000), _recording("QPSK", _framed_bits(rng, frames=3), rng.uniform(0, 6), rng,
                                             cfo=rng.uniform(-0.004, 0.004)).samples]
    samples = np.concatenate([*parts, np.zeros(4000)])
    noise = rng.normal(size=(samples.size, 2)) @ [1, 1j]
    return _source(tmp_path_factory.mktemp("whole") / "bursts.iq", samples + 0.02 * noise)


def test_window_size_does_not_change_the_frames(continuous):
    reports = [analyze_whole_file(continuous, CONFIG, window=window).report for window in (32_768, 65_536, 262_144)]
    size = continuous.description.sample_count
    for report in reports:
        assert report["confirmed_frames"] == len(report["frames"]) == 150
        assert report["coverage"]["decoded"] + report["coverage"]["without_signal"] == size
        assert report["coverage"]["complete"]
    assert reports[0]["coverage"]["pieces"] > reports[2]["coverage"]["pieces"]
    payloads = [[frame["payload_hex"] for frame in report["frames"]] for report in reports]
    assert payloads[0] == payloads[1] == payloads[2]


def test_bursts_with_their_own_phase_and_frequency_are_pooled(bursts):
    report = analyze_whole_file(bursts, CONFIG).report
    assert report["coverage"]["pieces"] == 6
    assert report["confirmed_frames"] == len(report["frames"]) == 18
    assert report["coverage"]["without_signal"] > 20_000


def test_frames_with_wrong_checksums_are_not_confirmed(tmp_path):
    rng = np.random.default_rng(5)
    samples = _recording("QPSK", _framed_bits(rng, frames=60, checksum=False), 0.7, rng).samples
    assert analyze_whole_file(_source(tmp_path / "bad.iq", samples), CONFIG).report["confirmed_frames"] == 0


def test_noise_gives_no_signal_and_no_frames(tmp_path):
    noise = np.random.default_rng(6).normal(size=(100_000, 2)) @ [1, 1j]
    report = analyze_whole_file(_source(tmp_path / "noise.iq", noise), CONFIG).report
    assert report["signal"] is None and report["frames"] == []


def test_a_part_of_the_recording(continuous):
    report = analyze_whole_file(continuous, CONFIG, start=20_000, end=60_000).report
    assert report["coverage"]["selected"] == [20_000, 60_000]
    assert 20 < report["confirmed_frames"] < 40
    assert all(20_000 <= frame["sample"] < 60_000 for frame in report["frames"])
    with pytest.raises(ValueError, match="no samples"):
        analyze_whole_file(continuous, CONFIG, start=10**9)


class _StopAfter:
    def __init__(self, token, pieces):
        self.token, self.pieces = token, pieces

    def update(self, done, total):
        if done >= self.pieces:
            self.token.cancel()


def test_a_stopped_job_goes_on_and_ends_with_the_same_report(bursts, tmp_path):
    whole = analyze_whole_file(bursts, CONFIG).report
    token = new_cancellation_token()
    stopped = analyze_whole_file(bursts, CONFIG, resume=tmp_path / "job", cancellation=token, progress=_StopAfter(token, 9), workers=1)
    assert stopped.execution_status.value == "CANCELLED"
    assert not stopped.report["coverage"]["complete"]
    lines = (tmp_path / "job").read_text().splitlines()
    assert 6 < len(lines) < 14
    # The job may have been killed in the middle of a line.
    (tmp_path / "job").write_text("\n".join([*lines, lines[-1][:40]]))
    assert analyze_whole_file(bursts, CONFIG, resume=tmp_path / "job").report == whole
    with pytest.raises(ValueError, match="other settings"):
        analyze_whole_file(bursts, {}, resume=tmp_path / "job")


def test_activity_needs_two_clear_levels():
    rng = np.random.default_rng(7)
    noise = rng.chisquare(128, 2000) / 128
    assert find_activity(noise).all()
    burst = noise.copy()
    burst[500:900] *= 10
    assert abs(find_activity(burst).sum() - 400) <= 4
    pieces = find_pieces(find_activity(burst), 0, 2000 * 64, 8192, 1000)
    assert all(b - a <= 8192 for a, b in pieces)
    assert all(before[1] - after[0] == 1000 for before, after in zip(pieces, pieces[1:]))


def test_only_the_start_of_a_large_file_is_loaded(tmp_path):
    path = tmp_path / "large.iq"
    with path.open("wb") as handle:
        handle.truncate(8 * 3_000_000)
    recording = load_recording(AnalysisRequest(path=path, raw_iq_config=RawIQConfig("complex64", "IQ", "little", 1000.0, 0.0)))
    assert len(recording.samples) == 1_048_576
    assert "START_OF_FILE_ONLY" in [d.code for d in recording.diagnostics]


@pytest.mark.skipif(not INTELSAT.exists(), reason="the Intelsat recording is not in this copy")
def test_real_satellite_packets_from_the_command_line():
    """Published recording of ICMP pings over Intelsat 37e. Each payload carries its own IPv4 header checksum."""
    out = subprocess.run(
        [sys.executable, "-m", "signal_analysis.cli", str(INTELSAT), "--wav-stereo-mode", "stereo_iq", "--whole-file",
         "--frame-profiles", "fixtures/intelsat37e_profiles.json"], capture_output=True, text=True, check=True).stdout
    report = json.loads(out)[str(INTELSAT)]
    assert report["signal"]["label"] == "QPSK"
    assert report["signal"]["symbol_rate_hz"] == pytest.approx(125.0, rel=1e-3)
    assert report["confirmed_frames"] >= 80
    for frame in report["frames"]:
        packet = bytes.fromhex(frame["payload_hex"])
        assert sum(int.from_bytes(packet[i:i + 2], "big") for i in range(0, 20, 2)) % 0xFFFF == 0
        assert packet[12:20] == bytes([192, 168, 10, 1, 192, 168, 10, 2])
