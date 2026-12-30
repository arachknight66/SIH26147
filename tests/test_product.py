"""Things a user relies on: the sample, running without GNU Radio, frame profile files, the whole-file window."""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import time

import numpy as np
import pytest

from signal_analysis import workflow
from signal_analysis.confidence import confidence
from signal_analysis.analysis import analyze_modulation
from signal_analysis.framing import read_frame_profiles
from signal_analysis.models import HypothesisStatus
from signal_analysis.pipeline import run_full_pipeline
from signal_analysis.release import SAMPLE
from signal_analysis.scrambling import scrambling_bits
from tests.test_mapping import PROFILE, _framed_bits, _recording

SENT = [f"Sample frame {number:02d} of 24" for number in range(1, 25)]


def _texts(report):
    return [bytes.fromhex(frame["payload_hex"]).decode().strip() for frame in report["frames"] if frame["status"] == "CONFIRMED"]


def test_the_sample_decodes_from_the_command_line():
    out = subprocess.run([sys.executable, "-m", "signal_analysis.cli", "--sample"], capture_output=True, text=True, check=True).stdout
    report, = json.loads(out).values()
    assert _texts(report) == SENT
    assert report["application_version"] and report["report_version"] == 1


def test_analysis_works_without_gnu_radio(monkeypatch):
    missing = dataclasses.replace(workflow.gnuradio_runtime(), available=False)
    monkeypatch.setattr(workflow, "gnuradio_runtime", lambda: missing)
    outcome = workflow.run_production_analysis(workflow.AnalysisRequest(
        path=SAMPLE, wav_stereo_mode="stereo_iq",
        pipeline_config={"frame_profiles": read_frame_profiles(SAMPLE.with_name("sample_profiles.json"))}))
    assert "GNU_RADIO_NOT_USED" in [d.code for d in outcome.recording.diagnostics]
    # The sample has pauses, so the first view shows one of its bursts.
    assert "ONE_BURST_ANALYZED" in [d.code for d in outcome.pipeline_result.diagnostics]
    assert outcome.pipeline_result.top_hypothesis.label == "QPSK"
    assert outcome.pipeline_result.confirmed_frames == 8


@pytest.mark.parametrize("change,message", [
    ({"crc_name": "CRC-5"}, "unsupported CRC"), ({"payload_bits": 0}, "positive"),
    ({"header_name": "NOPE"}, "unknown marker"), ({"scrambler": "NOPE"}, "unknown scrambler"),
])
def test_a_wrong_profile_file_is_refused_with_its_reason(tmp_path, change, message):
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps([PROFILE, {**PROFILE, **change}]))
    with pytest.raises(ValueError, match=f"profile 2: .*{message}"):
        read_frame_profiles(path)


def test_scrambled_frames_are_shown_as_sent():
    rng = np.random.default_rng(1)
    bits = _framed_bits(rng, frames=10)
    frames = bits.reshape(10, -1).copy()
    plain = {np.packbits(frame[32:-16]).tobytes() for frame in frames}
    frames[:, 32:] ^= scrambling_bits("CCSDS_17", frames.shape[1] - 32, 5)
    result = run_full_pipeline(_recording("QPSK", frames.ravel(), 1.0, rng), {
        "frame_profiles": [{**PROFILE, "scrambler": "CCSDS_17", "scrambler_skip_bits": 5}]})
    assert result.frame_structure.status is HypothesisStatus.CONFIRMED
    assert {np.packbits(frame.payload).tobytes() for frame in result.frames} == plain


def test_confidence_belongs_to_the_best_type_only():
    rng = np.random.default_rng(2)
    recording = _recording("QPSK", _framed_bits(rng), 0.3, rng)
    hypotheses = analyze_modulation(recording, {})[0]
    assert hypotheses[0].label == "QPSK" and hypotheses[0].confidence > 0.95
    assert all(other.confidence is None for other in hypotheses[1:])
    weak = dataclasses.replace(
        hypotheses[0], label="256-QAM", score=0.4, status=HypothesisStatus.AMBIGUOUS,
        candidate_parameters=dataclasses.replace(hypotheses[0].candidate_parameters, snr_db=5.0))
    assert confidence([weak, dataclasses.replace(weak, score=0.39)], 1000) < 0.6


def test_the_window_decodes_the_whole_sample(tmp_path):
    gui = pytest.importorskip("signal_analysis.gui")
    if not gui.HAS_QT:
        pytest.skip("needs Qt")
    app = gui.QApplication.instance() or gui.QApplication([])
    window = gui.MainWindow()

    def finish():
        deadline = time.monotonic() + 60
        while window._active_job is not None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert window._active_job is None

    assert not window.whole_file_btn.isEnabled()
    window.open_sample()
    finish()
    assert window.whole_file_btn.isEnabled()
    window.analyze_whole_file(ask=False)
    finish()
    shown = window.whole_file_window
    assert shown.table.rowCount() == 24
    shown.save(str(tmp_path / "report.json"))
    assert _texts(json.loads((tmp_path / "report.json").read_text())) == SENT


def test_the_window_can_cancel_a_whole_file_quickly():
    gui = pytest.importorskip("signal_analysis.gui")
    from signal_analysis.jobs.analysis_job import AnalysisJob
    from signal_analysis.sources import open_wav_source
    from signal_analysis.whole_file import analyze_whole_file

    job = AnalysisJob(lambda cancel, progress: analyze_whole_file(open_wav_source(SAMPLE, "stereo_iq"), {}, cancellation=cancel, progress=progress)).start()
    time.sleep(0.05)
    started = time.monotonic()
    job.cancel()
    job.result(timeout=5)
    assert time.monotonic() - started < 0.5
    assert gui is not None
