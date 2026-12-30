import sys
import numpy as np
import json
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from typing import Optional

HAS_QT = True
try:
    from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                                   QHBoxLayout, QLabel, QPushButton, QFileDialog, QInputDialog,
                                   QDialog, QComboBox, QFormLayout, QLineEdit, QDialogButtonBox,
                                   QScrollArea, QFrame, QTableWidget, QTableWidgetItem, QHeaderView, QSplitter, QTextEdit, QProgressBar, QMessageBox)
    from PySide6.QtCore import Qt, QTimer
    import pyqtgraph as pg
except ImportError:
    try:
        from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                                     QHBoxLayout, QLabel, QPushButton, QFileDialog, QInputDialog,
                                     QDialog, QComboBox, QFormLayout, QLineEdit, QDialogButtonBox,
                                     QScrollArea, QFrame, QTableWidget, QTableWidgetItem, QHeaderView, QSplitter, QTextEdit, QProgressBar, QMessageBox)
        from PyQt6.QtCore import Qt, QTimer
        import pyqtgraph as pg
    except ImportError:
        HAS_QT = False


class GuiPipelineContractError(RuntimeError):
    """A render-time dataclass contract drift, reported before widget mutation."""


def _require_fields(value, *names: str) -> None:
    if value is None:
        return
    if not is_dataclass(value):
        raise GuiPipelineContractError(f"GUI_PIPELINE_CONTRACT: expected dataclass, got {type(value).__name__}")
    available = {item.name for item in fields(value)}
    missing = set(names) - available
    if missing:
        raise GuiPipelineContractError(
            f"GUI_PIPELINE_CONTRACT: {type(value).__name__} missing field(s): {', '.join(sorted(missing))}"
        )

from .models import (SignalRecording, SourceFormat, MetadataValue, 
                     MetadataStatus, PipelineResult, PipelineStageStatus, FeatureValidity)
from .loaders import RawIQConfig
from .measurements import compute_psd, compute_spectrogram
from .pipeline import run_full_pipeline
from .correlation import BUILTIN_SYNC_WORDS, marker_pattern
from .framing import read_frame_profiles
from .release import SAMPLE
from .jobs.analysis_job import AnalysisJob, JobState
from .whole_file import WholeFileResult, analyze_whole_file, describe
from .workflow import AnalysisRequest, ProductionAnalysisResult, open_recording_source, run_production_analysis
from .demo import demo_catalog, get_demo, reveal_ground_truth

def _format_hz(hz: float) -> str:
    if hz is None: return "Unknown"
    if hz >= 1e6: return f"{hz/1e6:.3f} MHz"
    elif hz >= 1e3: return f"{hz/1e3:.3f} kHz"
    else: return f"{hz:.1f} Hz"

def _get_status_color(status: PipelineStageStatus) -> str:
    if status == PipelineStageStatus.NOT_ATTEMPTED: return "gray"
    if status == PipelineStageStatus.FAILED: return "red"
    if status == PipelineStageStatus.COMPLETED: return "green"
    return "white"

def format_stage_status(status: PipelineStageStatus, previous_status: PipelineStageStatus = None) -> str:
    color = _get_status_color(status)
    text = f"<span style='color: {color}; font-weight: bold;'>{status.value}</span>"
    if status == PipelineStageStatus.NOT_ATTEMPTED:
        if previous_status == PipelineStageStatus.FAILED:
            text += f"<br><span style='color: gray'>N/A — pipeline stopped upstream</span>"
        else:
            text += f"<br><span style='color: gray'>N/A</span>"
    return text

if HAS_QT:
    class CollapsibleSection(QWidget):
        def __init__(self, title, parent=None):
            super().__init__(parent)
            self.layout = QVBoxLayout(self)
            self.layout.setContentsMargins(0, 0, 0, 0)
            self.layout.setSpacing(0)
            
            self.toggle_btn = QPushButton(title)
            self.toggle_btn.setCheckable(True)
            self.toggle_btn.setChecked(True)
            self.toggle_btn.setStyleSheet("text-align: left; font-weight: bold; padding: 5px; background-color: #333; border: 1px solid #555;")
            self.toggle_btn.toggled.connect(self._on_toggle)
            
            self.content_area = QWidget()
            self.content_layout = QVBoxLayout(self.content_area)
            self.content_layout.setContentsMargins(10, 5, 0, 10)
            
            self.layout.addWidget(self.toggle_btn)
            self.layout.addWidget(self.content_area)
            
        def _on_toggle(self, checked):
            self.content_area.setVisible(checked)
            if checked:
                self.toggle_btn.setText(self.toggle_btn.text().replace("► ", "▼ "))
            else:
                self.toggle_btn.setText(self.toggle_btn.text().replace("▼ ", "► "))
            
        def addWidget(self, widget):
            self.content_layout.addWidget(widget)
            
        def setExpanded(self, expanded):
            self.toggle_btn.setChecked(expanded)
            self._on_toggle(expanded)

    class RawIQDialog(QDialog):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Raw I/Q Import Parameters")
            layout = QFormLayout(self)
            
            self.dtype_combo = QComboBox()
            self.dtype_combo.addItems(["int8", "int16", "float32", "complex64", "uint8"])
            layout.addRow("Data Type:", self.dtype_combo)
            
            self.sr_edit = QLineEdit("10000")
            layout.addRow("Sample Rate (Hz, assumed default):", self.sr_edit)
            
            self.cf_edit = QLineEdit("0")
            layout.addRow("Center Freq (Hz):", self.cf_edit)
            
            self.order_combo = QComboBox()
            self.order_combo.addItems(["IQ", "QI"])
            layout.addRow("I/Q Order:", self.order_combo)

            self.endian_combo = QComboBox()
            self.endian_combo.addItems(["little", "big"])
            layout.addRow("Endianness:", self.endian_combo)
            
            self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            self.buttons.accepted.connect(self.accept)
            self.buttons.rejected.connect(self.reject)
            layout.addRow(self.buttons)
            
        def get_config(self) -> RawIQConfig:
            sr = float(self.sr_edit.text()) if self.sr_edit.text() else None
            cf = float(self.cf_edit.text()) if self.cf_edit.text() else None
            return RawIQConfig(
                dtype=self.dtype_combo.currentText(),
                iq_order=self.order_combo.currentText(),
                endian=self.endian_combo.currentText(),
                sample_rate_hz=sr,
                center_frequency_hz=cf,
                sample_rate_source="gui_default_10ksps",
                sample_rate_status=MetadataStatus.ASSUMED,
            )

    class FrameProfileDialog(QDialog):
        """Collect one explicit framing profile without guessing protocol fields."""

        OWN_MARKER = "OWN_MARKER"
        CLEARED = 2

        def __init__(self, profile=None, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Frame Verification Profile")
            layout = QFormLayout(self)
            self.header_combo = QComboBox()
            self.header_combo.addItems([pattern.name for pattern in BUILTIN_SYNC_WORDS] + [self.OWN_MARKER])
            self.header_hex_edit = QLineEdit()
            self.header_hex_edit.setPlaceholderText("for example EB90")
            self.header_combo.currentTextChanged.connect(
                lambda text: self.header_hex_edit.setEnabled(text == self.OWN_MARKER))
            self.header_hex_edit.setEnabled(False)
            self.payload_bytes_edit = QLineEdit("64")
            self.crc_combo = QComboBox()
            self.crc_combo.addItems([
                "CRC-8", "CRC-16/CCITT-FALSE", "CRC-16/IBM", "CRC-32/IEEE", "CRC-32/IEEE-MSB",
            ])
            self.minimum_frames_edit = QLineEdit("2")
            if profile:
                header_index = self.header_combo.findText(str(profile.get("header_name", "")))
                if header_index >= 0:
                    self.header_combo.setCurrentIndex(header_index)
                self.header_hex_edit.setText(str(profile.get("header_hex", "")))
                self.payload_bytes_edit.setText(str(profile.get("payload_bytes", "")))
                crc_index = self.crc_combo.findText(str(profile.get("crc_name", "")))
                if crc_index >= 0:
                    self.crc_combo.setCurrentIndex(crc_index)
                self.minimum_frames_edit.setText(str(profile.get("minimum_valid_frames", 2)))
            layout.addRow("Sync marker:", self.header_combo)
            layout.addRow("Own marker (hex):", self.header_hex_edit)
            layout.addRow("Fixed payload bytes:", self.payload_bytes_edit)
            layout.addRow("CRC:", self.crc_combo)
            layout.addRow("Minimum distinct frames:", self.minimum_frames_edit)
            layout.addRow(QLabel("CRC spans crossing the next same marker are always rejected."))
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            buttons.accepted.connect(self.accept)
            buttons.rejected.connect(self.reject)
            if profile:
                clear = buttons.addButton("Remove profile", QDialogButtonBox.ButtonRole.ActionRole)
                clear.clicked.connect(lambda: self.done(self.CLEARED))
            layout.addRow(buttons)

        def profile(self) -> dict:
            try:
                payload_bytes = int(self.payload_bytes_edit.text())
                minimum_valid_frames = int(self.minimum_frames_edit.text())
            except ValueError as exc:
                raise ValueError("payload bytes and minimum frames must be integers") from exc
            if payload_bytes <= 0:
                raise ValueError("fixed payload bytes must be positive")
            if minimum_valid_frames < 2:
                raise ValueError("at least two distinct frame observations are required")
            profile = {
                "header_name": self.header_combo.currentText(),
                "payload_bytes": payload_bytes,
                "crc_name": self.crc_combo.currentText(),
                "minimum_valid_frames": minimum_valid_frames,
                "strict_next_header_boundary": True,
            }
            if profile["header_name"] == self.OWN_MARKER:
                profile["header_hex"] = self.header_hex_edit.text().strip()
                if marker_pattern(profile) is None:
                    raise ValueError("enter your own marker in hexadecimal")
            return profile

    class SampleRangeDialog(QDialog):
        """Which samples of the recording to analyze. The whole file unless changed."""

        def __init__(self, sample_count: int, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Analyze whole file")
            self.sample_count = sample_count
            layout = QFormLayout(self)
            self.start_edit = QLineEdit("0")
            self.end_edit = QLineEdit(str(sample_count))
            layout.addRow("From sample:", self.start_edit)
            layout.addRow("To sample:", self.end_edit)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            buttons.accepted.connect(self.accept)
            buttons.rejected.connect(self.reject)
            layout.addRow(buttons)

        def range(self) -> tuple:
            try:
                start, end = int(self.start_edit.text()), int(self.end_edit.text())
            except ValueError as exc:
                raise ValueError("the first and last sample must be whole numbers") from exc
            if not 0 <= start < end <= self.sample_count:
                raise ValueError(f"choose samples between 0 and {self.sample_count}")
            return start, end

    class WholeFileDialog(QDialog):
        """The outcome of a whole-file analysis: summary, every frame, and a way to save both."""

        SHOWN = 5000

        def __init__(self, report: dict, parent=None):
            super().__init__(parent)
            self.report = report
            self.setWindowTitle("Whole file")
            self.resize(900, 600)
            layout = QVBoxLayout(self)
            summary = QLabel(describe({**report, "frames": [], "confirmed_frames": 0}).rsplit("\n", 1)[0])
            summary.setWordWrap(True)
            layout.addWidget(summary)
            frames = report["frames"]
            unproven = len(frames) - report["confirmed_frames"]
            layout.addWidget(QLabel(
                f"{report['confirmed_frames']} confirmed frames, {unproven} not proven"
                + (f" (first {self.SHOWN} shown, all in the saved report)" if len(frames) > self.SHOWN else "")))
            self.table = QTableWidget(min(len(frames), self.SHOWN), 4)
            self.table.setHorizontalHeaderLabels(["Sample", "Profile", "Status", "Payload (hex)"])
            self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
            for row, frame in enumerate(frames[:self.SHOWN]):
                sample = "" if frame["sample"] is None else f"{frame['sample']:,}"
                for column, text in enumerate([sample, frame["profile"], frame["status"], frame["payload_hex"]]):
                    self.table.setItem(row, column, QTableWidgetItem(text))
            layout.addWidget(self.table)
            save = QPushButton("Save report…")
            save.clicked.connect(self._ask_and_save)
            layout.addWidget(save)

        def _ask_and_save(self) -> None:
            path, _ = QFileDialog.getSaveFileName(self, "Save report", "whole-file-report.json", "JSON (*.json)")
            if path:
                try:
                    self.save(path)
                except OSError as exc:
                    QMessageBox.critical(self, "Report not saved", str(exc))

        def save(self, path: str) -> None:
            Path(path).write_text(json.dumps(self.report, indent=2), encoding="utf-8")

    class MetadataSidebar(QScrollArea):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWidgetResizable(True)
            self.container = QWidget()
            self.layout = QVBoxLayout(self.container)
            self.setWidget(self.container)
            self.parent_window = None
            
            self.meta_section = CollapsibleSection("▼ Metadata & Physical Layer")
            self.layout.addWidget(self.meta_section)
            self.meta_text = QLabel("No file loaded.")
            self.meta_text.setWordWrap(True)
            self.meta_section.addWidget(self.meta_text)
            
            self.hyp_section = CollapsibleSection("▼ Hypothesis Ranking (Phase 2)")
            self.layout.addWidget(self.hyp_section)
            self.hyp_table = QTableWidget(0, 4)
            self.hyp_table.setHorizontalHeaderLabels(["Label", "Score", "Tier", "Confidence"])
            self.hyp_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            self.hyp_section.addWidget(self.hyp_table)
            
            self.sync_section = CollapsibleSection("▼ Demodulation & Sync (Phase 3)")
            self.layout.addWidget(self.sync_section)
            self.sync_text = QLabel("N/A")
            self.sync_text.setWordWrap(True)
            self.sync_section.addWidget(self.sync_text)
            
            self.fec_section = CollapsibleSection("▼ FEC & Interleaver (Phase 4)")
            self.layout.addWidget(self.fec_section)
            self.fec_text = QLabel("N/A")
            self.fec_text.setWordWrap(True)
            self.fec_section.addWidget(self.fec_text)
            
            self.framing_section = CollapsibleSection("▼ Framing & Payloads (Phase 5)")
            self.layout.addWidget(self.framing_section)
            self.framing_text = QLabel("N/A")
            self.framing_text.setWordWrap(True)
            self.framing_section.addWidget(self.framing_text)
            
            self.bitstream_section = CollapsibleSection("▼ Payload Bitstream (Hex)")
            self.layout.addWidget(self.bitstream_section)
            self.final_bitstream_text = QTextEdit()
            self.final_bitstream_text.setReadOnly(True)
            self.final_bitstream_text.setMaximumHeight(100)
            self.bitstream_section.addWidget(self.final_bitstream_text)

            self.layout.addStretch()

        def update_metadata(self, recording: SignalRecording, pipe_res: PipelineResult = None):
            if pipe_res is None:
                pipe_res = run_full_pipeline(recording)
            # Validate every structural contract before mutating any sidebar widget.
            _require_fields(recording, "source_format", "semantic_type", "samples", "sample_rate_hz", "center_frequency_hz", "diagnostics")
            _require_fields(pipe_res, "diagnostics", "parameter_analysis", "all_hypotheses", "hypothesis_status", "sync_status", "demod_result", "fec_status", "deint_result", "fec_result", "framing_status", "frame_structure")
            for hypothesis in pipe_res.all_hypotheses:
                _require_fields(hypothesis, "label", "status", "score", "quality_tier", "confidence")
            if pipe_res.demod_result is not None:
                _require_fields(pipe_res.demod_result, "sync_result", "hypothesis_confirmed", "hard_bits")
                _require_fields(pipe_res.demod_result.sync_result, "acquisition_status", "mapping_status", "cfo_estimate", "cfo_unit", "lock_quality_metric", "evm_percent", "unresolved_phase_rotations")
            if pipe_res.deint_result is not None:
                _require_fields(pipe_res.deint_result, "hypothesis")
                _require_fields(pipe_res.deint_result.hypothesis, "family")
            if pipe_res.fec_result is not None:
                _require_fields(pipe_res.fec_result, "codec_name", "corrected_bit_count", "corrected_bit_fraction", "decode_success", "decoded_bits")
            if pipe_res.frame_structure is not None:
                _require_fields(pipe_res.frame_structure, "header_match", "header_length_bits", "payload_start_bit", "payload_length_bits", "crc_candidate")
                _require_fields(pipe_res.frame_structure.header_match, "pattern")
                if pipe_res.frame_structure.crc_candidate is not None:
                    _require_fields(pipe_res.frame_structure.crc_candidate, "polynomial_name")
            
            # Check for NON_COMPLEX_PIPELINE
            has_non_complex = any(d.code == "NON_COMPLEX_PIPELINE" for d in pipe_res.diagnostics)
            
            # Metadata display
            details = ""
            if has_non_complex:
                details += "<p style='color: red; font-weight: bold;'>[WARNING] Real-valued signal. Phase/Cumulant features unavailable. Hypothesis max quality = LOW.</p>"
                
            details += f"<b>File:</b> {recording.source_format.name}<br>"
            details += f"<b>Type:</b> {recording.semantic_type}<br>"
            details += f"<b>Samples:</b> {len(recording.samples):,}<br>"
            
            sr = recording.sample_rate_hz
            details += f"<b>Sample Rate:</b> {_format_hz(sr.value)} [{sr.status.value}]<br>"
            
            cf = recording.center_frequency_hz
            details += f"<b>Center Freq:</b> {_format_hz(cf.value)} [{cf.status.value}]<br>"
            analysis = pipe_res.parameter_analysis
            if isinstance(analysis, dict):
                rate = analysis.get("symbol_rate", {})
                bandwidth = analysis.get("occupied_bandwidth", {})
                snr = analysis.get("snr", {})
                if rate.get("value") is not None:
                    details += f"<b>Estimated Symbol Rate:</b> {rate['value']:.6g} {rate.get('unit', '')} [{rate.get('validity', '')}]<br>"
                if bandwidth.get("value") is not None:
                    details += f"<b>Occupied Bandwidth:</b> {bandwidth['value']:.3g} {bandwidth.get('unit', '')}<br>"
                if snr.get("value") is not None:
                    details += f"<b>Estimated SNR:</b> {snr['value']:.1f} dB [{snr.get('validity', '')}]<br>"
            
            # What settled, or failed to settle, the bit mapping belongs next to the import notes.
            shown = list(recording.diagnostics) + [d for d in pipe_res.diagnostics if d.code.startswith("PHASE_")]
            shown += [d for d in (pipe_res.fec_result.diagnostics if pipe_res.fec_result else []) if d.code.startswith("CCSDS_")]
            if shown:
                details += "<b>Diagnostics:</b><br>"
                for d in shown:
                    color = "red" if d.severity.name == "ERROR" else "orange" if d.severity.name == "WARNING" else "gray"
                    details += f" - <span style='color: {color}'>[{d.severity.value}]</span> {d.code}: {d.message}<br>"
            self.meta_text.setText(details)
            
            # Hypotheses
            self.hyp_table.setRowCount(0)
            if has_non_complex:
                self.hyp_table.setStyleSheet("QTableWidget { color: #888888; }")
            else:
                self.hyp_table.setStyleSheet("")
                
            for h in pipe_res.all_hypotheses:
                r = self.hyp_table.rowCount()
                self.hyp_table.insertRow(r)
                self.hyp_table.setItem(r, 0, QTableWidgetItem(f"{h.label} [{h.status.value}]"))
                self.hyp_table.setItem(r, 1, QTableWidgetItem(f"{h.score:.2f}"))
                self.hyp_table.setItem(r, 2, QTableWidgetItem(str(h.quality_tier)))
                self.hyp_table.setItem(r, 3, QTableWidgetItem("" if h.confidence is None else f"{h.confidence:.0%}"))
                
            self.hyp_section.setExpanded(pipe_res.hypothesis_status != PipelineStageStatus.NOT_ATTEMPTED)
                
            # Sync / Demod
            if pipe_res.sync_status == PipelineStageStatus.COMPLETED and pipe_res.demod_result:
                dm = pipe_res.demod_result
                sync = dm.sync_result
                self.sync_text.setText(
                    format_stage_status(pipe_res.sync_status, pipe_res.hypothesis_status) + "<br>" +
                    f"<b>Locked:</b> {dm.hypothesis_confirmed}<br>"
                    f"<b>Acquisition:</b> {sync.acquisition_status}<br>"
                    f"<b>Bit Mapping:</b> {sync.mapping_status}<br>"
                    f"<b>CFO:</b> {sync.cfo_estimate:.1f} {sync.cfo_unit}<br>"
                    f"<b>Lock Quality:</b> {sync.lock_quality_metric:.2f}<br>"
                    f"<b>EVM:</b> {sync.evm_percent:.1f}%<br>"
                    f"<b>Bit Count:</b> {len(dm.hard_bits)}<br>"
                    f"<b>Phase Ambiguities:</b> {len(sync.unresolved_phase_rotations)}"
                )
                if self.parent_window:
                    self.parent_window.update_synced_constellation(dm, has_non_complex)
            else:
                self.sync_text.setText(format_stage_status(pipe_res.sync_status, pipe_res.hypothesis_status))
                if self.parent_window:
                    self.parent_window.update_synced_constellation(None, has_non_complex)
            
            self.sync_section.setExpanded(pipe_res.sync_status != PipelineStageStatus.NOT_ATTEMPTED)
                    
            # FEC / Deinterleaving
            if pipe_res.fec_status == PipelineStageStatus.COMPLETED:
                deint = pipe_res.deint_result
                fec = pipe_res.fec_result
                self.fec_text.setText(
                    format_stage_status(pipe_res.fec_status, pipe_res.sync_status) + "<br>" +
                    f"<b>Interleaver:</b> {deint.hypothesis.family.name}<br>"
                    f"<b>FEC Scheme:</b> {fec.codec_name}<br>"
                    f"<b>FEC Corrected Bits:</b> {fec.corrected_bit_count} ({fec.corrected_bit_fraction*100:.1f}%)<br>"
                    f"<b>FEC Success:</b> {fec.decode_success}"
                )
            else:
                self.fec_text.setText(format_stage_status(pipe_res.fec_status, pipe_res.sync_status))

            self.fec_section.setExpanded(pipe_res.fec_status != PipelineStageStatus.NOT_ATTEMPTED)

            # Framing
            if pipe_res.framing_status == PipelineStageStatus.COMPLETED and pipe_res.frame_structure:
                fs = pipe_res.frame_structure
                sync_name = fs.header_match.pattern.name if fs.header_match.pattern else "Unknown"
                crc_name = fs.crc_candidate.polynomial_name if fs.crc_candidate else "None"
                flen = fs.header_length_bits + (fs.payload_length_bits or 0)
                self.framing_text.setText(
                    format_stage_status(pipe_res.framing_status, pipe_res.fec_status) + "<br>" +
                    f"<b>Sync Word:</b> {sync_name}<br>"
                    f"<b>Frame Length:</b> {flen} bits<br>"
                    f"<b>Payload Length:</b> {fs.payload_length_bits} bits<br>"
                    f"<b>CRC Type:</b> {crc_name}<br>"
                    f"<b>Evidence Status:</b> {fs.status.value}<br>"
                    f"<b>Valid Frames:</b> {pipe_res.confirmed_frames or 'none confirmed'}"
                )
            else:
                self.framing_text.setText(format_stage_status(pipe_res.framing_status, pipe_res.fec_status))
                
            self.framing_section.setExpanded(pipe_res.framing_status != PipelineStageStatus.NOT_ATTEMPTED)
                
            # Bitstream
            final_bits = None
            if pipe_res.frame_structure and pipe_res.fec_result is not None and len(pipe_res.fec_result.decoded_bits) > 0:
                start = pipe_res.frame_structure.payload_start_bit
                end = start + (pipe_res.frame_structure.payload_length_bits or len(pipe_res.fec_result.decoded_bits))
                final_bits = pipe_res.fec_result.decoded_bits[start:end]
                if pipe_res.frame_structure.payload is not None:
                    final_bits = pipe_res.frame_structure.payload
            elif pipe_res.fec_result is not None and len(pipe_res.fec_result.decoded_bits) > 0:
                final_bits = pipe_res.fec_result.decoded_bits
            elif pipe_res.demod_result is not None:
                final_bits = pipe_res.demod_result.hard_bits
                
            if final_bits is not None and len(final_bits) > 0:
                # Pad to 8
                pad = (8 - len(final_bits) % 8) % 8
                if pad > 0:
                    final_bits = np.pad(final_bits, (0, pad))
                hex_str = np.packbits(final_bits, bitorder='big').tobytes().hex()
                self.final_bitstream_text.setText(hex_str)
                self.bitstream_section.setExpanded(True)
            else:
                self.final_bitstream_text.setText("N/A — pipeline stopped upstream" if pipe_res.framing_status in [PipelineStageStatus.FAILED, PipelineStageStatus.NOT_ATTEMPTED] else "N/A — no payload bits")
                self.bitstream_section.setExpanded(False)

    class MainWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Signal Analysis")
            self.resize(1200, 800)
            
            self._last_wav_mode_idx = 0
            self._last_raw_config = None
            
            self.central = QWidget()
            self.setCentralWidget(self.central)
            
            self.layout = QHBoxLayout(self.central)
            
            # Left panel with plots
            self.plot_splitter = QSplitter(Qt.Orientation.Vertical)
            self.layout.addWidget(self.plot_splitter, 3)
            
            self.waveform_plot = pg.PlotWidget(title="Waveform (I/Q)")
            self.waveform_plot.addLegend()
            self.plot_splitter.addWidget(self.waveform_plot)
            
            self.psd_plot = pg.PlotWidget(title="PSD")
            self.plot_splitter.addWidget(self.psd_plot)
            
            # Bottom plots split horizontally
            self.bottom_splitter = QSplitter(Qt.Orientation.Horizontal)
            self.plot_splitter.addWidget(self.bottom_splitter)
            
            self.waterfall_plot = pg.PlotWidget(title="Waterfall")
            self.waterfall_img = pg.ImageItem()
            self.waterfall_plot.addItem(self.waterfall_img)
            self.bottom_splitter.addWidget(self.waterfall_plot)
            
            self.constellation_plot = pg.PlotWidget(title="Constellation")
            self.constellation_scatter = pg.ScatterPlotItem(size=3, pen=pg.mkPen(None), brush=pg.mkBrush(0, 150, 255, 120))
            self.constellation_plot.addItem(self.constellation_scatter)
            self.constellation_plot.setAspectLocked(True)
            self.constellation_plot.addLine(x=0, pen=pg.mkPen('w', style=Qt.PenStyle.DashLine))
            self.constellation_plot.addLine(y=0, pen=pg.mkPen('w', style=Qt.PenStyle.DashLine))
            self.constellation_text = pg.TextItem("", color=(255, 100, 100), anchor=(0.5, 0))
            self.constellation_plot.addItem(self.constellation_text)
            self.constellation_text.setPos(0, 0)
            self.constellation_text.hide()
            self.bottom_splitter.addWidget(self.constellation_plot)
            
            # Right panel
            self.sidebar_layout = QVBoxLayout()
            self.layout.addLayout(self.sidebar_layout, 1)
            
            self.open_btn = QPushButton("Open File...")
            self.open_btn.clicked.connect(self.open_file)
            self.sidebar_layout.addWidget(self.open_btn)
            
            self.sample_btn = QPushButton("Open the sample recording")
            self.sample_btn.clicked.connect(self.open_sample)
            self.sidebar_layout.addWidget(self.sample_btn)
            self.demo_btn = QPushButton("Demo Mode...")
            self.demo_btn.clicked.connect(self.show_demo_mode)
            self.sidebar_layout.addWidget(self.demo_btn)

            self.fec_profile = QComboBox()
            self.fec_profile.addItem("FEC: Uncoded", "UNCODED")
            self.fec_profile.addItem("FEC: Convolutional K=7, r=1/2", "CONVOLUTIONAL_K7_R12")
            self.fec_profile.addItem("FEC: Reed-Solomon (255,223)", "RS_255_223")
            self.fec_profile.addItem("FEC: Concatenated K=7 + RS", "CONCATENATED_K7_RS_255_223")
            self.fec_profile.addItem("FEC: LDPC", "LDPC")
            self.fec_profile.addItem("FEC: Satellite (CCSDS) RS (255,223)", "CCSDS_RS_255_223")
            self.fec_profile.addItem("FEC: Satellite (CCSDS) RS (255,239)", "CCSDS_RS_255_239")
            self.fec_profile.addItem("FEC: Satellite (CCSDS) K=7 + RS (255,223)", "CCSDS_K7_RS_255_223")
            self.fec_profile.addItem("FEC: Satellite (CCSDS) K=7 + RS (255,239)", "CCSDS_K7_RS_255_239")
            self.sidebar_layout.addWidget(self.fec_profile)
            self.scrambler = QComboBox()
            self.scrambler.addItem("Satellite scrambler: detect", None)
            self.scrambler.addItem("Satellite scrambler: on", True)
            self.scrambler.addItem("Satellite scrambler: off", False)
            self.scrambler.setVisible(False)
            self.fec_profile.currentIndexChanged.connect(
                lambda _: self.scrambler.setVisible(self.fec_profile.currentData().startswith("CCSDS_")))
            self.sidebar_layout.addWidget(self.scrambler)
            self.convolutional_rate = QComboBox()
            for rate in ("1/2", "2/3", "3/4", "5/6", "7/8"):
                self.convolutional_rate.addItem(f"K=7 code rate: {rate}", rate)
            self.convolutional_rate.addItem("K=7 code rate: detect", "detect")
            self.convolutional_rate.setVisible(False)
            self.fec_profile.currentIndexChanged.connect(
                lambda _: self.convolutional_rate.setVisible("K7" in self.fec_profile.currentData()))
            self.sidebar_layout.addWidget(self.convolutional_rate)

            self.frame_profile_btn = QPushButton("Configure frame profile…")
            self.frame_profile_btn.clicked.connect(self.configure_frame_profile)
            self.sidebar_layout.addWidget(self.frame_profile_btn)
            self.load_profiles_btn = QPushButton("Load frame profiles…")
            self.load_profiles_btn.clicked.connect(self._ask_for_profiles)
            self.sidebar_layout.addWidget(self.load_profiles_btn)
            self.frame_profile_label = QLabel("Frame verification: exploratory headers only")
            self.frame_profile_label.setWordWrap(True)
            self.sidebar_layout.addWidget(self.frame_profile_label)

            self.job_status = QLabel("Analysis: idle")
            self.sidebar_layout.addWidget(self.job_status)
            self.job_progress = QProgressBar()
            self.job_progress.setRange(0, 100)
            self.job_progress.setValue(0)
            self.sidebar_layout.addWidget(self.job_progress)
            self.whole_file_btn = QPushButton("Analyze whole file…")
            self.whole_file_btn.setEnabled(False)
            self.whole_file_btn.clicked.connect(lambda: self.analyze_whole_file())
            self.sidebar_layout.addWidget(self.whole_file_btn)
            self.cancel_btn = QPushButton("Cancel analysis")
            self.cancel_btn.setEnabled(False)
            self.cancel_btn.clicked.connect(self.cancel_active_analysis)
            self.sidebar_layout.addWidget(self.cancel_btn)

            self._opened_request: AnalysisRequest | None = None
            self.whole_file_window: WholeFileDialog | None = None
            self._active_job: AnalysisJob[ProductionAnalysisResult] | None = None
            self._active_request: AnalysisRequest | None = None
            self._frame_profile: dict | None = None
            self._loaded_profiles: list | None = None
            self._analysis_generation = 0
            self._job_timer = QTimer(self)
            self._job_timer.setInterval(40)
            self._job_timer.timeout.connect(self._poll_analysis_job)
            
            self.sidebar = MetadataSidebar()
            self.sidebar.parent_window = self
            self.sidebar_layout.addWidget(self.sidebar)
            
        def show_demo_mode(self):
            class DemoDialog(QDialog):
                def __init__(self, parent=None):
                    super().__init__(parent)
                    self.setWindowTitle("Demo Mode")
                    self.resize(500, 300)
                    self.layout = QVBoxLayout(self)
                    self.fixtures = demo_catalog()
                    self.list = QComboBox()
                    for fixture in self.fixtures:
                        self.list.addItem(fixture.title, fixture.identifier)
                    self.layout.addWidget(QLabel("Select Demo Fixture:"))
                    self.layout.addWidget(self.list)
                    self.desc = QTextEdit()
                    self.desc.setReadOnly(True)
                    self.layout.addWidget(QLabel("Narration:"))
                    self.layout.addWidget(self.desc)
                    self.run_btn = QPushButton("Run Selected")
                    self.run_btn.clicked.connect(self.accept)
                    self.layout.addWidget(self.run_btn)
                    self.reveal_btn = QPushButton("Reveal Ground Truth")
                    self.reveal_btn.clicked.connect(self.reveal)
                    self.layout.addWidget(self.reveal_btn)
                    self.list.currentIndexChanged.connect(self.update_desc)
                    self.update_desc()
                def update_desc(self):
                    self.desc.setPlainText(get_demo(self.list.currentData()).narration)
                def reveal(self):
                    truth = reveal_ground_truth(self.list.currentData())
                    self.desc.append("\n\nGround truth (evaluation only):\n" + str(truth))
            
            dlg = DemoDialog(self)
            if dlg.exec():
                fixture = get_demo(dlg.list.currentData())
                if fixture.path.exists():
                    self.start_analysis_request(fixture.analysis_request(self._selected_pipeline_config()))
                else:
                    QMessageBox.warning(self, "Missing Fixture", f"Fixture not found at {fixture.path}")

        def open_sample(self) -> None:
            self.load_frame_profiles(str(SAMPLE.with_name("sample_profiles.json")))
            self.open_file(str(SAMPLE), force_stereo_iq=True)

        def _ask_for_profiles(self) -> None:
            path, _ = QFileDialog.getOpenFileName(self, "Load frame profiles", "", "JSON (*.json)")
            if path:
                try:
                    self.load_frame_profiles(path)
                except (OSError, ValueError) as exc:
                    QMessageBox.warning(self, "Frame profiles not loaded", str(exc))

        def load_frame_profiles(self, path: str) -> None:
            """Use a list of profiles from a file, the same format as the command line takes."""
            profiles = read_frame_profiles(path)
            self._loaded_profiles, self._frame_profile = profiles, None
            self.frame_profile_label.setText(
                f"Frame verification: {len(profiles)} profiles from {Path(path).name}")

        def configure_frame_profile(self) -> None:
            dialog = FrameProfileDialog(self._frame_profile, self)
            answer = dialog.exec()
            if answer == FrameProfileDialog.CLEARED:
                self._frame_profile = self._loaded_profiles = None
                self.frame_profile_label.setText("Frame verification: exploratory headers only")
                return
            if answer != QDialog.Accepted:
                return
            try:
                self._frame_profile = dialog.profile()
            except ValueError as exc:
                QMessageBox.warning(self, "Invalid frame profile", str(exc))
                return
            self._loaded_profiles = None
            profile = self._frame_profile
            self.frame_profile_label.setText(
                "Frame verification: "
                f"{profile.get('header_hex') or profile['header_name']}, {profile['payload_bytes']} B, {profile['crc_name']}"
            )

        def _selected_pipeline_config(self) -> dict:
            config = {"fec_profile": self.fec_profile.currentData()}
            if config["fec_profile"].startswith("CCSDS_"):
                config["ccsds"] = {"scrambled": self.scrambler.currentData()}
            if "K7" in config["fec_profile"]:
                config["convolutional_rate"] = self.convolutional_rate.currentData()
            if self._loaded_profiles is not None:
                config["frame_profiles"] = [dict(profile) for profile in self._loaded_profiles]
            if self._frame_profile is not None:
                config["frame_profiles"] = [dict(self._frame_profile)]
            return config

        def start_analysis_request(self, request: AnalysisRequest) -> None:
            """Run the shared production workflow without touching Qt from its worker."""
            if self._active_job is not None and not self._active_job.done:
                self._active_job.cancel()
            self._analysis_generation += 1
            self._active_request = request
            self._active_job = AnalysisJob(
                lambda cancellation, progress: run_production_analysis(request, cancellation, progress)
            ).start()
            self.open_btn.setEnabled(False)
            self._show_running(f"Analysis: loading {request.path.name}")

        def _show_running(self, text: str) -> None:
            self.demo_btn.setEnabled(False)
            self.sample_btn.setEnabled(False)
            self.whole_file_btn.setEnabled(False)
            self.cancel_btn.setEnabled(True)
            self.job_progress.setValue(0)
            self.job_status.setText(text)
            self._job_timer.start()

        def analyze_whole_file(self, ask: bool = True) -> None:
            """Decode the whole opened file, or a part of it, with the settings chosen now."""
            if self._opened_request is None:
                return
            request = replace(self._opened_request, pipeline_config=self._selected_pipeline_config())
            try:
                source = open_recording_source(request)
                start, end = 0, source.description.sample_count
                if ask:
                    dialog = SampleRangeDialog(end, self)
                    if not dialog.exec():
                        return
                    start, end = dialog.range()
            except (OSError, ValueError, RuntimeError) as exc:
                QMessageBox.critical(self, "Cannot analyze the whole file", str(exc))
                return
            self._active_job = AnalysisJob(lambda cancellation, progress: analyze_whole_file(
                source, request.pipeline_config, start=start, end=end, cancellation=cancellation, progress=progress)).start()
            self.open_btn.setEnabled(False)
            self._show_running(f"Analysis: whole file {request.path.name}")

        def cancel_active_analysis(self) -> None:
            if self._active_job is not None and not self._active_job.done:
                self._active_job.cancel()
                self.job_status.setText("Analysis: cancellation requested")

        def _finish_analysis_ui(self) -> None:
            self._job_timer.stop()
            self.open_btn.setEnabled(True)
            self.demo_btn.setEnabled(True)
            self.sample_btn.setEnabled(True)
            self.cancel_btn.setEnabled(False)
            self.whole_file_btn.setEnabled(self._opened_request is not None)

        def _poll_analysis_job(self) -> None:
            job = self._active_job
            if job is None:
                self._finish_analysis_ui()
                return
            snapshot = job.snapshot()
            self.job_progress.setValue(round(snapshot.progress_fraction * 100))
            if snapshot.state is JobState.RUNNING:
                return
            self._finish_analysis_ui()
            self._active_job = None
            if snapshot.state is JobState.FAILED:
                self.job_status.setText("Analysis: failed")
                QMessageBox.critical(self, "Analysis failed", snapshot.error or "Unknown analysis error")
                return
            try:
                outcome = job.result(timeout=0)
            except Exception as exc:
                self.job_status.setText("Analysis: failed")
                QMessageBox.critical(self, "Analysis failed", f"{type(exc).__name__}: {exc}")
                return
            if isinstance(outcome, WholeFileResult):
                stopped = outcome.execution_status.name == "CANCELLED"
                self.job_status.setText("Whole file: stopped, partial result" if stopped else "Whole file: completed")
                self.whole_file_window = WholeFileDialog(outcome.report, self)
                self.whole_file_window.show()
                return
            if outcome.execution_status.name == "CANCELLED":
                self.job_status.setText("Analysis: cancelled")
                return
            if outcome.recording is None or outcome.pipeline_result is None:
                self.job_status.setText("Analysis: incomplete")
                return
            self.update_plots(outcome.recording)
            try:
                self.sidebar.update_metadata(outcome.recording, outcome.pipeline_result)
            except GuiPipelineContractError as exc:
                self.job_status.setText("Analysis: GUI contract mismatch")
                QMessageBox.critical(self, "GUI Pipeline Contract", str(exc))
                return
            self._opened_request = outcome.request
            self.whole_file_btn.setEnabled(True)
            self.job_progress.setValue(100)
            self.job_status.setText("Analysis: completed")

        def _guess_stereo_mode_heuristic(self, path: str) -> str:
            import numpy as np
            try:
                from scipy.io import wavfile
                _, data = wavfile.read(path, mmap=True)
                if data.ndim != 2 or data.shape[1] != 2 or len(data) == 0:
                    return "unable to analyze"
                data = data[:4096].astype(np.float64)
                ch0, ch1 = data[:, 0], data[:, 1]
                ch0_c = ch0 - np.mean(ch0)
                ch1_c = ch1 - np.mean(ch1)
                var0, var1 = np.var(ch0_c), np.var(ch1_c)
                if var0 > 0 and var1 > 0:
                    correlation = abs(float(np.mean(ch0_c * ch1_c) / np.sqrt(var0 * var1)))
                    return "stereo_real" if correlation >= 0.95 else "stereo_iq"
                return "unable to analyze"
            except Exception:
                return "unable to analyze"

        def open_file(self, override_path: str = None, force_stereo_iq: bool = False):
            if override_path:
                path = override_path
            else:
                path, _ = QFileDialog.getOpenFileName(
                    self, "Open Signal File", "", "Signal recordings (*.wav *.WAV *.iq *.IQ *.raw *.RAW *.sigmf-meta *.SIGMF-META);;WAV (*.wav *.WAV);;Raw IQ (*.iq *.IQ *.raw *.RAW);;SigMF (*.sigmf-meta *.SIGMF-META);;All Files (*)",
                    options=QFileDialog.DontUseNativeDialog
                )
            if not path:
                return
                
            try:
                path_lower = path.lower()
                if path_lower.endswith(".wav"):
                    from scipy.io import wavfile
                    _, wav_samples = wavfile.read(path, mmap=True)
                    channels = 1 if wav_samples.ndim == 1 else wav_samples.shape[1]
                    
                    mode = "unresolved"
                    if force_stereo_iq:
                        mode = "stereo_iq"
                    elif channels == 2:
                        heuristic = self._guess_stereo_mode_heuristic(path)
                        hint = f"Heuristic: channels appear {heuristic} (not a determination — verify against file provenance)."
                        items = [
                            "Two independent real channels (stereo_real)",
                            "Complex I/Q pair (Ch0=I, Ch1=Q) (stereo_iq)",
                            "Auto-detect is unavailable - I'm not sure"
                        ]
                        dialog = QInputDialog(self)
                        dialog.setWindowTitle("Stereo WAV Detected")
                        dialog.setLabelText(f"Select semantic type for 2-channel WAV:\n\n{hint}")
                        dialog.setComboBoxItems(items)
                        dialog.setOption(QInputDialog.UseListViewForComboBoxItems, False)
                        dialog.setComboBoxEditable(False)
                        dialog.setWindowModality(Qt.ApplicationModal)

                        # Demo fixtures are stereo I/Q WAVs. Keep Open File's
                        # initial choice aligned with the channel heuristic so
                        # users don't accidentally import them as two real
                        # channels (the Q component would then be discarded).
                        # Re-evaluate each file: reusing the previous choice can
                        # silently classify a later I/Q capture as real stereo.
                        heuristic_index = 1 if heuristic == "stereo_iq" else 0
                        dialog.setTextValue(items[heuristic_index])
                        
                        QApplication.processEvents()
                        
                        if dialog.exec() != QDialog.Accepted:
                            return
                        item = dialog.textValue()
                        if item in items:
                            self._last_wav_mode_idx = items.index(item)
                        if "stereo_real" in item: mode = "stereo_real"
                        elif "stereo_iq" in item: mode = "stereo_iq"
                            
                    request = AnalysisRequest(
                        path=Path(path),
                        wav_stereo_mode=mode,
                        pipeline_config=self._selected_pipeline_config(),
                        origin="file",
                    )
                elif path_lower.endswith(".sigmf-meta"):
                    request = AnalysisRequest(
                        path=Path(path),
                        pipeline_config=self._selected_pipeline_config(),
                        origin="file",
                    )
                else:
                    dialog = RawIQDialog(self)
                    if self._last_raw_config:
                        # Pre-fill (simple version)
                        dialog.sr_edit.setText(str(self._last_raw_config.sample_rate_hz or 10000))
                        dialog.cf_edit.setText(str(self._last_raw_config.center_frequency_hz or 0))
                    
                    if dialog.exec():
                        config = dialog.get_config()
                        self._last_raw_config = config
                        request = AnalysisRequest(
                            path=Path(path), raw_iq_config=config,
                            pipeline_config=self._selected_pipeline_config(), origin="file",
                        )
                    else:
                        return
                self.start_analysis_request(request)
            except (OSError, ValueError) as e:
                # File IO or parsing errors
                QMessageBox.critical(self, "File Error", f"Failed to open file:\n{e}")
            except Exception as e:
                # Unexpected crashes should surface visibly as a Diagnostic
                import traceback
                tb_str = traceback.format_exc()
                print(tb_str)
                from .models import Diagnostic, Severity, PipelineResult, PipelineStageStatus
                
                QMessageBox.critical(self, "Pipeline Crash", f"An unexpected pipeline error occurred:\n{type(e).__name__}: {e}")
                
                # If we have a recording, forcibly render the error state in the sidebar
                if 'recording' in locals():
                    err_diag = Diagnostic(Severity.ERROR, "UNHANDLED_EXCEPTION", str(e), tb_str)
                    crash_res = PipelineResult(
                        recording=recording,
                        hypothesis_status=PipelineStageStatus.FAILED,
                        top_hypothesis=None,
                        all_hypotheses=[],
                        sync_status=PipelineStageStatus.FAILED,
                        demod_result=None,
                        fec_status=PipelineStageStatus.FAILED,
                        deint_result=None,
                        fec_result=None,
                        framing_status=PipelineStageStatus.FAILED,
                        frame_structure=None,
                        diagnostics=[err_diag]
                    )
                    # Pass the pre-rendered result
                    self.sidebar.update_metadata(recording, crash_res)
                
        def update_synced_constellation(self, res, has_non_complex=False):
            self.constellation_plot.clear()
            self.constellation_plot.addItem(self.constellation_text)
            
            # redraw axes
            self.constellation_plot.addLine(x=0, pen=pg.mkPen('w', style=Qt.PenStyle.DashLine))
            self.constellation_plot.addLine(y=0, pen=pg.mkPen('w', style=Qt.PenStyle.DashLine))
            
            if has_non_complex:
                self.constellation_text.setText("Real-valued input — constellation not physically meaningful")
                self.constellation_text.show()
            else:
                self.constellation_text.hide()
            
            if res and len(res.symbol_decisions) > 0:
                c_data = res.symbol_decisions
                
                # Decision boundaries based on label
                label = res.source_hypothesis_label
                if label == "BPSK":
                    self.constellation_plot.addLine(x=0, pen=pg.mkPen('y'))
                elif label == "QPSK":
                    self.constellation_plot.addLine(x=0, pen=pg.mkPen('y'))
                    self.constellation_plot.addLine(y=0, pen=pg.mkPen('y'))
                
                scatter = pg.ScatterPlotItem(size=3, pen=pg.mkPen(None), brush=pg.mkBrush(0, 255, 0, 150))
                scatter.setData(x=c_data.real, y=c_data.imag)
                self.constellation_plot.addItem(scatter)
            else:
                self.constellation_plot.addItem(self.constellation_scatter)

        def update_plots(self, recording: SignalRecording):
            self.waveform_plot.clear()
            
            max_points = 5000
            n_samples = len(recording.samples)
            if n_samples > max_points:
                step = n_samples // max_points
                indices = np.arange(0, n_samples, step)
                plot_data = recording.samples[indices]
            else:
                indices = np.arange(n_samples)
                plot_data = recording.samples
                
            if plot_data.ndim > 1:
                self.waveform_plot.plot(indices, plot_data[:, 0].real, pen='b', name='Ch0')
                self.waveform_plot.plot(indices, plot_data[:, 1].real, pen='r', name='Ch1')
            else:
                self.waveform_plot.plot(indices, plot_data.real, pen='b', name='I / Real')
                if recording.semantic_type == "complex_iq":
                    self.waveform_plot.plot(indices, plot_data.imag, pen='r', name='Q / Imag')
                    
            psd_result = compute_psd(recording, backend="auto")
            self.psd_plot.clear()
            self.psd_plot.plot(psd_result.frequencies, 10 * np.log10(psd_result.psd + 1e-12), pen='g')
            self.psd_plot.setLabel('bottom', "Frequency", units=psd_result.freq_unit)
            self.psd_plot.setLabel('left', f"PSD (dB {psd_result.power_unit})")
            self.psd_plot.setTitle(
                f"Power Spectral Density — {psd_result.processed_samples:,}/"
                f"{psd_result.source_samples:,} samples"
            )
            
            spec_result = compute_spectrogram(recording, backend="auto")
            self.waterfall_img.setImage(10 * np.log10(spec_result.Sxx.T + 1e-12), autoLevels=True)
            
            if len(spec_result.times) > 0 and len(spec_result.frequencies) > 0:
                t0 = spec_result.times[0]
                t_range = spec_result.times[-1] - spec_result.times[0]
                if t_range == 0: t_range = 1.0
                f0 = spec_result.frequencies[0]
                f_range = spec_result.frequencies[-1] - spec_result.frequencies[0]
                if f_range == 0: f_range = 1.0
                self.waterfall_img.setRect(t0, f0, t_range, f_range)
                
            self.waterfall_plot.setLabel('bottom', "Time", units=spec_result.time_unit)
            self.waterfall_plot.setLabel('left', "Frequency", units=spec_result.freq_unit)
            self.waterfall_plot.setTitle(
                f"Waterfall — {spec_result.processed_samples:,}/"
                f"{spec_result.source_samples:,} samples"
            )
            
            # Constellation sub-sampled to ~2000 points
            max_const = 2000
            if n_samples > max_const:
                c_step = max(1, n_samples // max_const)
                c_data = recording.samples[::c_step]
            else:
                c_data = recording.samples
                
            if c_data.ndim > 1:
                self.constellation_scatter.setData(x=c_data[:, 0].real, y=c_data[:, 1].real)
            else:
                self.constellation_scatter.setData(x=c_data.real, y=c_data.imag)

def run_app():
    if not HAS_QT:
        print("PySide6/PyQt6 or pyqtgraph not found. Cannot run GUI.")
        sys.exit(1)
        
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
