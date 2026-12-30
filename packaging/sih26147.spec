# One folder with the window and the command line. Build: pyinstaller packaging/sih26147.spec
from PyInstaller.utils.hooks import collect_data_files, copy_metadata

data = collect_data_files("signal_analysis", include_py_files=False, excludes=["**/__pycache__"]) + copy_metadata("sih26147-signal-analysis")
hidden = ["signal_analysis._native", "scipy.io.wavfile"]
unused = ["tkinter", "matplotlib", "sklearn", "cupy", "PyQt6", "PySide6.QtWebEngineCore", "PySide6.QtQml", "PySide6.QtQuick"]


def program(name, console):
    found = Analysis([f"start_{name}.py"], datas=data, hiddenimports=hidden, excludes=unused)
    return found, EXE(PYZ(found.pure), found.scripts, [], exclude_binaries=True, name=name, console=console)


cli, cli_program = program("sih26147", True)
gui, gui_program = program("sih26147-gui", False)
COLLECT(cli_program, cli.binaries, cli.datas, gui_program, gui.binaries, gui.datas, name="sih26147")
