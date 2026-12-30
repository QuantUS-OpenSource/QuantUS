"""Main entry point for the QuantUS QUS GUI (dev mode and PyInstaller frozen builds)."""
import multiprocessing
import os
import sys
from pathlib import Path

def _ensure_std_streams():
    """Windowed builds have sys.stdout/sys.stderr = None; send output to a log file."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        if sys.platform == "win32":
            log_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "QuantUS"
        elif sys.platform == "darwin":
            log_dir = Path.home() / "Library" / "Application Support" / "QuantUS"
        else:
            log_dir = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "quantus"
        log_dir.mkdir(parents=True, exist_ok=True)
        stream = open(log_dir / "quantus.log", "a", encoding="utf-8", buffering=1)
    except OSError:
        stream = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream

_ensure_std_streams()

# The backend lives in the engines/qus submodule and is imported as `quantus`.
# In dev mode, put it on sys.path; in a frozen build it is bundled as `quantus`.
_ROOT = Path(__file__).resolve().parent
_BACKEND = _ROOT / "engines" / "qus"
if not getattr(sys, "frozen", False) and str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


def _user_data_dir() -> Path:
    """User-writable folder for plugins and outputs (the app bundle is read-only)."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "QuantUS"
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "QuantUS"
    return Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "quantus"

_PLUGIN_DIRS = [
    "image_loading",
    "seg_loading",
    "analysis_config",
    "analysis/paramap/analysis_methods",
    "analysis/paramap/analysis_aggregators",
    "analysis/bmode/analysis_methods",
    "analysis/bmode/analysis_aggregators",
    "visualizations/paramap/visualization_funcs",
    "data_export/csv/export_funcs",
]

_PLUGIN_README = """QuantUS external plugins. Restart QuantUS after adding or changing a plugin.

image_loading/<name>/main.py            scan loader (must define EntryClass)
seg_loading/<file>.py                   segmentation loader
analysis_config/<file>.py               analysis config loader
analysis/<type>/analysis_methods/       analysis methods
analysis/<type>/analysis_aggregators/   aggregate methods
visualizations/<type>/visualization_funcs/
data_export/<type>/export_funcs/

Import QuantUS code with absolute imports, e.g.
    from quantus.data_objs.image import UltrasoundRfImage
Relative imports like 'from ....data_objs' only work for built-in plugins.
Plugins can only use Python libraries that are bundled with QuantUS.
"""


def _create_plugin_folders(plugins: Path) -> None:
    """
    Create the external plugin folder tree so users know where plugins go.
    """
    for sub in _PLUGIN_DIRS:
        (plugins / sub).mkdir(parents=True, exist_ok=True)
    readme = plugins / "README.txt"
    if not readme.exists():
        readme.write_text(_PLUGIN_README, encoding="utf-8")

def _configure_frozen_env() -> None:
    """One-time setup when running as a PyInstaller bundle."""
    if not (getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS")):
        return

    # External plugins: the backend's default (<repo>/.quantus/plugins) would be inside the bundle.
    plugins = _user_data_dir() / "plugins"
    _create_plugin_folders(plugins)
    os.environ.setdefault("QUANTUS_PLUGIN_DIR", str(plugins))

    qt_plugin_path = os.path.join(sys._MEIPASS, "PyQt6", "Qt6", "plugins")
    if os.path.isdir(qt_plugin_path):
        os.environ.setdefault("QT_PLUGIN_PATH", qt_plugin_path)

    if sys.platform == "darwin":
        # Finder-launched apps don't get Homebrew on PATH; the Clarius loader needs `lzop`.
        extra = ["/opt/homebrew/bin", "/usr/local/bin"]
        os.environ["PATH"] = os.pathsep.join(extra + [os.environ.get("PATH", "")])


def main() -> int:
    _configure_frozen_env()
    try:
        from src.qus.application_controller import create_application
        app_controller = create_application()
        app_controller.run()
    except Exception as e:
        if getattr(sys, "frozen", False):
            try:
                from PyQt6.QtWidgets import QApplication, QMessageBox
                _app = QApplication.instance() or QApplication(sys.argv)
                QMessageBox.critical(None, "QuantUS Error", str(e))
            except Exception:
                pass
        else:
            print(f"Error starting QuantUS: {e}")
            raise
        return 1
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()   # must run first: stops spawned workers relaunching the GUI
    sys.exit(main())
