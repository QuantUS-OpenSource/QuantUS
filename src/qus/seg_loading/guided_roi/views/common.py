"""Shared look and helpers for the Window Sizes & ROI step (dark theme matching the QuantUS GUI)."""

from typing import Callable, Optional

import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import QFrame, QLabel, QToolButton, QVBoxLayout, QWidget

BG = (42 / 255, 42 / 255, 42 / 255)
PANEL = (52 / 255, 52 / 255, 52 / 255)
GRID = (0.38, 0.38, 0.38)
TEXT = "white"
MUTED = "#bdbdbd"
LATERAL = "#ffb347"     # lateral width / window
AXIAL = "#4fa3ff"       # axial length / window
# loading screens (Guided ROI, Automatic ROI, Measured from the Data): one wording
LOADING_TITLE = "Computing Window Sizes and Power Spectra"
STARTING_TEXT = "Computing starting parameters..."   # correlation lengths etc., before the power spectra (no bar)
USABLE = "#ff4fd8"      # usable in sample and reference / shared band
UNUSABLE = "#ff3b3b"    # not usable / unusable rows
# spectra (power vs frequency vs depth) and power / bandwidth maps: the parametric maps' colour-blind-safe map
from engines.qus.quantus.visualizations.paramap.display import COLORMAP as SPEC_CMAP  # noqa: E402
REGION = "#7cd992"      # measured region on the reference

SIDEBAR_WIDTH = 340


def style_axes(ax, title: str = None, xlabel: str = None, ylabel: str = None) -> None:
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color((0.55, 0.55, 0.55))
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.8)
    if title is not None:
        ax.set_title(title, color=TEXT, fontsize=10, pad=6)
    if xlabel is not None:
        ax.set_xlabel(xlabel, color=TEXT, fontsize=9)
    if ylabel is not None:
        ax.set_ylabel(ylabel, color=TEXT, fontsize=9)


IMAGE_BG = "black"        # background of the B-mode images (outside the sector)


def probe_at_bottom(image) -> bool:
    """True when the loader shows this image with the probe at the bottom (tilt 180: the image of tilt 0 flipped
    top to bottom, left / right unchanged, e.g. Clarius endocavity probes, loader option probe_at_bottom). The
    B-mode / depth axes here are plotted from RF-grid positions, so they follow it by reversing the depth limits
    (depth_lim); the lateral axis is unchanged."""
    try:
        return abs(abs(float(getattr(image, "tilt", 0) or 0)) - 180.0) < 1e-6
    except (TypeError, ValueError):
        return False


def depth_lim(shallow: float, deep: float, bottom: bool) -> tuple:
    """Depth-axis limits: probe at the top (deep end at the bottom), or with bottom=True the probe at the bottom."""
    return (shallow, deep) if bottom else (deep, shallow)


def _clamp_range(a: float, b: float, home: tuple) -> tuple:
    """(a, b) shifted to lie inside home, keeping its width and orientation (an inverted depth axis stays so)."""
    lo_h, hi_h = sorted(home)
    lo, hi = sorted((a, b))
    w = hi - lo
    lo = min(max(lo, lo_h), hi_h - w)
    return (lo, lo + w) if a <= b else (lo + w, lo)


class WheelZoom:
    """Scroll on an image's axes: zoom in / out around the cursor (never beyond the whole image); right-click:
    the whole image again. The zoom is kept across redraws: call apply(ax) after setting the axes' full limits."""

    def __init__(self, canvas, get_ax):
        self.canvas, self.get_ax = canvas, get_ax
        self.view, self.home = None, None
        canvas.mpl_connect("scroll_event", self._scroll)
        canvas.mpl_connect("button_press_event", self._press)

    def apply(self, ax) -> None:
        """After a redraw: remember the full limits, then restore the zoom."""
        self.home = (ax.get_xlim(), ax.get_ylim())
        if self.view is not None:
            ax.set_xlim(*self.view[0])
            ax.set_ylim(*self.view[1])

    def reset(self) -> None:
        self.view = None
        ax = self.get_ax()
        if ax is not None and self.home is not None:
            ax.set_xlim(*self.home[0])
            ax.set_ylim(*self.home[1])
            self.canvas.draw_idle()

    def _scroll(self, event) -> None:
        ax = self.get_ax()
        if ax is None or event.inaxes is not ax or event.xdata is None:
            return
        if self.home is None:
            self.home = (ax.get_xlim(), ax.get_ylim())
        f = 0.8 if event.step > 0 else 1.25
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        cx, cy = event.xdata, event.ydata
        nx = (cx + (x0 - cx) * f, cx + (x1 - cx) * f)
        ny = (cy + (y0 - cy) * f, cy + (y1 - cy) * f)
        (hx0, hx1), (hy0, hy1) = self.home
        if abs(nx[1] - nx[0]) >= abs(hx1 - hx0) * 0.999 or abs(ny[1] - ny[0]) >= abs(hy1 - hy0) * 0.999:
            self.reset()                              # zoomed all the way out: the whole image
            return
        self.view = (_clamp_range(*nx, self.home[0]), _clamp_range(*ny, self.home[1]))
        ax.set_xlim(*self.view[0])
        ax.set_ylim(*self.view[1])
        self.canvas.draw_idle()

    def _press(self, event) -> None:
        ax = self.get_ax()
        if event.button == 3 and ax is not None and event.inaxes is ax:
            self.reset()


def style_legend(legend) -> None:
    if legend is None:
        return
    legend.get_frame().set_facecolor(BG)
    legend.get_frame().set_edgecolor((0.45, 0.45, 0.45))
    for text in legend.get_texts():
        text.set_color(TEXT)


def bmode_db(rf_2d: np.ndarray, dynamic_range_db: float = 60.0) -> np.ndarray:
    """Log-compressed Hilbert envelope (dB re max, clipped to the dynamic range) of one RF frame."""
    from engines.qus.quantus.seg_loading.correlation_length.correlation import envelope_frames

    env = envelope_frames(np.asarray(rf_2d, dtype=float)[None])[0]
    with np.errstate(divide="ignore"):
        db = 20 * np.log10(env / env.max())
    return np.clip(np.nan_to_num(db, neginf=-dynamic_range_db), -dynamic_range_db, 0)


def tgc_db(image, frame: Optional[int] = None, phantom: bool = False) -> Optional[np.ndarray]:
    """Gain (dB per RF sample) the loader removed from frame `frame` of rf_data (or of phantom_rf_frames), or None
    if it removed none (loaders that keep the TGC; Clarius RF removes it so the QUS parameters are computed on
    TGC-free RF)."""
    arr = getattr(image, "phantom_tgc_db" if phantom else "rf_tgc_db", None)
    if arr is None:
        return None
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return arr
    k = 0 if frame is None else int(frame)
    return arr[k] if 0 <= k < len(arr) else None


def rf_as_recorded(rf_2d: np.ndarray, gain_db: Optional[np.ndarray]) -> np.ndarray:
    """One RF frame (samples, lines) with the removed gain put back (gain_db: dB per sample; None: unchanged)."""
    if gain_db is None:
        return rf_2d
    g = 10 ** (np.asarray(gain_db, dtype=float) / 20)
    out = np.array(rf_2d, dtype=float)
    n = min(len(g), out.shape[0])
    out[:n] *= g[:n, None]
    return out


def bmode_db_as_recorded(image, rf_2d: np.ndarray, frame: Optional[int] = None, phantom: bool = False,
                         dynamic_range_db: float = 60.0) -> np.ndarray:
    """bmode_db of an RF frame with the scanner's TGC put back: for what was tuned on RF as recorded (the vessel
    guide, liver capsule, speckle size), so it finds the same as before the loader removed the TGC."""
    return bmode_db(rf_as_recorded(rf_2d, tgc_db(image, frame, phantom)), dynamic_range_db)


def display_bmode_db(image, frame: Optional[int] = None, dynamic_range_db: float = 60.0) -> np.ndarray:
    """The B-mode to show for frame `frame` on the RF grid, in dB (-dynamic_range_db to 0, as bmode_db): the
    loader's display B-mode when it is on the RF grid (Clarius: the scanner's own env.raw image, its grey levels
    mapped linearly onto the range), else made from the RF with any removed TGC put back."""
    rf = np.asarray(image.rf_data)
    k = 0 if frame is None else int(frame)
    bm = getattr(image, "bmode", None)
    if getattr(image, "bmode_on_rf_grid", False) and bm is not None:
        bm = np.asarray(bm)
        b = bm[k] if bm.ndim == 3 else bm
        if b.shape == rf.shape[-2:]:
            return (np.asarray(b, dtype=float) / 255.0 - 1.0) * dynamic_range_db
    rf2 = rf[k] if rf.ndim == 3 else rf
    return bmode_db_as_recorded(image, rf2, frame, dynamic_range_db=dynamic_range_db)


def first_frame(rf: np.ndarray) -> np.ndarray:
    rf = np.asarray(rf)
    return rf[0] if rf.ndim == 3 else rf


def heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("font-size: 22px; font-weight: bold;")
    return label


def hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color: rgb(190, 190, 190);")
    return label


def results_box() -> QLabel:
    label = QLabel()
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setStyleSheet("font-size: 13px; padding: 6px; border: 1px solid rgb(80, 80, 80);")
    return label


def error_label() -> QLabel:
    label = QLabel()
    label.setWordWrap(True)
    label.setStyleSheet("color: rgb(255, 110, 110);")
    label.hide()
    return label


ACCENT = "rgb(90, 37, 255)"   # the GUI's purple (selected buttons, Accept)
# sliders in the GUI's purple: filled track up to the handle, round handle; grey when disabled
SLIDER_STYLE = f"""
QSlider::groove:horizontal {{ height: 4px; background: rgb(85, 85, 85); border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; border: 1px solid white; width: 12px; height: 12px;
                              margin: -5px 0; border-radius: 7px; }}
QSlider::sub-page:horizontal:disabled {{ background: rgb(95, 95, 95); }}
QSlider::handle:horizontal:disabled {{ background: rgb(95, 95, 95); border-color: rgb(130, 130, 130); }}
"""


def section_rule() -> QWidget:
    """Faint grey line between left-panel sections, inset from both sides."""
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(18, 4, 18, 4)
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setFixedHeight(1)
    line.setStyleSheet("QFrame { border: none; background: rgb(72, 72, 72); }")
    lay.addWidget(line)
    return box


class CollapsibleSection(QWidget):
    """Left-panel section that opens / closes from its heading, with a faint inset line above it; add widgets
    to .body. note: a muted line at the top of the section (hidden with it). opened: open at the start."""

    def __init__(self, text: str, tip: str = None, parent=None, note: str = None, opened: bool = False):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(section_rule())
        self.toggle = QToolButton()
        self.toggle.setText(text.upper())
        self.toggle.setCheckable(True)
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.toggle.setStyleSheet(f"QToolButton {{ border: none; color: {MUTED}; font-size: 12px; font-weight: bold; "
                                  "letter-spacing: 1px; }")
        if tip:
            self.toggle.setToolTip(tip)
        lay.addWidget(self.toggle)
        self.content = QWidget()
        self.body = QVBoxLayout(self.content)
        self.body.setContentsMargins(0, 0, 0, 0)
        if note:
            self.body.addWidget(hint(note))
        lay.addWidget(self.content)
        self.content.hide()
        self.toggle.toggled.connect(self.set_open)
        self.set_open(opened)

    def set_open(self, on: bool) -> None:
        self.content.setVisible(on)
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        if self.toggle.isChecked() != on:
            self.toggle.setChecked(on)


def stop_worker(worker) -> None:
    """Disconnect a Worker so its result is ignored (it finishes in the background)."""
    if worker is None:
        return
    for sig in (worker.done, worker.failed, worker.progress):
        try:
            sig.disconnect()
        except TypeError:
            pass
    # no wait(): a running Worker keeps itself alive (_RUNNING) and finishes in the background,
    # so leaving a page never blocks the GUI; results go nowhere once disconnected


_RUNNING = set()  # running workers keep themselves alive, so deleting a page never destroys a running QThread
_QUIT_HOOKED = False


def _wait_all_on_quit() -> None:
    for worker in list(_RUNNING):
        worker.wait()


class Worker(QThread):
    """Runs fn() off the GUI thread; emits done(result) or failed(exception). Has no Qt parent:
    it holds a reference to itself from start() until it finishes, and running workers are waited
    for when the application quits."""

    done = pyqtSignal(object)
    failed = pyqtSignal(object)
    progress = pyqtSignal(float, str)   # fraction 0-1, message (with_progress=True)

    def __init__(self, fn: Callable, parent=None, with_progress: bool = False):
        super().__init__(None)
        self._fn = fn
        self._with_progress = with_progress
        self.finished.connect(lambda: _RUNNING.discard(self))

    def start(self, *args) -> None:
        global _QUIT_HOOKED
        _RUNNING.add(self)  # before the thread runs, so there is no window where it can be collected
        if not _QUIT_HOOKED:
            from PyQt6.QtWidgets import QApplication

            app = QApplication.instance()
            if app is not None:
                app.aboutToQuit.connect(_wait_all_on_quit)
                _QUIT_HOOKED = True
        super().start(*args)

    def run(self) -> None:
        import warnings

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                self.done.emit(self._fn(self.progress.emit) if self._with_progress else self._fn())
        except Exception as e:  # reported in the page
            self.failed.emit(e)


# ---------------------------------------------------------------- cine frame numbers
# Frames are indexed 0..n-1 in the loaded image; after frames were excluded (frame selection step) the image
# holds a subset and image.frame_indices gives each one's original cine index. Everything shown to the user
# and saved in ROI files uses the original cine numbers (1-based on screen).

def frame_numbers(image) -> list:
    """1-based original cine number of each frame the image holds."""
    idx = getattr(image, "frame_indices", None)
    if idx is not None:
        return [int(i) + 1 for i in idx]
    rf = getattr(image, "rf_data", None)
    n = rf.shape[0] if rf is not None and np.ndim(rf) == 3 else 1
    return list(range(1, n + 1))


def parse_frames(text: str, n_frames: int, numbers=None) -> list:
    """'1-40, 45-60, 70' (frame numbers as shown, inclusive) -> sorted 0-based positions. numbers: the shown
    number of each position (default 1..n_frames). ValueError if malformed / not a frame held / empty."""
    numbers = list(numbers) if numbers is not None else list(range(1, n_frames + 1))
    pos = {num: k for k, num in enumerate(numbers)}
    lo_all, hi_all = min(numbers), max(numbers)
    frames = set()
    for part in text.replace(";", ",").split(","):
        part = part.strip().replace("\u2013", "-")
        if not part:
            continue
        a, sep, b = part.partition("-")
        try:
            lo, hi = int(a), int(b) if sep else int(a)
        except ValueError:
            raise ValueError(f"'{part}' is not a frame or a range") from None
        if lo > hi:
            lo, hi = hi, lo
        if lo < lo_all or hi > hi_all:
            raise ValueError(f"'{part}' is outside frames {lo_all}-{hi_all}")
        held = [pos[v] for v in range(lo, hi + 1) if v in pos]
        if not held:
            raise ValueError(f"'{part}': {'that frame was' if lo == hi else 'those frames were'} excluded")
        frames.update(held)
    if not frames:
        raise ValueError("no frames given")
    return sorted(frames)


def format_frames(frames, numbers=None) -> str:
    """0-based positions -> '1-40, 45-60, 70' in shown frame numbers (numbers: shown number of each position,
    default position + 1). Runs are of consecutive shown numbers."""
    shown = sorted(numbers[f] if numbers is not None else f + 1 for f in frames)
    out, i = [], 0
    while i < len(shown):
        j = i
        while j + 1 < len(shown) and shown[j + 1] == shown[j] + 1:
            j += 1
        out.append(f"{shown[i]}" if i == j else f"{shown[i]}-{shown[j]}")
        i = j + 1
    return ", ".join(out)


# ---------------------------------------------------------------- where ROIs are saved
WINDOWS_USED = "#ff9f1c"   # outer edge of the windows used (band check / spectra), on every ROI screen


def default_roi_folder(image):
    """Folder of the scan's raw data file: ROIs are saved next to it."""
    from pathlib import Path
    scan = Path(getattr(image, "scan_path", "") or ".")
    return scan.parent if scan.suffix else scan


def roi_file_path(target: str, image, kind: str):
    """Where an accepted ROI is saved: target is a folder (default: the scan's folder) -> <kind>ROI_<date>-<time>.pkl
    in it (the scan's name is inside the file), or a .pkl file name. Never overwrites (a numbered name if it exists)."""
    from datetime import datetime
    from pathlib import Path
    p = Path(target.strip()) if target and target.strip() else default_roi_folder(image)
    if p.suffix.lower() not in (".pkl", ".pickle"):
        p = p / f"{kind}ROI_{datetime.now().strftime('%Y%m%d-%H%M%S')}.pkl"
    if p.exists():
        n = 2
        while (c := p.with_name(f"{p.stem}_{n}{p.suffix}")).exists():
            n += 1
        p = c
    return p


def draw_frame_dividers(painter, n: int, width: int, height: int) -> None:
    """Faint gray outline of every frame cell of a cine bar (cells change width with the number of frames); skipped
    when the cells are too narrow to show it."""
    from PyQt6.QtGui import QColor, QPen
    if n <= 1 or width / n < 4:
        return
    painter.setPen(QPen(QColor(150, 150, 150, 110), 1))
    for f in range(1, n):
        x = int(f * width / n)
        painter.drawLine(x, 2, x, height - 3)
