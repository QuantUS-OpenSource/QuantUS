"""Guided ROI screen: power check with the correlation-length window, then draw the
ROI with a live band check. The window comes from the
correlation lengths (computed automatically; 'Adjust window sizes...' opens their settings)."""

import threading
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib import patheffects
from matplotlib.widgets import RectangleSelector

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QFormLayout, QFrame, QPushButton, QLineEdit, QMessageBox, QDoubleSpinBox,
    QLabel, QCheckBox, QButtonGroup, QSlider, QScrollArea, QSizePolicy, QSpinBox, QProgressBar, QStackedWidget,
)

from engines.qus.quantus.seg_loading.correlation_length import (
    NyquistError, calc_first_pass_from_image, intersect_first_pass, positions_from_image,
)
from engines.qus.quantus.seg_loading.correlation_length.first_pass import (
    ABOVE_NOISE_DB, MIN_SIGNAL_POWER_DB, with_usable_level,
)
from engines.qus.quantus.seg_loading.correlation_length.roi import (
    FULL_WINDOWS, blocks_in_roi, check_sector_roi, is_shape_spec, roi_from_spec, save_roi_pkl, sector_roi_from_box,
)
from matplotlib.path import Path as MplPath
from src.qus.seg_loading.guided_roi.views.manual_roi_page import _closed_spline, _densify, _open_spline, is_curvilinear
from src.qus.seg_loading.guided_roi import GUIDED_ROI
from engines.qus.quantus.image_loading.frame_selection import roi_frames_to_cine
from .common import (
    CollapsibleSection, SLIDER_STYLE,
    IMAGE_BG, WheelZoom, depth_lim, probe_at_bottom,
    BG, LOADING_TITLE, MUTED, SPEC_CMAP, STARTING_TEXT, TEXT, UNUSABLE, USABLE, Worker, bmode_db,
    bmode_db_as_recorded, display_bmode_db,
    default_roi_folder, error_label, first_frame, frame_numbers, heading,
    roi_file_path,
    hint, results_box, stop_worker, style_axes, style_legend,
)

FIND_PRESS = "Press <b>Find ROIs</b> to search."   # Automatic ROI banner (the button is on the banner)
FIND_STYLE = ("QPushButton { color: white; font-weight: bold; font-size: 14px; background: rgb(90, 37, 255); "
              "border-radius: 8px; padding: 6px 22px; } QPushButton:disabled { background: rgb(70, 70, 70); "
              "color: #9a9a9a; }")
NOT_CHECKED_ALPHA = 0.55  # dimming of the image outside the power check area
ALL_LINES_BAND = "#c8c8c8"  # spectra plot: shared band over all lines (dotted)
FAN_HANDLE_PX = 12        # fan ROI handles: a press this close (screen pixels) grabs one
ERASE_RADIUS_MM = 1.5     # vessel eraser: a click removes the possible vessel(s) within this distance
CAPSULE = "#9db4ff"       # liver capsule (solid) and the ROI upper limit below it (dashed)
CAPTURE_ZONE = "#c9a3ff"  # Reference B-mode: the shown capture's own edge zone (dashed), vs the combined one (white)
ZONE_TOL = 0.005          # share of an ROI allowed in those zones before it is flagged (outline edge pixels)
LEGEND_MAX_FRAC = 0.6    # at most this share of the canvas under the plots (legends, display row, toggles)
LEGEND_MARGIN_PX = 8      # gap between the lowest legend and the bottom of the canvas
DISABLED_TEXT = "rgb(115, 115, 115)"
DISABLED_SPIN_STYLE = (f"QDoubleSpinBox:disabled {{ color: {DISABLED_TEXT}; background: rgb(44, 44, 44); "
                       "border-color: rgb(60, 60, 60); }")
BMODE_DR_DEFAULT = 60    # B-mode display: dynamic range (contrast) and top of the gray scale (brightness), dB
NOTE_YELLOW = "#ffd84d"   # "quick power check only" note
ROI_TITLE = "Spectra: ROI Average"
IMAGE_TITLE = "Spectra: Entire Image\n(laterally averaged)"   # right plot before an ROI is drawn
# ... when the excluded zones are on: averaged only inside the white dashed lines (probe edge / ring-down left out)
IMAGE_TITLE_ZONES = "Spectra: Inside the Dashed Lines\n(laterally averaged)"
MAP_CMAP = SPEC_CMAP     # same colour-blind-safe map as the parametric maps
OVERLAY_ALPHA = 0.55      # colour overlay on the B-mode (the B-mode stays visible underneath)
DONT_USE_STYLE = ("QPushButton { color: white; font-weight: bold; background: rgb(170, 45, 45); border-radius: 10px; "
                  "padding: 5px 14px; }")
USE_STYLE = ("QPushButton { color: white; font-weight: bold; background: rgb(35, 135, 75); border-radius: 10px; "
             "padding: 5px 14px; }")
PENDING_STYLE = ("QPushButton { color: #bdbdbd; background: rgb(60, 60, 60); border-radius: 10px; padding: 5px 14px; }")
EDIT_PAUSE_MS = 1500     # ROI size / vessel limit boxes: wait this long after the last click before recomputing
TOGGLE_STYLE = """
QPushButton { padding: 4px 12px; border: 1px solid rgb(110, 110, 110); border-radius: 10px; }
QPushButton:checked { background: rgb(90, 37, 255); border-color: rgb(90, 37, 255); color: white; }
"""
VESSEL = "#3fe0ff"        # possible vessel: dark region of the B-mode (bmode_mask.DarkVesselMap)
VESSEL_DB_DEFAULT = -6.0  # possible vessel if the darkest line mean is below this (dB vs the surrounding tissue)
CM = 0.1                  # display unit: plots and text in cm (positions and settings stay in mm)
ACCEPTED = "#3ddc84"      # cine frame accepted: every ROI row usable, no possible vessel in the ROI
MIN_BW_DEFAULT_MHZ = 1.5  # narrowest shared ROI band that passes (the user sets it per study)


def band_passes(b, min_bw_mhz: float) -> bool:
    """The ROI band check passes: every depth row usable and a shared band at least min_bw_mhz wide."""
    return (b is not None and bool(b.all_rows_usable) and bool(np.isfinite(b.bw_mhz))
            and float(b.bw_mhz) >= max(min_bw_mhz, 0.0) - 1e-9)


class _ChoiceButtons(QWidget):
    """Exclusive toggle buttons (e.g. Sample | Reference) with a combo box's currentText / currentTextChanged."""
    currentTextChanged = pyqtSignal(str)

    def __init__(self, choices, tips=None, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        for i, text in enumerate(choices):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setStyleSheet(TOGGLE_STYLE)
            if tips:
                b.setToolTip(tips[i])
            self._group.addButton(b)
            lay.addWidget(b)
        self._group.buttons()[0].setChecked(True)
        self._group.buttonToggled.connect(lambda b, on: on and self.currentTextChanged.emit(b.text()))

    def currentText(self) -> str:
        return self._group.checkedButton().text()


class _Selector(RectangleSelector):
    """RectangleSelector without the second full redraw after every draw: its artists are animated (never in the
    canvas's own drawing), so the finished drawing already is the blit background. (The stock one redraws the
    whole figure once more to be safe: twice the time of every redraw of this screen.)"""

    def update_background(self, event):
        if not self.useblit:
            return
        artists = sorted(self.artists + self._get_animated_artists(), key=lambda a: a.get_zorder())
        if not all(a.get_animated() for a in artists):
            super().update_background(event)
            return
        self.background = self.canvas.copy_from_bbox(self.ax.bbox)
        for a in artists:
            if a.get_visible():
                self.ax.draw_artist(a)


class FanRaster:
    """RF-grid arrays (samples x lines, decimated by `step` rows) as a screen-resolution image of the scan
    geometry: a lookup (built once) from each image pixel to the nearest RF sample; pixels outside the scan masked.
    Drawing an image is far faster than a mesh of one quad per sample (the B-mode and its shadings)."""

    WIDTH_PX = 1200

    def __init__(self, axial_mm, lateral_mm, step: int):
        from scipy.spatial import cKDTree
        ax_d, lat_d = np.asarray(axial_mm, float)[::step], np.asarray(lateral_mm, float)[::step]
        self.shape = ax_d.shape
        x0, x1 = float(np.nanmin(lat_d)), float(np.nanmax(lat_d))
        z0, z1 = float(np.nanmin(ax_d)), float(np.nanmax(ax_d))
        w = self.WIDTH_PX
        h = int(np.clip(round(w * (z1 - z0) / max(x1 - x0, 1e-9)), 50, 2000))
        px, pz = (x1 - x0) / w, (z1 - z0) / h
        xs = x0 + (np.arange(w) + 0.5) * px
        zs = z0 + (np.arange(h) + 0.5) * pz
        X, Z = np.meshgrid(xs, zs)
        ok = np.isfinite(ax_d) & np.isfinite(lat_d)
        pts = np.c_[lat_d[ok], ax_d[ok]]
        dist, idx = cKDTree(pts).query(np.c_[X.ravel(), Z.ravel()])
        flat = np.flatnonzero(ok.ravel())[idx]
        # outside the scan: farther from the nearest sample than the local sample spacing allows
        dl = np.abs(np.diff(lat_d, axis=1))
        spacing = np.maximum(np.r_["1", dl[:, :1], dl] if dl.size else np.ones(self.shape),
                             np.nanmedian(np.abs(np.diff(ax_d[:, self.shape[1] // 2]))))
        lim = 0.75 * spacing.ravel()[flat] + 0.75 * max(px, pz)
        self.index = flat.reshape(h, w)
        self.outside = (dist > lim).reshape(h, w)
        self.extent = (x0, x1, z1, z0)                 # (left, right, bottom, top): depth grows downward

    def image(self, values) -> np.ma.MaskedArray:
        """A decimated RF-grid array (or a boolean mask) as the image (masked outside the scan)."""
        v = np.asarray(values)
        return np.ma.masked_array(v.ravel()[self.index], mask=self.outside)


_RASTERS: "OrderedDict" = None
_RASTERS_LOCK = threading.Lock()


def fan_raster(axial_mm, lateral_mm, step: int) -> FanRaster:
    """FanRaster for this geometry, built once per geometry and step and kept for the next screens (the last few):
    the images of a stack share their scan geometry, so only the first one pays for the lookup. Thread-safe (the
    stack precompute builds it in the background)."""
    global _RASTERS
    import hashlib
    from collections import OrderedDict
    ax, lat = np.ascontiguousarray(axial_mm, dtype=float), np.ascontiguousarray(lateral_mm, dtype=float)
    key = (ax.shape, int(step), hashlib.sha1(ax.tobytes()).hexdigest(), hashlib.sha1(lat.tobytes()).hexdigest())
    with _RASTERS_LOCK:
        if _RASTERS is None:
            _RASTERS = OrderedDict()
        r = _RASTERS.get(key)
        if r is not None:
            _RASTERS.move_to_end(key)
            return r
    r = FanRaster(ax, lat, step)
    with _RASTERS_LOCK:
        _RASTERS[key] = r
        while len(_RASTERS) > 4:
            _RASTERS.popitem(last=False)
    return r


class FrameStrip(QWidget):
    """One cell per cine frame: green accepted, red not accepted, grey not checked yet; faded outside the
    frames to analyse; white marker on the frame shown. Click / drag to show a frame."""

    frame_clicked = pyqtSignal(int)

    def __init__(self, n_frames: int, parent=None):
        super().__init__(parent)
        self.n = max(1, n_frames)
        self.status = {}              # frame -> True / False
        self.selected = set(range(self.n))
        self.current = 0
        self.setFixedHeight(16)
        self.setMouseTracking(False)
        self.setToolTip("Green: used for the analysis. Red: not used. Red line underneath: not accepted by the "
                        "check (an ROI row not usable, or too much possible vessel). Grey: not checked yet. "
                        "Click to show a frame.")

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        w, h = self.width(), self.height()
        for f in range(self.n):
            x0, x1 = int(f * w / self.n), int((f + 1) * w / self.n)
            st = self.status.get(f)
            used = f in self.selected
            c = QColor("#5a5a5a" if st is None else ACCEPTED if used else UNUSABLE)
            p.fillRect(x0, 2, max(1, x1 - x0), h - 4, c)
            if st is False:                           # not accepted by the check (dark red on a frame not used)
                p.fillRect(x0, h - 5, max(1, x1 - x0), 3, QColor(UNUSABLE if used else "#6e0f0f"))
        from src.qus.seg_loading.guided_roi.views.common import draw_frame_dividers
        draw_frame_dividers(p, self.n, w, h)
        x0, x1 = int(self.current * w / self.n), int((self.current + 1) * w / self.n)
        p.setPen(QColor("white"))
        p.drawRect(x0, 0, max(2, x1 - x0) - 1, h - 1)
        p.end()

    def _emit(self, x) -> None:
        self.frame_clicked.emit(int(np.clip(x * self.n / max(1, self.width()), 0, self.n - 1)))

    def mousePressEvent(self, e) -> None:
        self._emit(e.position().x())

    def mouseMoveEvent(self, e) -> None:
        self._emit(e.position().x())


class RoiBandPage(QWidget):
    """First pass on reference + sample, usable region on the sample B-mode, box ROI + band check."""

    accepted = pyqtSignal(object)        # dict: seg_path, roi, first pass summary
    back_requested = pyqtSignal()
    adjust_requested = pyqtSignal()      # open the correlation-length / first-pass settings
    first_pass_done = pyqtSignal(object) # FirstPassIntersect (usable depths -> window depth range)

    def __init__(self, image_data, parent: Optional[QWidget] = None, auto: bool = False):
        super().__init__(parent)
        self.setStyleSheet(SLIDER_STYLE)  # every slider on the screen in the GUI's purple
        self._auto = auto                 # Automatic ROI: the screen places the best ROI itself
        self._auto_worker, self._auto_cancel = None, threading.Event()
        self._search_requested = False    # Find ROIs pressed before the inputs were ready: start when they are
        self._searching = False           # a search is running (the frame strip shows its progress)
        self._search_frame_list = []
        self._auto_defaults_done = False
        self._anchor_mm = None            # point clicked in the organ (lateral, depth mm): every ROI contains it
        self._picking = False             # waiting for the click (search around a point: off by default)
        self._activate_on_release = False
        self._legend_ncol = 1             # B-mode legend columns (2 when one column does not fit: _fit_legends)
        self._auto_rois = None            # {frame: {"box": selector extents mm, "size": (depth, width) cm}}
        self._auto_version = 0            # bumps with each search (frame check key)
        self._user_roi_edit = False       # the ROI change came from the user (drag / size boxes)
        self._frame_bright = {}           # bright-structure masks per frame (diaphragm, capsule)
        self._capsules = {}               # liver capsule per frame (liver_capsule.CapsuleLine), detected when needed
        self._capsule_masks = {}          # (frame, gap, offset): RF-grid mask above the ROI upper limit
        self._capsule_proxies = []
        self._erased = {}                 # vessel eraser: {frame: [clicked points (lateral, depth mm)]}
        self._erase_idx = {}              # point -> nearest RF-grid (row, line)
        self._erase_cache = {}            # id(mask) -> (mask, points, erased mask)
        self._anchor_artist = None
        self._bright_artists, self._bright_proxy = [], None
        self._image = image_data
        rf_all = np.asarray(image_data.rf_data)
        self._n_frames = rf_all.shape[0] if rf_all.ndim == 3 else 1
        self._numbers = frame_numbers(image_data)   # original cine number of each frame (frames may be excluded)
        self._frame = 0                   # frame shown; the power check and vessel guide use it
        self._first_frame_shown = 0
        rf = first_frame(image_data.rf_data)
        self._axial, self._lateral = positions_from_image(image_data, *rf.shape)
        # self._bmode: the shown frame's B-mode as recorded (TGC put back), for the vessel guide and liver capsule,
        # tuned on it; what is drawn is the display B-mode (_display_bmode: the scanner's own image)
        self._bmode = bmode_db_as_recorded(image_data, rf, 0)
        self._ref_fp = {}                 # reference first pass per settings (does not change with the frame)
        self._vessel_maps = {}            # DarkVesselMap per frame (last few)
        self._speckle_mm = reference_speckle_mm(image_data)   # vessel guide scale: one size for every frame
        self._intersect = None
        self._roi = None
        self._roi_extents = None
        self._windows = None
        self.correlation_settings: Optional[dict] = None   # correlation page settings, saved with the ROI
        self._job = None   # settings of the first pass that is running / last ran
        self._worker: Optional[Worker] = None
        self._selector: Optional[RectangleSelector] = None
        self._vessel_artists = []
        self._build_ui()
        self._bm = None                   # DarkVesselMap (vessel guide: dark regions) of the shown frame
        self._bm_masks = None
        self._bm_error: Optional[str] = None
        self._bm_worker: Optional[Worker] = None
        self._start_vessel_map()

    def _start_vessel_map(self) -> None:
        """Vessel guide for the shown frame: cached, else built in the background (~0.1-0.3 s)."""
        frame = self._frame
        if frame in self._vessel_maps:
            self._on_bmode_mask((frame, self._vessel_maps[frame]))
            return
        if self._bm_worker is not None and self._bm_worker.isRunning():
            return                        # _on_bmode_mask starts the one for the new frame
        bmode, axial, lateral, speckle = self._bmode, self._axial, self._lateral, self._speckle_mm

        def build():
            from src.qus.seg_loading.guided_roi.bmode_mask import DarkVesselMap
            return frame, DarkVesselMap(bmode, axial, lateral, speckle_mm=speckle)

        self._bm_worker = Worker(build, self)
        self._bm_worker.done.connect(self._on_bmode_mask)
        self._bm_worker.failed.connect(self._on_bmode_mask_failed)
        self._bm_worker.start()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        side_frame = QFrame()
        side_frame.setFixedWidth(340)
        side = QVBoxLayout(side_frame)
        side.addWidget(heading("Automatic ROI" if self._auto else "Guided ROI"))
        self._names_hint = hint(f"Sample: {self._image.scan_name}\nReference: {self._image.phantom_name}")
        side.addWidget(self._names_hint)
        # reference captures with a weak side (poor contact?): warning, show / drop it (_update_ref_check)
        self._ref_check = QFrame()
        self._ref_check.setObjectName("refCheck")
        self._ref_check.setStyleSheet(f"QFrame#refCheck {{ border: 1px solid {NOTE_YELLOW}; border-radius: 6px; }}")
        self._ref_check_lay = QVBoxLayout(self._ref_check)
        self._ref_check_lay.setContentsMargins(8, 6, 8, 6)
        self._ref_check.hide()
        side.addWidget(self._ref_check)
        # WINDOW SIZES (top, closed): the analysis window (correlation lengths on the reference), one short line
        # with the details on hover, and the Adjust dialog
        win_sec = CollapsibleSection("Window sizes", "The analysis window size, from correlation lengths measured on "
                                     "the reference phantom")
        side.addWidget(win_sec)
        self._window_box = results_box()
        self._window_box.setText("Window: computing correlation lengths...")
        win_sec.body.addWidget(self._window_box)
        self._adjust_button = QPushButton("Adjust window sizes...")
        self._adjust_button.setToolTip("Correlation-length settings and plots, power check depth step")
        win_sec.body.addWidget(self._adjust_button)
        self._windows_section = win_sec
        # rarely changed, collapsed (placed under the passing criteria): excluded zones
        self._where_section = CollapsibleSection(
            "Excluded zones", "Keep ROIs off the probe's edge and ring-down zones, and below the liver capsule")
        advl = self._where_section.body
        # where the system, not the tissue, limits the data (measured on the reference: auto_roi.system_zones)
        self._edge_on = QCheckBox("Keep ROIs off the probe's edge and ring-down zones")
        self._edge_on.setChecked(True)
        self._edge_on.setToolTip("Measured on the reference phantom (homogeneous, so any change is the system's): "
                                 "the sides where its power differs from the image centre at the same depth (the "
                                 "receive aperture is cut off by the end of the array, more so with depth; made "
                                 "symmetric with the wider side) and the ring-down at the top. Outlined dashed "
                                 "white; the ROIs are kept out of them.")
        advl.addWidget(self._edge_on)
        edge_row = QHBoxLayout()
        edge_row.setContentsMargins(0, 0, 0, 0)
        edge_row.addWidget(QLabel("Edge: reference differs from centre by >"))
        self._edge_db = QDoubleSpinBox()
        self._edge_db.setRange(0.5, 20.0)
        self._edge_db.setDecimals(1)
        self._edge_db.setSingleStep(0.5)
        self._edge_db.setSuffix(" dB")
        self._edge_db.setValue(EDGE_DB_DEFAULT)
        self._edge_db.setKeyboardTracking(False)
        self._edge_db.setStyleSheet(DISABLED_SPIN_STYLE)
        edge_row.addWidget(self._edge_db)
        edge_row.addStretch()
        advl.addLayout(edge_row)
        self._zone_label = hint("")
        self._zone_label.hide()                         # not shown: the figure draws the zones (kept for its text)
        self._edge_on.toggled.connect(self._edge_db.setEnabled)
        self._edge_on.toggled.connect(lambda _on: self._on_zone_settings())
        self._edge_db.valueChanged.connect(lambda _v: self._on_zone_settings())
        # in vivo liver: the ROI's upper edge a set distance below the liver capsule (detected on each frame's B-mode)
        self._capsule_on = QCheckBox("Keep ROIs below the liver capsule (in vivo)")
        self._capsule_on.setChecked(False)          # off by default: turn on for in vivo liver
        self._capsule_on.setToolTip("The capsule is detected on each frame's B-mode: below the layered body wall "
                                    "(skin, fat, muscle), where the echo level drops to the more homogeneous liver. "
                                    "Drawn as a solid blue line; the dashed line below it is the ROI's upper limit "
                                    "(guideline: the upper edge of the measurement box 2 cm below the capsule). "
                                    "Turn off for ex vivo samples (no body wall).")
        advl.addWidget(self._capsule_on)
        cap_row = QHBoxLayout()
        cap_row.setContentsMargins(0, 0, 0, 0)
        cap_row.addWidget(QLabel("ROI top at least"))
        self._capsule_gap = QDoubleSpinBox()
        self._capsule_gap.setRange(0.0, 5.0)
        self._capsule_gap.setDecimals(1)
        self._capsule_gap.setSingleStep(0.5)
        self._capsule_gap.setSuffix(" cm")
        self._capsule_gap.setValue(CAPSULE_GAP_MM / 10)
        self._capsule_gap.setKeyboardTracking(False)
        self._capsule_gap.setStyleSheet(DISABLED_SPIN_STYLE)
        cap_row.addWidget(self._capsule_gap)
        cap_row.addWidget(QLabel("below it"))
        cap_row.addStretch()
        advl.addLayout(cap_row)
        off_row = QHBoxLayout()
        off_row.setContentsMargins(0, 0, 0, 0)
        off_row.addWidget(QLabel("Move the detected capsule"))
        self._capsule_offset = QDoubleSpinBox()
        self._capsule_offset.setRange(-50.0, 50.0)
        self._capsule_offset.setDecimals(0)
        self._capsule_offset.setSingleStep(1.0)
        self._capsule_offset.setSuffix(" mm")
        self._capsule_offset.setValue(0.0)
        self._capsule_offset.setKeyboardTracking(False)
        self._capsule_offset.setStyleSheet(DISABLED_SPIN_STYLE)
        self._capsule_offset.setToolTip("If the detected line is off: positive moves it deeper, negative shallower "
                                        "(along each beam line, every frame)")
        off_row.addWidget(self._capsule_offset)
        off_row.addStretch()
        advl.addLayout(off_row)
        self._capsule_label = hint("")
        advl.addWidget(self._capsule_label)
        for w in (self._capsule_gap, self._capsule_offset):
            self._capsule_on.toggled.connect(w.setEnabled)
            w.setEnabled(False)
            w.valueChanged.connect(lambda _v: self._on_capsule_settings())
        self._capsule_on.toggled.connect(lambda _on: self._on_capsule_settings())

        # power check depth step: in the Adjust dialog's Measurement section (step_box); changing it reruns the check
        self._step = QDoubleSpinBox()
        self._step.setRange(0.01, 20)
        self._step.setDecimals(2)
        self._step.setSingleStep(0.05)
        self._step.setSuffix(" mm")
        self._step.setKeyboardTracking(False)
        self._step.setToolTip("Depth step between the power check's rows (default a quarter of the axial window)")
        self._save_widget = QWidget()                  # save folder: the Save section of this screen
        adv = QFormLayout(self._save_widget)
        adv.setContentsMargins(0, 0, 0, 0)
        self._save_path = QLineEdit(str(self._default_save_path()))
        self._save_path.setToolTip("Folder the accepted ROI is saved in (default: the scan's folder), as "
                                   "GuidedROI_<date>-<time>.pkl (AutomaticROI_... for Automatic ROI); a .pkl "
                                   "file name is used as is")
        adv.addRow("Save ROIs in:", self._save_path)

        self._spectrum_src = _ChoiceButtons(            # in the display row above the plots (_build_display_row)
            ["Sample", "Reference"],
            ["Show the sample's spectra (ROI spectra plot and signal power map)",
             "Show the reference phantom's spectra (ROI spectra plot and signal power map)"])

        # PASSING CRITERIA (thresholds: draggable): set before drawing, so they come first
        self._checks_section = CollapsibleSection(
            "Passing criteria", "What an ROI (or cine frame) must meet to pass",
            note="An ROI (or cine frame) passes only if it meets all of these.")
        side.addWidget(self._checks_section)
        checks = self._checks_section.body
        self._checks_layout = checks                   # Automatic ROI adds its bright-structure limit here
        self._power_label = QLabel()
        self._power_slider = QSlider(Qt.Orientation.Horizontal)
        self._power_slider.setRange(int(ABOVE_NOISE_DB), 30)           # total dB above the noise floor
        self._power_slider.setValue(int(round(ABOVE_NOISE_DB + MIN_SIGNAL_POWER_DB)))
        self._power_slider.setToolTip("A block is usable (magenta) if its peak is at least this far above the "
                                      "noise floor in both sample and reference (default 15 dB). Band edges stay "
                                      f"at the noise floor + {ABOVE_NOISE_DB:g} dB.")
        checks.addWidget(self._power_label)
        checks.addWidget(self._power_slider)

        def slider(lo, hi, value, tip):
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(lo, hi)
            sl.setValue(value)
            sl.setToolTip(tip)
            return sl

        def onoff(tip):
            box = QCheckBox()
            box.setChecked(True)
            box.setToolTip(tip)
            return box

        def add_row(box, label, sl):
            """[x] label  /  slider: unticking switches it off and greys out its slider."""
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(box, 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(label, 1)
            checks.addLayout(row)
            checks.addWidget(sl)
            box.toggled.connect(sl.setEnabled)
            box.toggled.connect(label.setEnabled)

        # possible vessels: dark regions of the B-mode (bmode_mask.DarkVesselMap)
        self._show_vessels = onoff("Use the possible-vessel check: regions of the B-mode darker than the tissue "
                                   "around them (same depth and beam line), averaged along thin lines so thin vessels "
                                   "show. Off: no vessel check (the outlines are shown or hidden above the plots)")
        self._vessel_label = QLabel()
        self._vessel_slider = slider(-30, -4, int(round(VESSEL_DB_DEFAULT * 2)),
                                     "Possible vessel if the mean along a thin line (9 x 2.5 speckle sizes, about "
                                     "1 x 0.3 mm on L20) is this many dB below the tissue at that depth. "
                                     "Default -6 dB. Further right = less dark needed = MORE flagged.")  # x 0.5 dB
        add_row(self._show_vessels, self._vessel_label, self._vessel_slider)
        lim_row = QHBoxLayout()
        lim_row.setContentsMargins(0, 0, 0, 0)
        self._vessel_limit = QDoubleSpinBox()
        self._vessel_limit.setRange(0.0, 100.0)
        self._vessel_limit.setDecimals(1)
        self._vessel_limit.setSingleStep(0.5)
        self._vessel_limit.setSuffix(" %")
        self._vessel_limit.setValue(0.0)
        self._vessel_limit.setKeyboardTracking(False)
        self._vessel_limit.setToolTip("Largest share of the ROI that may be possible vessel. Above it the ROI "
                                      "outline turns red and a cine frame is not accepted. 0 % = no possible "
                                      "vessel allowed.")
        lim_row.addSpacing(24)                          # under the vessel check box: part of that check
        lim_label = QLabel("Allowed in the ROI: up to")
        lim_row.addWidget(lim_label)
        lim_row.addWidget(self._vessel_limit)
        lim_row.addStretch()
        checks.addLayout(lim_row)
        self._show_vessels.toggled.connect(self._vessel_limit.setEnabled)
        self._show_vessels.toggled.connect(lim_label.setEnabled)
        bw_row = QHBoxLayout()
        bw_row.setContentsMargins(0, 0, 0, 0)
        self._min_bw = QDoubleSpinBox()
        self._min_bw.setRange(0.0, 20.0)
        self._min_bw.setDecimals(1)
        self._min_bw.setSingleStep(0.1)
        self._min_bw.setSuffix(" MHz")
        self._min_bw.setValue(MIN_BW_DEFAULT_MHZ)
        self._min_bw.setKeyboardTracking(False)
        self._min_bw.setToolTip("Narrowest band shared by every ROI depth row (sample and reference) that passes. "
                                "Narrower: the ROI outline turns red, a cine frame is not accepted, and the "
                                "Automatic ROI search looks for ROIs with at least this band. 0 = any shared band.")
        bw_row.addWidget(QLabel("Minimum shared bandwidth:"))
        bw_row.addWidget(self._min_bw)
        bw_row.addStretch()
        checks.addLayout(bw_row)
        for lab in (self._power_label, self._vessel_label):
            lab.setWordWrap(True)
        self._update_threshold_labels()
        side.addWidget(self._where_section)
        save_sec = CollapsibleSection("Save", "Where the accepted ROI is saved")
        save_sec.body.addWidget(self._save_widget)
        side.addWidget(save_sec)
        self._fp_box = results_box()      # only "Running the first pass..." while it runs
        self._fp_box.hide()
        side.addWidget(self._fp_box)
        size_row = QHBoxLayout()
        size_row.setContentsMargins(0, 0, 0, 0)
        self._size_depth, self._size_width = QDoubleSpinBox(), QDoubleSpinBox()
        for sb, tip in ((self._size_depth, "ROI depth extent (cm)"),
                        (self._size_width, "ROI width (cm), across the beam lines at mid-depth (the arc on a "
                                           "curvilinear probe)")):
            sb.setRange(0.1, 30.0)
            sb.setDecimals(1)
            sb.setSingleStep(0.1)
            sb.setSuffix(" cm")
            sb.setKeyboardTracking(False)              # apply on Enter / arrows, not on every key
            sb.setStyleSheet(DISABLED_SPIN_STYLE)      # greyed out when the size does not apply
            sb.setToolTip(tip + ". Type a size or use the arrows: the ROI is resized about its centre "
                          "(created in the middle of the image if none is drawn).")
        self._size_depth.setValue(3.0)
        self._size_width.setValue(3.0)
        self._draft, self._dragging, self._move, self._moved = [], False, None, False
        if not self._auto:                             # Guided ROI: a fan / rectangle, or points / freehand
            self._draw_section = CollapsibleSection("Draw the ROI", "Drawing tools and the ROI size")
            side.addWidget(self._draw_section)
            draw = self._draw_section.body
            tools = QHBoxLayout()
            tools.setContentsMargins(0, 0, 0, 0)
            tools.addWidget(QLabel("Draw:"))
            self._tool_group = QButtonGroup(self)
            self._tool_group.setExclusive(True)
            self._tool_buttons = {}
            box_name = "Fan" if is_curvilinear(self._image) else "Rectangle"
            for key, text, tip in (
                    ("box", box_name, "Drag a box: whole beam lines over a depth range (drag inside to move it, its "
                                      "handles to resize it; the size boxes below set its size)"),
                    ("points", "Points", "Click points around the region (joined by a smooth curve); click the first "
                                         "point, double-click or Close ROI to close it. Drag inside to move it."),
                    ("freehand", "Freehand", "Press and drag around the region; release to close it. Drag inside "
                                             "to move it.")):
                b = QPushButton(text)
                b.setCheckable(True)
                b.setStyleSheet(TOGGLE_STYLE)
                b.setToolTip(tip)
                b.clicked.connect(lambda _c, k=key: self._on_tool(k))
                self._tool_group.addButton(b)
                self._tool_buttons[key] = b
                tools.addWidget(b)
            self._tool_buttons["box"].setChecked(True)
            draw.addLayout(tools)
            prow = QHBoxLayout()
            prow.setContentsMargins(0, 0, 0, 0)
            close_b, undo_b = QPushButton("Close ROI"), QPushButton("Undo point")
            close_b.clicked.connect(self._close_points)
            undo_b.clicked.connect(self._undo_point)
            prow.addWidget(close_b)
            prow.addWidget(undo_b)
            self._points_row = QWidget()
            self._points_row.setLayout(prow)
            self._points_row.hide()
            draw.addWidget(self._points_row)
            # Redraw ROI: the next press draws a new ROI even inside the current one (where a press would move it),
            # with the tool selected, on the frames "ROI changes apply to" says
            self._redraw_button = QPushButton("Redraw ROI")
            self._redraw_button.setCheckable(True)
            self._redraw_button.setStyleSheet(TOGGLE_STYLE)
            self._redraw_button.setToolTip("Draw a new ROI with the tool selected (Fan, Points or Freehand). On a "
                                           "cine it replaces the ROI on the frames chosen under 'ROI changes apply "
                                           "to' (e.g. This frame). Click again to cancel.")
            self._redraw_button.toggled.connect(self._on_redraw)
            draw.addWidget(self._redraw_button)
        if self._auto:     # inside the Automatic ROI box: the label on its own line (narrow windows clipped it)
            self._size_label = QLabel("ROI size (depth \u00d7 width):")
        else:
            size_row.addWidget(QLabel("ROI size: depth"))
        size_row.addWidget(self._size_depth)
        size_row.addWidget(QLabel("\u00d7" if self._auto else "\u00d7 width"))
        size_row.addWidget(self._size_width)
        size_row.addStretch()
        if self._auto:                                 # the size is the fixed-size option of the search
            self._size_row = size_row
        else:
            draw.addLayout(size_row)
            # start at a set size: a click places a fan / rectangle of the size above (a drag keeps that size too)
            self._place_at_size = QPushButton(f"Fixed size: click to place a {box_name.lower()}")
            self._place_at_size.setCheckable(True)
            self._place_at_size.setStyleSheet(TOGGLE_STYLE)
            self._place_at_size.setToolTip("On: the ROI keeps the size above. A click on the B-mode places a "
                                           f"{box_name.lower()} of that size centred there; dragging it moves it and "
                                           "it keeps that size (deeper, the same size spans fewer beam lines). Type "
                                           "a new size in the boxes to change it. Off: drag a box of any size.")
            self._place_at_size.toggled.connect(lambda _on: self._set_bmode_title() or self._canvas.draw_idle())
            draw.addWidget(self._place_at_size)
        if self._auto:
            self._search_section = CollapsibleSection("Search", "How the ROIs are searched for",
                                                      note="Then press Find ROIs above the B-mode.")
            side.addWidget(self._search_section)
            self._build_auto_section(self._search_section.body)
        self._roi_box = results_box()
        side.addWidget(self._roi_box)
        self._error = error_label()
        side.addWidget(self._error)
        side.addStretch()
        self._review_button = QPushButton("Review frames...")
        self._review_button.setToolTip("List the checked frames with their band, power and vessel share, and select "
                                       "the frames to analyse (e.g. the best 10 for a study)")
        if self._n_frames <= 1:          # hide only: setVisible(True) before it is in a layout shows it as a window
            self._review_button.hide()
        self._accept_button = QPushButton("Accept ROI")
        self._back_button = QPushButton("‹  Back: segmentation type")
        self._next_box = QFrame()                      # Review / Accept: outlined in yellow when it is their turn
        self._next_box.setObjectName("nextBox")
        nb = QVBoxLayout(self._next_box)
        nb.setContentsMargins(4, 4, 4, 4)
        nb.addWidget(self._review_button)
        nb.addWidget(self._accept_button)
        self._highlight_next(False)
        side.addWidget(self._next_box)
        side.addWidget(self._back_button)
        scroll = QScrollArea()            # scrolls only if the window is too short for the sidebar
        scroll.setWidget(side_frame)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(side_frame.width() + 20)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        root.addWidget(scroll)

        # header above the plots: title, how to draw, first-pass summary; colour key below the plots
        main = QVBoxLayout()
        header = QLabel()
        self._header = header
        header.setTextFormat(Qt.TextFormat.RichText)
        header.setWordWrap(True)
        header.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        header.setStyleSheet(f"color: {TEXT}; font-size: 14px; padding: 4px 12px;")
        # never squeezed below its text by the figure (a short window clipped a line)
        header.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        main.addWidget(header)
        self._update_instructions()
        self._fig = Figure(facecolor=BG)
        self._canvas = FigureCanvas(self._fig)
        self._zoom = WheelZoom(self._canvas, lambda: getattr(self, "_ax_b", None))   # scroll: zoom; right-click: all
        self._canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        content = QWidget()
        cl = QVBoxLayout(content)
        cl.setContentsMargins(0, 0, 0, 0)
        if self._auto:
            cl.addWidget(self._build_auto_banner(), 0, Qt.AlignmentFlag.AlignHCenter)
        cl.addWidget(self._canvas, 1)
        self._build_overlay_row()                     # on the canvas, above the B-mode legend
        cl.addWidget(self._build_frame_panel())
        loading = QWidget()                 # shown until the power check (and, for a cine, every frame) is ready
        ll = QVBoxLayout(loading)
        ll.addStretch(1)                    # same layout and wording as Measured from the Data
        title = QLabel(LOADING_TITLE)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(f"font-size: 22px; font-weight: bold; color: {TEXT};")
        ll.addWidget(title)
        sub = QLabel("A quick power check of the whole image, to guide where to draw the ROI"
                     + (" (and to search for it)" if self._auto else "") + ".")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setWordWrap(True)
        sub.setStyleSheet(f"font-size: 14px; color: {MUTED};")
        ll.addWidget(sub)
        self._load_bar = QProgressBar()
        self._load_bar.setTextVisible(False)
        self._load_bar.setFixedHeight(14)
        self._load_bar.setMinimumWidth(500)
        self._load_bar.setMaximumWidth(700)
        # text only until there is a frame count (no busy animation); the space is kept so nothing jumps
        sp = self._load_bar.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        self._load_bar.setSizePolicy(sp)
        self._load_bar.hide()
        ll.addWidget(self._load_bar, 0, Qt.AlignmentFlag.AlignHCenter)
        self._load_label = QLabel(STARTING_TEXT)          # correlation lengths -> window sizes first
        self._load_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._load_label.setStyleSheet(f"font-size: 14px; color: {TEXT};")
        ll.addWidget(self._load_label)
        ll.addStretch(2)
        self._main_stack = QStackedWidget()
        self._main_stack.addWidget(loading)
        self._main_stack.addWidget(content)
        self._loading = True
        main.addWidget(self._main_stack, 1)
        root.addLayout(main, 1)

        self._step.valueChanged.connect(lambda _: self._run_first_pass())
        self._adjust_button.clicked.connect(self.adjust_requested.emit)
        self._spectrum_src.currentTextChanged.connect(lambda _: self._intersect is not None and self._draw())
        self._ov_group.buttonClicked.connect(lambda _b: self._intersect is not None and self._draw())
        self._vessel_outline_button.toggled.connect(
            lambda _on: self._intersect is not None and (self._draw_vessels(), self._canvas.draw_idle()))
        self._canvas.mpl_connect("draw_event", lambda _e: self._place_overlay_row())
        # after every draw: re-fit the room under the plots (a legend entry can arrive later, e.g. vessels or the
        # edge / ring-down zones); a no-op unless it moved by > 4 px, so it settles after one more draw
        self._canvas.mpl_connect("draw_event", lambda _e: QTimer.singleShot(0, self._fit_legends))
        self._show_vessels.toggled.connect(lambda _: self._update_vessels())
        self._erase_button.toggled.connect(self._on_erase_mode)
        self._restore_button.clicked.connect(self._restore_vessels)
        self._show_usable.toggled.connect(self._on_show_usable)
        # clicking the arrows a few times: apply once the clicking stops (no recompute per click)
        self._size_timer = QTimer(self)
        self._size_timer.setSingleShot(True)
        self._size_timer.setInterval(EDIT_PAUSE_MS)
        self._size_timer.timeout.connect(self._on_size_box)
        self._vessel_timer = QTimer(self)
        self._vessel_timer.setSingleShot(True)
        self._vessel_timer.setInterval(EDIT_PAUSE_MS)
        self._vessel_timer.timeout.connect(self._update_vessels)
        self._vessel_limit.valueChanged.connect(lambda _v: self._vessel_timer.start())
        self._min_bw.valueChanged.connect(lambda _v: self._vessel_timer.start())   # same refresh: ROI box, frames
        if self._auto:                                 # and the search, if it has run
            self._min_bw.valueChanged.connect(lambda _v: self._auto_rois is not None and self._auto_rerun.start())
        self._size_depth.valueChanged.connect(lambda _v: self._size_timer.start())
        self._size_width.valueChanged.connect(lambda _v: self._size_timer.start())
        self._frame_slider.valueChanged.connect(self._on_frame_slider)
        self._frame_slider.sliderReleased.connect(self._apply_frame)
        self._review_button.clicked.connect(self._open_review)
        self._strip.frame_clicked.connect(self._frame_slider.setValue)
        self._power_slider.valueChanged.connect(self._on_power_slider)
        self._power_slider.sliderReleased.connect(self._apply_power_level)
        self._vessel_slider.valueChanged.connect(lambda _v: self._on_vessel_slider())
        self._vessel_slider.sliderReleased.connect(self._update_vessels)
        self._accept_button.clicked.connect(self._on_accept)
        self._back_button.clicked.connect(self.back_requested.emit)
        # Enter accepts only while the image has focus (not while typing in the step / save path)
        self._canvas.mpl_connect("key_press_event", lambda e: e.key == "enter" and self._on_accept())
        self._canvas.mpl_connect("resize_event", self._on_canvas_resize)
        self._canvas.mpl_connect("button_press_event", self._on_canvas_click)       # Automatic ROI: the point
        self._canvas.mpl_connect("button_release_event", self._on_canvas_release)
        self._canvas.mpl_connect("motion_notify_event", self._shape_motion)
        self._canvas.mpl_connect("motion_notify_event", self._fan_motion)
        self._accept_button.setEnabled(False)

    # ------------------------------------------------------------------ automatic ROI
    # The user clicks once in the organ (the point); on each frame the search then finds the largest ROI that
    # passes the Guided ROI checks, contains the point and stays off bright structures (diaphragm, capsule). The
    # ROIs can be adjusted per frame and given a common size in the review.
    BRIGHT = "#ff9f1a"            # bright structures (DarkVesselMap.bright_mask)
    ANCHOR = "#39ff6a"            # the clicked point (green: the usable outline is pink)

    def _build_auto_section(self, side) -> None:
        box = QFrame()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        self._use_point = QCheckBox("Search around a point I click in the organ")
        self._use_point.setChecked(False)              # off by default
        self._use_point.setToolTip("On: every ROI must contain the clicked point, which keeps the ROIs in the organ. "
                                   "Off: the largest ROI that passes the checks anywhere in the usable outline (it can "
                                   "land outside the organ, e.g. below the diaphragm).")
        shape_row = QHBoxLayout()
        shape_row.setContentsMargins(0, 0, 0, 0)
        shape_row.addWidget(QLabel("ROI shape:"))
        self._shape_group = QButtonGroup(self)
        self._shape_group.setExclusive(True)
        self._shape_buttons = {}
        box_name = "Fan" if is_curvilinear(self._image) else "Rectangle"
        for key, text, tip in (
                ("box", box_name, "The largest (or fixed-size) fan / rectangle that passes"),
                ("region", "Free shape","The largest region of connected windows that pass: each depth row "
                                                "one continuous run (so no vessel can sit inside it), nothing below "
                                                "a possible vessel (acoustic effects), drawn as a smooth outline just "
                                                "outside those windows")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setStyleSheet(TOGGLE_STYLE)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c: self._on_auto_shape())
            self._shape_group.addButton(b)
            self._shape_buttons[key] = b
            shape_row.addWidget(b)
        self._shape_buttons["box"].setChecked(True)
        shape_row.addStretch()
        lay.addLayout(shape_row)
        self._same_region = QCheckBox("Same region on every frame")
        self._same_region.setToolTip("On: one region whose windows pass on every frame searched. Off: each frame "
                                     "its own region.")
        self._same_region.hide()
        lay.addWidget(self._same_region)
        self._fixed_size = QCheckBox("Fixed ROI size (instead of the largest)")
        self._fixed_size.setToolTip("On: the search tries only this size and finds its best position on each "
                                    "frame (widest band, then strongest signal). Off: the largest ROI that passes. "
                                    "Analysis needs at least 2 x the window each way.")
        lay.addWidget(self._fixed_size)
        lay.addWidget(self._size_label)
        lay.addLayout(self._size_row)
        lay.addWidget(self._use_point)
        self._size_label.setStyleSheet(f"QLabel:disabled {{ color: {DISABLED_TEXT}; }}")
        for sb in (self._size_depth, self._size_width):
            sb.setToolTip("Fixed ROI size for the search (cm); the search runs again when it changes")
        self._set_size_enabled(False)                  # only with "Fixed ROI size"
        adv = self._checks_layout                      # bright-structure limit: a pass check
        br = QHBoxLayout()
        br.addWidget(QLabel("Bright structure allowed: up to"))
        self._bright_limit = QDoubleSpinBox()
        self._bright_limit.setRange(0.0, 100.0)
        self._bright_limit.setDecimals(1)
        self._bright_limit.setSingleStep(0.5)
        self._bright_limit.setSuffix(" %")
        self._bright_limit.setKeyboardTracking(False)
        self._bright_limit.setToolTip("Bright structures: regions much brighter than the tissue around them over a "
                                      "large area (diaphragm, liver capsule), outlined in orange. The search keeps "
                                      "each ROI's share of them within this limit.")
        br.addWidget(self._bright_limit)
        br.addStretch()
        adv.addLayout(br)
        dr = QHBoxLayout()
        dr.addWidget(QLabel("Search depths"))
        self._auto_z0, self._auto_z1 = QDoubleSpinBox(), QDoubleSpinBox()
        for sb in (self._auto_z0, self._auto_z1):
            sb.setRange(0.0, 50.0)
            sb.setDecimals(1)
            sb.setSingleStep(0.1)
            sb.setSuffix(" cm")
            sb.setKeyboardTracking(False)
            sb.setToolTip("The ROIs stay between these depths, e.g. raise the top to keep them below the body wall "
                          "(skin, fat, muscle)")
        dr.addWidget(self._auto_z0)
        dr.addWidget(QLabel("to"))
        dr.addWidget(self._auto_z1)
        dr.addStretch()
        lay.insertLayout(0, dr)                        # first in the Search section (the note sits above it)
        adv = lay                                      # adjusting by hand: the search section
        self._manual_adjust = QCheckBox("Allow adjusting the ROIs by hand")
        self._manual_adjust.setToolTip("Drag on the B-mode to move / resize the ROI of the frame shown (that frame "
                                       "is checked again). Off: the ROIs are only placed by the search.")
        adv.addWidget(self._manual_adjust)
        btns = QHBoxLayout()
        # moving the point: click the B-mode again; this button only while dragging adjusts the ROIs by hand
        self._auto_pick = QPushButton("Pick the point again")
        self._auto_pick.setToolTip("Click a new point in the organ (while adjusting the ROIs by hand, a click on "
                                   "the B-mode drags the ROI instead)")
        self._auto_pick.setVisible(False)
        self._auto_pick.setEnabled(self._use_point.isChecked())
        # Find ROIs: in the banner above the B-mode (_build_auto_banner), where the next step is shown
        self._auto_button = QPushButton("Find ROIs")
        self._auto_button.setToolTip("Search with the settings (point, shape, size, bright limit, depths, usable "
                                     "level, minimum bandwidth, vessel threshold and limit); replaces the ROIs, "
                                     "including adjusted ones")
        self._auto_button.setStyleSheet(FIND_STYLE)
        self._auto_button.setMinimumHeight(36)
        btns.addWidget(self._auto_pick)
        lay.addLayout(btns)
        side.addWidget(box)
        self._auto_pick.clicked.connect(self._start_picking)
        self._use_point.toggled.connect(self._on_use_point)
        self._auto_rerun = QTimer(self)                # the fixed size changed: search again (after typing stops)
        self._auto_rerun.setSingleShot(True)
        self._auto_rerun.setInterval(500)
        self._auto_rerun.timeout.connect(self._rerun_auto_search)
        self._watchdog = QTimer(self)                  # a search that runs too long: thread stacks to the log
        self._watchdog.setSingleShot(True)
        self._watchdog.timeout.connect(self._search_watchdog)
        self._fixed_size.toggled.connect(self._on_fixed_size)
        for sb in (self._auto_z0, self._auto_z1):      # new depth limits: search again
            sb.valueChanged.connect(lambda _v: self._auto_rois is not None and self._auto_rerun.start())
        self._manual_adjust.toggled.connect(lambda _on: self._update_selector())
        self._manual_adjust.toggled.connect(lambda _on: self._update_pick_button())
        self._auto_button.clicked.connect(self._on_find_rois)
        self._bright_limit.valueChanged.connect(lambda _v: self._draw_bright() or self._canvas.draw_idle())

    def _build_auto_banner(self) -> QWidget:
        """Main area, above the plots: what to do next (click the point) and the search progress."""
        banner = QFrame()
        banner.setObjectName("autoBanner")
        banner.setMinimumWidth(760)                    # not the full width: centred above the B-mode
        banner.setMaximumWidth(980)
        banner.setStyleSheet("QFrame#autoBanner { background: rgb(52, 52, 52); border: 1px solid rgb(90, 90, 90); "
                             "border-radius: 6px; }")
        lay = QHBoxLayout(banner)
        lay.setContentsMargins(12, 6, 12, 6)
        self._auto_status = QLabel(STARTING_TEXT)
        self._auto_status.setWordWrap(True)
        self._auto_status.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self._auto_status, 1)
        self._auto_bar = QProgressBar()
        self._auto_bar.setRange(0, 100)
        self._auto_bar.setTextVisible(False)
        self._auto_bar.setFixedSize(320, 14)
        self._auto_bar.hide()
        lay.addWidget(self._auto_bar)
        self._auto_button.setParent(self._canvas)      # the main action: right above the B-mode (_place_find_button)
        self._auto_button.hide()
        return banner

    def _build_display_row(self) -> QWidget:
        """Main area, above the plots: B-mode brightness / contrast (display only; the checks use the RF)."""
        row = QWidget()                                # on the canvas, above the overlay toggles (_build_overlay_row)
        row.setObjectName("displayRow")
        row.setStyleSheet("QWidget#displayRow { background: transparent; } "
                          "QLabel { background: transparent; }")
        lines = QVBoxLayout(row)                       # brightness / contrast, then Sample | Reference
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(4)
        lay = QHBoxLayout()
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lines.addLayout(lay)
        src = QHBoxLayout()
        src.setContentsMargins(0, 0, 0, 0)
        src.setSpacing(8)
        lines.addLayout(src)

        def slider(lo, hi, value, tip):
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(lo, hi)
            s.setValue(value)
            s.setFixedWidth(130)
            s.setToolTip(tip)
            s.valueChanged.connect(lambda _v: self._apply_bmode_display())
            return s

        self._bright_slider = slider(-30, 30, 0, "B-mode brightness: shifts the gray scale (dB). Right: brighter.")
        self._contrast_slider = slider(20, 100, BMODE_DR_DEFAULT,
                                       "B-mode contrast: the dynamic range shown (dB). Left: more contrast.")
        self._display_label = QLabel()
        self._display_label.setStyleSheet(f"color: {MUTED};")
        for text, s in (("B-mode brightness", self._bright_slider), ("Contrast", self._contrast_slider)):
            lay.addWidget(QLabel(text))
            lay.addWidget(s)
            lay.addSpacing(10)
        lay.addWidget(self._display_label)
        # Sample / Reference B-mode (display only), own line: to see the reference phantom, e.g. poor contact
        lbl = QLabel("B-mode shown:")
        lbl.setStyleSheet(f"color: {MUTED};")
        src.addWidget(lbl)
        self._show_sample = QPushButton("Sample")
        self._show_sample.setToolTip("Show the sample's B-mode (the frame shown)")
        self._show_ref = QPushButton("Reference")
        self._show_ref.setToolTip("Show the reference phantom's B-mode instead of the sample's (display only: the "
                                  "overlays stay the sample's). Useful to see poor contact, e.g. one side darker.")
        self._src_group = QButtonGroup(row)            # exactly one on
        self._src_group.setExclusive(True)
        for b in (self._show_sample, self._show_ref):
            b.setCheckable(True)
            b.setStyleSheet(TOGGLE_STYLE)
            self._src_group.addButton(b)
            src.addWidget(b)
        self._show_sample.setChecked(True)
        self._show_ref.toggled.connect(lambda _on: self._on_bmode_source())
        self._ref_capture = QSpinBox()
        self._ref_capture.setRange(1, 1)               # set to the number of reference captures when shown
        self._ref_capture.setToolTip("Which reference capture (file / frame) to show")
        self._ref_capture.setKeyboardTracking(False)
        self._ref_capture.setFixedWidth(84)
        self._ref_capture.valueChanged.connect(lambda _v: self._on_bmode_source())
        sp = self._ref_capture.sizePolicy()            # its space is kept while hidden: the row does not jump
        sp.setRetainSizeWhenHidden(True)
        self._ref_capture.setSizePolicy(sp)
        self._ref_capture.hide()
        src.addWidget(self._ref_capture)
        src.addSpacing(16)
        spec_lbl = QLabel("Spectra shown:")
        spec_lbl.setStyleSheet(f"color: {MUTED};")
        src.addWidget(spec_lbl)
        src.addWidget(self._spectrum_src)
        src.addStretch(1)
        reset = QPushButton("Reset")
        reset.setStyleSheet(TOGGLE_STYLE)              # same size / look as the other display buttons
        reset.setToolTip(f"Brightness 0 dB, dynamic range {BMODE_DR_DEFAULT} dB")
        reset.clicked.connect(lambda: (self._bright_slider.setValue(0),
                                       self._contrast_slider.setValue(BMODE_DR_DEFAULT)))
        lay.addWidget(reset)
        self._update_display_label()
        return row

    def _ref_frames(self):
        """Every reference capture as loaded (n, samples, lines), including any dropped from the reference (so the
        Reference B-mode can show the one that was dropped, numbered as loaded); None if not available."""
        if not hasattr(self, "_ref_rf"):
            try:
                self._ref_rf = np.asarray(self._all_reference()["frames"])
            except Exception:
                self._ref_rf = None
        return self._ref_rf

    # ------------------------------------------------------------------ reference captures (weak side, drop)
    def _all_reference(self) -> dict:
        """The reference as loaded, kept on the image (so it survives leaving and re-entering this screen): every
        capture, the file paths and the name. Dropping a capture changes the image's reference; this is the undo."""
        img = self._image
        if getattr(img, "_all_phantom", None) is None:
            tgc = getattr(img, "phantom_tgc_db", None)
            img._all_phantom = dict(frames=np.asarray(img.get_phantom_frames()), data=img.phantom_rf_data,
                                    tgc_db=None if tgc is None else np.asarray(tgc),
                                    paths=list(getattr(img, "phantom_paths", []) or []),
                                    name=getattr(img, "phantom_name", ""))
        return img._all_phantom

    def _kept_captures(self) -> list:
        """0-based captures (as loaded) used in the reference now."""
        n = self._all_reference()["frames"].shape[0]
        return list(getattr(self._image, "_kept_phantom", None) or range(n))

    def _capture_name(self, i: int) -> str:
        """'capture 4' (numbered as loaded; the folder name is in the tooltip, not the text)."""
        return f"capture {i + 1}"

    def _set_reference_captures(self, keep: list) -> None:
        """Use only these captures (0-based, as loaded) as the reference, for this screen and everything after it
        (the image's reference changes), then recompute the reference power check, the zones and the frame checks."""
        allr = self._all_reference()
        n = allr["frames"].shape[0]
        keep = sorted(set(int(k) for k in keep))
        if not keep:
            return
        img = self._image
        img.phantom_rf_frames = allr["frames"][keep]
        img.phantom_rf_data = img.phantom_rf_frames[0]
        if allr.get("tgc_db") is not None:              # the gain removed from each capture follows it
            img.phantom_tgc_db = allr["tgc_db"][keep]
        if len(allr["paths"]) == n:                     # one file per capture: the file list follows
            img.phantom_paths = [allr["paths"][k] for k in keep]
            img.phantom_path = img.phantom_paths[0]
        img._kept_phantom = None if len(keep) == n else keep
        img.phantom_name = allr["name"] if len(keep) == n else f"{allr['name']} - {len(keep)} of {n} captures used"
        self._names_hint.setText(f"Sample: {img.scan_name}\nReference: {img.phantom_name}")
        self._ref_version = getattr(self, "_ref_version", 0) + 1
        self._ref_fp.clear()                           # reference first pass: recomputed with these captures
        self._intersect_raw = None
        if self._auto and self._auto_rois is not None:
            self._auto_rerun.start()                   # the ROIs are from the old reference
        self._run_first_pass()

    def _update_ref_check(self) -> None:
        """The warning box under the file names: captures with a weak side (more than the edge threshold below the
        median capture, averaged over depth below the near field), each with Show and Drop; and the undo."""
        lay = self._ref_check_lay
        def discard(w):                                # detached now (gone at once), deleted later
            w.hide()
            w.setParent(None)
            w.deleteLater()

        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                discard(w)
            elif item.layout() is not None:
                sub = item.layout()
                while sub.count():
                    sw = sub.takeAt(0).widget()
                    if sw is not None:
                        discard(sw)
        allr = self._all_reference()
        frames = allr["frames"]
        inter = getattr(self, "_intersect_raw", None)
        if inter is None:
            return
        key = (id(frames), round(self._edge_db.value(), 2))
        if getattr(self, "_weak_key", None) != key:
            from src.qus.seg_loading.guided_roi.auto_roi import system_zones, weak_reference_captures
            z = system_zones(inter.reference, self._edge_db.value())
            start = np.nanmax([z.ring_down_mm, z.near_field_mm, 0.0])
            depth = self._axial[:, self._axial.shape[1] // 2]
            self._weak, self._weak_key = weak_reference_captures(frames, depth, start, self._edge_db.value()), key
        kept = self._kept_captures()
        dropped = [i for i in range(frames.shape[0]) if i not in kept]
        accepted = self._accepted_weak()               # "Keep it": warned about, kept as it is
        weak = [w for w in self._weak if w.capture in kept and w.capture not in accepted]
        if not weak and not dropped:
            self._ref_check.hide()
            return
        for w in weak:
            text = QLabel(f"<b>Reference {self._capture_name(w.capture)}</b>: {w.side} edge {-w.db:.1f} dB weaker "
                          "than the other captures (poor contact?)")
            text.setWordWrap(True)
            text.setStyleSheet(f"color: {NOTE_YELLOW}; border: none;")
            paths = self._all_reference()["paths"]
            if len(paths) == frames.shape[0]:          # which file it is: on hover only
                text.setToolTip(str(paths[w.capture]))
            lay.addWidget(text)
            row = QHBoxLayout()
            show = QPushButton("Show")
            show.setToolTip("Show this capture's B-mode (Reference) to look at it")
            show.clicked.connect(lambda _c=False, i=w.capture: self._show_capture(i))
            keep = QPushButton("Keep it")
            keep.setToolTip("Keep this capture in the reference as it is; the warning goes away")
            keep.clicked.connect(lambda _c=False, i=w.capture: self._accept_weak(i))
            drop = QPushButton("Drop it")
            drop.setToolTip("Leave this capture out of the reference from here on (power check, zones, spectra and "
                            "analysis); undo with 'Use all captures again'")
            drop.clicked.connect(lambda _c=False, i=w.capture: self._set_reference_captures(
                [k for k in self._kept_captures() if k != i]))
            for b in (show, keep, drop):
                row.addWidget(b)
            lay.addLayout(row)
        if dropped:
            note = QLabel(f"Reference: {len(kept)} of {frames.shape[0]} captures used (dropped: "
                          + ", ".join(str(i + 1) for i in dropped) + ")")
            note.setWordWrap(True)
            note.setStyleSheet(f"color: {TEXT}; border: none;")
            lay.addWidget(note)
            undo = QPushButton("Use all captures again")
            undo.clicked.connect(lambda: self._set_reference_captures(list(range(frames.shape[0]))))
            lay.addWidget(undo)
        self._ref_check.show()

    def _accepted_weak(self) -> set:
        """Captures (0-based, as loaded) whose weak-side warning was answered with "Keep it" (kept on the image, so
        the warning stays away when this screen is opened again)."""
        return set(getattr(self._image, "_accepted_weak_phantom", None) or ())

    def _accept_weak(self, i: int) -> None:
        self._image._accepted_weak_phantom = self._accepted_weak() | {int(i)}
        self._update_ref_check()

    def _show_capture(self, i: int) -> None:
        """Reference B-mode on capture i (0-based, as loaded)."""
        self._show_ref.setChecked(True)                # sets the capture box's range
        self._on_bmode_source()
        self._ref_capture.setValue(i + 1)

    def _showing_reference(self) -> bool:
        return getattr(self, "_show_ref", None) is not None and self._show_ref.isChecked() \
            and self._ref_frames() is not None

    def _display_bmode(self) -> np.ndarray:
        """The B-mode drawn: the sample's shown frame, or a reference capture on the sample's grid (same sampling,
        so sample i is at the same depth: cropped to / padded at the bottom of the sample's rows)."""
        if not self._showing_reference():
            if getattr(self, "_shown_bmode_frame", None) != self._frame:
                self._shown_bmode = display_bmode_db(self._image, self._frame)
                self._shown_bmode_frame = self._frame
            return self._shown_bmode
        ref = self._ref_frames()
        k = int(np.clip(self._ref_capture.value() - 1, 0, ref.shape[0] - 1))
        key = ("ref", k)
        if getattr(self, "_ref_bmode_key", None) != key:
            b = bmode_db_as_recorded(self._image, ref[k], k, phantom=True)     # (captures as loaded)
            n_s, n_l = self._bmode.shape
            out = np.full((n_s, n_l), np.nan)
            rows, lines = min(n_s, b.shape[0]), min(n_l, b.shape[1])
            out[:rows, :lines] = b[:rows, :lines]
            self._ref_bmode, self._ref_bmode_key = out, key
        return self._ref_bmode

    def _on_bmode_source(self) -> None:
        """Sample / reference B-mode switched (or another reference capture): redraw the gray image only."""
        ref = self._ref_frames()
        if ref is not None and ref.shape[0] > 1:
            self._ref_capture.setRange(1, ref.shape[0])
            self._ref_capture.setSuffix(f" of {ref.shape[0]}")   # "2 of 5" (the tooltip says capture)
        self._ref_capture.setVisible(self._showing_reference() and ref is not None and ref.shape[0] > 1)
        if self._show_ref.isChecked() and ref is None:
            self._show_sample.setChecked(True)         # (exclusive pair: checking Sample unchecks Reference)
            self._show_ref.setToolTip("No reference RF data available to show")
            return
        mesh = getattr(self, "_bmode_mesh", None)
        if mesh is not None:
            self._set_bmode_values(self._display_bmode()[::self._display_step()])
            self._set_bmode_title()
            self._draw_capture_zone()
            self._canvas.draw_idle()

    def _capture_zones(self, k: int):
        """Edge / ring-down zones of reference capture k (0-based, as loaded) ALONE (its own first pass on the
        current windows; cached), to compare with the zones of the combined reference; None if not available."""
        inter = getattr(self, "_intersect_raw", None)
        frames = self._ref_frames()
        if inter is None or frames is None or self._windows is None:
            return None
        key = (k, round(self._edge_db.value(), 2), self._windows, round(self._step.value(), 4))
        cache = getattr(self, "_capture_zone_cache", {})
        if key not in cache:
            from engines.qus.quantus.seg_loading.correlation_length.first_pass import calc_first_pass
            rf = frames[k:k + 1]
            ax_mm, lat_mm = positions_from_image(self._image, rf.shape[1], rf.shape[2])
            try:
                fp = calc_first_pass(rf, ax_mm, lat_mm, block_lines=inter.reference.block_lines,
                                     on_nyquist="ignore", **self._first_pass_kw())
                cache[key] = system_zones(fp, self._edge_db.value(), symmetric=False)   # each side its own
            except Exception as e:                     # a display aid only: never block the screen
                search_log().log(TIMING, "capture %d zones failed: %s", k + 1, e)
                cache[key] = None
            self._capture_zone_cache = cache
        return cache[key]

    def _draw_capture_zone(self) -> None:
        """Reference B-mode shown: the shown capture's own edge / ring-down zone (lavender dashed) next to the
        combined reference's (white dashed), to see e.g. one side cut off by poor contact."""
        for art in getattr(self, "_capture_zone_artists", []):
            try:
                art.remove()
            except Exception:
                pass
        self._capture_zone_artists, self._capture_zone_proxy = [], None
        ax = getattr(self, "_ax_b", None)
        if ax is None or not self._showing_reference() or self._zones() is None:
            if ax is not None:
                self._left_legend()
            return
        k = int(self._ref_capture.value()) - 1
        z = self._capture_zones(k)
        if z is not None:
            d = self._display_step()
            inter = self._intersect
            checked = checked_masks(inter.sample, inter.usable_both_2d, self._axial.shape, d)[0]
            m = (z.mask(self._axial.shape, d) & checked).astype(float)   # inside the checked area: one outline
            lat_d, ax_d = self._lateral[::d] * CM, self._axial[::d] * CM
            cs = ax.contour(np.pad(lat_d, 1, mode="edge"), np.pad(ax_d, 1, mode="edge"), np.pad(m, 1), [0.5],
                            colors=[CAPTURE_ZONE], linewidths=1.4, linestyles=[(3.5, (4, 3))])   # dashes in the
            # white outline's gaps: where the two fans coincide both stay visible (white / lavender alternating)
            self._capture_zone_artists.append(cs)
            self._capture_zone_proxy, = ax.plot([], [], color=CAPTURE_ZONE, linewidth=1.4, linestyle=(0, (4, 3)),
                                                label=f"Capture {k + 1} alone: edge / ring-down")
            self._capture_zone_artists.append(self._capture_zone_proxy)
        self._left_legend()

    def _bmode_clim(self) -> tuple:
        """(vmin, vmax) dB of the B-mode gray scale: brightness lowers the top, contrast is the range shown."""
        top = -float(self._bright_slider.value())
        return top - float(self._contrast_slider.value()), top

    def _update_display_label(self) -> None:
        lo, hi = self._bmode_clim()
        self._display_label.setText(f"{lo:.0f} to {hi:.0f} dB")

    def _apply_bmode_display(self) -> None:
        self._update_display_label()
        mesh = getattr(self, "_bmode_mesh", None)
        if mesh is not None:
            mesh.set_clim(*self._bmode_clim())         # the gray color bar follows
            if getattr(self, "_bmode_artist", None) is not None:
                self._bmode_artist.set_data(self._bmode_rgba())
            self._canvas.draw_idle()

    def _set_auto_status(self, html: str, attention: bool = False) -> None:
        """Banner text; attention (the next step is the user's): yellow and bold."""
        style = f"color: {NOTE_YELLOW}; font-weight: bold;" if attention else f"color: {TEXT};"
        self._auto_status.setStyleSheet(f"{style} font-size: 14px; border: none; background: transparent;")
        self._auto_status.setText(html)

    def _selector_allowed(self) -> bool:
        """Drawing / dragging the ROI: Guided ROI always; Automatic ROI only if allowed (advanced settings)."""
        if getattr(self, "_erase_button", None) is not None and self._erase_button.isChecked():
            return False                               # erasing vessels: clicks erase
        return not self._picking and (not self._auto or self._manual_adjust.isChecked())

    def _update_selector(self) -> None:
        if self._selector is not None:
            on = self._selector_allowed()
            self._selector.set_active(on)
            if self._auto:
                self._selector.set_visible(on)         # no handles when the ROIs cannot be dragged
        self._update_fan_handles()
        self._set_bmode_title()
        self._canvas.draw_idle()

    def _on_fixed_size(self, on: bool) -> None:
        self._set_size_enabled(on)
        self._auto_rerun.start()

    def _frames_to_search(self) -> list:
        """0-based frames the search looks at: every frame held (cine: the frames kept in the frame selection
        step); still: the frame shown."""
        return list(range(self._n_frames)) if self._n_frames > 1 else [self._frame]

    def _rerun_auto_search(self) -> None:
        """A search setting changed: the search only runs on Find ROIs, so say the ROIs are out of date."""
        running = self._auto_worker is not None and self._auto_worker.isRunning()
        if self._auto_rois is not None and not running and not self._picking:
            self._set_auto_status("Settings changed: the ROIs shown are from the last search. " + FIND_PRESS,
                                  attention=True)

    def _on_find_rois(self) -> None:
        self._search_requested = True
        self._start_auto_search()

    def _bmode_title(self) -> str:
        if self._auto and self._picking:
            return "Sample B-Mode: Click Once to Add a Point"
        if self._auto and self._auto_worker is not None and self._auto_worker.isRunning():
            return "Sample B-Mode: Searching for the ROIs..."
        if self._auto and self._auto_rois is None:
            return "Sample B-Mode: Press Find ROIs to Search"
        if self._auto and self._auto_rois:
            return ("Sample B-Mode: Drag to Adjust This Frame's ROI" if self._manual_adjust.isChecked()
                    else "Sample B-Mode: ROI Found on This Frame")
        tool = self._tool()
        if self._redrawing():                          # Redraw ROI: which frames the new ROI goes on
            where = {"all": "All Frames", "frame": "This Frame", "end": "This Frame On"}.get(self._roi_scope(), "")
            return ("Sample B-Mode: Draw the New ROI" + (f" ({where})" if self._n_frames > 1 and where else ""))
        if is_shape_spec(self._roi_extents) and not self._draft:   # a drawn ROI: it can be dragged
            return "Sample B-Mode: Drag the ROI to Move It, or Draw a New One"
        if tool == "points":
            return "Sample B-Mode: Click Points Around the ROI"
        if tool == "freehand":
            return "Sample B-Mode: Press and Drag Around the ROI"
        if self._placing_at_size():
            return "Sample B-Mode: Click to Place the ROI"
        return "Sample B-Mode: Drag a Box to Draw the ROI"

    def _set_bmode_title(self) -> None:
        ax = getattr(self, "_ax_b", None)
        if ax is not None:                             # the next step: yellow, to draw attention
            title = self._bmode_title()
            if self._showing_reference():              # the gray image is the reference's (overlays: the sample's)
                ref = self._ref_frames()
                cap = f" {self._ref_capture.value()} of {ref.shape[0]}" if ref.shape[0] > 1 else ""
                title = title.replace("Sample B-Mode", f"Reference B-Mode{cap}")
            ax.set_title(title, color=NOTE_YELLOW, fontweight="bold", fontsize=11, pad=6)

    def _highlight_next(self, on: bool) -> None:
        """No outline around Review frames / Accept ROI (the yellow highlight after a search was removed)."""
        self._next_box.setStyleSheet("QFrame#nextBox { border: 2px solid transparent; border-radius: 6px; }")

    def _click_text(self) -> str:
        return "Select settings on the left before computation."

    def _start_picking(self) -> None:
        self._auto_cancel.set()
        self._picking = True
        self._update_selector()
        self._set_auto_status(self._click_text(), attention=True)
        self._set_bmode_title()
        self._canvas.draw_idle()

    def _update_pick_button(self) -> None:
        """"Pick the point again": only with a point (Search around a point) AND adjusting by hand, where a click on
        the B-mode drags the ROI instead of moving the point."""
        self._auto_pick.setVisible(self._use_point.isChecked() and self._manual_adjust.isChecked())

    def _on_use_point(self, on: bool) -> None:
        self._auto_pick.setEnabled(on)
        self._update_pick_button()
        self._update_header()                          # the "click to place the point" hint only with a point
        if on:
            self._start_picking()
            return
        self._auto_cancel.set()
        self._picking = False
        self._anchor_mm = None
        self._update_selector()
        self._draw_anchor()
        self._set_bmode_title()
        self._canvas.draw_idle()
        self._set_auto_status("No point: the search looks anywhere inside the usable outline. " + FIND_PRESS,
                              attention=True)

    def _on_canvas_click(self, event) -> None:
        if self._fan_press(event):                     # a fan's handle (or inside it): edit it, nothing else
            return
        if self._erase_button.isChecked():             # vessel eraser: the click erases, nothing else
            if (event.button == 1 and not event.dblclick and event.xdata is not None
                    and getattr(self, "_ax_b", None) is not None and event.inaxes is self._ax_b):
                self._erase_at((event.xdata / CM, event.ydata / CM))
            return
        if not self._auto:
            if self._place_click(event):               # "Click to place ... of this size"
                return
            self._shape_press(event)
            return
        # adjusting by hand: a press inside a Free shape ROI drags it (this frame's ROI, as for a fan)
        p = self._event_mm(event) if event.button == 1 and not event.dblclick else None
        if p is not None and self._shape_movable() and self._press_inside_roi(p):
            self._start_move(p)
            return
        # the point: the first click, or any later click to move it (unless clicks drag the ROI by hand)
        movable = self._use_point.isChecked() and not self._manual_adjust.isChecked()
        if not (self._picking or movable) or event.button != 1 or event.xdata is None or event.dblclick:
            return
        if getattr(self, "_ax_b", None) is None or event.inaxes is not self._ax_b or self._loading:
            return
        moved = self._anchor_mm is not None
        running = self._auto_worker is not None and self._auto_worker.isRunning()
        if running:                                    # the search was for the old point
            self._auto_cancel.set()
        self._anchor_mm = (event.xdata / CM, event.ydata / CM)
        self._picking = False
        self._activate_on_release = True               # the selector must not start a box with this click
        self._draw_anchor()
        self._set_bmode_title()
        self._canvas.draw_idle()
        if moved and self._auto_rois is not None:
            msg = "Point moved (green +): the ROIs shown are from the old point. " + FIND_PRESS
        else:
            msg = ("Point " + ("moved" if moved else "added") + " (green +). " + FIND_PRESS
                   + " Click the B-mode again to move it.")
        self._set_auto_status(msg, attention=True)

    def _on_canvas_release(self, _event) -> None:
        if getattr(self, "_reactivate_selector", False):   # after a "Click to place" click: the box tool again
            self._reactivate_selector = False
            self._sync_tool_selector()
            self._canvas.draw_idle()
            return
        if getattr(self, "_fan_drag", None) is not None:
            self._fan_release()
            return
        if getattr(self, "_fan_preview", None) is not None:
            self._fan_preview.set_data([], [])         # the dragged fan's outline: _on_box draws the ROI now
        if self._erase_button.isChecked():
            return
        if not self._auto or self._move is not None:   # (Automatic ROI: the end of dragging a Free shape ROI)
            self._shape_release(_event)
            return
        if self._activate_on_release:
            self._activate_on_release = False
            self._update_selector()

    def _draw_anchor(self) -> None:
        ax = getattr(self, "_ax_b", None)
        if ax is None:
            return
        if self._anchor_artist is not None:
            try:
                self._anchor_artist.remove()
            except Exception:
                pass
        self._anchor_artist = None
        if self._anchor_mm is not None:
            self._anchor_artist, = ax.plot([self._anchor_mm[0] * CM], [self._anchor_mm[1] * CM], linestyle="none",
                                           marker="+", markersize=12, markeredgewidth=1.5, color=self.ANCHOR,
                                           label="Clicked point: every ROI contains it")
        self._left_legend()

    def _draw_bright(self) -> None:
        """Bright structures of the shown frame (outline) on the B-mode: the search keeps the ROIs off them."""
        ax = getattr(self, "_ax_b", None)
        if ax is None or not self._auto:
            return
        for art in self._bright_artists:
            try:
                art.remove()
            except Exception:
                pass
        self._bright_artists, self._bright_proxy = [], None
        mask = self._frame_bright.get(self._frame)
        if mask is not None and mask.any():
            self._bright_artists.append(ax.contour(self._lateral * CM, self._axial * CM, mask.astype(float), [0.5],
                                                   colors=[self.BRIGHT], linewidths=1.3))
        lim = self._bright_limit.value()
        self._bright_proxy, = ax.plot([], [], color=self.BRIGHT, linewidth=1.3,
                                      label="Bright structure (diaphragm, capsule): "
                                     + ("kept out of ROIs" if lim <= 0 else f"up to {lim:g}% of an ROI"))
        self._bright_artists.append(self._bright_proxy)
        self._left_legend()

    def _auto_inputs_ready(self) -> bool:
        if getattr(self, "_intersect_raw", None) is None or self._windows is None:
            return False
        if self._use_point.isChecked() and self._anchor_mm is None:
            return False
        if self._n_frames > 1:
            n = self._n_frames
            ref_key = (self._windows, round(self._step.value(), 4))
            vm_ok = not self._vessel_on() or (self._frame_vmask_key == self._vessel_db()
                                                and len(self._frame_vmask) >= n)
            return (self._frame_fp_key == ref_key and len(self._frame_fp) >= n and vm_ok
                    and len(self._frame_bright) >= n)
        return (self._frame in self._frame_bright
                and (not self._vessel_on() or self._bm_masks is not None))

    def _maybe_auto_search(self) -> None:
        """Automatic ROI: ask for the point once the image is shown; search once everything is ready."""
        if not self._auto or getattr(self, "_intersect_raw", None) is None:
            return
        if not self._auto_defaults_done:
            self._auto_defaults_done = True
            self._init_auto_defaults()
        if self._picking:
            if not self._loading:
                self._set_auto_status(self._click_text(), attention=True)
            return
        self._auto_ready_status()
        running = self._auto_worker is not None and self._auto_worker.isRunning()
        if self._search_requested and not running and self._auto_inputs_ready():   # Find ROIs was pressed early
            self._start_auto_search()

    def _init_auto_defaults(self) -> None:
        """Search depths: the evaluated depths."""
        s = self._intersect_raw.sample
        z0, z1 = float(np.nanmin(s.depths)) * CM, float(np.nanmax(s.depths)) * CM
        for sb, v in ((self._auto_z0, np.floor(z0 * 10) / 10), (self._auto_z1, np.ceil(z1 * 10) / 10)):
            sb.blockSignals(True)
            sb.setValue(v)
            sb.blockSignals(False)

    def _start_auto_search(self) -> None:
        from src.qus.seg_loading.guided_roi.auto_roi import largest_roi_per_frame
        if self._use_point.isChecked() and self._anchor_mm is None:
            if not self._picking:
                self._start_picking()
            self._search_requested = False
            self._set_auto_status("Click once on the B-mode image to add the point first (or turn off "
                                  "“Search around a point I click in the organ”), then press Find ROIs.",
                                  attention=True)
            return
        if not self._auto_inputs_ready():
            self._set_auto_status("Finishing the frame checks: the search starts when they are done...")
            return                                     # _maybe_auto_search starts it when they are ready
        if self._auto_worker is not None and self._auto_worker.isRunning():
            self._auto_cancel.set()
            stop_worker(self._auto_worker)
        ref = self._ref_fp.get((self._windows, round(self._step.value(), 4)))
        vessel_on = self._vessel_on()
        if self._n_frames > 1:
            try:
                frames = self._frames_to_search()
            except ValueError as e:
                self._set_auto_status(f"<span style='color:{UNUSABLE}'>Frames to search: {e}</span>")
                return
            fps = [self._frame_fp[f] for f in frames]
            vms = [self._erase_vessels(self._frame_vmask[f], f) for f in frames] if vessel_on else None
        else:
            frames = [self._frame]
            fps = [self._intersect_raw.sample]
            vms = [self._erase_vessels(self._bm_masks["vessel"], self._frame)] if vessel_on else None
        bms = [self._frame_bright[f] for f in frames]
        ax_mm, lat_mm = self._windows
        min_size = (2 * ax_mm, 2 * lat_mm)             # at least one independent window each way (attenuation)
        fixed = self._fixed_size.isChecked()
        size_mm = (self._size_depth.value() / CM, self._size_width.value() / CM) if fixed else None
        args = dict(frame_fps=fps, ref_fp=ref, axial=self._axial, lateral=self._lateral,
                    level_db=self._power_total_db(), min_size_mm=size_mm or min_size, max_size_mm=size_mm,
                    vessel_masks=vms,
                    vessel_limit=self._vessel_allowed(), depth_range_cm=(self._auto_z0.value(), self._auto_z1.value()),
                    bright_masks=bms, bright_limit=self._bright_limit.value() / 100,
                    anchor_mm=self._anchor_mm if self._use_point.isChecked() else None,
                    full_windows=self._full_windows(), min_bw_mhz=self._min_bw.value(),
                    edge_db=self._edge_db_used())
        cancel = threading.Event()
        self._auto_cancel = cancel
        self._search_requested = False
        self._highlight_next(False)

        region = self._auto_shape() == "region"
        if region:                                     # irregular: the largest connected region of passing windows
            from src.qus.seg_loading.guided_roi.auto_roi import largest_region_per_frame
            fixed, size_mm = False, None
            rargs = {k: v for k, v in args.items() if k not in ("max_size_mm", "min_size_mm", "full_windows")}
            rargs.update(min_size_mm=min_size, same_region=self._same_region.isChecked())

        cap_mask = self._capsule_mask if self._capsule_settings() is not None else None

        def work(progress):
            import json                                # the worker's progress signal carries text
            report = lambda frac, info: progress(frac, json.dumps(info))
            # above the liver capsule limit (detected per frame, here: not on the screen's thread)
            # above the ROI upper limit: no ROI there, and its possible vessels cast no shadow (the search is below it)
            ex = {} if cap_mask is None else {"exclude_masks": [cap_mask(f) for f in frames],
                                              "wall_masks": [cap_mask(f) for f in frames]}
            if region:
                res = largest_region_per_frame(**rargs, **ex, progress=report, cancelled=cancel.is_set)
            else:
                res = largest_roi_per_frame(**args, **ex, progress=report, cancelled=cancel.is_set)
            return None if res is None else (frames, res, min_size, size_mm)

        each = " on each frame..." if len(frames) > 1 else "..."
        self._set_auto_status("Searching for the largest region of passing windows" + each if region else
                              f"Searching for the best position of the {size_mm[0] * CM:.1f} × "
                              f"{size_mm[1] * CM:.1f} cm ROI{each}" if fixed else
                              f"Searching for the largest ROI{each}")
        self._auto_button.setEnabled(False)
        self._auto_bar.setValue(0)
        self._auto_bar.show()
        log = search_log()
        log.log(TIMING, "search: started (%s, %d frames, %s, point %s, vessel limit %.1f %%, bright limit %.1f %%, "
                 "depths %.1f-%.1f cm, usable %.0f dB, min band %.1f MHz)",
                 "fixed %.1f x %.1f cm" % (size_mm[0] * CM, size_mm[1] * CM)
                 if fixed else "largest", len(frames), "cine" if self._n_frames > 1 else "still",
                 "on" if self._use_point.isChecked() else "off", self._vessel_limit.value(),
                 self._bright_limit.value(), self._auto_z0.value(), self._auto_z1.value(), self._power_total_db(),
                 self._min_bw.value())
        self._search_t0 = time.perf_counter()
        self._search_frame_list = list(frames)
        self._searching = True
        if self._n_frames > 1:                         # the strip fills in as frames get their ROI
            self._strip.status = {}
            self._strip.update()
        self._watchdog.start(SEARCH_WATCHDOG_S * 1000)
        self._auto_worker = Worker(work, self, with_progress=True)
        self._auto_worker.progress.connect(self._on_auto_progress)
        self._auto_worker.done.connect(self._on_auto_result)
        self._auto_worker.failed.connect(self._on_auto_failed)
        self._auto_worker.start()
        self._set_bmode_title()

    def _search_watchdog(self) -> None:
        if self._auto_worker is None or not self._auto_worker.isRunning():
            return
        import faulthandler
        log = search_log()
        log.warning("search: still running after %d s; stacks of every thread follow (please send %s)",
                    SEARCH_WATCHDOG_S, SEARCH_LOG)
        for h in log.handlers:
            h.flush()
        try:
            with open(SEARCH_LOG, "a", encoding="utf-8") as fh:
                faulthandler.dump_traceback(file=fh, all_threads=True)
        except OSError:
            pass
        faulthandler.dump_traceback(all_threads=True)  # and in the terminal
        self._watchdog.start(SEARCH_WATCHDOG_S * 1000) # again if it keeps running

    def _on_auto_progress(self, frac: float, msg: str) -> None:
        """After each size: the bar by size steps, the banner, and the frame strip turning green as frames get
        their ROI."""
        import json
        self._auto_bar.setValue(int(round(100 * frac)))
        try:
            info = json.loads(msg)
        except (TypeError, ValueError):
            return
        frames = self._search_frame_list
        found = [frames[i] for i in info["found"]]
        d, w = info["size_cm"]
        n = len(frames)
        size = (f" · checked {d:.1f} × {w:.1f} cm (step {info['step']} of {info['steps']})"
                if d > 0 and w > 0 else "")          # Free shape: no sizes are stepped through
        self._set_auto_status(f"Searching: ROIs found on <b>{len(found)}</b> of {n} frame{'' if n == 1 else 's'}"
                              + size)
        if self._n_frames > 1:
            self._strip.status = {f: True for f in found}
            self._strip.selected = set(found)          # full green (unselected frames are drawn faded)
            self._strip.update()

    def _on_auto_failed(self, error) -> None:
        self._searching = False
        self._watchdog.stop()
        search_log().warning("search: failed: %s", error)
        self._auto_bar.hide()
        self._auto_button.setEnabled(True)
        self._set_auto_status(f"<span style='color:{UNUSABLE}'>Search failed: {error}</span>")

    def _on_auto_result(self, result) -> None:
        if result is None:                             # cancelled
            if not (self._auto_worker is not None and self._auto_worker.isRunning()):   # no newer search
                self._searching = False
                self._watchdog.stop()
                self._auto_bar.hide()
                self._auto_button.setEnabled(True)     # e.g. the point was moved: search again
                self._refresh_frame_panel()
                self._set_bmode_title()
                self._canvas.draw_idle()
            return
        frames, res, min_size, size_mm = result
        self._searching = False
        self._watchdog.stop()
        search_log().log(TIMING, "search: result shown %.2f s after the start",
                          time.perf_counter() - getattr(self, "_search_t0", time.perf_counter()))
        self._auto_bar.hide()
        self._highlight_next(bool(res["frames"]))      # next: review the frames, accept
        self._auto_button.setEnabled(True)
        found = res["frames"]
        stairs = res.get("windows_outline") or {}
        self._auto_rois = {frames[i]: {"box": tuple(r.box_mm), "size": tuple(r.size_cm),
                                       **({"windows": stairs[i]} if i in stairs else {})}
                           for i, r in found.items()}
        self._auto_why = {frames[i]: txt for i, txt in res.get("why_none", {}).items()}
        self._auto_version += 1
        self._use_override = {}                      # new ROIs: the check decides again
        self._hand_frames = set()
        n, total = len(self._auto_rois), len(frames)
        of = f"{total} searched frames" if total < self._n_frames else f"{total} frames"
        self._set_bmode_title()
        if not n:
            why = next((self._auto_why[f] for f in frames if self._auto_why.get(f)), "")
            region = "windows_outline" in res            # Free shape: its own reason (no sizes are tried)
            self._set_auto_status(
                f"<span style='color:{UNUSABLE}'>No ROI passes"
                f"{' and contains the point' if self._use_point.isChecked() else ''}</span> "
                + (f"({why}). " if region and why else "" if region else
                   f"(fixed size {size_mm[0] * CM:.1f} × {size_mm[1] * CM:.1f} cm). " if size_mm else
                   f"(smallest tried {min_size[0] * CM:.1f} × {min_size[1] * CM:.1f} cm: 2 × the window). ")
                + ("Pick another point, or allow" if self._use_point.isChecked() else "Allow")
                + (" a smaller size," if size_mm else "")
                + " more possible vessel / bright structure, or lower the usable level."
                # an ROI is never directly below a possible vessel: dark spots in the body wall shadow every line
                + (" In vivo, dark spots in the body wall rule out the lines below them: turn on “Keep ROIs below "
                   "the liver capsule” (Advanced settings) or start the search depths below the body wall."
                   if self._vessel_on() and self._vessel_allowed() <= 0 and self._capsule_settings() is None else ""))
            self._refresh_frame_panel()
            self._canvas.draw_idle()
            return
        sizes = np.array([v["size"] for v in self._auto_rois.values()])
        rng = lambda a: f"{a.min():.1f}" if a.max() - a.min() < 0.05 else f"{a.min():.1f}-{a.max():.1f}"
        size_txt = f"{rng(sizes[:, 0])} cm deep × {rng(sizes[:, 1])} cm wide"
        kind = ("the largest region that passes" if res.get("windows_outline") is not None else
                "fixed size, best position" if size_mm else "the largest that passes")
        small = ""
        if size_mm and (size_mm[0] < min_size[0] - 1e-6 or size_mm[1] < min_size[1] - 1e-6):
            small = (f" <span style='color:{NOTE_YELLOW}'>Smaller than 2 × the window ({min_size[0] * CM:.2g} "
                     f"× {min_size[1] * CM:.2g} cm), the minimum for an independent attenuation window.</span>")
        shadowed = sum(1 for t in self._auto_why.values() if "directly below a possible vessel" in (t or ""))
        if shadowed:                                   # frames without an ROI because of dark spots above
            small += (f" <span style='color:{NOTE_YELLOW}'>{shadowed} frame{'s' if shadowed > 1 else ''} without an "
                      "ROI: most of the usable area is directly below a possible vessel (in vivo, dark spots in the "
                      "body wall): turn on the liver capsule limit (Advanced settings) or start the search below "
                      "the body wall.</span>")
        if total > 1:
            self._set_auto_status(
                f"ROI found on <b>{n}</b> of {of} ({size_txt}; {kind}).{small}<br>"
                + "<b>Review frames</b> to select specific frames"
                + (" or a common ROI size" if not size_mm and res.get("windows_outline") is None else ""))
        else:
            self._set_auto_status(f"ROI found: {size_txt} ({kind}).{small}")
        if self._frame in self._auto_rois:
            r = self._auto_rois[self._frame]
            self._roi_extents = tuple(r["box"])
            self._sync_size_boxes(r["size"])
            if self._selector is not None:
                if not is_shape_spec(self._roi_extents):
                    self._selector.extents = tuple(v * CM for v in self._roi_extents)
                self._on_box(None, None)
        else:                                          # show the first frame that has one
            self._frame_slider.setValue(min(self._auto_rois))
        self._refresh_frame_panel()

    def _common_size(self, frames: list) -> Optional[dict]:
        """Review: shrink the ticked frames' ROIs about their centres to the smallest depth and width among them
        (0.1 cm), check those frames again and return the frame status."""
        rois = self._auto_rois
        frames = [f for f in frames if f in rois and not is_shape_spec(rois[f]["box"])]   # fans / rectangles
        if len(frames) < 2:
            return None
        # the smallest, to the nearest 0.1 cm (the ROI snaps to beam lines anyway), not below 2 x the window
        # (one independent window each way)
        d_min, w_min = 2 * self._windows[0] * CM, 2 * self._windows[1] * CM
        d = max(round(min(rois[f]["size"][0] for f in frames), 1), d_min)      # cm
        w = max(round(min(rois[f]["size"][1] for f in frames), 1), w_min)
        self._fc_cancel.set()                          # the running check would overwrite these frames
        stop_worker(self._fc_worker)
        check = self._frame_checker()
        for f in frames:
            x0, x1, z0, z1 = rois[f]["box"]
            box = self._fit_box((x0 + x1) / 2, (z0 + z1) / 2, d / CM, w / CM)
            roi = sector_roi_from_box(self._axial, self._lateral, *box)
            rois[f] = {"box": box, "size": self._roi_size_cm(roi)}
            self._frame_status[f] = check(f)
        if self._frame in frames:
            self._roi_extents = tuple(rois[self._frame]["box"])
            self._sync_size_boxes(rois[self._frame]["size"])
            if self._selector is not None:
                self._selector.extents = tuple(v * CM for v in self._roi_extents)
                self._on_box(None, None)
        self._set_auto_status(f"Common size {d:.2g} × {w:.2g} cm on {len(frames)} frames; the others keep "
                                  "their own size.")
        self._fc_timer.start()                         # frames the cancelled check had not reached
        self._refresh_frame_panel()
        return {f: dict(v) for f, v in self._frame_status.items()}

    def _guided_frame_rois_info(self) -> dict:
        """Guided ROI redrawn on some frames: every frame's ROI (as Automatic ROI saves them)."""
        rois = self._frame_roi_map() if self._auto_rois is None else None
        if not rois:
            return {}
        out, shapes = {}, {}
        for f, r in sorted(rois.items()):
            roi = roi_from_spec(self._axial, self._lateral, r["box"])
            size = tuple(round(float(v), 3) for v in self._roi_size_cm(roi))
            if is_shape_spec(r["box"]):                # a drawn ROI: its outline (mm)
                shapes[int(f)] = {"outline_mm": (r["box"][1], r["box"][2]), "size_cm": size}
            else:
                out[int(f)] = {"box_mm": tuple(float(v) for v in r["box"]), "size_cm": size}
        info = {"Frame ROIs": out, "Frame ROIs Drawn By Hand": sorted(int(f) for f in self._hand_frames)}
        if shapes:
            info["Frame ROI Shapes"] = shapes
        return info

    def _auto_save_info(self) -> dict:
        if not self._auto:
            return {}
        rois = self._auto_rois or {}
        return {
            "Automatic ROI": True,
            "Frame ROIs": {int(f): {"box_mm": tuple(float(v) for v in r["box"]),
                                    "size_cm": tuple(round(float(v), 3) for v in r["size"])}
                           for f, r in sorted(rois.items()) if not is_shape_spec(r["box"])},
            "Frame ROI Shapes": {int(f): {"outline_mm": (r["box"][1], r["box"][2]),
                                          "size_cm": tuple(round(float(v), 3) for v in r["size"])}
                                 for f, r in sorted(rois.items()) if is_shape_spec(r["box"])},
            "Automatic ROI Shape": "region (follows the tissue)" if self._auto_shape() == "region" else "fan",
            "Automatic ROI Same Region On Every Frame": (self._same_region.isChecked()
                                                         if self._auto_shape() == "region" else None),
            "Automatic ROI Uses Clicked Point": self._use_point.isChecked(),
            "Automatic ROI Point mm (lateral, depth)": self._anchor_mm if self._use_point.isChecked() else None,
            "Bright Structure Allowed %": self._bright_limit.value(),
            "Automatic ROI Search Depths cm": (self._auto_z0.value(), self._auto_z1.value()),
            "Automatic ROI Frames Searched": self._frames_to_search(),
            "Automatic ROI Fixed Size cm (depth, width)": ((self._size_depth.value(), self._size_width.value())
                                                           if self._fixed_size.isChecked() else None),
            "Automatic ROI Adjusted By Hand Allowed": self._manual_adjust.isChecked(),
            "Automatic ROI Min Size mm (depth, width)": (2 * self._windows[0], 2 * self._windows[1])
            if self._windows else None,
        }

    # ------------------------------------------------------------------ loading page
    def _set_loading(self, text: str, done: Optional[int] = None, total: Optional[int] = None) -> None:
        if not self._loading:
            return
        self._load_text = text
        if total:
            self._load_total = total
            self._load_bar.setRange(0, total)
            self._show_load_count(done or 0)
            self._load_bar.show()
        else:
            self._load_label.setText(text)
            self._load_bar.hide()       # no count yet: the text says what is happening

    def _show_load_count(self, done: float) -> None:
        """'Sample spectra (k of n frames)  (x%)' and the bar, as Measured from the Data."""
        n = max(1, getattr(self, "_load_total", 1))
        k = int(round(done))
        self._load_bar.setValue(k)
        self._load_label.setText(f"{self._load_text} ({min(k + 1, n)} of {n} frames)  ({k / n:.0%})")

    def _finish_loading(self) -> None:
        if getattr(self, "_pending_saved", None):
            QTimer.singleShot(0, self._apply_saved_roi)     # an image stack's saved ROI (show_saved_roi)
        if self._loading:
            self._loading = False
            self._main_stack.setCurrentIndex(1)
            self._canvas.draw_idle()
            # the canvas only has its final size once the loading page is gone
            QTimer.singleShot(0, self._relayout)
            self._auto_ready_status()

    def _auto_ready_status(self) -> None:
        """Automatic ROI banner once everything is loaded and no search has run: what to do next (it still said
        "Computing starting parameters..." when no point is asked for)."""
        if not self._auto or self._loading or self._auto_rois is not None:
            return
        if self._auto_worker is not None and self._auto_worker.isRunning():
            return
        if self._picking:
            self._set_auto_status(self._click_text(), attention=True)
        elif not self._search_requested:
            self._set_auto_status("Ready: choose the options in the left panel, then " + FIND_PRESS[0].lower()
                                  + FIND_PRESS[1:])

    def _update_gs(self, gs, **kwargs) -> None:
        """Change the plots' grid margins AND move the plots. (GridSpec.update only repositions the axes of
        pyplot-managed figures; this page's Figure is not one, so the plots kept their old place until a full
        redraw - e.g. turning on a map overlay made the B-mode suddenly fill the space.)"""
        gs.update(**kwargs)
        for ax in self._fig.axes:
            ss = ax.get_subplotspec()
            if ss is not None and ss.get_gridspec() is gs:
                ax.set_position(ss.get_position(self._fig))

    def _relayout(self) -> None:
        """Fit the plots to the canvas as it is now (margins for the controls above and the key below), as a full
        redraw would: the first layout can be made while the canvas is hidden or still being resized."""
        gs = getattr(self, "_gs", None)
        if gs is None or not self._canvas.isVisible():
            return
        self._update_gs(gs, top=self._top_frac(), bottom=self._bottom_frac())
        self._match_heights()
        self._canvas.draw_idle()
        QTimer.singleShot(0, self._fit_legends)

    # ------------------------------------------------------------------ figure layout
    def _raster(self) -> "FanRaster":
        """The B-mode's image lookup (FanRaster) for this geometry and display step (built once, 1-2.5 s; shared
        by every screen with the same geometry, e.g. the images of a stack: fan_raster)."""
        d = self._display_step()
        if getattr(self, "_raster_obj", None) is None or self._raster_step != d:
            self._raster_obj, self._raster_step = fan_raster(self._axial, self._lateral, d), d
        return self._raster_obj

    def _set_bmode_values(self, values_d) -> None:
        """New B-mode values (decimated RF grid) on the drawn image."""
        if getattr(self, "_bmode_artist", None) is not None:
            self._bmode_vals = self._raster().image(values_d)
            self._bmode_artist.set_data(self._bmode_rgba())

    def _bmode_rgba(self) -> np.ndarray:
        """The B-mode image as RGBA bytes with the brightness / contrast applied (gray, linear: black at the low
        limit, white at the high one; transparent outside the scan). Drawn as is: no colour mapping per redraw."""
        v = self._bmode_vals
        lo, hi = self._bmode_clim()
        g = np.clip((np.asarray(v.filled(lo), float) - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        out = np.empty(g.shape + (4,), np.uint8)
        out[..., :3] = np.round(g * 255).astype(np.uint8)[..., None]
        out[..., 3] = np.where(np.ma.getmaskarray(v), 0, 255)
        return out

    @staticmethod
    def _mask_rgba(mask_img, color: str, alpha: float) -> np.ndarray:
        """A boolean image (masked outside the scan) as RGBA bytes: `color` at `alpha` where True, clear elsewhere."""
        from matplotlib.colors import to_rgb
        m = np.asarray(mask_img.filled(False), bool)
        out = np.zeros(m.shape + (4,), np.uint8)
        out[m, :3] = np.round(np.array(to_rgb(color)) * 255).astype(np.uint8)
        out[m, 3] = int(round(alpha * 255))
        return out

    def _display_step(self) -> int:
        """Axial decimation for drawing the B-mode (~800 rows); the RF grid has 1-3k samples per line."""
        return max(1, int(np.asarray(self._axial).shape[0] // 800))

    LEGEND_ROOM_PX = 150     # axis label + the 5-line legends under the plots (at least; see _fit_legends)

    def _top_frac(self) -> float:
        """Top of the plots: room above the B-mode for the display controls (brightness / contrast, B-mode shown,
        map overlay; _place_overlay_row), then (Automatic ROI) Find ROIs, then the B-mode's title."""
        h = max(1, self._canvas.height())
        row = getattr(self, "_ov_row", None)
        rows = row.sizeHint().height() if row is not None else 0
        # controls, gap, title (the spectra title: 2 lines), (button)
        need = rows + 10 + 52 + (48 if self._auto else 0)
        return float(np.clip(1 - need / h, 0.45, 0.93))

    def _bottom_frac(self) -> float:
        h = max(1, self._canvas.height())
        room = getattr(self, "_legend_room_px", None)
        room = self.LEGEND_ROOM_PX if room is None else room
        # on a short canvas (a cine's frame panel, a small screen) keep the plots at least 10% of the height:
        # a bottom at or above the top would raise in matplotlib (and PyQt6 then closes the program)
        return float(min(np.clip(room / h, 0.08, LEGEND_MAX_FRAC), self._top_frac() - 0.1))

    def _fit_legends(self) -> None:
        """Bottom margin = the height of what hangs under the plots (tick and axis labels, legends), measured from
        each plot's own bottom edge. That distance does not depend on the margin, so one measurement settles it (no
        feedback loop). The B-mode is anchored to the top of its cell, so when it is narrower than its cell allows,
        the legend simply ends higher. If one column cannot fit (a short canvas, e.g. a cine's frame panel), the
        B-mode legend gets two. (The display controls are above the plots: _top_frac.)"""
        gs = getattr(self, "_gs", None)
        if gs is None:
            return
        try:
            renderer = self._canvas.get_renderer()
            below = max([ax.get_window_extent(renderer).y0 - ax.get_legend().get_window_extent(renderer).y0
                         for ax in (getattr(self, "_ax_b", None), getattr(self, "_ax_r", None),
                                    getattr(self, "_ax_z", None))
                         if ax is not None and ax.get_visible() and ax.get_legend() is not None] or [0.0])
        except Exception:
            return
        h = max(1, self._canvas.height())
        room = below / self._dpr() + LEGEND_MARGIN_PX   # widget px
        try:                                           # where the lowest legend ends now (widget px, 0 = bottom)
            low = min(a.get_legend().get_window_extent(renderer).y0
                      for a in (getattr(self, "_ax_b", None), getattr(self, "_ax_z", None))
                      if a is not None and a.get_visible() and a.get_legend() is not None) / self._dpr()
        except ValueError:
            low = float("nan")
        clipped = np.isfinite(low) and low < 0 and abs(room - getattr(self, "_legend_room_px", 0)) <= 4
        if (room > LEGEND_MAX_FRAC * h or clipped) and self._legend_ncol == 1 \
                and getattr(self, "_ax_b", None) is not None:
            self._legend_ncol = 2                      # does not fit (or still cut off after fitting): two columns
            self._left_legend()                        # schedules _fit_legends again
            return
        if abs(room - getattr(self, "_legend_room_px", 0)) > 4:
            self._legend_room_px = room
            self._update_gs(gs, top=self._top_frac(), bottom=self._bottom_frac())
            self._match_heights()
            self._canvas.draw_idle()

    def _on_canvas_resize(self, _event) -> None:
        gs = getattr(self, "_gs", None)
        if gs is not None:
            self._update_gs(gs, top=self._top_frac(), bottom=self._bottom_frac())
            self._match_heights()
            self._canvas.draw_idle()
            if self._legend_ncol != 1 and getattr(self, "_ax_b", None) is not None:
                self._legend_ncol = 1                  # a new size: try one column again
                self._left_legend()                    # (schedules _fit_legends)
            else:
                QTimer.singleShot(0, self._fit_legends)

    def _match_heights(self) -> None:
        """ROI spectra plot as tall as the B-mode image (the B-mode keeps its aspect, so its box is shorter
        than its grid cell): same top and bottom."""
        axb, axz = getattr(self, "_ax_b", None), getattr(self, "_ax_z", None)
        if axb is None or axz is None:
            return
        try:
            axb.apply_aspect()
            b = axb.get_position()
            z = axz.get_subplotspec().get_position(self._fig)
            axz.set_position([z.x0, b.y0, z.width, b.height])
        except Exception:
            pass

    # ------------------------------------------------------------------ cine frames
    def _build_overlay_row(self) -> None:
        """Map overlay buttons (B-mode only / signal power / shared bandwidth, one on) on the canvas, between the
        B-mode's axis label and its legend; placed after every draw (_place_overlay_row)."""
        row = QWidget(self._canvas)
        row.setObjectName("overlayRow")
        row.setStyleSheet("QWidget#overlayRow { background: transparent; }")
        col = QVBoxLayout(row)                          # B-mode brightness / contrast, then the overlay toggles
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)
        col.addWidget(self._build_display_row(), 0, Qt.AlignmentFlag.AlignHCenter)
        lay = QHBoxLayout()
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        col.addLayout(lay)
        label = QLabel("Map overlay:")
        label.setStyleSheet(f"color: {MUTED}; background: transparent;")
        lay.addWidget(label)
        self._ov_none = QPushButton("B-mode only")
        self._ov_none.setToolTip("No map: the B-mode alone")
        self._ov_power = QPushButton("Signal power")
        self._ov_power.setToolTip("Each power-check block colored by how far its spectral peak is above the noise "
                                  "floor (dB). Color limits: lowest to highest over every frame of the cine.")
        self._ov_bw = QPushButton("Shared bandwidth")
        self._ov_bw.setToolTip("The band (MHz) shared by sample and reference in each usable block. Color limits: "
                               "narrowest to widest over every frame of the cine.")
        self._ov_group = QButtonGroup(row)          # exactly one on
        self._ov_group.setExclusive(True)
        for b in (self._ov_none, self._ov_power, self._ov_bw):
            b.setCheckable(True)
            b.setStyleSheet(TOGGLE_STYLE)
            self._ov_group.addButton(b)
            lay.addWidget(b)
        self._ov_none.setChecked(True)
        lay.addSpacing(16)
        self._show_usable = QPushButton("Usable outline")
        self._show_usable.setCheckable(True)
        self._show_usable.setChecked(True)
        self._show_usable.setStyleSheet(TOGGLE_STYLE)
        self._show_usable.setToolTip("Show or hide the usable-signal overlay (magenta outline, red not-usable "
                                     "shading). Display only: the usable-signal level still applies to the checks.")
        lay.addWidget(self._show_usable)
        self._vessel_outline_button = QPushButton("Vessel outlines")
        self._vessel_outline_button.setCheckable(True)
        self._vessel_outline_button.setChecked(True)
        self._vessel_outline_button.setStyleSheet(TOGGLE_STYLE)
        self._vessel_outline_button.setToolTip("Show or hide the possible-vessel outlines on the B-mode. Display only: "
                                               "the vessel check still counts (turn it off with the box in the left "
                                               "panel)")
        lay.addWidget(self._vessel_outline_button)
        self._erase_button = QPushButton("Erase vessels")
        self._erase_button.setCheckable(True)
        self._erase_button.setStyleSheet(TOGGLE_STYLE)
        self._erase_button.setToolTip("While on, click a possible vessel (cyan outline) to erase it, e.g. an artifact: "
                                      "it is no longer a vessel for the display, the vessel check, the frame check and "
                                      "the search. On a cine: on the frame shown only")
        lay.addWidget(self._erase_button)
        self._restore_button = QPushButton("Restore")
        self._restore_button.setStyleSheet(TOGGLE_STYLE)
        self._restore_button.setToolTip("Bring back the possible vessels erased on the frame shown")
        self._restore_button.setEnabled(False)
        lay.addWidget(self._restore_button)
        row.adjustSize()
        row.hide()                                   # placed (and shown) once the B-mode is drawn
        self._ov_row = row

    def _dpr(self) -> float:
        """Figure (renderer) pixels per widget pixel, measured (screen scaling)."""
        h = self._canvas.height()
        return float(self._fig.bbox.height) / h if h > 0 else 1.0

    def _place_overlay_row(self) -> None:
        """Put the display controls (brightness / contrast, B-mode shown, map overlay) at the top of the canvas,
        centred on the B-mode: the space between the page subtitle and the B-mode's title (_top_frac keeps room),
        so the key under the B-mode has the room below."""
        row, ax = getattr(self, "_ov_row", None), getattr(self, "_ax_b", None)
        if row is None or ax is None or not ax.get_visible():
            return
        try:
            renderer = self._canvas.get_renderer()
            dpr = self._dpr()
            box = ax.get_window_extent(renderer)
        except Exception:
            return
        row.adjustSize()
        x = int((box.x0 + box.x1) / 2 / dpr - row.width() / 2)
        row.move(max(0, x), 4)
        if not row.isVisible():
            row.show()
        row.raise_()
        self._place_find_button()

    def _place_find_button(self) -> None:
        """Automatic ROI: Find ROIs centred right above the B-mode's title."""
        btn, ax = getattr(self, "_auto_button", None), getattr(self, "_ax_b", None)
        if not self._auto or btn is None or ax is None or not ax.get_visible():
            return
        try:
            renderer = self._canvas.get_renderer()
            dpr = self._dpr()
            box = ax.get_window_extent(renderer)
            title_top = ax.title.get_window_extent(renderer).y1
        except Exception:
            return
        btn.adjustSize()
        x = int((box.x0 + box.x1) / 2 / dpr - btn.width() / 2)
        y = int((self._fig.bbox.height - title_top) / dpr - btn.height() - 6)
        btn.move(max(0, x), max(0, y))
        if not btn.isVisible():
            btn.show()
        btn.raise_()

    def _build_frame_panel(self) -> QWidget:
        """Under the plots (cine only): frame shown, per-frame acceptance strip, frames to analyse."""
        panel = QFrame()
        panel.setStyleSheet("QFrame#framePanel { border: 1px solid rgb(90, 90, 90); border-radius: 6px; }")
        panel.setObjectName("framePanel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(4)
        # compact (3 rows): title + colour key + frame shown / accepted; the bar; slider + ROI controls
        explain = "Each cell in the bar is one frame of the cine. Click the bar or use the slider to show a frame."
        title = QLabel("Cine Frames")
        tf = title.font()
        tf.setBold(True)
        tf.setPointSize(tf.pointSize() + 1)
        title.setFont(tf)
        title.setToolTip(explain)
        sq = "&#9632;"
        key = QLabel(f"<span style='color:{ACCEPTED}'>{sq}</span> used &nbsp; "
                     f"<span style='color:{UNUSABLE}'>{sq}</span> not used &nbsp; "
                     f"<span style='color:{UNUSABLE}'>&#9473;</span> not accepted &nbsp; "
                     f"<span style='color:#5a5a5a'>{sq}</span> not checked")
        key.setStyleSheet(f"color: {MUTED};")
        key.setToolTip(explain + " Red line under a cell: the frame did not pass the checks.")
        key.setWordWrap(False)
        top = QHBoxLayout()
        self._frame_label = QLabel()
        self._accept_label = QLabel()
        top.addWidget(title)
        top.addSpacing(14)
        top.addWidget(key)
        top.addStretch(1)
        top.addWidget(self._frame_label)
        top.addSpacing(16)
        top.addWidget(self._accept_label)
        lay.addLayout(top)
        prep = QHBoxLayout()
        self._prep_label = QLabel()
        self._prep_bar = QProgressBar()
        self._prep_bar.setRange(0, max(1, self._n_frames))
        self._prep_bar.setTextVisible(True)
        self._prep_bar.setFormat("%v of %m frames")
        prep.addWidget(self._prep_label)
        prep.addWidget(self._prep_bar, 1)
        self._prep_row = QWidget()
        self._prep_row.setLayout(prep)
        self._prep_row.hide()
        lay.addWidget(self._prep_row)
        self._strip = FrameStrip(self._n_frames)
        lay.addWidget(self._strip)
        self._frame_slider = QSlider(Qt.Orientation.Horizontal)
        self._frame_slider.setRange(0, max(0, self._n_frames - 1))
        self._frame_slider.setToolTip("Cine frame shown. The power check, the vessel guide and the ROI checks on "
                                      "the plots use this frame.")
        self._prev_frame = QPushButton("◀")
        self._next_frame = QPushButton("▶")
        for btn, step, tip in ((self._prev_frame, -1, "Previous frame"), (self._next_frame, 1, "Next frame")):
            btn.setFixedWidth(36)
            btn.setToolTip(tip)
            btn.setAutoRepeat(True)                       # hold to step through the cine
            btn.setAutoRepeatDelay(400)
            btn.setAutoRepeatInterval(250)
            btn.clicked.connect(lambda _c, d=step: self._frame_slider.setValue(
                int(np.clip(self._frame_slider.value() + d, 0, self._n_frames - 1))))
        ctl = QHBoxLayout()            # frame slider, then: ROI changes apply to which frames; use / don't use
        ctl.addWidget(self._prev_frame)
        ctl.addWidget(self._frame_slider, 1)
        ctl.addWidget(self._next_frame)
        ctl.addSpacing(14)
        ctl.addWidget(QLabel("ROI changes apply to:"))
        self._scope_group = QButtonGroup(panel)
        self._scope_group.setExclusive(True)
        self._scope_buttons = {}
        for key_, text, tip in (
                ("all", "All frames", "Moving or resizing the ROI changes it on every frame"),
                ("frame", "This frame", "Moving or resizing the ROI changes it on the frame shown only"),
                ("end", "From this frame on", "Moving or resizing the ROI changes it on the frame shown and the "
                                              "frames after it, up to the next frame whose ROI you set yourself "
                                              "(nudge it off a vessel and it stays nudged on the following frames)")):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setStyleSheet(TOGGLE_STYLE)
            b.setToolTip(tip)
            self._scope_group.addButton(b)
            self._scope_buttons[key_] = b
            ctl.addWidget(b)
        # Guided ROI: a nudge carries forward through the cine; Automatic ROI: the frames' own ROIs
        self._scope_buttons["frame" if self._auto else "end"].setChecked(True)
        self._scope_group.buttonClicked.connect(   # (the B-mode title names the frames while redrawing)
            lambda _b: getattr(self, "_ax_b", None) is not None and (self._set_bmode_title(), self._canvas.draw_idle()))
        self._same_roi_button = QPushButton("Same ROI on all frames")
        self._same_roi_button.setToolTip("Drop the per-frame ROIs: the ROI shown is used on every frame")
        self._same_roi_button.clicked.connect(self._same_roi_all_frames)
        ctl.addSpacing(8)
        ctl.addWidget(self._same_roi_button)
        ctl.addSpacing(14)
        self._use_button = QPushButton()
        self._use_button.setMinimumWidth(200)
        self._use_button.setToolTip("Use or don't use the frame shown for the analysis, whatever the check says "
                                    "(the check's result is the red line)")
        self._use_button.clicked.connect(self._toggle_use)
        ctl.addWidget(self._use_button)
        lay.addLayout(ctl)
        if self._n_frames <= 1:          # hide only: shown before it is in a layout, it flashed up as a window
            panel.hide()

        # per-frame check (background, cancellable): cached per-frame power check and vessel masks
        self._frame_fp, self._frame_fp_key = {}, None
        self._frame_vmask, self._frame_vmask_key = {}, None
        self._frame_status = {}           # frame -> {ok, share, lo, hi, bw, p_s, p_r, rows_ok, rows}
        self._use_override = {}           # frame -> True / False: used or not, set by hand (else: the check's result)
        self._base_box = None             # Guided ROI: the ROI of every frame without its own
        self._frame_boxes = {}            # Guided ROI: frame -> its own ROI (selector extents mm)
        self._hand_frames = set()         # frames whose ROI was set by hand (a nudge carries forward up to the next)
        self._fc_cancel = threading.Event()
        self._fc_worker: Optional[Worker] = None
        self._fc_done = 0
        self._fc_key = None               # what the last / running check used (ROI, levels, vessel, window)
        self._fc_pending = False          # re-run the check when the running one ends (new frames prepared)
        self._pc_key, self._pc_worker = None, None          # frame precompute (power spectra, vessel masks)
        self._pc_cancel = threading.Event()
        self._fc_timer = QTimer(self)
        self._fc_timer.setSingleShot(True)
        self._fc_timer.setInterval(400)   # after the ROI / a threshold stops changing
        self._fc_timer.timeout.connect(self._start_frame_check)
        self._refresh_frame_panel()
        return panel

    def _open_review(self) -> bool:
        """Frame review dialog; True if frames were chosen."""
        from .frame_review_dialog import FrameReviewDialog
        if self._roi_extents is None or not self._frame_status:
            QMessageBox.information(self, "Review frames", "Draw an ROI first; the frames are checked with it.")
            return False
        checking = ("" if self._fc_done >= self._n_frames else
                    f" <span style='color:{MUTED}'>Still checking ({self._fc_done} of {self._n_frames}); "
                    "the rest are not listed yet.</span>")
        dlg = FrameReviewDialog({f: dict(v) for f, v in self._frame_status.items()}, self._n_frames,
                                self._selected_frames(), None, checking, self,
                                rule=self._vessel_rule_text(), vessel_limit_pct=self._vessel_limit.value(),
                                preview=self._frame_preview,
                                common_size=self._common_size if self._auto_rois is not None else None,
                                numbers=self._numbers)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return False
        chosen = set(dlg.selected_frames())          # the ticks -> used / not used by hand where they differ
        for f, v in self._frame_status.items():
            if (f in chosen) == bool(v.get("ok")):
                self._use_override.pop(f, None)
            else:
                self._use_override[f] = f in chosen
        self._refresh_frame_panel()
        return True

    def _frame_preview(self, f: int) -> Optional[dict]:
        """One frame for the review preview: the B-mode (possible vessels; Automatic ROI: bright structures and the
        point) with the ROI outline, and the ROI-averaged spectra with the per-row band and the ROI band. Accepted
        frames: zoomed around the ROI; not accepted / no ROI: the whole frame, for context. Uses the cached
        per-frame data."""
        fp = self._frame_fp.get(f)
        ref = self._ref_fp.get((self._windows, round(self._step.value(), 4)))
        if fp is None or ref is None:
            return None
        rois_map = self._frame_roi_map()
        box = self._roi_extents if rois_map is None else (rois_map.get(f) or {}).get("box")
        roi = roi_from_spec(self._axial, self._lateral, box) if box is not None else None
        n_ax, n_lat = self._axial.shape
        if roi is not None and self._frame_status.get(f, {}).get("ok"):
            (r1, r2), (l1, l2) = roi.rows, roi.lines
            pr, pl = max(20, (r2 - r1) // 2), max(4, (l2 - l1) // 2)        # margin around the ROI
            ra, rb = max(0, r1 - pr), min(n_ax, r2 + pr + 1)
            la, lb = max(0, l1 - pl), min(n_lat, l2 + pl + 1)
        else:                                          # the whole frame
            ra, rb, la, lb = 0, n_ax, 0, n_lat
        step = max(1, (rb - ra) // 500)
        b = display_bmode_db(self._image, f)[ra:rb:step, la:lb]
        vm = self._frame_vmask.get(f) if self._frame_vmask_key == self._vessel_db() else None
        if vm is not None:
            z = fp.block_z
            vm = (vm & (self._axial >= np.nanmin(z)) & (self._axial <= np.nanmax(z)))[ra:rb:step, la:lb]
        bright = self._frame_bright.get(f) if self._auto else None
        extra = dict(lateral=self._lateral[ra:rb:step, la:lb] * CM, axial=self._axial[ra:rb:step, la:lb] * CM,
                     bmode=b, vessel=vm, whole=(ra, rb, la, lb) == (0, n_ax, 0, n_lat),
                     probe_at_bottom=probe_at_bottom(self._image),
                     bright=bright[ra:rb:step, la:lb] if bright is not None else None,
                     point=(tuple(v * CM for v in self._anchor_mm)
                            if self._auto and self._anchor_mm is not None and self._use_point.isChecked() else None))
        if roi is None:                                # no ROI on this frame: the B-mode only
            return dict(extra, roi_x=None, roi_z=None, p_db=None, band=None, no_roi=True)
        m = self._power_total_db() - fp.above_noise_db
        check_sector_roi(intersect_first_pass(with_usable_level(fp, m), with_usable_level(ref, m)), roi,
                         require_all_blocks=True, full_windows=self._full_windows())
        src = ref if self._spectrum_src.currentText() == "Reference" else fp
        inside = blocks_in_roi(fp, roi, self._full_windows())
        rows = np.nonzero(inside.any(axis=1))[0]
        p_db = None
        if rows.size:
            with np.errstate(divide="ignore", invalid="ignore"):
                p_db = 10 * np.log10(np.array([np.nanmean(src.block_ps[r][inside[r]], axis=0) for r in rows]))
        return dict(extra, roi_x=np.r_[roi.x_mm, roi.x_mm[0]] * CM,
                    roi_z=np.r_[roi.z_mm, roi.z_mm[0]] * CM, freq=src.freq_axis,
                    depths=fp.depths[rows] * CM if rows.size else None, p_db=p_db,
                    top=getattr(self, "_spec_top", None), band=roi.band, source=self._spectrum_src.currentText(),
                    xmax=self._ax_z.get_xlim()[1] if getattr(self, "_ax_z", None) is not None else None)

    def _selected_frames(self) -> list:
        """Frames to analyse: the accepted ones, changed by hand with Use / Don't use (Review frames too)."""
        frames = range(self._n_frames)
        if self._auto_rois is not None:                # frames without an ROI cannot be analysed
            frames = [f for f in frames if f in self._auto_rois]
        return [f for f in frames if self._frame_used(f)]

    def _frame_used(self, f: int) -> bool:
        return self._use_override.get(f, bool(self._frame_status.get(f, {}).get("ok")))

    def _toggle_use(self) -> None:
        """Use / don't use the frame shown (against the check's result if need be), then show the next frame."""
        f = self._frame_slider.value()
        if f not in self._frame_status:
            return
        used = not self._frame_used(f)
        if used == bool(self._frame_status[f].get("ok")):
            self._use_override.pop(f, None)            # back to the check's result
        else:
            self._use_override[f] = used
        self._refresh_frame_panel()
        if f < self._n_frames - 1:
            self._frame_slider.setValue(f + 1)

    # ------------------------------------------------------------------ per-frame ROIs (Guided ROI)
    def _roi_scope(self) -> str:
        return next((k for k, b in self._scope_buttons.items() if b.isChecked()), "all") \
            if hasattr(self, "_scope_buttons") else "all"

    def _box_for(self, f: int):
        """Guided ROI: frame f's ROI (its own, else the one of every frame)."""
        return self._frame_boxes.get(f, self._base_box)

    def _guided_box(self, f: int):
        """Guided ROI: the ROI frame f is checked with (its own, the shared one, or the ROI drawn)."""
        return self._box_for(f) if self._base_box is not None else self._roi_extents

    def _frame_roi_map(self):
        """{frame: {"box": extents mm}} when frames have their own ROIs (Automatic ROI, or Guided ROI redrawn on
        some frames), else None (one ROI for every frame)."""
        if self._auto_rois is not None:
            return self._auto_rois
        if self._frame_boxes and self._base_box is not None:
            return {f: {"box": self._box_for(f)} for f in range(self._n_frames)}
        return None

    def _store_roi_edit(self, ext, passing: bool = True) -> None:
        """An ROI drawn / moved / resized by hand on the frame shown: apply it to all frames, this frame, or from
        this frame on (the buttons under the frame bar). From this frame on: the frame shown and the frames after
        it, up to the next frame whose ROI was set by hand (later nudges are kept)."""
        f, scope = self._frame, self._roi_scope()
        if scope == "all":
            frames = range(self._n_frames)
            self._hand_frames = set()
        elif scope == "frame":
            frames = [f]
        elif not passing:                              # a red ROI is not carried on to the next frames
            frames = [f]
        else:
            later = [g for g in self._hand_frames if g > f]
            frames = range(f, min(later) if later else self._n_frames)
        if scope != "all":
            self._hand_frames.add(f)
        if self._auto_rois is not None:                # Automatic ROI: the frames' own ROIs
            roi = roi_from_spec(self._axial, self._lateral, ext)
            size = self._roi_size_cm(roi)
            for g in frames:
                self._auto_rois[g] = {"box": tuple(ext), "size": size}
                self._frame_status.pop(g, None)
            if scope != "frame":
                self._auto_version += 1                # many frames changed: check them all again
            return
        if self._base_box is None or scope == "all":
            self._base_box, self._frame_boxes, self._hand_frames = tuple(ext), {}, set()
            return
        for g in frames:
            self._frame_boxes[g] = tuple(ext)
        boxes = {self._box_for(g) for g in range(self._n_frames)}
        if len(boxes) == 1:                            # every frame the same again: one shared ROI
            self._base_box, self._frame_boxes, self._hand_frames = boxes.pop(), {}, set()
        else:
            self._frame_boxes = {g: b for g, b in self._frame_boxes.items() if b != self._base_box}

    def _same_roi_all_frames(self) -> None:
        if self._roi_extents is None:
            return
        if self._auto_rois is not None:
            scope = self._scope_buttons["all"]
            prev = self._roi_scope()
            scope.setChecked(True)
            self._store_roi_edit(self._roi_extents)
            self._scope_buttons[prev].setChecked(True)
        else:
            self._base_box, self._frame_boxes = tuple(self._roi_extents), {}
        self._hand_frames = set()
        self._schedule_frame_check()
        self._refresh_frame_panel()

    def _schedule_frame_check(self) -> None:
        if self._n_frames > 1:
            self._start_precompute()                  # no-op unless the window / vessel settings changed
            self._fc_timer.start()

    def _first_pass_kw(self) -> dict:
        ax_mm, lat_mm = self._windows
        fs = getattr(self._image, "sampling_frequency", None)
        return dict(window_length_mm=ax_mm, block_width_mm=lat_mm, ax_step_mm=self._step.value(),
                    sampling_frequency_mhz=float(fs) / 1e6 if fs else None)

    def _vessel_on(self) -> bool:
        return self._show_vessels.isChecked() and not self._bm_error

    def _start_precompute(self) -> None:
        """Every frame's power spectra (scan first pass) and vessel mask, once, in the background with a
        progress bar: flipping frames and the per-frame ROI check then only read them."""
        if self._n_frames <= 1 or self._windows is None:
            return
        ref_key = (self._windows, round(self._step.value(), 4))
        ref = self._ref_fp.get(ref_key)
        if ref is None:
            return
        vessel_on, thr = self._vessel_on(), self._vessel_db()
        key = (ref_key, vessel_on, thr if vessel_on else None)
        if key == self._pc_key:
            return
        self._pc_key = key
        self._pc_cancel.set()
        stop_worker(self._pc_worker)
        cancel = threading.Event()
        self._pc_cancel = cancel
        if self._frame_fp_key != ref_key:             # window / step changed: power spectra are stale
            self._frame_fp.clear()
            self._frame_fp_key = ref_key
        if self._frame_vmask_key != thr:
            self._frame_vmask.clear()
            self._frame_vmask_key = thr
        raw = getattr(self, "_intersect_raw", None)
        if raw is not None:
            self._frame_fp.setdefault(self._frame, raw.sample)
        stack_cache = getattr(self._image, "spectra_cache", None)   # image stack: computed before the ROIs
        if stack_cache is not None:
            pre_fp = stack_cache.frames_for(ref_key)
            pre_vm = stack_cache.vessel.get(float(thr), {}) if vessel_on else {}
            for f in range(self._n_frames):
                o = self._numbers[f] - 1
                if o in pre_fp:
                    self._frame_fp.setdefault(f, pre_fp[o])
                if o in pre_vm:
                    self._frame_vmask.setdefault(f, pre_vm[o])
        frame_fp, frame_vmask, frame_bright, auto = self._frame_fp, self._frame_vmask, self._frame_bright, self._auto
        n = self._n_frames
        order = [self._frame] + [f for f in range(n) if f != self._frame]

        def missing(f):
            return f not in frame_fp or (vessel_on and f not in frame_vmask) or (auto and f not in frame_bright)

        todo = [f for f in order if missing(f)]
        if not todo:
            self._prep_row.hide()
            self._finish_loading()
            return
        kw, image, axial, lateral = self._first_pass_kw(), self._image, self._axial, self._lateral

        def work(progress):
            from src.qus.seg_loading.guided_roi.bmode_mask import DarkVesselMap
            from src.qus.seg_loading.guided_roi.frame_precompute import precompute_frames
            done = [0]

            def on_result(f, fp, vm, bm=None):
                if fp is not None:
                    frame_fp[f] = fp
                if vm is not None:
                    frame_vmask[f] = vm
                if bm is not None:
                    frame_bright[f] = bm
                done[0] += 1
                progress(done[0] / len(todo), "")

            items = [(f, f not in frame_fp, vessel_on and f not in frame_vmask, auto and f not in frame_bright)
                     for f in todo]
            try:                                       # worker processes: several frames at once
                finished = precompute_frames(np.asarray(image.rf_data), items, axial, lateral, kw, ref.block_lines,
                                             thr if vessel_on else None, on_result, cancel.is_set,
                                             speckle_mm=self._speckle_mm,
                                             gains_db=getattr(image, "rf_tgc_db", None))
                return True if finished else None
            except Exception as e:                     # processes unavailable: one frame at a time here
                import logging
                logging.warning(f"Frame precompute in worker processes failed ({type(e).__name__}: {e}); "
                                "computing the frames one at a time instead")
            todo_left = [f for f in todo if missing(f)]
            for i, f in enumerate(todo_left):
                if cancel.is_set():
                    return None
                if f not in frame_fp:
                    frame_fp[f] = calc_first_pass_from_image(image, "scan", frames=[f], block_lines=ref.block_lines,
                                                             **kw)
                if (vessel_on and f not in frame_vmask) or (auto and f not in frame_bright):
                    dm = DarkVesselMap(bmode_db_as_recorded(image, np.asarray(image.rf_data)[f], f), axial, lateral,
                                       speckle_mm=self._speckle_mm)
                    if vessel_on and f not in frame_vmask:
                        frame_vmask[f] = dm.mask(thr)
                    if auto and f not in frame_bright:
                        frame_bright[f] = dm.bright_mask()
                progress((len(todo) - len(todo_left) + i + 1) / len(todo), "")
            return True

        what = "power spectra and vessel guide" if vessel_on else "power spectra"
        self._prep_label.setText(f"Preparing every frame ({what}):")
        self._prep_bar.setValue(n - len(todo))
        self._prep_row.setVisible(not self._loading)  # the loading page has its own bar
        self._set_loading("Sample spectra", n - len(todo), n)
        self._pc_worker = Worker(work, self, with_progress=True)
        done_before = n - len(todo)
        self._pc_worker.progress.connect(lambda frac, _m: self._on_precompute_progress(done_before + frac * len(todo)))
        self._pc_worker.done.connect(self._on_precompute_done)
        self._pc_worker.failed.connect(lambda e: self._prep_label.setText(f"Preparing the frames failed: {e}"))
        self._pc_worker.start()

    def _on_precompute_progress(self, done: float) -> None:
        self._prep_bar.setValue(int(round(done)))
        if self._loading and self._load_bar.isVisible():
            self._show_load_count(done)
        if int(round(done)) % 8 == 0:                 # evaluate the ROI on the frames ready so far
            self._fc_timer.start()

    def _on_precompute_done(self, result) -> None:
        if result is None:
            return
        self._prep_bar.setValue(self._n_frames)
        self._prep_row.hide()
        self._finish_loading()
        if self._intersect is not None and not self._ov_none.isChecked():
            self._draw()                        # overlay colour limits now cover every frame
        self._fc_timer.start()
        self._maybe_auto_search()

    def _start_frame_check(self) -> None:
        """Evaluate the ROI on every prepared frame (fast: it only reads the precomputed spectra and vessel
        masks); frames prepared later are evaluated when they are ready."""
        raw = getattr(self, "_intersect_raw", None)
        if self._n_frames <= 1 or raw is None or self._roi_extents is None or self._windows is None:
            return
        ref_key = (self._windows, round(self._step.value(), 4))
        ref = self._ref_fp.get(ref_key)
        if ref is None or self._frame_fp_key != ref_key:
            return
        vessel_on, thr = self._vessel_on(), self._vessel_db()
        allowed = self._vessel_allowed()
        rois_map = self._frame_roi_map()
        guided = self._auto_rois is None
        # Guided ROI: each frame's result remembers the ROI it was checked with, so a change on some frames
        # re-checks only those (not every frame); Automatic ROI: a new search re-checks every frame
        box_key = ("auto", self._auto_version) if not guided else "guided"
        key = (box_key, self._power_total_db(), ref_key, vessel_on, thr, round(allowed, 6), self._full_windows(),
               round(self._min_bw.value(), 3), self._edge_db_used(), getattr(self, "_ref_version", 0),
               self._capsule_settings(), tuple(sorted((f, tuple(v)) for f, v in self._erased.items() if v)))
        running = self._fc_worker is not None and self._fc_worker.isRunning()
        if key != self._fc_key:
            self._fc_key = key
            self._fc_cancel.set()
            stop_worker(self._fc_worker)
            running = False
            self._frame_status = {}
        elif guided:
            stale = [f for f, v in self._frame_status.items() if v.get("box") != _rounded_box(self._guided_box(f))]
            if stale:
                if running:                           # checking with an old ROI: stop, then check again
                    self._fc_cancel.set()
                    stop_worker(self._fc_worker)
                    running = False
                for f in stale:
                    self._frame_status.pop(f, None)
        if running:
            self._fc_pending = True                   # more frames prepared meanwhile: evaluate them after
            return
        self._frame_fp.setdefault(self._frame, raw.sample)
        status, frame_fp, frame_vmask = self._frame_status, self._frame_fp, self._frame_vmask
        if vessel_on and self._frame_vmask_key != thr:
            return                                    # the precompute for this threshold has not started yet
        frames = [f for f in range(self._n_frames)
                  if f not in status and f in frame_fp and (not vessel_on or f in frame_vmask)]
        if not frames:
            self._refresh_frame_panel()
            return
        cancel = threading.Event()
        self._fc_cancel = cancel
        box, rois = self._roi_extents, rois_map
        check = self._frame_checker()
        axial, lateral = self._axial, self._lateral
        boxes = {f: _rounded_box(self._guided_box(f)) for f in frames} if guided else {}

        def work(progress):
            fixed = None if rois is not None else roi_from_spec(axial, lateral, box)
            for i, f in enumerate(frames):
                if cancel.is_set():
                    return None
                st = check(f, fixed)
                if guided:
                    st["box"] = boxes[f]               # the ROI this result was checked with
                status[f] = st
                if i % 4 == 3:
                    progress((i + 1) / len(frames), "")
            return status

        self._fc_pending = False
        self._fc_worker = Worker(work, self, with_progress=True)
        self._fc_worker.progress.connect(self._on_frame_check_progress)
        self._fc_worker.done.connect(self._on_frame_check_done)
        self._fc_worker.failed.connect(lambda e: self._accept_label.setText(f"Frame check failed: {e}"))
        self._fc_worker.start()
        self._refresh_frame_panel()

    def _frame_checker(self):
        """check(frame, roi=None) -> status dict for one frame with the current levels (roi None: the frame's own
        ROI, Automatic ROI). Reads the precomputed spectra / vessel masks only: fast, and safe in a worker."""
        raw, ref = self._intersect_raw, self._ref_fp.get((self._windows, round(self._step.value(), 4)))
        m = self._power_total_db() - raw.sample.above_noise_db
        ref_l = with_usable_level(ref, m)
        vessel_on, allowed = self._vessel_on(), self._vessel_allowed()
        z = raw.sample.block_z
        axial, lateral = self._axial, self._lateral
        depth_ok_all = (axial >= float(np.nanmin(z))) & (axial <= float(np.nanmax(z)))
        frame_fp, frame_vmask, rois = self._frame_fp, self._frame_vmask, self._frame_roi_map()
        why = dict(getattr(self, "_auto_why", {}) or {})
        full = self._full_windows()
        min_bw = self._min_bw.value()
        zmask = self._zone_mask_full()                 # probe edge / ring-down zones (None: off)
        cap_mask = self._capsule_mask if self._capsule_settings() is not None else None   # above the capsule limit
        erase, erased = self._erase_vessels, {f: tuple(v) for f, v in self._erased.items() if v}

        def check(f, roi=None):
            if roi is None:
                r = rois.get(f) if rois is not None else None
                if r is None:
                    return {"ok": False, "no_roi": True, "rows": 0, "rows_ok": 0, "lo": None, "hi": None, "bw": None,
                            "p_s": None, "p_r": None, "peak": None, "share": None, "size": None,
                            "why": why.get(f)}
                roi = roi_from_spec(axial, lateral, r["box"])
            (r1, r2), (l1, l2) = roi.rows, roi.lines
            check_sector_roi(intersect_first_pass(with_usable_level(frame_fp[f], m), ref_l), roi,
                             require_all_blocks=True, full_windows=full)
            b = roi.band
            ok = band_passes(b, min_bw)
            info = {"rows": 0, "rows_ok": 0, "lo": None, "hi": None, "bw": None, "p_s": None, "p_r": None}
            if b is not None:
                info.update(rows=int(b.row_usable.size), rows_ok=int(np.sum(b.row_usable)),
                            lo=float(b.f_low_roi), hi=float(b.f_high_roi), bw=float(b.bw_mhz),
                            p_s=float(np.nanmin(b.signal_power_s1)) if np.isfinite(b.signal_power_s1).any() else None,
                            p_r=float(np.nanmin(b.signal_power_l1)) if np.isfinite(b.signal_power_l1).any() else None)
            share = None
            if vessel_on:                             # over the ROI itself (a drawn one: its own shape)
                used = getattr(roi, "rf_mask", None)
                if used is None:
                    used = np.zeros(axial.shape, bool)
                    used[r1:r2 + 1, l1:l2 + 1] = True
                n_used = int(used.sum())
                vm_f = erase(frame_vmask[f], f, erased.get(f, ()))     # (vessel eraser)
                share = float((vm_f & depth_ok_all & used).sum() / n_used) if n_used else 0.0
                ok = ok and share <= allowed + 1e-9
            zone = None
            if zmask is not None:                     # in the probe's edge / ring-down zones: flagged
                used = getattr(roi, "rf_mask", None)
                if used is None:
                    used = np.zeros(axial.shape, bool)
                    used[r1:r2 + 1, l1:l2 + 1] = True
                n_used = int(used.sum())
                zone = float((zmask & used).sum() / n_used) if n_used else 0.0
            zone_over = zone is not None and zone > ZONE_TOL
            ok = ok and not zone_over
            cap = None
            if cap_mask is not None:                  # above the liver capsule limit: flagged
                used = getattr(roi, "rf_mask", None)
                if used is None:
                    used = np.zeros(axial.shape, bool)
                    used[r1:r2 + 1, l1:l2 + 1] = True
                n_used = int(used.sum())
                cap = float((cap_mask(f) & used).sum() / n_used) if n_used else 0.0
            cap_over = cap is not None and cap > ZONE_TOL
            ok = ok and not cap_over
            info.update(ok=ok, share=share, zone=zone, zone_over=zone_over, cap=cap, cap_over=cap_over,
                        min_bw=min_bw)
            if info["p_s"] is not None:              # peak above the noise floor (p_s is above the band level)
                info["peak"] = info["p_s"] + raw.sample.above_noise_db
            # every frame's result records its ROI (the shared one or its own): the review groups frames by ROI
            # position and shows sizes whenever the frames' ROIs differ
            info["size"] = self._roi_size_cm(roi)
            info["rect"] = (int(r1), int(r2), int(l1), int(l2))     # review: position groups (overlap)
            info["depth_cm"] = (float(roi.depth_range_mm[0]) * CM, float(roi.depth_range_mm[1]) * CM)
            return info

        return check

    def _on_frame_check_progress(self, _frac: float, _msg: str) -> None:
        self._refresh_frame_panel()

    def _on_frame_check_done(self, status) -> None:
        if status is None:
            return
        self._refresh_frame_panel()
        if self._fc_pending:
            self._fc_pending = False
            self._fc_timer.start()

    def _refresh_frame_panel(self) -> None:
        st = self._frame_status
        self._fc_done = len(st)
        n_ok = sum(1 for v in st.values() if v.get("ok"))
        checking = (f"  <span style='color:{MUTED}'>(checking {self._fc_done} of {self._n_frames}...)</span>"
                    if self._fc_done < self._n_frames and self._roi_extents is not None else "")
        if self._roi_extents is None:
            self._accept_label.setText(f"<span style='color:{MUTED}'>Draw an ROI to check the frames</span>")
        else:
            self._accept_label.setText(f"Accepted: <b style='color:{ACCEPTED}'>{n_ok}</b> of {self._n_frames}"
                                       f"{checking}")
            self._accept_label.setToolTip(f"Accepted by the check: all ROI rows usable, {self._vessel_rule_text()}")
        if not self._searching:                        # during a search the strip shows the frames found so far
            self._strip.status = {f: bool(v.get("ok")) for f, v in st.items()}
        sel = self._selected_frames()
        if not self._searching:
            self._strip.selected = set(sel)
        self._strip.current = self._frame_slider.value()
        self._strip.update()
        if self._roi_extents is not None:
            by_hand = len(self._use_override)
            self._accept_label.setText(self._accept_label.text() + f" &nbsp;·&nbsp; <b>{len(sel)}</b> used"
                                       + (f" ({by_hand} set by hand)" if by_hand else ""))
        n_own = len(self._frame_boxes) if self._auto_rois is None else 0
        self._same_roi_button.setVisible(n_own > 0 or self._auto_rois is not None)
        self._update_frame_label()
        self._update_use_button()

    def _update_use_button(self) -> None:
        if not hasattr(self, "_use_button"):
            return
        f = self._frame_slider.value()
        num = self._numbers[f]
        checked = f in self._frame_status
        self._use_button.setEnabled(checked)
        if not checked:
            self._use_button.setText(f"Frame {num}: not checked yet")
            self._use_button.setStyleSheet(PENDING_STYLE)
        elif self._frame_used(f):
            self._use_button.setText(f"Don't use frame {num}")
            self._use_button.setStyleSheet(DONT_USE_STYLE)
        else:
            self._use_button.setText(f"Use frame {num}")
            self._use_button.setStyleSheet(USE_STYLE)

    def _update_frame_label(self) -> None:
        shown = self._frame_slider.value()
        st = self._frame_status.get(shown) if hasattr(self, "_frame_status") else None
        note = ("" if st is None else f" <span style='color:{ACCEPTED}'>accepted</span>" if st.get("ok")
                else f" <span style='color:{UNUSABLE}'>not accepted</span>")
        if st is not None and shown in self._use_override:
            note += (f" <span style='color:{MUTED}'>(used: set by hand)</span>" if self._use_override[shown]
                     else f" <span style='color:{MUTED}'>(not used: set by hand)</span>")
        if self._auto_rois is None and shown in self._hand_frames:
            note += f" <span style='color:{MUTED}'>· ROI moved here</span>"
        elif self._auto_rois is None and shown in self._frame_boxes:
            note += f" <span style='color:{MUTED}'>· ROI carried from an earlier frame</span>"
        where = (f" ({shown + 1} of {self._n_frames} included)" if self._numbers[-1] != self._n_frames
                 else f" of {self._n_frames}")
        self._frame_label.setText(f"Frame shown: <b>{self._numbers[shown]}</b>{where}{note}")

    def _on_frame_slider(self, value: int) -> None:
        """Dragging: B-mode preview only; the power check and vessel guide follow on release."""
        self._strip.current = value
        self._strip.update()
        self._update_frame_label()
        self._update_use_button()
        if self._frame_slider.isSliderDown():
            mesh = getattr(self, "_bmode_mesh", None)
            if mesh is not None and not self._showing_reference():     # the reference does not change with it
                try:
                    self._set_bmode_values(display_bmode_db(self._image, value)[::self._display_step()])
                    self._canvas.draw_idle()
                except Exception:
                    pass
        else:
            self._apply_frame()

    def _apply_frame(self) -> None:
        frame = self._frame_slider.value()
        if frame == self._frame:
            return
        self._frame = frame
        self._update_restore_button()                 # (erased vessels are per frame)
        self._bmode = bmode_db_as_recorded(self._image, np.asarray(self._image.rf_data)[frame], frame)
        self._bm, self._bm_masks = None, None
        vm = self._frame_vmask.get(frame) if self._frame_vmask_key == self._vessel_db() else None
        if vm is not None:                            # precomputed: no wait for the vessel guide
            self._bm_masks = {"vessel": vm}
        if self._auto_rois is not None and frame in self._auto_rois:     # Automatic ROI: this frame's own
            self._roi_extents = tuple(self._auto_rois[frame]["box"])
            self._sync_size_boxes(self._auto_rois[frame]["size"])
        elif self._auto_rois is None and self._base_box is not None:     # Guided ROI: this frame's ROI
            box = self._box_for(frame)
            if box != self._roi_extents:
                self._roi_extents = tuple(box)
                self._sync_size_boxes(self._roi_size_cm(roi_from_spec(self._axial, self._lateral, box)))
        self._start_vessel_map()
        self._run_first_pass()            # the scan's power check on this frame (reference cached)

    # ------------------------------------------------------------------ thresholds (sliders)
    def _vessel_rule_text(self) -> str:
        v = self._vessel_limit.value()
        return "no possible vessel" if v <= 0 else f"possible vessel \u2264 {v:g}%"

    def _vessel_allowed(self) -> float:
        """Largest allowed possible-vessel share of the ROI (0-1)."""
        return self._vessel_limit.value() / 100.0

    def _over_vessel_limit(self, share) -> bool:
        return share is not None and share > self._vessel_allowed() + 1e-9

    def _vessel_db(self) -> float:
        """Possible vessel if the darkest line mean is below this (dB vs the surrounding tissue)."""
        return self._vessel_slider.value() / 2

    def _on_bmode_mask(self, result) -> None:
        frame, bm = result
        self._vessel_maps[frame] = bm
        while len(self._vessel_maps) > 6:                     # keep the last few frames
            self._vessel_maps.pop(next(iter(self._vessel_maps)))
        if frame != self._frame:                              # the frame changed while it was built
            self._start_vessel_map()
            return
        self._bm = bm
        if self._auto and frame not in self._frame_bright:
            try:
                self._frame_bright[frame] = bm.bright_mask()
            except Exception:
                pass
            self._draw_bright()
            self._canvas.draw_idle()
        if (self._bm_masks is not None and self._frame_vmask_key == self._vessel_db()
                and self._frame_vmask.get(frame) is self._bm_masks.get("vessel")):
            return                                            # already drawn from the precomputed mask
        self._recompute_bmode_mask()
        self._update_vessels()
        self._maybe_auto_search()

    def _on_bmode_mask_failed(self, error) -> None:
        self._bm_error = str(error)
        self._update_vessels()

    def _recompute_bmode_mask(self) -> None:
        """Threshold the vessel response (fast: the line filtering is done once)."""
        if self._bm is not None:
            try:
                self._bm_masks = {"vessel": self._bm.mask(self._vessel_db())}
            except Exception as e:
                self._bm_masks, self._bm_error = None, str(e)

    def _on_vessel_slider(self) -> None:
        self._update_threshold_labels()
        self._update_instructions()
        self._recompute_bmode_mask()                    # ~10 ms
        if self._vessel_slider.isSliderDown():
            if self._intersect is not None:
                self._draw_vessels()
                self._canvas.draw_idle()
        else:
            self._update_vessels()

    def _power_total_db(self) -> float:
        """Usable level: peak at least this many dB above the noise floor."""
        return float(self._power_slider.value())

    def _update_threshold_labels(self) -> None:
        self._power_label.setText(f"Usable signal: peak \u2265 noise floor + <b>{self._power_total_db():.0f} dB</b>")
        if hasattr(self, "_vessel_label"):
            self._vessel_label.setText(f"Possible vessel: darker than the tissue around it by "
                                       f"<b>{-self._vessel_db():.1f} dB</b> or more")

    def _update_header(self) -> None:
        self._header.setText(
            f"<span style='font-size:18px; font-weight:bold'>"
            f"{'Automatic ROI Selection' if self._auto else 'Guided ROI Selection'}</span><br>"
            f"<span style='color:{MUTED}'>Quick power check only: spectra are recomputed "
            "for analysis. " + ("Click the B-mode to place the point. "
                                if self._auto and getattr(self, "_use_point", None) is not None
                                and self._use_point.isChecked() else "")
            + "Scroll on the B-mode to zoom; right-click for the whole image.</span>")
        w = self._header.width()          # never squeezed below its text (a short window clipped a line)
        self._header.setMinimumHeight(self._header.heightForWidth(w) if w > 50 else self._header.sizeHint().height())

    def _update_instructions(self) -> None:
        if hasattr(self, "_header"):
            self._update_header()
        if getattr(self, "_ax_b", None) is not None:   # thresholds are in the legend labels
            self._left_legend()
            self._canvas.draw_idle()

    def _usable_label(self) -> str:
        """Legend label of the red shading (inside the power check area, everything else is usable)."""
        return f"Not usable: sample or reference < noise + {self._power_total_db():.0f} dB"

    def _vessel_label_text(self) -> str:
        return f"Possible vessel: \u2265 {-self._vessel_db():g} dB darker than surroundings"

    def _on_show_usable(self, on: bool) -> None:
        for art in getattr(self, "_usable_artists", []):
            art.set_visible(on)
        if getattr(self, "_ax_b", None) is not None:
            self._left_legend()
            self._canvas.draw_idle()

    def _left_legend(self) -> None:
        """B-mode legend (rebuilt when a threshold or an overlay changes)."""
        ax = self._ax_b
        handles = [self._eval_proxy]
        if getattr(self, "_zone_proxy", None) is not None:
            handles.append(self._zone_proxy)
        if getattr(self, "_capture_zone_proxy", None) is not None and self._showing_reference():
            handles.append(self._capture_zone_proxy)
        handles.extend(getattr(self, "_capsule_proxies", []))
        if self._show_usable.isChecked():               # inside the area: usable unless red
            self._unusable_proxy.set_label(self._usable_label())
            handles.append(self._unusable_proxy)
        if self._show_vessels.isChecked() and self._vessel_proxy is not None:
            self._vessel_proxy.set_label(self._vessel_label_text())
            handles.append(self._vessel_proxy)
        if self._bright_proxy is not None:
            handles.append(self._bright_proxy)
        if self._anchor_artist is not None:
            handles.append(self._anchor_artist)
        handles.append(self._outline_proxy)           # last: appears only once drawn
        if getattr(self, "_region_artists", None):    # Automatic ROI region: its windows
            handles.append(self._region_artists[0])
        # the key under the B-mode's axis label (the display controls are above the plots now)
        style_legend(ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0),
                               bbox_transform=self._below(ax), ncol=self._legend_ncol, fontsize=8))
        QTimer.singleShot(0, self._fit_legends)         # make room if the key grew

    def _on_power_slider(self, _value) -> None:
        self._update_threshold_labels()
        self._update_instructions()
        if not self._power_slider.isSliderDown():  # keyboard / click; dragging applies on release
            self._apply_power_level()

    def _leveled(self, intersect):
        """The first pass with the slider's usable level (stored signal powers, nothing recomputed)."""
        m = self._power_total_db() - intersect.sample.above_noise_db
        return intersect_first_pass(with_usable_level(intersect.sample, m), with_usable_level(intersect.reference, m))

    def _full_windows(self) -> bool:
        """The ROI's band uses only the first-pass windows lying entirely inside it (always)."""
        return FULL_WINDOWS

    def _edge_db_used(self):
        """The edge threshold (dB) the search and the display use, or None when the zones are off."""
        return float(self._edge_db.value()) if self._edge_on.isChecked() else None

    def _zones(self):
        """The reference's edge / ring-down zones (auto_roi.SystemZones) for the current windows and threshold,
        cached; None when off or the reference first pass is not ready."""
        db = self._edge_db_used()
        inter = getattr(self, "_intersect_raw", None) or self._intersect
        if db is None or inter is None:
            return None
        ref = inter.reference
        key = (id(ref), db)
        if getattr(self, "_zones_key", None) != key:
            self._zones_cache, self._zones_key = system_zones(ref, db), key
        return self._zones_cache

    def _lateral_mean_db(self, src) -> tuple:
        """(dB spectra per depth row, zones applied): the first-pass block spectra averaged across each row, only
        over the blocks outside the excluded zones (probe edge / ring-down, inside the white dashed lines) when they
        are on; rows entirely in a zone (the ring-down) are left blank. Zones off: every block (src.mean_ps)."""
        zones = self._zones()
        ps = np.asarray(src.block_ps, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-excluded rows: mean of nothing
            if zones is None or zones.excluded_2d.shape != ps.shape[:2]:
                return 10 * np.log10(src.mean_ps), False
            kept = np.where(~zones.excluded_2d[..., None], ps, np.nan)
            return 10 * np.log10(np.nanmean(kept, axis=1)), True

    def _zone_mask_full(self):
        """The edge / ring-down zones on the full RF grid (cached), or None when off."""
        zones = self._zones()
        if zones is None:
            return None
        key = (self._zones_key, self._axial.shape)
        if getattr(self, "_zone_full_key", None) != key:
            self._zone_full, self._zone_full_key = zones.mask(self._axial.shape), key
        return self._zone_full

    def _zone_share(self, roi):
        """Share of the ROI inside the edge / ring-down zones (None when the zones are off)."""
        zmask = self._zone_mask_full()
        if zmask is None:
            return None
        used = self._used_region(roi)
        n = int(used.sum())
        return float((zmask & used).sum() / n) if n else 0.0

    def _zone_line(self, share) -> str:
        """ROI box line: share of the ROI in the probe's edge / ring-down zones (only when there is some)."""
        if share is None or share <= 0:
            return ""
        colour = UNUSABLE if share > ZONE_TOL else TEXT
        pct = "<1%" if share < 0.01 else f"{100 * share:.0f}%"
        return f"<br><span style='color:{colour}'>Probe edge / ring-down: {pct} of the ROI</span>"

    def _update_zone_label(self, zones) -> None:
        if zones is None:
            self._zone_label.setText("Edge and ring-down zones off: the ROIs can reach the image edges.")
            return
        ex = zones.excluded_2d
        nb = ex.shape[1]
        side = ex[zones.ring_down_rows:]
        w = side.argmin(axis=1) if side.size else np.zeros(0, int)   # blocks from each side (symmetric fan)
        d = np.asarray(zones.fp.depths, float)[zones.ring_down_rows:] * CM
        steps = [i for i in range(1, w.size) if w[i] != w[i - 1]]
        fan = (f"{w[0]} of {nb} blocks per side" + "".join(f", {w[i]} from {d[i]:.1f} cm" for i in steps)
               if w.size else "none")
        ring = (f"ring-down to {zones.ring_down_mm * CM:.1f} cm" if zones.ring_down_rows
                else "no ring-down found")
        self._zone_label.setText(f"From the reference: {ring}; edges {fan}.")

    # ------------------------------------------------------------------ fan ROI handles (curvilinear)
    # The fan is RF rows r1..r2 (depth along the beam) x lines l1..l2. Handles on the fan itself: the middle of
    # the top / bottom arcs (depth), of the side edges (beam lines), and the centre (move).
    def _fan_active(self) -> bool:
        return (getattr(self, "_fan_handles", None) is not None and is_curvilinear(self._image)
                and self._roi_extents is not None and not is_shape_spec(self._roi_extents)
                and self._tool() == "box" and self._selector_allowed() and self._intersect is not None
                and not self._redrawing())                 # Redraw ROI: no handles until the new ROI is drawn

    def _fan_rl(self) -> tuple:
        roi = sector_roi_from_box(self._axial, self._lateral, *self._roi_extents)
        (r1, r2), (l1, l2) = roi.rows, roi.lines
        return int(r1), int(r2), int(l1), int(l2)

    def _fan_extents(self, r1, r2, l1, l2) -> tuple:
        """Box extents (lateral x0, x1, depth z0, z1 mm) that sector_roi_from_box turns back into these rows /
        lines: depths on the centre line, lateral positions at the middle row."""
        n_l = self._axial.shape[1]
        mid = int(np.floor(n_l / 2 + 0.5)) - 1
        rm = int(np.floor((r1 + r2) / 2 + 0.5))
        return (float(self._lateral[rm, l1]), float(self._lateral[rm, l2]),
                float(self._axial[r1, mid]), float(self._axial[r2, mid]))

    def _fan_points(self, r1, r2, l1, l2) -> dict:
        lm, rm = (l1 + l2) // 2, (r1 + r2) // 2
        at = lambda r, l: (float(self._lateral[r, l]) * CM, float(self._axial[r, l]) * CM)
        return {"top": at(r1, lm), "bottom": at(r2, lm), "left": at(rm, l1), "right": at(rm, l2),
                "move": at(rm, lm)}

    def _update_fan_handles(self, rl=None) -> None:
        h = getattr(self, "_fan_handles", None)
        if h is None:
            return
        if not self._fan_active():
            h.set_data([], [])
            self._fan_centre.set_data([], [])
            return
        pts = self._fan_points(*(rl or self._fan_rl()))
        side = [pts[k] for k in ("top", "bottom", "left", "right")]
        h.set_data([p[0] for p in side], [p[1] for p in side])
        self._fan_centre.set_data([pts["move"][0]], [pts["move"][1]])

    def _nearest_rl(self, x_cm: float, z_cm: float) -> tuple:
        """Nearest RF-grid (row, line) of a point (cm): on a coarse grid first, then around it (fast while dragging)."""
        x, z = x_cm / CM, z_cm / CM
        sr, sl = 8, 2
        d2 = (self._lateral[::sr, ::sl] - x) ** 2 + (self._axial[::sr, ::sl] - z) ** 2
        r, l = np.unravel_index(int(np.nanargmin(d2)), d2.shape)
        r0, l0 = max(r * sr - 2 * sr, 0), max(l * sl - 2 * sl, 0)
        win = (slice(r0, r * sr + 2 * sr + 1), slice(l0, l * sl + 2 * sl + 1))
        d2 = (self._lateral[win] - x) ** 2 + (self._axial[win] - z) ** 2
        r, l = np.unravel_index(int(np.nanargmin(d2)), d2.shape)
        return int(r0 + r), int(l0 + l)

    def _fan_press(self, event) -> bool:
        """A press on a fan handle or inside the fan starts editing it (True: handled)."""
        if (event.button != 1 or event.dblclick or event.xdata is None or not self._fan_active()
                or event.inaxes is not self._ax_b):
            return False
        rl = self._fan_rl()
        pts = self._fan_points(*rl)
        to_px = self._ax_b.transData.transform
        ex, ey = event.x, event.y
        dpr = self._dpr()
        kind, best = None, FAN_HANDLE_PX * dpr
        for k, p in pts.items():
            px, py = to_px(p)
            d = float(np.hypot(px - ex, py - ey))
            if d <= best:
                kind, best = k, d
        r, l = self._nearest_rl(event.xdata, event.ydata)
        if kind is None and rl[0] <= r <= rl[1] and rl[2] <= l <= rl[3]:
            kind = "move"                              # anywhere inside the fan: move it
        if kind is None:
            return False                               # outside: the selector draws a new fan
        self._fan_drag = {"kind": kind, "rl0": rl, "start": (r, l), "rl": rl}
        self._selector.set_active(False)               # (this press is not a new box)
        # while dragging, the new outline is blitted over the screen as it is now (no full redraw: that takes about a
        # second); the ROI is redrawn and checked on release
        self._fan_drag["bg"] = self._canvas.copy_from_bbox(self._ax_b.bbox)
        return True

    def _fan_blit(self, arts) -> None:
        bg = (self._fan_drag or {}).get("bg")
        if bg is None:
            self._canvas.draw_idle()
            return
        self._canvas.restore_region(bg)
        for a in arts:
            self._ax_b.draw_artist(a)
        self._canvas.blit(self._ax_b.bbox)

    def _fan_drag_to(self, event) -> None:
        d = self._fan_drag
        if event.xdata is None or event.inaxes is not self._ax_b:
            return
        r, l = self._nearest_rl(event.xdata, event.ydata)
        r1, r2, l1, l2 = d["rl0"]
        n_s, n_l = self._axial.shape
        k = d["kind"]
        if k == "top":
            r1 = min(max(r, 0), r2 - 1)
        elif k == "bottom":
            r2 = max(min(r, n_s - 1), r1 + 1)
        elif k == "left":
            l1 = min(max(l, 0), l2)
        elif k == "right":
            l2 = max(min(l, n_l - 1), l1)
        else:                                          # move: keep its rows / lines count
            dr = int(np.clip(r - d["start"][0], -r1, n_s - 1 - r2))
            dl = int(np.clip(l - d["start"][1], -l1, n_l - 1 - l2))
            r1, r2, l1, l2 = r1 + dr, r2 + dr, l1 + dl, l2 + dl
        d["rl"] = (r1, r2, l1, l2)
        from engines.qus.quantus.seg_loading.correlation_length.roi import sector_roi_from_rows_lines
        roi = sector_roi_from_rows_lines(self._axial, self._lateral, (r1, r2), (l1, l2))
        self._fan_ghost.set_data(np.r_[roi.x_mm, roi.x_mm[0]] * CM, np.r_[roi.z_mm, roi.z_mm[0]] * CM)
        pts = self._fan_points(*d["rl"])
        self._fan_ghost_h.set_data([p[0] for p in pts.values()], [p[1] for p in pts.values()])
        self._fan_blit((self._fan_ghost, self._fan_ghost_h))

    def _fan_release(self) -> None:
        d, self._fan_drag = self._fan_drag, None
        if d["rl"] != d["rl0"]:
            self._roi_extents = self._fan_extents(*d["rl"])
            # the fan at its new place right away (a redraw before the check must not show the old one), and the
            # hidden selector's extents without its blit (its background is the screen before the drag: the old fan)
            self._outline.set_data(self._fan_ghost.get_xdata(), self._fan_ghost.get_ydata())
            self._update_fan_handles(d["rl"])
            self._selector.background = None
            self._selector.extents = tuple(v * CM for v in self._roi_extents)
            self._user_roi_edit = True                 # by hand (Automatic ROI: this frame's ROI)
            if self._placing_at_size():
                # fixed size: the fan keeps the size in the boxes at its new place (same beam lines deeper = wider)
                self._fan_ghost.set_data([], [])
                self._fan_ghost_h.set_data([], [])
                self._apply_size()
                QTimer.singleShot(0, self._update_selector)
                return
            if not self._auto:
                self._sync_size_boxes(self._roi_size_cm(
                    sector_roi_from_box(self._axial, self._lateral, *self._roi_extents)))
            self._evaluate_roi()
        else:
            self._canvas.draw_idle()                   # (clears the blitted outline)
        self._fan_ghost.set_data([], [])
        self._fan_ghost_h.set_data([], [])
        QTimer.singleShot(0, self._update_selector)    # after matplotlib has handled this release

    def _fan_motion(self, event) -> None:
        """Dragging a fan: its handles (the fan follows), or drawing a new one (its bounding box is not drawn: the
        fan's outline follows the drag)."""
        if getattr(self, "_fan_drag", None) is not None:
            self._fan_drag_to(event)
            return
        sel, prev = self._selector, getattr(self, "_fan_preview", None)
        if (sel is None or prev is None or event.button != 1 or not sel.active or self._erase_button.isChecked()
                or not is_curvilinear(self._image)):
            return
        x0, x1, z0, z1 = (v / CM for v in sel.extents)
        if abs(x1 - x0) < 1e-6 or abs(z1 - z0) < 1e-6:
            return
        try:
            roi = sector_roi_from_box(self._axial, self._lateral, min(x0, x1), max(x0, x1), min(z0, z1), max(z0, z1))
        except Exception:
            return
        prev.set_data(np.r_[roi.x_mm, roi.x_mm[0]] * CM, np.r_[roi.z_mm, roi.z_mm[0]] * CM)

    # ------------------------------------------------------------------ vessel eraser
    def _erase_index(self, pt) -> tuple:
        """Nearest RF-grid (row, line) of a point (lateral, depth mm), cached."""
        ij = self._erase_idx.get(pt)
        if ij is None:
            d2 = (self._lateral - pt[0]) ** 2 + (self._axial - pt[1]) ** 2
            ij = tuple(int(v) for v in np.unravel_index(int(np.nanargmin(d2)), d2.shape))
            self._erase_idx[pt] = ij
        return ij

    def _erase_vessels(self, mask, frame: int, pts=None):
        """Frame `frame`'s vessel mask without the possible vessels erased on that frame (each connected region within
        ERASE_RADIUS_MM of a clicked point). Cached per mask; safe in a worker (pts: a snapshot of the points)."""
        pts = tuple(self._erased.get(frame, ())) if pts is None else tuple(pts)
        if mask is None or not pts:
            return mask
        hit = self._erase_cache.get(id(mask))
        if hit is not None and hit[0] is mask and hit[1] == pts:
            return hit[2]
        from scipy import ndimage as ndi
        m = np.asarray(mask, bool)
        lab, n = ndi.label(m, structure=np.ones((3, 3), bool))
        drop = set()
        if n:
            n_s, n_l = m.shape
            dz = float(np.nanmedian(np.abs(np.diff(self._axial[:, n_l // 2]))))
            for pt in pts:
                r, c = self._erase_index(pt)
                dx = abs(float(self._lateral[r, min(c + 1, n_l - 1)] - self._lateral[r, max(c - 1, 0)])) / 2
                ry = int(np.ceil(ERASE_RADIUS_MM / max(dz, 1e-9)))
                rx = int(np.ceil(ERASE_RADIUS_MM / max(dx, 1e-9)))
                win = lab[max(0, r - ry):r + ry + 1, max(0, c - rx):c + rx + 1]
                drop.update(int(v) for v in np.unique(win[win > 0]))
        out = (m & ~np.isin(lab, sorted(drop))) if drop else m
        if len(self._erase_cache) > 4 * max(self._n_frames, 1):
            self._erase_cache.clear()
        self._erase_cache[id(mask)] = (mask, pts, out)
        return out

    def _on_erase_mode(self, on: bool) -> None:
        self._erase_button.setText("Erasing: click a vessel" if on else "Erase vessels")
        self._update_selector()
        if on and not self._vessel_outline_button.isChecked():
            self._vessel_outline_button.setChecked(True)          # the outlines are what is clicked
        if self._auto:
            self._set_auto_status("Click a possible vessel (cyan outline) to erase it; click “Erasing” again when "
                                  "done." if on else "Vessel eraser off.", attention=on)

    def _erase_at(self, pt) -> None:
        """Erase the possible vessel(s) at a clicked point (lateral, depth mm), if any is there on this frame."""
        raw = (self._bm_masks or {}).get("vessel")
        if raw is None:
            return
        f = self._frame
        before = int(self._erase_vessels(raw, f).sum())
        pts = tuple(self._erased.get(f, ())) + (tuple(float(v) for v in pt),)
        after = int(self._erase_vessels(raw, f, pts).sum())
        if after == before:
            if self._auto:
                self._set_auto_status("No possible vessel there on this frame: click inside or on a cyan outline.",
                                      attention=True)
            return
        self._erased.setdefault(f, []).append(tuple(float(v) for v in pt))
        self._after_erase()

    def _restore_vessels(self) -> None:
        """Bring back the vessels erased on the frame shown."""
        self._erased.pop(self._frame, None)
        self._after_erase()

    def _update_restore_button(self) -> None:
        n = len(self._erased.get(self._frame, ()))
        self._restore_button.setEnabled(n > 0)
        self._restore_button.setText(f"Restore ({n})" if n else "Restore")

    def _after_erase(self) -> None:
        """Erased vessels changed: redraw, re-check the ROI and frames, mark the automatic ROIs out of date."""
        self._update_restore_button()
        self._update_vessels()
        self._schedule_frame_check()
        if self._auto:
            self._auto_rerun.start()

    # ------------------------------------------------------------------ liver capsule (in vivo)
    def _capsule_settings(self):
        """(gap mm, offset mm) of the ROI upper limit below the liver capsule, or None when off."""
        if not self._capsule_on.isChecked():
            return None
        return (round(self._capsule_gap.value() * 10, 3), round(self._capsule_offset.value(), 3))

    def _capsule(self, f: int):
        """Liver capsule of frame f (detected on its B-mode once, cached). Safe in a worker."""
        c = self._capsules.get(f)
        if c is None:
            from src.qus.seg_loading.guided_roi.liver_capsule import detect_capsule
            rf = np.asarray(self._image.rf_data)
            bm = self._bmode if f == self._frame else bmode_db_as_recorded(self._image, rf[f] if rf.ndim == 3 else rf, f)
            c = detect_capsule(bm, self._axial, self._lateral)
            self._capsules[f] = c
        return c

    def _capsule_mask(self, f: int):
        """RF-grid mask above the ROI upper limit on frame f (the capsule + gap), or None when off."""
        st = self._capsule_settings()
        if st is None:
            return None
        key = (f,) + st
        m = self._capsule_masks.get(key)
        if m is None:
            gap, off = st
            m = self._capsule(f).limit_mask(self._axial, self._lateral, gap, off)
            if len(self._capsule_masks) > 4 * max(self._n_frames, 1):
                self._capsule_masks.clear()
            self._capsule_masks[key] = m
        return m

    def _capsule_measures_per_frame(self, frames) -> Optional[dict]:
        """{frame: (shallowest capsule depth mm, ROI top below the capsule mm)} for each frame, with that frame's
        own capsule and ROI (_capsule_measures); None when the capsule option is off."""
        if self._capsule_settings() is None:
            return None
        rois = self._frame_roi_map()
        out = {}
        for f in frames:
            spec = (rois.get(f) or {}).get("box") if rois else None
            roi = roi_from_spec(self._axial, self._lateral, spec) if spec is not None else self._roi
            m = self._capsule_measures(roi, frame=f)
            out[int(f)] = (m.get("shallowest_mm"), m.get("roi_below_mm"))
        return out

    def _capsule_measures(self, roi, frame: Optional[int] = None) -> dict:
        """Measured on a frame (default the shown one; capsule on, after the detected-line offset): the capsule's
        shallowest depth inside the probe-edge zones' dashed sector (mm), and the ROI top's distance below the capsule
        along the beam lines (mm, the closest beam line in the ROI; negative = the ROI starts above the capsule).
        {} when off."""
        st = self._capsule_settings()
        if st is None:
            return {}
        _gap, off = st
        try:
            c = self._capsule(self._frame if frame is None else frame)
        except Exception:
            return {}
        x, z = c.points_mm(self._axial, self._lateral, off)
        zm = self._zone_mask_full()
        cols = np.arange(self._axial.shape[1])
        inside = np.ones(cols.size, bool) if zm is None else ~zm[c._rows_at(self._axial, self._lateral, off), cols]
        out = {"shallowest_mm": float(np.nanmin(z[inside])) if np.isfinite(z[inside]).any() else None,
               "roi_below_mm": None}
        if roi is not None:
            used = self._used_region(roi)
            lines = np.nonzero(used.any(axis=0))[0]
            if lines.size:
                top = used[:, lines].argmax(axis=0)                    # the ROI's first sample on each of its lines
                d = np.hypot(self._axial[top, lines] - z[lines], self._lateral[top, lines] - x[lines])
                d *= np.sign(self._axial[top, lines] - z[lines])
                out["roi_below_mm"] = float(np.nanmin(d)) if np.isfinite(d).any() else None
        return out

    def _capsule_share(self, roi):
        """Share of the ROI above the capsule limit on the shown frame (None when off)."""
        m = self._capsule_mask(self._frame)
        if m is None or roi is None:
            return None
        used = self._used_region(roi)
        n = int(used.sum())
        return float((m & used).sum() / n) if n else 0.0

    def _capsule_line(self, share) -> str:
        """ROI box line: share of the ROI above the capsule limit (only when there is some)."""
        if share is None or share <= 0:
            return ""
        colour = UNUSABLE if share > ZONE_TOL else TEXT
        pct = "<1%" if share < 0.01 else f"{100 * share:.0f}%"
        return (f"<br><span style='color:{colour}'>Less than {self._capsule_gap.value():g} cm below the liver "
                f"capsule: {pct} of the ROI</span>")

    def _draw_capsule(self, ax) -> None:
        """The detected capsule (solid) and the ROI upper limit (dashed) on the shown frame; legend entries."""
        self._capsule_proxies = []
        st = self._capsule_settings()
        if st is None:
            self._capsule_label.setText("")
            self._capsule_label.hide()                  # off: nothing shown
            return
        self._capsule_label.show()
        gap, off = st
        try:
            c = self._capsule(self._frame)
        except Exception as e:
            self._capsule_label.setText(f"Liver capsule not detected: {e}")
            return
        x, z = c.points_mm(self._axial, self._lateral, off)
        xl, zl = c.points_mm(self._axial, self._lateral, off, gap)
        zm = self._zone_mask_full()                    # only inside the probe-edge zones' dashed sector
        if zm is not None:
            cols = np.arange(zm.shape[1])
            for xs, zs, extra in ((x, z, 0.0), (xl, zl, gap)):
                out = zm[c._rows_at(self._axial, self._lateral, off + extra), cols]
                xs[out] = np.nan
                zs[out] = np.nan
        stroke = [patheffects.withStroke(linewidth=3.2, foreground="black")]
        ax.plot(x * CM, z * CM, color=CAPSULE, linewidth=1.6, path_effects=stroke, zorder=4)
        ax.plot(xl * CM, zl * CM, color=CAPSULE, linewidth=1.4, linestyle=(0, (4, 3)), path_effects=stroke, zorder=4)
        self._capsule_proxies = [
            ax.plot([], [], color=CAPSULE, linewidth=1.6, label="Liver capsule (detected)")[0],
            ax.plot([], [], color=CAPSULE, linewidth=1.4, linestyle=(0, (4, 3)),
                    label=f"{gap / 10:g} cm below the capsule: ROI upper limit")[0]]
        dz = np.asarray(z, float) * CM
        self._capsule_label.setText((f"Capsule on this frame: {np.nanmin(dz):.1f} cm deep"   # shallowest point
                                     if np.isfinite(dz).any() else "Capsule: not inside the dashed sector")
                                    + (f" (moved {off:+g} mm)" if off else "") + ".")

    def _on_capsule_settings(self) -> None:
        """Capsule limit changed: redraw, re-check the frames, and mark the automatic ROIs out of date."""
        if getattr(self, "_intersect_raw", None) is None:
            return
        self._apply_power_level()
        self._schedule_frame_check()
        if self._auto:
            self._auto_rerun.start()

    def _on_zone_settings(self) -> None:
        """Edge / ring-down settings changed: redraw (the usable area changes) and mark the ROIs out of date."""
        if getattr(self, "_intersect_raw", None) is None:
            return
        self._apply_power_level()
        self._update_ref_check()                       # the weak-capture threshold is the edge threshold
        if self._auto:
            self._auto_rerun.start()

    # ------------------------------------------------------------------ drawn ROIs (points / freehand; Guided ROI)
    def _auto_shape(self) -> str:
        buttons = getattr(self, "_shape_buttons", None)
        return next((k for k, b in buttons.items() if b.isChecked()), "box") if buttons else "box"

    def _on_auto_shape(self) -> None:
        region = self._auto_shape() == "region"
        self._same_region.setVisible(region and self._n_frames > 1)
        self._fixed_size.setEnabled(not region)
        self._set_size_enabled(not region and self._fixed_size.isChecked())
        # a Free shape ROI already fills the passing region: moving it by hand can only make it worse
        if region:
            self._manual_adjust.setChecked(False)
        self._manual_adjust.setEnabled(not region)
        self._manual_adjust.setToolTip(
            "Not with Free shape: the ROI already fills the region that passes." if region else
            "Drag on the B-mode to move / resize the ROI of the frame shown (that frame is checked again). "
            "Off: the ROIs are only placed by the search.")

    def _set_size_enabled(self, on: bool) -> None:
        """The ROI size boxes (and, Automatic ROI, their label): greyed out when they do not apply."""
        for w in (self._size_depth, self._size_width, getattr(self, "_size_label", None)):
            if w is not None:
                w.setEnabled(on)

    def _draw_region_windows(self) -> None:
        """(Automatic ROI region: only the ROI itself, yellow, is shown; the windows' stair-step edge is not drawn.)"""
        for art in getattr(self, "_region_artists", []):
            try:
                art.remove()
            except Exception:
                pass
        self._region_artists = []

    def _tool(self) -> str:
        """Guided ROI drawing tool: "box" (fan / rectangle, the selector), "points" or "freehand"."""
        buttons = getattr(self, "_tool_buttons", None)
        if self._auto or not buttons:
            return "box"
        return next((k for k, b in buttons.items() if b.isChecked()), "box")

    def _on_tool(self, key: str) -> None:
        had_draft = bool(self._draft)
        self._draft, self._dragging, self._move = [], False, None
        self._points_row.setVisible(key == "points")
        for sb in (self._size_depth, self._size_width):          # the size boxes resize a fan / rectangle
            sb.setEnabled(key == "box")
        self._place_at_size.setEnabled(key == "box")
        self._sync_tool_selector()
        self._draw_draft()
        if had_draft and self._roi_extents is not None and self._intersect is not None:
            self._evaluate_roi()                       # the unfinished ROI is dropped: the current one comes back
        self._set_bmode_title()
        self._canvas.draw_idle()

    def _sync_tool_selector(self) -> None:
        """The box selector: active with the box tool; shown only while the ROI is a box."""
        if self._selector is None:
            return
        if self._auto:                                 # Automatic ROI: no handles on a region (it is not a box)
            if is_shape_spec(self._roi_extents):
                self._selector.set_active(False)
                self._selector.set_visible(False)
            return
        self._selector.set_active(self._tool() == "box" and self._selector_allowed())
        self._selector.set_visible(self._tool() == "box" and not is_shape_spec(self._roi_extents)
                                   and self._roi_extents is not None)

    def _draw_draft(self) -> None:
        line = getattr(self, "_draft_line", None)
        if line is None:
            return
        if self._draft:
            p = np.asarray(self._draft) * CM
            curve = _open_spline(p) if self._tool() == "points" else p
            line.set_data(curve[:, 0], curve[:, 1])
            self._draft_pts.set_data(*(p.T if self._tool() == "points" else ([], [])))
        else:
            line.set_data([], [])
            self._draft_pts.set_data([], [])

    def _event_mm(self, event):
        ax = getattr(self, "_ax_b", None)
        if ax is None or event.inaxes is not ax or event.xdata is None:
            return None
        return float(event.xdata / CM), float(event.ydata / CM)

    def _redrawing(self) -> bool:
        b = getattr(self, "_redraw_button", None)
        return b is not None and b.isChecked()

    def _on_redraw(self, on: bool) -> None:
        """Redraw ROI on: the current ROI's outline goes and the next press starts a new ROI anywhere (also inside
        the current one; the fan selector stops dragging the old box); off (done or cancelled): back to normal."""
        sel = getattr(self, "_selector", None)
        if sel is not None:
            sel.drag_from_anywhere = not on                # a press inside the old fan starts a new one
        if on:
            self._draft = []
            self._draw_draft()
            self._hide_roi_outline()
            if sel is not None and self._tool() == "box":
                sel.set_visible(False)
        elif self._roi_extents is not None and self._intersect is not None:
            self._evaluate_roi()                       # (cancelled: the current ROI back; done: the new one)
        self._set_bmode_title()
        self._canvas.draw_idle()

    def _end_redraw(self) -> None:
        b = getattr(self, "_redraw_button", None)
        if b is not None and b.isChecked():
            b.setChecked(False)

    def _shape_movable(self) -> bool:
        """A drawn ROI (points / freehand / Free shape) can be dragged: Guided ROI always (whatever the tool),
        Automatic ROI when adjusting by hand is allowed."""
        if not is_shape_spec(self._roi_extents) or self._loading or self._intersect is None:
            return False
        return not self._auto or self._manual_adjust.isChecked()

    def _press_inside_roi(self, p) -> bool:
        if self._roi_extents is None:
            return False
        hm = getattr(self, "_handle_mm", None)         # on the move handle (a few pixels around it)
        ax = getattr(self, "_ax_b", None)
        if hm is not None and ax is not None:
            tol = 0.012 * abs(ax.get_xlim()[1] - ax.get_xlim()[0]) / CM
            if np.hypot(p[0] - hm[0], p[1] - hm[1]) <= tol:
                return True
        roi = roi_from_spec(self._axial, self._lateral, self._roi_extents)
        return bool(MplPath(np.column_stack([roi.x_mm, roi.z_mm])).contains_point(p))

    def _start_move(self, p) -> None:
        """This press may move the drawn ROI (decided on motion); the box selector must not start a new box."""
        self._move, self._moved = (p, self._roi_extents), False
        if self._selector is not None:
            self._selector.set_active(False)

    def _after_move(self) -> None:
        """After a move's release (all release handlers done): the box selector back as the tool / mode allows."""
        if self._auto:
            self._update_selector()
        self._sync_tool_selector()

    def _shape_handle_mm(self, roi):
        """Where a drawn ROI's move handle goes (mm): its centre, or the inside point nearest it when the shape
        curves around its centre (a concave freehand outline)."""
        m = getattr(roi, "rf_mask", None)
        if m is None or not m.any():
            return float(np.mean(roi.x_mm)), float(np.mean(roi.z_mm))
        xs, zs = self._lateral[m], self._axial[m]
        cx, cz = float(xs.mean()), float(zs.mean())
        i = int(np.argmin((xs - cx) ** 2 + (zs - cz) ** 2))
        return float(xs[i]), float(zs[i])

    def _update_shape_handle(self, roi=None) -> None:
        """The small square on a drawn ROI (points / freehand / Free shape) that can be dragged to move it, like the
        fan selector's centre handle; hidden for a fan (the selector has its own) or when it cannot be moved."""
        h = getattr(self, "_shape_handle", None)
        if h is None:
            return
        if roi is None or not self._shape_movable():
            h.set_data([], [])
            self._handle_mm = None
            return
        self._handle_mm = self._shape_handle_mm(roi)
        h.set_data([self._handle_mm[0] * CM], [self._handle_mm[1] * CM])

    def _hide_roi_outline(self) -> None:
        """A new ROI is being drawn: the old one's outline (and its windows) disappear meanwhile."""
        if getattr(self, "_shape_handle", None) is not None:
            self._shape_handle.set_data([], [])
        if getattr(self, "_fan_handles", None) is not None:   # the old fan's handles (top / bottom / sides, centre)
            self._fan_handles.set_data([], [])
            self._fan_centre.set_data([], [])
        if getattr(self, "_outline", None) is not None:
            self._outline.set_data([], [])
        self._canvas.draw_idle()

    def _shape_press(self, event) -> None:
        tool = self._tool()
        p = self._event_mm(event)
        if p is None or event.button != 1 or self._intersect is None or self._loading:
            return
        if not self._draft and not event.dblclick and not self._redrawing() and self._shape_movable() \
                and self._press_inside_roi(p):
            self._start_move(p)                        # any tool: drag a drawn ROI to move it (not when redrawing)
            return
        if tool == "box":
            # a new fan / rectangle replacing a drawn shape: hide the shape (the selector shows the new box). A fan's
            # own outline is left alone: its selector handles lie outside the fan, and a redraw on the press broke the
            # selector's blitting (dragging / resizing a fan looked wrong)
            if is_shape_spec(self._roi_extents):
                self._hide_roi_outline()
            return
        self._shape_draw_press(p, event.dblclick)

    def _shape_draw_press(self, p, dblclick: bool = False) -> None:
        if not self._draft and not dblclick:           # starting a new ROI: the old one's outline goes
            self._hide_roi_outline()
        if self._tool() == "points":
            if dblclick:
                self._close_points()
                return
            if len(self._draft) >= 3:
                x0, x1 = self._ax_b.get_xlim()
                if np.hypot(p[0] - self._draft[0][0], p[1] - self._draft[0][1]) < 0.02 * abs(x1 - x0) / CM:
                    self._close_points()
                    return
            self._draft.append(p)
        else:
            self._dragging, self._draft = True, [p]
        self._draw_draft()
        self._canvas.draw_idle()

    def _shape_motion(self, event) -> None:
        p = self._event_mm(event)
        if p is None:
            return
        if self._move is not None:
            (x0, z0), spec = self._move
            if not self._moved and np.hypot(p[0] - x0, p[1] - z0) < 0.3:
                return
            self._moved = True
            xs, zs = np.asarray(spec[1]) + p[0] - x0, np.asarray(spec[2]) + p[1] - z0
            self._outline.set_data(np.r_[xs, xs[0]] * CM, np.r_[zs, zs[0]] * CM)
            hm = getattr(self, "_handle_mm_start", None) or getattr(self, "_handle_mm", None)
            if hm is not None and getattr(self, "_shape_handle", None) is not None:   # the handle moves along
                self._handle_mm_start = hm
                self._shape_handle.set_data([(hm[0] + p[0] - x0) * CM], [(hm[1] + p[1] - z0) * CM])
            self._canvas.draw_idle()
        elif self._dragging:
            self._draft.append(p)
            self._draw_draft()
            self._canvas.draw_idle()

    def _shape_release(self, event) -> None:
        if self._move is not None:
            (x0, z0), spec = self._move
            self._move = None
            self._handle_mm_start = None
            p = self._event_mm(event)
            if self._moved and p is not None:
                xs, zs = np.asarray(spec[1]) + p[0] - x0, np.asarray(spec[2]) + p[1] - z0
                self._set_shape(np.column_stack([xs, zs]))   # this frame / all / from here on, as the scope says
            elif self._moved:
                self._evaluate_roi()
            elif self._tool() == "points" and not self._auto:   # a click inside: a point of a new ROI
                self._shape_draw_press((x0, z0))
            QTimer.singleShot(0, self._after_move)
            return
        if not self._dragging:
            return
        self._dragging = False
        pts = np.asarray(self._draft)
        self._draft = []
        self._draw_draft()
        if len(pts) >= 3:
            self._set_shape(_densify(pts))
        elif self._roi_extents is not None:            # too short to be an ROI: the old one comes back
            self._evaluate_roi()
        else:
            self._canvas.draw_idle()

    def _close_points(self) -> None:
        pts = np.asarray(self._draft)
        if len(pts) >= 2 and np.allclose(pts[-1], pts[-2]):      # double-click: one point twice
            pts = pts[:-1]
        if len(pts) < 3:
            self._error.setText("Click at least 3 points around the region.")
            self._error.show()
            return
        self._error.hide()
        self._draft = []
        self._draw_draft()
        self._set_shape(_densify(_closed_spline(pts)))

    def _undo_point(self) -> None:
        if self._draft:
            self._draft.pop()
            self._draw_draft()
            if not self._draft and self._roi_extents is not None:   # every point undone: the current ROI back
                self._evaluate_roi()
            self._canvas.draw_idle()

    def _set_shape(self, outline: np.ndarray) -> None:
        """A drawn / moved shape becomes the ROI (all frames / this frame / from this frame on, as a box)."""
        o = np.round(np.asarray(outline, float), 3)
        self._roi_extents = ("shape", tuple(float(v) for v in o[:, 0]), tuple(float(v) for v in o[:, 1]))
        self._user_roi_edit = True
        self._sync_size_boxes(self._roi_size_cm(roi_from_spec(self._axial, self._lateral, self._roi_extents)))
        self._evaluate_roi()
        self._end_redraw()                             # a new ROI drawn: Redraw ROI done
        self._set_bmode_title()                        # "Drag the ROI to Move It, or Draw a New One"

    def _apply_power_level(self) -> None:
        raw = getattr(self, "_intersect_raw", None)
        if raw is None:
            return
        self._intersect = self._leveled(raw)
        self._show_first_pass_summary()
        try:
            self._draw()
        except Exception as e:
            self.show_error(f"Could not draw the power check: {e}")

    def _show_first_pass_summary(self) -> None:
        """The first-pass numbers repeat the window box and the plots, so the box only shows progress."""
        self._fp_box.setText("")
        self._fp_box.hide()

    def _default_save_path(self) -> Path:
        return default_roi_folder(self._image)

    @property
    def step_box(self) -> QWidget:
        """The power check depth step, for the Adjust dialog's Measurement section."""
        return self._step

    def set_window_summary(self, short_html: str, full_html: str = None) -> None:
        """The window box: one short line, the full description on hover."""
        self._window_box.setText(short_html)
        self._window_box.setToolTip(full_html or "")

    def show_window_error(self, message: str) -> None:
        self._windows_section.set_open(True)           # the message and the Adjust button are in there
        self._window_box.setText(f"<span style='color:{UNUSABLE}'>Window sizes not available: {message}</span>"
                                 "<br>Use 'Adjust window sizes...' to change the settings.")
        self._fp_box.setText("")
        self._fp_box.hide()
        self._finish_loading()

    # ------------------------------------------------------------------ first pass
    def set_windows(self, ax_mm: float, lat_mm: float) -> None:
        """Called when the page is shown with the correlation-length window; reruns the first pass
        if the window changed."""
        if self._windows == (ax_mm, lat_mm) and self._intersect is not None:
            return
        self._windows = (ax_mm, lat_mm)
        self._step.blockSignals(True)   # one run below, not one per change
        self._step.setValue(round(0.25 * ax_mm, 2))   # 75% axial overlap
        self._step.blockSignals(False)
        self._run_first_pass()

    def _settings(self) -> tuple:
        return (self._windows, round(self._step.value(), 4), self._frame)

    def _run_first_pass(self) -> None:
        if self._windows is None:
            return
        if self._worker is not None and self._worker.isRunning():
            return  # _on_first_pass reruns if the settings changed meanwhile
        ax_mm, lat_mm = self._windows
        fs = getattr(self._image, "sampling_frequency", None)
        kw = dict(window_length_mm=ax_mm, block_width_mm=lat_mm, ax_step_mm=self._step.value(),
                  sampling_frequency_mhz=float(fs) / 1e6 if fs else None)
        self._job = self._settings()

        frame, ref_key = self._frame, (self._windows, round(self._step.value(), 4))
        ref_cache = self._ref_fp
        cached = self._frame_fp.get(frame) if getattr(self, "_frame_fp_key", None) == ref_key else None
        stack_cache = getattr(self._image, "spectra_cache", None)   # image stack: computed before the ROIs
        if cached is None and stack_cache is not None:
            cached = stack_cache.frames_for(ref_key).get(self._numbers[frame] - 1)

        def work():
            ref = ref_cache.get(ref_key)
            if ref is None and stack_cache is not None:
                ref = stack_cache.ref_fp.get(ref_key)
                if ref is not None:
                    ref_cache.clear()
                    ref_cache[ref_key] = ref
            if ref is None:
                ref = calc_first_pass_from_image(self._image, "phantom", **kw)
                ref_cache.clear()
                ref_cache[ref_key] = ref
            # the shown frame of the scan (a still has one); same lateral blocks as the reference even if
            # the sample's imaging depth differs
            smp = cached if cached is not None else calc_first_pass_from_image(
                self._image, "scan", frames=[frame], block_lines=ref.block_lines, **kw)
            return intersect_first_pass(smp, ref)

        self._intersect, self._roi = None, None
        self._error.hide()
        self._accept_button.setEnabled(False)
        if cached is None:   # flipping to a precomputed frame takes a moment: no "running" message (flicker)
            # the loading page says what is running; no extra box in the left panel (it flashed up above the
            # ROI size boxes and pushed them down)
            self._set_loading("Reference and sample spectra...")
            self._roi_box.setText("")
        self._worker = Worker(work, self)
        self._worker.done.connect(self._on_first_pass)
        self._worker.failed.connect(self._on_first_pass_failed)
        self._worker.start()

    def _on_first_pass(self, intersect) -> None:
        if self._job != self._settings():   # window / step changed while this one ran: run again
            self._run_first_pass()
            return
        self._intersect_raw = intersect            # as computed (default level)
        self._intersect = self._leveled(intersect)  # with the slider's usable level
        self._show_first_pass_summary()
        self._roi_box.setText("No ROI drawn yet.")
        try:
            self._draw()
        except Exception as e:  # never let a plotting problem take down the app (exceptions in slots abort)
            self.show_error(f"Could not draw the power check: {e}")
        try:
            self._update_ref_check()                   # reference captures with a weak side (poor contact?)
        except Exception as e:
            search_log().log(TIMING, "reference capture check failed: %s", e)
        if self._frame == self._first_frame_shown:   # the window adapts to the usable depths of the first frame
            self.first_pass_done.emit(intersect)    # only: flipping frames must not change the window
        self._start_precompute()
        if self._n_frames <= 1:
            self._finish_loading()
        self._maybe_auto_search()

    def _on_first_pass_failed(self, error) -> None:
        if self._job != self._settings():
            self._run_first_pass()
            return
        self._fp_box.setText("")
        self._fp_box.hide()
        msg = str(error)
        if isinstance(error, NyquistError):
            msg = "<b>Not usable for spectral analysis</b><br>" + msg
        self._error.setText(msg)
        self._error.show()
        self._finish_loading()
        self._fig.clear()
        self._canvas.draw_idle()

    # ------------------------------------------------------------------ figure
    def _draw(self) -> None:
        inter = self._intersect
        s = inter.sample
        fig = self._fig
        fig.clear()
        # the B-mode (the plot the ROI is drawn on) takes most of the width; the ROI spectra on the right
        # the B-mode always has a color bar (gray dB, or the map's), so it does not move when a map is turned on
        # (the display controls sit above the plots, the B-mode's key below it)
        gs = fig.add_gridspec(1, 2, width_ratios=[3.6, 1.0], wspace=0.3, left=0.04, right=0.93,
                              top=self._top_frac(), bottom=self._bottom_frac())
        self._gs = gs
        self._ax_b = fig.add_subplot(gs[0])
        self._ax_b.set_anchor("N")                     # equal aspect: spare height goes below (the key), not above
        self._ax_r = None                            # (the entire-image spectra plot was removed: the maps show it)
        self._ax_z = fig.add_subplot(gs[1])          # spectra, ROI average (zoomed to the ROI depths)
        ax = self._ax_b
        d = self._display_step()        # draw about screen resolution (the checks use every sample)
        vmin, vmax = self._bmode_clim()                # brightness / contrast sliders above the plots
        rast = self._raster()                          # images, not meshes: a redraw is several times faster
        ext = tuple(v * CM for v in rast.extent)
        img_kw = dict(extent=ext, origin="upper", interpolation="nearest", aspect="auto")
        self._bmode_vals = rast.image(self._display_bmode()[::d])
        self._bmode_artist = ax.imshow(self._bmode_rgba(), **img_kw)
        # the gray colour bar's scale (the image itself is RGBA, brightness / contrast applied: _bmode_rgba)
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        self._bmode_mesh = ScalarMappable(Normalize(vmin, vmax), cmap="gray")
        self._draw_overlay(ax)                        # under every other guide (drawn next, same zorder)
        # the power check's coverage, as the search uses it (auto_roi.checked_masks): outside = dimmed (not
        # checked), red = checked but not usable, one outline at the edge of what was checked
        zones = self._zones()                          # the reference's edge / ring-down zones (None: off)
        self._update_zone_label(zones)
        zone = zones.mask(self._axial.shape, d) if zones is not None else None
        checked, usable = checked_masks(s, inter.usable_both_2d, self._axial.shape, d, zone)
        lat_d, ax_d = self._lateral[::d] * CM, self._axial[::d] * CM
        ax.imshow(self._mask_rgba(rast.image(~checked), "black", NOT_CHECKED_ALPHA), **img_kw)
        self._zone_proxy = None
        if zone is not None and (zone & checked).any():  # outlined only (dashed white): the image stays visible
            z = (zone & checked).astype(float)           # drawn before the pink outline, which covers the shared edge
            ax.contour(np.pad(lat_d, 1, mode="edge"), np.pad(ax_d, 1, mode="edge"), np.pad(z, 1), [0.5],
                       colors=["white"], linewidths=1.4, linestyles=[(0, (4, 3))])
            self._zone_proxy, = ax.plot([], [], color="white", linewidth=1.4, linestyle=(0, (4, 3)),
                                        label=f"Probe edge / ring-down: reference differs > {zones.edge_db:g} dB "
                                             "(kept out of ROIs)")
        self._draw_capsule(ax)                         # liver capsule and the ROI upper limit below it
        # red: checked and failing the power check, whether or not the edge / ring-down zones are on (a zone is
        # outlined, dashed, on top; ROIs are kept out of it either way)
        power_ok = usable if zone is None else checked_masks(s, inter.usable_both_2d, self._axial.shape, d)[1]
        not_red = ~checked | power_ok
        self._usable_artists = [ax.imshow(self._mask_rgba(rast.image(~not_red), UNUSABLE, 0.25), **img_kw)]
        for art in self._usable_artists:
            art.set_visible(self._show_usable.isChecked())
        if checked.any():                              # padded: closes where the area reaches the data's edge
            ax.contour(np.pad(lat_d, 1, mode="edge"), np.pad(ax_d, 1, mode="edge"),
                       np.pad(checked.astype(float), 1), [0.5], colors=[USABLE], linewidths=2)
        self._eval_proxy, = ax.plot([], [], color=USABLE, linewidth=2,
                                    label="Power check area (outside: not checked)")
        self._draft_line, = ax.plot([], [], color="#3fe0ff", linewidth=2.0, zorder=6)
        self._draft_pts, = ax.plot([], [], "o", color="#3fe0ff", markersize=5, markeredgecolor="black", zorder=6)
        self._outline, = ax.plot([], [], color=NOTE_YELLOW, linewidth=2.5,
                                 path_effects=[patheffects.withStroke(linewidth=4.5, foreground="black")])
        # a drawn ROI's move handle (as the fan selector's centre square): drag it, or anywhere inside, to move
        self._shape_handle, = ax.plot([], [], linestyle="none", marker="s", markersize=7, markerfacecolor="white",
                                      markeredgecolor="black", markeredgewidth=1.0, zorder=8)
        self._handle_mm = None
        # legend sample: always yellow (the outline itself turns red)
        self._outline_proxy, = ax.plot([], [], color=NOTE_YELLOW, linewidth=2.5,
                                       label="ROI: yellow; red if it fails a check")
        self._unusable_proxy = ax.fill([], [], color=UNUSABLE, alpha=0.25, label=self._usable_label())[0]
        self._vessel_proxy = None
        self._capture_zone_artists, self._capture_zone_proxy = [], None   # (the figure was cleared)
        ax.set_aspect("equal", adjustable="box")       # the image fills its box (no empty margins)
        style_axes(ax, None, "Lateral (cm)", "Depth (cm)")
        ax.set_facecolor(IMAGE_BG)
        self._set_bmode_title()
        self._vessel_artists = []
        self._bright_artists, self._bright_proxy, self._anchor_artist = [], None, None
        self._draw_bright()
        if self._showing_reference():                  # the shown capture's own edge zone, next to the combined one
            self._draw_capture_zone()
        self._draw_anchor()
        self._draw_vessels()

        axz = self._ax_z
        d = s.depths * CM
        # ROI-average power vs frequency vs depth: absolute dB, 60 dB below the top of the entire image's
        # laterally averaged spectra (kept while flipping frames)
        src = inter.reference if self._spectrum_src.currentText() == "Reference" else s
        p_db, zoned = self._lateral_mean_db(src)
        self._image_title = IMAGE_TITLE_ZONES if zoned else IMAGE_TITLE
        top = float(np.nanmax(p_db[np.isfinite(p_db)])) if np.isfinite(p_db).any() else 0.0
        top = self._fixed_top(("image", self._spectrum_src.currentText()), top)
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        mesh = ScalarMappable(Normalize(top - 60, top), cmap=SPEC_CMAP)
        self._spec_mesh, self._spec_src, self._roi_mesh, self._spec_top = mesh, src, None, top
        cbar = fig.colorbar(mesh, cax=axz.inset_axes([1.06, 0.0, 0.07, 1.0]))
        cbar.set_label(f"{self._spectrum_src.currentText()} power (dB)", color=TEXT, fontsize=8)
        cbar.ax.tick_params(colors=TEXT, labelsize=8)
        lo = np.where(inter.usable_both, inter.f_low_both, np.nan)
        hi = np.where(inter.usable_both, inter.f_high_both, np.nan)
        # dotted grey: the B-mode's dashed white line is the probe edge / ring-down zone, a different thing
        axz.plot(lo, d, color=ALL_LINES_BAND, linestyle=":", linewidth=1.8, label="Shared band, all lines")
        axz.plot(hi, d, color=ALL_LINES_BAND, linestyle=":", linewidth=1.8)
        self._roi_depth_lines = []
        self._row_lo, = axz.plot([], [], color=USABLE, linewidth=2.5, label="Shared band, each ROI row")
        self._row_hi, = axz.plot([], [], color=USABLE, linewidth=2.5)
        self._band_box, = axz.plot([], [], color="white", linewidth=2.5, label="ROI band (all ROI rows)")
        self._bad_rows, = axz.plot([], [], "x", color=UNUSABLE, markersize=8, mew=1.5,
                                   label="Unusable ROI row")
        # before an ROI is drawn: the entire image's laterally averaged spectra (same color scale)
        self._image_mesh = axz.pcolormesh(src.freq_axis, d, p_db, cmap=SPEC_CMAP, vmin=top - 60, vmax=top,
                                          shading="nearest", rasterized=True, zorder=0)
        fmax = np.nanmax(np.r_[s.f_high, inter.reference.f_high, 0])
        xmax = min(1.25 * fmax, s.freq_axis[-1]) if fmax > 0 else s.freq_axis[-1]
        axz.set_xlim(0, xmax)
        style_axes(axz, self._image_title, "Frequency (MHz)", "Depth (cm)")
        axz.grid(False)
        axz.tick_params(labelleft=True)
        style_legend(axz.legend(loc="upper center", bbox_to_anchor=(0.5, 0), bbox_transform=self._below(axz),
                                ncol=1, fontsize=8))
        ax.set_ylim(*self._image_depth_lim())
        ax.set_xlim(float(np.nanmin(self._lateral)) * CM, float(np.nanmax(self._lateral)) * CM)
        self._zoom.apply(ax)                         # keep the user's zoom across redraws
        axz.set_ylim(self._image_depth_lim())

        curved = is_curvilinear(self._image)
        self._selector = _Selector(
            ax, self._on_box, useblit=True, button=[1], minspanx=0.05, minspany=0.05, spancoords="data",
            # a rectangle: drag inside the box to move it, its handles resize it; a fan: only draws a new one (its
            # bounding box is not the fan: the fan has its own handles, _fan_press)
            interactive=not curved, drag_from_anywhere=not curved,
            props=dict(edgecolor="white", facecolor="none", linewidth=1, linestyle="--"))
        self._fan_handles, = ax.plot([], [], linestyle="none", marker="o", markersize=5, markerfacecolor="white",
                                     markeredgecolor="black", markeredgewidth=0.8, zorder=8)
        self._fan_centre, = ax.plot([], [], linestyle="none", marker="s", markersize=5, markerfacecolor="white",
                                    markeredgecolor="black", markeredgewidth=0.8, zorder=8)
        # while a handle is dragged: the fan's new outline and handles (animated: blitted over the screen as it is)
        self._fan_ghost, = ax.plot([], [], color=NOTE_YELLOW, linewidth=2.0, linestyle="--", animated=True, zorder=9,
                                   path_effects=[patheffects.withStroke(linewidth=3.5, foreground="black")])
        self._fan_ghost_h, = ax.plot([], [], linestyle="none", marker="o", markersize=5, markerfacecolor="white",
                                     markeredgecolor="black", markeredgewidth=0.8, animated=True, zorder=9)
        self._fan_drag = None
        # a fan: its bounding box (square, behind the fan) is not drawn; the fan's outline follows the drag instead
        # (animated: the selector's blit draws it). The handles stay.
        self._fan_preview, = ax.plot([], [], color=NOTE_YELLOW, linewidth=1.8, linestyle="--", animated=True,
                                     zorder=7)
        if curved:
            self._selector.set_props(alpha=0.0)       # (not interactive: no handles of its own)
        self._selector.set_active(self._selector_allowed())   # Automatic ROI: the click places the point;
        if self._auto:                                         # dragging only if allowed
            self._selector.set_visible(self._selector_allowed())
        self._update_header()
        if self._roi_extents is not None:            # redraw (e.g. spectrum switched): keep the ROI
            if not is_shape_spec(self._roi_extents):
                self._selector.extents = tuple(v * CM for v in self._roi_extents)
            self._on_box(None, None)
        self._sync_tool_selector()
        self._draw_draft()
        self._match_heights()
        self._canvas.draw_idle()

    def _overlay_values(self, kind: str):
        """(values on the block grid, low, high, colour-bar label) of an overlay, on the frame shown. The colour
        limits are the minimum and maximum over every frame of the cine (the frames computed so far; a still: its
        one frame), so the colours compare between frames. Power: spectral peak above the noise floor (dB) of the
        spectrum shown. Bandwidth: band shared by sample and reference (MHz) in usable blocks."""
        inter = self._intersect
        name = self._spectrum_src.currentText()
        if kind == "power":
            src = inter.reference if name == "Reference" else inter.sample
            v = np.asarray(src.snr_2d, dtype=float)
            label = f"{name}: peak above noise floor (dB)"
        else:
            v = np.where(inter.usable_both_2d, inter.f_high_both_2d - inter.f_low_both_2d, np.nan)
            label = "Shared bandwidth (MHz)"
        low, top = self._overlay_limits(kind, name, v)
        return v, low, top, label

    def _overlay_limits(self, kind: str, name: str, current: np.ndarray) -> tuple:
        """(min, max) of an overlay over all frames with a cached first pass (cached per settings)."""
        ref_key = (self._windows, round(self._step.value(), 4))
        ref = self._ref_fp.get(ref_key)
        frames = dict(self._frame_fp) if self._frame_fp_key == ref_key else {}
        level = self._power_total_db()
        key = (kind, name, ref_key, level if kind == "bw" else None, tuple(sorted(frames)))
        cache = getattr(self, "_overlay_lim_cache", {})
        if key not in cache:
            values = [current[np.isfinite(current)]]
            if kind == "power" and name == "Reference":
                pass                                    # the reference does not change with the frame
            elif ref is not None:
                m = level - ref.above_noise_db
                ref_l = with_usable_level(ref, m) if kind == "bw" else None
                for fp in frames.values():
                    if kind == "power":
                        a = np.asarray(fp.snr_2d, dtype=float)
                    else:
                        it = intersect_first_pass(with_usable_level(fp, m), ref_l)
                        a = np.where(it.usable_both_2d, it.f_high_both_2d - it.f_low_both_2d, np.nan)
                    values.append(a[np.isfinite(a)])
            allv = np.concatenate(values) if values else np.array([])
            if allv.size:
                step = 1.0 if kind == "power" else 0.1            # rounded out to 1 dB / 0.1 MHz
                lo = float(np.floor(allv.min() / step) * step)
                hi = float(np.ceil(allv.max() / step) * step)
            else:
                lo, hi = 0.0, 1.0
            # this kind: current settings only
            cache = {k: v for k, v in cache.items() if k[0] != kind or k[:3] == key[:3]}
            cache[key] = (lo, max(hi, lo + (1.0 if kind == "power" else 0.1)))
            self._overlay_lim_cache = cache
        return cache[key]

    def _draw_overlay(self, ax) -> None:
        """Colour overlay of the first-pass blocks on the B-mode (guide for drawing the ROI): signal power or
        shared bandwidth (one at a time) in MAP_CMAP, with a colour bar right of the image."""
        power, bw = self._ov_power.isChecked(), self._ov_bw.isChecked()
        if not (power or bw):                        # B-mode only: its own gray scale in the same place
            cbar = self._fig.colorbar(self._bmode_mesh, cax=ax.inset_axes([1.02, 0.0, 0.02, 1.0]))
            cbar.set_label("B-mode (dB)", color=TEXT, fontsize=8)
            cbar.ax.tick_params(colors=TEXT, labelsize=8)
            return
        inter = self._intersect
        x, z = inter.sample.block_x * CM, inter.sample.block_z * CM
        v, low, top, label = self._overlay_values("power" if power else "bw")
        mesh = ax.pcolormesh(x, z, np.ma.masked_invalid(v), cmap=MAP_CMAP, vmin=low, vmax=top, shading="nearest",
                             edgecolors="none", linewidth=0, antialiased=False, rasterized=True, alpha=OVERLAY_ALPHA)
        cax = ax.inset_axes([1.02, 0.0, 0.02, 1.0])
        cbar = self._fig.colorbar(mesh, cax=cax)
        cbar.solids.set_alpha(OVERLAY_ALPHA)
        cbar.set_label(label, color=TEXT, fontsize=8)
        cbar.ax.tick_params(colors=TEXT, labelsize=8)

    # ------------------------------------------------------------------ vessels (dark regions of the B-mode)
    def _vessel_mask(self):
        """Possible vessels: dark regions (DarkVesselMap: darkest thin-line mean below the threshold), inside the first
        pass's evaluated depths (leaves out the transducer near field)."""
        if self._bm_masks is None:
            return None
        mask = self._erase_vessels(self._bm_masks["vessel"], self._frame)
        if self._intersect is not None:
            z = self._intersect.sample.block_z
            mask = mask & (self._axial >= np.nanmin(z)) & (self._axial <= np.nanmax(z))
        return mask

    def _draw_vessels(self) -> None:
        """Possible-vessel area (shaded + outline) on the B-mode and the legend entry."""
        ax = getattr(self, "_ax_b", None)
        if ax is None:
            return
        for art in self._vessel_artists:
            try:
                art.remove()
            except Exception:
                pass
        self._vessel_artists = []
        self._vessel_proxy = None
        if self._show_vessels.isChecked():
            mask = self._vessel_mask()
            if not self._vessel_outline_button.isChecked():
                mask = None                           # outlines hidden (display only: the vessel check still runs)
            if mask is not None and mask.any():
                self._vessel_artists.append(ax.contourf(self._lateral * CM, self._axial * CM, mask.astype(float),
                                                        [0.5, 1.5], colors=[VESSEL], alpha=0.22))
                self._vessel_artists.append(ax.contour(self._lateral * CM, self._axial * CM, mask.astype(float), [0.5],
                                                       colors=[VESSEL], linewidths=1.3))
            if self._vessel_outline_button.isChecked():   # legend entry only while the outlines are shown
                proxy = ax.fill([], [], facecolor=VESSEL, alpha=0.35, edgecolor=VESSEL, linewidth=1.3,
                                label=self._vessel_label_text())[0]
                self._vessel_artists.append(proxy)
                self._vessel_proxy = proxy
        self._left_legend()

    def _update_vessels(self) -> None:
        if self._intersect is None:
            return
        self._draw_vessels()
        if self._roi is not None and self._roi.band is not None:
            self._on_box(None, None)          # refresh the ROI box (vessel share)
        else:
            self._canvas.draw_idle()

    def _used_region(self, roi) -> np.ndarray:
        """RF-grid region of the ROI itself (a drawn ROI: its shape; a fan / rectangle: its rows x lines)."""
        used = getattr(roi, "rf_mask", None)
        if used is None:
            used = np.zeros(self._axial.shape, bool)
            (r1, r2), (l1, l2) = roi.rows, roi.lines
            used[r1:r2 + 1, l1:l2 + 1] = True
        return used

    def _vessel_share(self, roi):
        """Share of the ROI that is possible vessel (None if the check is off or not ready)."""
        if not self._show_vessels.isChecked() or self._bm_error:
            return None
        mask = self._vessel_mask()
        if mask is None:
            return None
        used = self._used_region(roi)
        n = int(used.sum())
        return float((mask & used).sum() / n) if n else 0.0

    def _vessel_line(self, roi) -> str:
        """ROI box line: share of the ROI that is possible vessel (short)."""
        if not self._show_vessels.isChecked():
            return f"<br><span style='color:{MUTED}'>Possible vessel: check off</span>"
        if self._bm_error:
            return f"<br><span style='color:{MUTED}'>Possible vessel: not available</span>"
        if self._vessel_mask() is None:
            return f"<br><span style='color:{MUTED}'>Possible vessel: checking...</span>"
        share = self._vessel_share(roi)
        if share <= 0:
            return "<br>Possible vessel: none"
        pct = "&lt;1%" if share < 0.005 else f"{share:.0%}"
        limit = f"{self._vessel_limit.value():g}%"
        colour = UNUSABLE if self._over_vessel_limit(share) else TEXT
        return f"<br><span style='color:{colour}'>Possible vessel: {pct} (limit {limit})</span>"

    # ------------------------------------------------------------------ ROI
    def _below(self, ax, extra_pt: float = 0.0):
        """Axes coordinates shifted down a fixed 36 pt (plus extra_pt): legends sit under the tick labels and the
        axis label whatever the plot's height (the B-mode's also under the overlay toggles)."""
        from matplotlib.transforms import ScaledTranslation
        return ax.transAxes + ScaledTranslation(0, -(36 + extra_pt) / 72, self._fig.dpi_scale_trans)

    def _fixed_top(self, key, top: float) -> float:
        """Colour scale top (dB) of the spectra plot: set by the first frame shown and kept while flipping
        frames, so the colours compare between frames; a new ROI / source / window starts a new scale."""
        cache = getattr(self, "_top_cache", None)
        full = (key, self._windows, round(self._step.value(), 4))
        if cache is None or cache.get("_windows") != full[1:]:
            cache = {"_windows": full[1:]}
            self._top_cache = cache
        return cache.setdefault(full, top)

    def _image_depth_lim(self) -> tuple:
        """Whole-image depth range (cm) for the B-mode and spectra plots: deepest first (probe at the top), or
        shallowest first when the image is shown with the probe at the bottom."""
        return depth_lim(float(min(np.nanmin(self._axial), 0)) * CM, float(np.nanmax(self._axial)) * CM,
                         probe_at_bottom(self._image))

    def _show_roi_spectra(self, roi) -> None:
        """ROI panel: spectra averaged over the ROI's blocks at each depth row, zoomed to the ROI (fast: the
        block spectra are stored); the entire-image panel marks the ROI depths."""
        axz, inter = getattr(self, "_ax_z", None), self._intersect
        if axz is None or inter is None or getattr(self, "_spec_mesh", None) is None:
            return
        if self._roi_mesh is not None:
            try:
                self._roi_mesh.remove()
            except Exception:
                pass
            self._roi_mesh = None
        src, s = self._spec_src, inter.sample
        rows = np.array([], dtype=int)
        if roi is not None:
            inside = blocks_in_roi(s, roi, self._full_windows())
            rows = np.nonzero(inside.any(axis=1))[0]
        if rows.size == 0:                             # no ROI (yet): the entire image
            self._image_mesh.set_visible(True)
            axz.set_title(getattr(self, "_image_title", IMAGE_TITLE), color=TEXT)
            axz.set_ylim(self._image_depth_lim())
            return
        with np.errstate(divide="ignore", invalid="ignore"):
            p_db = 10 * np.log10(np.array([np.nanmean(src.block_ps[r][inside[r]], axis=0) for r in rows]))
        depths = s.depths[rows] * CM
        top = self._spec_top                            # same scale as the entire image (one colour bar)
        self._roi_mesh = axz.pcolormesh(src.freq_axis, depths, p_db, cmap=SPEC_CMAP, vmin=top - 60, vmax=top,
                                        shading="nearest", rasterized=True, zorder=0)
        self._image_mesh.set_visible(False)
        step = float(np.median(np.diff(depths))) if depths.size > 1 else 0.1
        z_top, z_bot = float(depths.min()) - step / 2, float(depths.max()) + step / 2
        for line, zz in zip(self._roi_depth_lines, (z_top, z_bot)):
            line.set_ydata([zz, zz])
        pad = max(step, 0.08 * (z_bot - z_top))
        axz.set_ylim(*depth_lim(z_top - pad, z_bot + pad, probe_at_bottom(self._image)))

    def _roi_size_cm(self, roi) -> tuple:
        """Depth extent and width (at mid-depth, across the beam lines: the arc on a sector probe) in cm."""
        (r1, r2), (l1, l2) = roi.rows, roi.lines
        depth = abs(roi.depth_range_mm[1] - roi.depth_range_mm[0])
        rm = (r1 + r2) // 2
        xs, zs = self._lateral[rm, l1:l2 + 1], self._axial[rm, l1:l2 + 1]
        width = float(np.sum(np.hypot(np.diff(xs), np.diff(zs))))
        return depth * CM, width * CM

    def _on_size_box(self) -> None:
        if self._auto:                                 # the fixed search size
            if self._fixed_size.isChecked():
                self._auto_rerun.start()
            return
        self._user_roi_edit = True
        self._apply_size()

    def _place_click(self, event) -> bool:
        """"Click to place ... of this size": a click on the B-mode (outside the current ROI, which a press drags)
        places a fan / rectangle of the size in the boxes centred there. The box selector is paused for this press
        (it would start a box of its own) and resumes on the release. True if the click was used."""
        if not self._placing_at_size() or event.button != 1 or event.dblclick or self._loading:
            return False
        if self._intersect is None or self._selector is None or self._draft:
            return False
        if getattr(self, "_ax_b", None) is None or event.inaxes is not self._ax_b:
            return False
        p = self._event_mm(event)
        if p is None or (self._roi_extents is not None and self._press_inside_roi(p)):
            return False
        self._selector.set_active(False)
        self._reactivate_selector = True
        self._user_roi_edit = True
        self._roi_extents = (p[0], p[0], p[1], p[1])   # its centre; _apply_size sets the size from the boxes
        self._apply_size()
        self._end_redraw()
        return True

    def _placing_at_size(self) -> bool:
        """Guided ROI with "Click to place ... of this size" on and the fan / rectangle tool."""
        box = getattr(self, "_place_at_size", None)
        return (not self._auto and box is not None and box.isChecked() and box.isEnabled()
                and self._tool() == "box")

    def _sync_size_boxes(self, size_cm) -> None:
        """Show a size (cm) in the size boxes without resizing the ROI (Guided ROI; in Automatic ROI the boxes are
        the fixed search size)."""
        if size_cm is None or self._auto:
            return
        for sb, v in ((self._size_depth, size_cm[0]), (self._size_width, size_cm[1])):
            sb.blockSignals(True)
            sb.setValue(max(0.1, round(float(v), 1)))
            sb.blockSignals(False)

    def _fit_box(self, cx: float, cz: float, target_d: float, target_w: float) -> tuple:
        """Selector extents (mm) centred at (cx, cz) whose ROI measures target_d x target_w mm (the ROI snaps to
        beam lines / samples: the box is adjusted a few times and the closest kept)."""
        zmin, zmax = float(np.nanmin(self._axial)), float(np.nanmax(self._axial))
        xmin, xmax = float(np.nanmin(self._lateral)), float(np.nanmax(self._lateral))
        bw, bd = target_w, target_d
        best, best_err = None, np.inf
        for _ in range(8):
            ext = (cx - bw / 2, cx + bw / 2, max(zmin, cz - bd / 2), min(zmax, cz + bd / 2))
            d_cm, w_cm = self._roi_size_cm(sector_roi_from_box(self._axial, self._lateral, *ext))
            err = abs(d_cm / CM - target_d) + abs(w_cm / CM - target_w)
            if err < best_err:
                best, best_err = ext, err
            if w_cm <= 0 or d_cm <= 0 or err < 0.05:
                break
            bw = float(np.clip(bw * target_w / (w_cm / CM), 0.1, xmax - xmin))
            bd = float(np.clip(bd * target_d / (d_cm / CM), 0.1, zmax - zmin))
        return best

    def _apply_size(self, anchor: Optional[dict] = None) -> None:
        """Resize the ROI (about its centre) to the size in the boxes; create it in the middle if none. anchor:
        box edges (x0 / x1 / z0 / z1, mm) to keep where they are (a resize by a handle: the other side stays)."""
        if self._intersect is None or self._selector is None or is_shape_spec(self._roi_extents):
            return                                     # (the size boxes resize a fan / rectangle only)
        target_d, target_w = self._size_depth.value() / CM, self._size_width.value() / CM     # mm
        if self._roi_extents is not None:
            x0, x1, z0, z1 = self._roi_extents
            cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
        else:                                          # middle of the evaluated region
            z = self._intersect.sample.block_z
            cz = float(np.nanmin(z) + np.nanmax(z)) / 2
            cx = float(np.nanmedian(self._lateral))
        ext = list(self._fit_box(cx, cz, target_d, target_w))
        for k, (lo, hi) in (("x", (0, 1)), ("z", (2, 3))):   # shift so a kept edge stays put
            a = anchor or {}
            if f"{k}0" in a and f"{k}1" not in a:
                shift = a[f"{k}0"] - ext[lo]
            elif f"{k}1" in a and f"{k}0" not in a:
                shift = a[f"{k}1"] - ext[hi]
            else:
                continue
            ext[lo] += shift
            ext[hi] += shift
        self._selector.extents = tuple(v * CM for v in ext)
        self._on_box(None, None)

    def _on_box(self, press, release) -> None:
        if self._intersect is None:
            return
        if press is None and is_shape_spec(self._roi_extents):   # a drawn ROI: check it again as it is
            self._evaluate_roi()
            return
        x0, x1, z0, z1 = (v / CM for v in self._selector.extents)   # plot cm -> mm
        if press is not None and self._placing_at_size():
            # "Click to place ... of this size": the click (or the drag's centre) is the centre of the new ROI;
            # a drag that only moved the current ROI keeps its own position
            prev = self._roi_extents if (self._roi_extents is not None and not is_shape_spec(self._roi_extents)) \
                else None
            moved = prev is not None and abs((x1 - x0) - abs(prev[1] - prev[0])) < 1e-3 \
                and abs((z1 - z0) - abs(prev[3] - prev[2])) < 1e-3
            if abs(x1 - x0) < 1e-6 or abs(z1 - z0) < 1e-6:
                cx = cz = None
                if getattr(press, "xdata", None) is not None:
                    cx, cz = press.xdata / CM, press.ydata / CM
                if cx is None:
                    return
                x0 = x1 = cx
                z0 = z1 = cz
            self._user_roi_edit = True
            self._roi_extents = (x0, x1, z0, z1)       # its centre; _apply_size sets the size from the boxes
            self._apply_size()
            if not moved:
                self._end_redraw()
            return
        if abs(x1 - x0) < 1e-6 or abs(z1 - z0) < 1e-6:   # a click, not a drag: keep the previous ROI
            if self._roi_extents is not None:
                if not is_shape_spec(self._roi_extents):
                    self._selector.extents = tuple(v * CM for v in self._roi_extents)
                    self._canvas.draw_idle()
                else:
                    self._evaluate_roi()               # a drawn shape's outline was hidden on the press
            return
        if press is not None:
            self._user_roi_edit = True                 # dragged by hand (Automatic ROI: this frame's ROI)
        prev = self._roi_extents if (self._roi_extents is not None and not is_shape_spec(self._roi_extents)) \
            else None
        moved = prev is not None and abs((x1 - x0) - abs(prev[1] - prev[0])) < 1e-3 \
            and abs((z1 - z0) - abs(prev[3] - prev[2])) < 1e-3          # same box size: a move, not a resize
        if press is not None and moved and not self._auto:   # keeps its size: the drag moved it
            self._roi_extents = (x0, x1, z0, z1)       # new position; _apply_size restores the size
            self._apply_size()
            return
        if press is not None and not self._auto:      # drawn / resized by hand: snap the size to 0.1 cm
            d_cm, w_cm = self._roi_size_cm(sector_roi_from_box(self._axial, self._lateral, x0, x1, z0, z1))
            for sb, v in ((self._size_depth, d_cm), (self._size_width, w_cm)):
                sb.blockSignals(True)
                sb.setValue(max(0.1, round(v, 1)))
                sb.blockSignals(False)
            # a resize keeps the edges that were not dragged where they are (the snap must not shift them)
            anchor = {}
            if prev is not None:
                for k, (new, old) in zip(("x0", "x1", "z0", "z1"), zip((x0, x1, z0, z1), prev)):
                    if abs(new - old) < 1e-3:
                        anchor[k] = old
            self._roi_extents = (x0, x1, z0, z1)
            self._apply_size(anchor)
            self._end_redraw()                         # a new fan drawn: Redraw ROI done
            return
        self._roi_extents = (x0, x1, z0, z1)
        self._evaluate_roi()

    def _evaluate_roi(self) -> None:
        """Band check of the ROI (a box or a drawn shape, self._roi_extents), the plots and the ROI box."""
        if self._intersect is None or self._roi_extents is None:
            return
        self._sync_tool_selector()
        self._draw_region_windows()
        # a row fails if any of its blocks in the ROI is not usable
        roi = check_sector_roi(self._intersect, roi_from_spec(self._axial, self._lateral, self._roi_extents),
                               require_all_blocks=True, full_windows=self._full_windows())
        self._roi = roi
        store_edit = self._user_roi_edit or (self._auto_rois is None and self._base_box is None)
        self._user_roi_edit = False
        self._outline.set_data(np.r_[roi.x_mm, roi.x_mm[0]] * CM, np.r_[roi.z_mm, roi.z_mm[0]] * CM)
        self._outline.set_color(UNUSABLE)               # yellow below once the band check passes
        self._update_shape_handle(roi)
        self._update_fan_handles()
        b = roi.band
        axz = self._ax_z
        if b is None:
            for h in (self._row_lo, self._row_hi, self._band_box, self._bad_rows):
                h.set_data([], [])
            self._show_roi_spectra(None)
            axz.set_title(f"{ROI_TITLE}\nno power-check blocks inside", color=UNUSABLE, fontsize=10)
            self._roi_box.setText(f"<span style='color:{UNUSABLE}'>No power-check blocks inside the ROI - make it "
                                  "larger.</span>")
            if store_edit:
                self._store_roi_edit(self._roi_extents, passing=False)
            self._accept_button.setEnabled(False)
            self._canvas.draw_idle()
            return
        self._row_lo.set_data(b.f_low_row, b.depths * CM)
        self._row_hi.set_data(b.f_high_row, b.depths * CM)
        zt, zb = b.depths.min() * CM, b.depths.max() * CM
        if np.isfinite(b.bw_mhz):
            self._band_box.set_data([b.f_low_roi, b.f_high_roi, b.f_high_roi, b.f_low_roi, b.f_low_roi],
                                    [zt, zt, zb, zb, zt])
        else:
            self._band_box.set_data([], [])
        bad = ~b.row_usable
        bx = np.where(np.isnan(b.f_low_row[bad]), 0.02 * axz.get_xlim()[1], b.f_low_row[bad])
        self._bad_rows.set_data(bx, b.depths[bad] * CM)
        rows_ok = bool(b.all_rows_usable) and np.isfinite(b.bw_mhz)
        min_bw = self._min_bw.value()
        narrow = np.isfinite(b.bw_mhz) and not band_passes(b, min_bw) and bool(b.all_rows_usable)
        ok = band_passes(b, min_bw)
        line1 = (f"Band {b.f_low_roi:.2f}–{b.f_high_roi:.2f} MHz ({b.bw_mhz:.2f} MHz wide)"
                 if np.isfinite(b.bw_mhz) else f"<span style='color:{UNUSABLE}'>No shared band</span>")
        if narrow:
            line1 = f"<span style='color:{UNUSABLE}'>{line1}: narrower than the minimum {min_bw:.1f} MHz</span>"
        line3 = (f"All {b.depths.size} depth rows usable" if rows_ok
                 else f"{int(bad.sum())} of {b.depths.size} depth rows not usable")
        self._show_roi_spectra(roi)
        rows_txt = ("all rows usable" if rows_ok else f"{int(bad.sum())} of {b.depths.size} rows not usable"
                    if bad.any() else "no shared band")
        if narrow:
            rows_txt += f", band < {min_bw:.1f} MHz"
        short_band = f"{b.f_low_roi:.2f}-{b.f_high_roi:.2f} MHz" if np.isfinite(b.bw_mhz) else "no shared band"
        axz.set_title(f"{ROI_TITLE}\n{short_band}, {rows_txt}" if np.isfinite(b.bw_mhz) else f"{ROI_TITLE}\n{rows_txt}",
                      color=TEXT if ok else UNUSABLE,
                      fontsize=10)
        (r1, r2), (l1, l2) = roi.rows, roi.lines
        colour = "white" if rows_ok else UNUSABLE
        depth_cm, width_cm = self._roi_size_cm(roi)
        # the technical details: hover tooltip (the box itself stays short)
        noise = self._intersect.sample.above_noise_db
        self._roi_box.setToolTip(
            f"Exact size (whole beam lines / samples): {depth_cm:.2f} × {width_cm:.2f} cm\n"
            f"Beam lines {l1}-{l2}, samples {r1}-{r2} ({roi.depth_range_mm[0] * CM:.2f}-"
            f"{roi.depth_range_mm[1] * CM:.2f} cm deep)\n"
            f"Band low edge set at {b.f_low_limit_depth * CM:.2f} cm, high edge at {b.f_high_limit_depth * CM:.2f} cm\n"
            f"Weakest row peak above noise: sample {np.nanmin(b.signal_power_s1) + noise:.1f} dB, reference "
            f"{np.nanmin(b.signal_power_l1) + noise:.1f} dB (usable from {self._power_total_db():.0f} dB)")
        if self._auto:                                 # the size boxes hold the fixed search size
            show_d, show_w = depth_cm, width_cm
        else:                                          # the set size (0.1 cm) when within a beam line / sample
            set_d, set_w = self._size_depth.value(), self._size_width.value()
            show_d = set_d if abs(depth_cm - set_d) < 0.08 else depth_cm
            show_w = set_w if abs(width_cm - set_w) < 0.08 else width_cm
        self._roi_box.setText(
            f"<b>ROI {show_d:.1f} × {show_w:.1f} cm</b> <span style='color:{MUTED}'>(depth × width)"
            f"</span><br>{line1}<br><span style='color:{colour}'>{line3}</span>" + self._vessel_line(roi)
            + self._zone_line(zshare := self._zone_share(roi))
            + self._capsule_line(cshare := self._capsule_share(roi)))
        share = self._vessel_share(roi)
        # unusable rows, too narrow a band, too much possible vessel, in the probe's edge / ring-down zones, or
        # above the liver capsule limit
        flagged = (not ok or self._over_vessel_limit(share) or (zshare is not None and zshare > ZONE_TOL)
                   or (cshare is not None and cshare > ZONE_TOL))
        self._outline.set_color(UNUSABLE if flagged else NOTE_YELLOW)
        if store_edit:                                # all frames / this frame / from this frame on
            self._store_roi_edit(self._roi_extents, passing=not flagged)
            if flagged and self._roi_scope() == "end" and self._base_box is not None and self._n_frames > 1:
                self._roi_box.setText(self._roi_box.text() + f"<br><span style='color:{MUTED}'>Red ROI: changed on "
                                      "this frame only (a yellow ROI carries on to the next frames)</span>")
        self._schedule_frame_check()
        self._accept_button.setEnabled(True)
        self._canvas.draw_idle()

    def _on_accept(self) -> None:
        if not self.isVisible() or not self._accept_button.isEnabled():
            return
        if self._roi is None or self._roi.band is None:
            self._error.setText("Draw an ROI with power-check blocks inside it first.")
            self._error.show()
            return
        path = self._save_roi()
        if not path:
            return
        self._accept_button.setEnabled(False)   # one accept per visit (loading opens the preview)
        self.accepted.emit({"seg_path": str(path), "roi": self._roi, "intersect": self._intersect,
                            "seg_type": GUIDED_ROI})

    def show_saved_roi(self, path) -> None:
        """Image stack, an image already done: its saved ROI is drawn again (once the screen has loaded), and counts
        as saved (going on does not save it again unless it is changed)."""
        self._pending_saved = str(path)
        if not self._loading and self._intersect is not None:
            self._apply_saved_roi()

    def _apply_saved_roi(self) -> None:
        path, self._pending_saved = getattr(self, "_pending_saved", None), None
        if not path or self._intersect is None:
            return
        import pickle
        try:
            with open(path, "rb") as f:
                info = pickle.load(f)
        except Exception as e:
            self._roi_box.setText(f"<span style='color:{UNUSABLE}'>Could not open the saved ROI: {e}</span>")
            return
        ext = info.get("Guided ROI Extents")
        if ext is None and info.get("ROI Outline mm") is not None:          # saved before the extents were kept
            xs, zs = info["ROI Outline mm"]
            ext = ("shape", tuple(float(v) for v in xs), tuple(float(v) for v in zs))
        if ext is None:
            boxes = [r.get("box_mm") for r in (info.get("Frame ROIs") or {}).values() if r.get("box_mm")]
            ext = tuple(boxes[0]) if boxes else None
        if ext is None:
            self._roi_box.setText("The saved ROI could not be shown here (an older file); it is still logged.")
            return
        self._roi_extents = tuple(ext)
        self._user_roi_edit = True
        self._evaluate_roi()
        self._canvas.draw_idle()
        self._saved_roi, self._saved_path = self._roi, str(path)

    def save_roi_for_stack(self):
        """Image stack, going to another image: the ROI drawn here counts as accepted. Saves it as Accept does
        (same questions when a check fails) unless this very ROI is already saved. Returns the ROI file's path,
        None if no ROI is drawn (nothing to save), or False if a question was answered No (stay on this image)."""
        if self._intersect is None or self._roi is None or self._roi.band is None:
            return None
        if self._roi is getattr(self, "_saved_roi", None) and getattr(self, "_saved_path", None):
            return self._saved_path
        return self._save_roi() or False

    def _save_roi(self):
        """Check the drawn ROI (asking when a check fails) and save it: its path, or None (declined / failed)."""
        roi = self._roi
        b = roi.band
        if not band_passes(b, self._min_bw.value()):
            answer = QMessageBox.question(
                self, "ROI check", "The ROI contains depth rows that are not usable in the sample and reference "
                f"(or its shared band is missing or narrower than {self._min_bw.value():.1f} MHz). Keep it anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        zshare = self._zone_share(roi)
        if zshare is not None and zshare > ZONE_TOL:   # flagged, but the user may keep it
            pct = "<1%" if zshare < 0.01 else f"{100 * zshare:.0f}%"
            answer = QMessageBox.question(
                self, "ROI check", f"{pct} of the ROI is in the probe's edge / ring-down zone (dashed white "
                "outline), where the reference phantom shows the system, not the tissue, changing the signal. "
                "Keep it anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        cshare = self._capsule_share(roi)
        if cshare is not None and cshare > ZONE_TOL:   # flagged, but the user may keep it
            pct = "<1%" if cshare < 0.01 else f"{100 * cshare:.0f}%"
            answer = QMessageBox.question(
                self, "ROI check", f"{pct} of the ROI is less than {self._capsule_gap.value():g} cm below the "
                "detected liver capsule (above the dashed blue line). Keep it anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        frames = [self._frame] if self._n_frames <= 1 else self._selected_frames()
        if self._n_frames > 1:
            if self._fc_done < self._n_frames:
                answer = QMessageBox.question(
                    self, "Frame check", f"The frame check is still running ({self._fc_done} of {self._n_frames} "
                    "frames). Accept with the frames accepted so far?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
                if answer != QMessageBox.StandardButton.Yes:
                    return
            if not frames:
                self._error.setText("No frames to analyse: use some frames (Use frame N under the frame bar).")
                self._error.show()
                return
        target = roi_file_path(self._save_path.text(), self._image, "Automatic" if self._auto else "Guided")
        try:
            s = self._intersect.sample
            # frames saved as original cine numbers (valid whichever frames were excluded)
            info = roi_frames_to_cine(self._image, {"Frame": self._frame,
                "Frames": frames,                       # 0-based: frames to analyse (same ROI)
                "Accepted Frames": sorted(f for f, v in self._frame_status.items() if v.get("ok")),
                "Frame Use Set By Hand": {int(f): bool(v) for f, v in self._use_override.items()},
                "Frame Checks": {int(f): dict(v) for f, v in self._frame_status.items()},
                "Number of Frames": self._n_frames,
                "ROI Size cm (depth, width)": tuple(round(v, 3) for v in self._roi_size_cm(roi)),
                "Power Check Window mm": (s.window_length_mm, s.block_width_mm),
                "Power Check Block Lines": s.block_lines,
                "Correlation Settings": dict(self.correlation_settings or {}),
                "Usable Level dB Above Noise": self._power_total_db(),
                **({"ROI Shape": "drawn", "ROI Outline mm": (self._roi_extents[1], self._roi_extents[2])}
                   if is_shape_spec(self._roi_extents) else {}),
                "Vessel Check On": self._show_vessels.isChecked(),
                "Possible Vessel Allowed % (frame acceptance, ROI flag)": self._vessel_limit.value(),
                "Minimum Shared Bandwidth MHz (frame acceptance, ROI flag)": self._min_bw.value(),
                "Probe Edge / Ring-down Zones dB (from the reference; None: off)": self._edge_db_used(),
                "Liver Capsule Limit (gap mm, detected-line offset mm; None: off)": self._capsule_settings(),
                "Liver Capsule Depth mm (shown frame, per beam line; None: off)": (
                    [round(float(v), 2) for v in self._capsule(self._frame).depth_mm(self._axial)]
                    if self._capsule_settings() is not None else None),
                "Liver Capsule Shallowest Depth mm (shown frame, inside the dashed sector; None: off)":
                    self._capsule_measures(roi).get("shallowest_mm"),
                "ROI Top Below Liver Capsule mm (closest beam line, along the beam; None: off)":
                    self._capsule_measures(roi).get("roi_below_mm"),
                # every frame analysed: its own capsule and ROI (cine; a still: the one frame)
                "Liver Capsule Per Frame mm (frame: (shallowest depth, ROI top below capsule); None: off)":
                    self._capsule_measures_per_frame(frames),
                "Reference Captures Used (1-based, as loaded)": [i + 1 for i in self._kept_captures()],
                "Reference Captures Kept Despite A Weak Edge (1-based)": sorted(i + 1 for i in self._accepted_weak()),
                "Ring-down Depth mm (from the reference)": (self._zones().ring_down_mm
                                                            if self._zones() is not None else None),
                "Possible Vessel Share of ROI": self._vessel_share(roi) if roi is not None else None,
                "Possible Vessels Erased At (cine frame number: [(lateral, depth mm)])": {
                    int(self._numbers[f]) if f < len(self._numbers) else f + 1:
                        [tuple(round(v, 2) for v in pt) for pt in pts]
                    for f, pts in sorted(self._erased.items()) if pts},
                "Vessel Dark Threshold dB": self._vessel_db(),
                # the screen's own ROI (box mm (x0, x1, z0, z1) or ("shape", x mm, z mm)): shown again when the
                # image is opened later in a stack (show_saved_roi)
                "Guided ROI Extents": self._roi_extents,
                "Vessel Line Filter mm (length x width)": ((round(self._bm.length_mm, 3), round(self._bm.width_mm, 3))
                                                           if self._bm is not None else None),
                **self._auto_save_info(),
                **self._guided_frame_rois_info(),
            })
            path = save_roi_pkl(target, self._image, roi, frame=info.pop("Frame"), extra=info)
        except Exception as e:
            self._error.setText(f"Could not save the ROI: {e}")
            self._error.show()
            return None
        self._error.hide()
        self._saved_roi, self._saved_path = roi, str(path)
        return str(path)

    def showEvent(self, event) -> None:
        """Coming back (e.g. from the preview): the current ROI can be accepted again."""
        super().showEvent(event)
        self._accept_button.setEnabled(self._intersect is not None and self._roi is not None
                                       and self._roi.band is not None)
        QTimer.singleShot(50, self._relayout)          # shown (again): fit the plots to the canvas's size now

    def shutdown(self) -> None:
        self._auto_cancel.set()
        stop_worker(getattr(self, "_auto_worker", None))
        if hasattr(self, "_fc_cancel"):
            self._fc_cancel.set()
            stop_worker(self._fc_worker)
            self._pc_cancel.set()
            stop_worker(self._pc_worker)
        stop_worker(self._worker)
        stop_worker(self._bm_worker)

    def show_error(self, message: str) -> None:
        self._error.setText(message)
        self._error.show()
        # e.g. loading the accepted ROI failed: Accept was turned off for the load, so allow another try
        self._accept_button.setEnabled(self._intersect is not None and self._roi is not None
                                       and self._roi.band is not None)


# imported after the page classes (E402): search log level; power check area; edge / ring-down
from src.qus.seg_loading.guided_roi.auto_roi import (  # noqa: E402
    EDGE_DB_DEFAULT, TIMING, checked_masks, system_zones,
)
from src.qus.seg_loading.guided_roi.liver_capsule import CAPSULE_GAP_MM   # noqa: E402
SEARCH_LOG = Path.home() / "QuantUS_logs" / "automatic_roi.log"
SEARCH_WATCHDOG_S = 60                # a search still running after this long: all thread stacks to the log


def search_log():
    """The Automatic ROI search log: terminal + SEARCH_LOG (set up once)."""
    import logging
    log = logging.getLogger("quantus.auto_roi")
    if not getattr(log, "_quantus_setup", False):
        from src.qus.seg_loading.guided_roi.auto_roi import TIMING
        log.setLevel(TIMING)
        fmt = logging.Formatter("%(asctime)s %(threadName)s %(message)s")
        handlers = [logging.StreamHandler()]
        try:
            SEARCH_LOG.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(logging.FileHandler(SEARCH_LOG, encoding="utf-8"))
        except OSError:
            pass
        for h in handlers:
            h.setFormatter(fmt)
            log.addHandler(h)
        log.propagate = False
        log._quantus_setup = True
    return log


def reference_speckle_mm(image_data) -> Optional[float]:
    """Axial speckle size (mm) measured on the reference phantom (uniform speckle, same probe and settings):
    the vessel guide's size scale, the same for every frame of the scan. None if it cannot be measured (the
    vessel guide then measures each frame itself)."""
    from src.qus.seg_loading.guided_roi.bmode_mask import speckle_size_mm
    try:
        ph = np.asarray(image_data.phantom_rf_data)
        if ph.ndim == 3:
            ph = ph[0]
        axial, _ = positions_from_image(image_data, *ph.shape)
        return speckle_size_mm(bmode_db_as_recorded(image_data, ph, 0, phantom=True), axial)
    except Exception:
        return None


def _rounded_box(box):
    """Selector extents (mm) rounded for comparing (None stays None; a drawn ROI's spec as it is)."""
    if box is None or is_shape_spec(box):
        return box
    return tuple(round(float(v), 4) for v in box)
