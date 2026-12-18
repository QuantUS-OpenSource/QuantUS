"""Manual Segmentation / Load ROI screen: Guided ROI's B-mode, ROI drawing and frame bar, without its guides.

Drawing as on Guided ROI: the B-mode of the frame shown (dB, on the beam-line grid), a box drawn by dragging (drag
inside it to move it, drag its handles to resize it) that becomes a fan ROI on a curvilinear probe (whole beam
lines x samples, as Guided ROI) and a rectangle on a linear probe; the ROI outline in yellow. Also points (joined by
a smooth closed curve) and freehand; drag inside those to move them. "ROI changes apply to: All frames / This frame
/ From this frame on" as on Guided ROI. Load ROI opens a saved ROI (.pkl) on the same screen.

Saved in the QuantUS UI ROI pickle format read by pkl_roi (Spline X / Y; Frame) plus "Frames" (the frames with an
ROI). Fan / rectangle ROIs on every frame: saved like a Guided ROI (save_roi_pkl: RF Rows / Lines, depth range;
"Frame ROIs" {frame: box} when the frames' ROIs differ), so Measured from the Data reads them the same way. Otherwise
"Frame Splines" {frame: (X, Y)} when the frames' ROIs differ. Frames are saved as original cine numbers."""

import pickle
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from matplotlib import patheffects
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from matplotlib.widgets import RectangleSelector
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from engines.qus.quantus.image_loading.frame_selection import roi_frames_to_cine, roi_frames_to_positions
from engines.qus.quantus.image_loading.rf_bandpass import (
    RfBandpass, apply_rf_bandpass, bandpass_rf, unfiltered_phantom_frames, unfiltered_rf,
)
from engines.qus.quantus.seg_loading.correlation_length.correlation import positions_from_image
from engines.qus.quantus.seg_loading.correlation_length.roi import (
    frame_rf_mask_keys, rf_spline_keys, roi_spline_for_pkl, save_roi_pkl, sc_affine, sector_roi_from_box, shape_roi,
)
from engines.qus.quantus.seg_loading.power_spectrum_mtm.estimators import METHOD_LABELS, METHODS
from engines.qus.quantus.seg_loading.seg_loaders.pkl_roi import saved_rf_mask, rf_frame_shape, save_roi_mat
from src.qus.seg_loading.guided_roi.quick_spectrum import (
    inside_segments, quick_spectra, quick_spectra_tiles, segments_mask, tile_windows, tiles_mask,
)
from .common import (
    CollapsibleSection, SLIDER_STYLE,
    IMAGE_BG, WheelZoom, WINDOWS_USED, depth_lim, probe_at_bottom, default_roi_folder, roi_file_path,
    BG, MUTED, SIDEBAR_WIDTH, TEXT, UNUSABLE, Worker, bmode_db, bmode_db_as_recorded, display_bmode_db, error_label, frame_numbers, heading, hint,
    results_box, stop_worker, style_axes, style_legend,
)

ROI_YELLOW = "#ffd84d"    # ROI outline (Guided ROI's NOTE_YELLOW)
DRAFT = "#3fe0ff"         # ROI being drawn
HAS_ROI = "#3ddc84"       # frame bar: the frame has an ROI (analysed)
OWN_ROI = "#ffb347"       # frame bar underline: the frame has its own ROI (differs from the others)
CM = 0.1                  # plots in cm (as Guided ROI); ROIs kept in mm
SAMPLE_COLOR = "#4fe0d0"  # sample spectrum: teal, as Measured from the Data (blue / orange mean axial / lateral)
REFERENCE_COLOR = "#ffd166"  # reference spectrum: yellow
BAND_COLOR = "#5fd35f"
VESSEL = "#3fe0ff"        # possible vessel, as Guided ROI
BMODE_DR_DEFAULT = 60      # B-mode display: dynamic range (contrast), dB, as Guided ROI
VESSEL_DB_DEFAULT = -6.0  # possible vessel: at least this much darker than the tissue around it (Guided ROI default)
LEAVE_OUT_STYLE = ("QPushButton { color: white; font-weight: bold; background: rgb(170, 45, 45); border-radius: 10px; "
                   "padding: 5px 14px; }")
USE_STYLE = ("QPushButton { color: white; font-weight: bold; background: rgb(35, 135, 75); border-radius: 10px; "
             "padding: 5px 14px; }")
PENDING_STYLE = "QPushButton { color: #bdbdbd; background: rgb(60, 60, 60); border-radius: 10px; padding: 5px 14px; }"
OUTLINE_POINTS = 400      # saved outline points of a points / freehand ROI
MOVE_START_MM = 0.3       # a press inside an ROI that moves less than this is a click, not a move
TOGGLE_STYLE = """
QPushButton { padding: 4px 12px; border: 1px solid rgb(110, 110, 110); border-radius: 10px; }
QPushButton:checked { background: rgb(90, 37, 255); border-color: rgb(90, 37, 255); color: white; }
"""
SCOPES = (("all", "All frames", "A new or moved ROI is used on every frame"),
          ("frame", "This frame", "A new or moved ROI is used on the frame shown only"),
          ("end", "From this frame on", "A new or moved ROI is used on the frame shown and every frame after it"))


def is_curvilinear(image) -> bool:
    """Sector / curvilinear probe (beam lines fan out): positions_from_image's sector geometry."""
    return bool(getattr(image, "width", None)) and getattr(image, "start_depth", None) is not None


class _Roi:
    """A box (fan on a curvilinear probe, rectangle on a linear one: whole beam lines x samples, as Guided ROI)
    or a shape (points / freehand outline). Lateral / depth mm as positions_from_image."""

    def __init__(self, kind: str, outline: np.ndarray, box=None, sector=None):
        self.kind, self.outline, self.box, self.sector = kind, outline, box, sector

    @classmethod
    def from_box(cls, axial, lateral, box) -> "_Roi":
        box = tuple(float(v) for v in box)
        sector = sector_roi_from_box(axial, lateral, *box)
        return cls("box", np.column_stack([sector.x_mm, sector.z_mm]), box, sector)

    @classmethod
    def from_shape(cls, outline) -> "_Roi":
        return cls("shape", np.asarray(outline, float))

    def shifted(self, axial, lateral, dx: float, dz: float) -> "_Roi":
        if self.kind == "box":
            x0, x1, z0, z1 = self.box
            return _Roi.from_box(axial, lateral, (x0 + dx, x1 + dx, z0 + dz, z1 + dz))
        return _Roi.from_shape(self.outline + np.array([dx, dz]))

    def contains(self, p) -> bool:
        return bool(MplPath(self.outline).contains_point(p))

    def same(self, other) -> bool:
        if other is None or other.kind != self.kind:
            return False
        if self.kind == "box":
            return self.sector.rows == other.sector.rows and self.sector.lines == other.sector.lines
        return self.outline.shape == other.outline.shape and np.allclose(self.outline, other.outline)


def _same(a, b) -> bool:
    return (a is None and b is None) or (a is not None and a.same(b))


class _PixelMap:
    """(lateral, axial) mm as positions_from_image <-> the coordinates of a saved outline (pkl_roi): scan-converted
    pixels (affine fit on xmap / ymap) or, without scan conversion, RF (line, sample)."""

    def __init__(self, image, axial, lateral):
        self.sc = getattr(image, "sc_bmode", None) is not None
        fit = sc_affine(image) if self.sc else None
        if fit is not None:
            cx, cy = fit
            self.a = np.array([[cx[0], cx[1]], [cy[0], cy[1]]])
            self.c = np.array([cx[2], cy[2]])
        elif self.sc:                                    # no fit: sc pixel spacing, centred laterally
            w = np.asarray(image.xmap).shape[1]
            self.a = np.diag([1 / float(image.sc_lateral_res), 1 / float(image.sc_axial_res)])
            self.c = np.array([(w - 1) / 2, 0.0])
        else:
            n_samples, n_lines = axial.shape
            dlat = (lateral[0, -1] - lateral[0, 0]) / max(1, n_lines - 1)
            dax = (axial[-1, 0] - axial[0, 0]) / max(1, n_samples - 1)
            self.a = np.diag([1 / dlat, 1 / dax])
            self.c = np.array([-lateral[0, 0] / dlat, -axial[0, 0] / dax])
        self.a_inv = np.linalg.inv(self.a)
        self.offset = 0.5 if self.sc else 0.0            # pkl_roi looks sc pixels up with int() (floor)

    def saved(self, outline: np.ndarray) -> tuple:
        p = self.a @ outline.T + self.c[:, None] + self.offset
        return tuple(float(v) for v in p[0]), tuple(float(v) for v in p[1])

    def mm(self, sx, sy) -> np.ndarray:
        q = self.a_inv @ (np.vstack([np.asarray(sx, float), np.asarray(sy, float)]) - self.offset - self.c[:, None])
        return q.T


def _closed_spline(pts: np.ndarray, n: int = 300) -> np.ndarray:
    """Smooth closed curve through the clicked points (straight polygon if the spline fails)."""
    if len(pts) < 3:
        return pts
    from scipy import interpolate
    try:
        tck, _ = interpolate.splprep(np.vstack([pts, pts[:1]]).T, s=0.0, per=True, k=min(3, len(pts) - 1))
        return np.column_stack(interpolate.splev(np.linspace(0, 1, n), tck))
    except Exception:
        return pts


def _open_spline(pts: np.ndarray, n: int = 300) -> np.ndarray:
    if len(pts) < 3:
        return pts
    from scipy import interpolate
    try:
        tck, _ = interpolate.splprep(pts.T, s=0.0, k=min(3, len(pts) - 1))
        return np.column_stack(interpolate.splev(np.linspace(0, 1, n), tck))
    except Exception:
        return pts


def _densify(poly: np.ndarray, n: int = OUTLINE_POINTS) -> np.ndarray:
    """n points evenly spaced along the closed outline."""
    p = np.vstack([poly, poly[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if s[-1] <= 0:
        return poly
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])


class RoiFrameStrip(QWidget):
    """One cell per frame: green has an ROI, grey none; orange line underneath: its own ROI; white box: shown."""

    frame_clicked = pyqtSignal(int)

    def __init__(self, n_frames: int, parent=None):
        super().__init__(parent)
        self.n = max(1, n_frames)
        self.has_roi, self.own, self.left_out = set(), set(), set()
        self.current = 0
        self.setFixedHeight(18)
        self.setToolTip("Green: the frame has an ROI (it is analysed). Red: left out. Grey: no ROI. Orange line: the "
                        "frame has its own ROI. Click or drag to show a frame.")

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        w, h = self.width(), self.height()
        for f in range(self.n):
            x0, x1 = int(f * w / self.n), int((f + 1) * w / self.n)
            c = UNUSABLE if f in self.left_out else HAS_ROI if f in self.has_roi else "#5a5a5a"
            p.fillRect(x0, 2, max(1, x1 - x0), h - 4, QColor(c))
            if f in self.own:
                p.fillRect(x0, h - 5, max(1, x1 - x0), 3, QColor(OWN_ROI))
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


class ManualRoiPage(QWidget):
    """Draw (or load) an ROI on the B-mode, per frame or on all frames; Accept saves it and emits its path."""

    roi_accepted = pyqtSignal(dict)      # {'seg_path', 'seg_loader_kwargs'}
    back_requested = pyqtSignal()
    close_requested = pyqtSignal()

    def __init__(self, image_data, load: bool = False, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._image = image_data
        self._load = load
        self._rf = np.asarray(unfiltered_rf(image_data)[0])   # as loaded (the band-pass is applied on Accept)
        self._n =self._rf.shape[0] if self._rf.ndim == 3 else 1
        self._axial, self._lateral = positions_from_image(image_data, *self._rf.shape[-2:])
        self._map = _PixelMap(image_data, self._axial, self._lateral)
        self._curved = is_curvilinear(image_data)
        self._box_name = "Fan" if self._curved else "Rectangle"
        self._d = max(1, int(self._axial.shape[0] // 800))   # axial decimation for drawing (as Guided ROI)
        self._bmodes: dict = {}
        self._numbers = frame_numbers(image_data)
        self._frame = 0
        self._base: Optional[_Roi] = None      # ROI of the frames without their own
        self._rois: dict = {}                  # frame -> own ROI, or None: no ROI on that frame
        self._left_out: set = set()            # frames left out of the analysis (their ROI is kept)
        self._vessel_maps: dict = {}           # frame -> possible-vessel mask (DarkVesselMap, as Guided ROI)
        self._vessel_artists: list = []
        self._vessel_worker = None
        self._draft: list = []                 # points of the shape being drawn (mm)
        self._dragging = False                 # freehand drag in progress
        self._move = None                      # (press point, ROI) while a press inside an ROI may move it
        self._moved = False
        self._loaded_path: Optional[Path] = None
        self._changed = False
        self._stack_saved = None               # (path, band-pass) saved when leaving for another stack image
        self._asked_file = False
        self._win, self._win_error = None, None    # analysis-size window (correlation lengths), computed below
        self._display_bp: Optional[RfBandpass] = None   # band-pass of the B-mode / vessel outlines shown
        self._bp_gen = 0                           # bumped when it changes (drops vessel maps of the previous one)
        self.setStyleSheet(SLIDER_STYLE)      # every slider on the screen in the GUI's purple (as Guided ROI)
        self._build_ui()
        self._set_frame(0)
        self._start_window_size()

    # ------------------------------------------------------------------ layout
    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        side_frame = QFrame()
        side_frame.setFixedWidth(SIDEBAR_WIDTH)
        side = QVBoxLayout(side_frame)
        side.addWidget(heading("Load ROI" if self._load else "Manual Segmentation"))
        side.addWidget(hint(f"Sample: {self._image.scan_name}\nReference: {self._image.phantom_name}"))
        if self._load:                                 # LOAD ROI: the file
            file_sec = CollapsibleSection("ROI file", "The ROI file opened")
            side.addWidget(file_sec)
            self._file_label = hint("No ROI file opened yet.")
            file_sec.body.addWidget(self._file_label)
            open_button = QPushButton("Open ROI file...")
            open_button.setToolTip("A QuantUS ROI file (.pkl): drawn by hand, Guided ROI or Automatic ROI")
            open_button.clicked.connect(self._open_file)
            file_sec.body.addWidget(open_button)
            file_sec.body.addWidget(hint("You can change the ROI before accepting it; a changed ROI is saved as a "
                                         "new file."))

        # VESSEL OUTLINES (closed): what is outlined as a possible vessel (display only: Manual ROI has no pass / fail;
        # the outlines are shown / hidden with the Vessel outlines button above the B-mode)
        ves = CollapsibleSection("Vessel outlines", "How dark a region must be to be outlined as a possible vessel")
        side.addWidget(ves)
        self._vessel_label = QLabel()
        self._vessel_label.setWordWrap(True)
        self._vessel_slider = QSlider(Qt.Orientation.Horizontal)
        self._vessel_slider.setRange(-30, -4)                # x 0.5 dB
        self._vessel_slider.setValue(int(round(VESSEL_DB_DEFAULT * 2)))
        self._vessel_slider.setToolTip("Outlined as a possible vessel if the mean along a thin line is this many dB "
                                       "below the tissue at that depth. Default -6 dB. Further right = less dark "
                                       "needed = MORE outlined. Display only.")
        ves.body.addWidget(self._vessel_label)
        ves.body.addWidget(self._vessel_slider)
        self._vessel_slider.valueChanged.connect(lambda _v: self._update_vessels())

        # RF BAND-PASS FILTER (closed): suppress out-of-band energy (e.g. coverslip reverberation) before analysis
        self._build_bandpass_section(side)

        # SPECTRUM (closed): how the ROI-average spectra are estimated
        spec_sec =CollapsibleSection("Spectrum", "How the ROI-average spectra on the right are estimated")
        side.addWidget(spec_sec)
        form = QFormLayout()
        self._method = QComboBox()
        for m in METHODS:
            self._method.addItem(METHOD_LABELS[m], m)
        self._method.setToolTip("How the ROI-average spectra on the right are estimated (one window over the ROI's "
                                "depth range on each beam line, averaged over the lines)")
        form.addRow("Method:", self._method)
        spec_sec.body.addLayout(form)
        self._spec_box = results_box()
        spec_sec.body.addWidget(self._spec_box)

        # SAVE (closed): where the ROI is saved (as Guided ROI)
        save_sec = CollapsibleSection("Save", "Where the accepted ROI is saved")
        side.addWidget(save_sec)
        save_sec.body.addWidget(QLabel("Save ROIs in:"))
        self._save_path = QLineEdit(str(self._default_save_path()))
        self._save_path.setToolTip("Folder the accepted ROI is saved in (default: the scan's folder), as "
                                   "ManualROI_<date>-<time>.pkl, as Guided ROI; a .pkl file name is used as is")
        save_sec.body.addWidget(self._save_path)

        # DRAW THE ROI (near the bottom: the criteria above are set first)
        draw_sec = CollapsibleSection("Draw the ROI", "Drawing tools and the ROI size")
        side.addWidget(draw_sec)
        draw = draw_sec.body
        tools = QHBoxLayout()
        tools.addWidget(QLabel("Draw:"))
        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)
        self._tool_buttons = {}
        box_tip = ("Drag to draw a fan ROI: whole beam lines over a depth range, as on Guided ROI" if self._curved
                   else "Drag to draw a rectangle, as on Guided ROI")
        for key, text, tip in (
                ("box", self._box_name, box_tip + ". Drag inside it to move it, drag its handles to resize it."),
                ("points", "Points", "Click points around the region; they are joined by a smooth closed curve. "
                                     "Close it by clicking the first point, double-clicking, Enter or Close ROI."),
                ("freehand", "Freehand", "Press and drag around the region; releasing closes the ROI.")):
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
        pts = QHBoxLayout()
        self._close_button = QPushButton("Close ROI")
        self._close_button.setToolTip("Join the last point to the first (Enter)")
        self._close_button.clicked.connect(self._close_points)
        self._undo_button = QPushButton("Undo point")
        self._undo_button.setToolTip("Remove the last point (Backspace)")
        self._undo_button.clicked.connect(self._undo_point)
        pts.addWidget(self._close_button)
        pts.addWidget(self._undo_button)
        self._points_row = QWidget()
        self._points_row.setLayout(pts)
        draw.addWidget(self._points_row)
        self._clear_button = QPushButton("Clear ROI")
        self._clear_button.setToolTip("Remove the ROI from the frames the ROI changes apply to (under the frame bar)")
        self._clear_button.clicked.connect(self._clear_roi)
        draw.addWidget(self._clear_button)
        # ROI size (fan / rectangle): type a size to resize the ROI about its centre, or click to place one
        size_row = QHBoxLayout()
        size_row.setContentsMargins(0, 0, 0, 0)
        size_row.addWidget(QLabel("ROI size: depth"))
        self._size_depth, self._size_width = QDoubleSpinBox(), QDoubleSpinBox()
        for sb, tip in ((self._size_depth, "ROI depth extent (cm)"),
                        (self._size_width, "ROI width (cm), across the beam lines at mid-depth (the arc on a "
                                           "curvilinear probe)")):
            sb.setRange(0.1, 30.0)
            sb.setDecimals(1)
            sb.setSingleStep(0.1)
            sb.setSuffix(" cm")
            sb.setValue(3.0)
            sb.setKeyboardTracking(False)              # apply on Enter / arrows, not on every key
            sb.setToolTip(tip + ". Type a size or use the arrows: the ROI is resized about its centre (created in "
                          "the middle of the image if none is drawn).")
            sb.valueChanged.connect(lambda _v: self._on_size_box())
        size_row.addWidget(self._size_depth)
        size_row.addWidget(QLabel("\u00d7 width"))
        size_row.addWidget(self._size_width)
        size_row.addStretch()
        draw.addLayout(size_row)
        self._place_at_size = QPushButton(f"Fixed size: click to place a {self._box_name.lower()}")
        self._place_at_size.setCheckable(True)
        self._place_at_size.setStyleSheet(TOGGLE_STYLE)
        self._place_at_size.setToolTip(f"On: the ROI keeps the size above. A click on the B-mode places a "
                                       f"{self._box_name.lower()} of that size centred there; dragging it moves it "
                                       "and it keeps that size. Type a new size in the boxes to change it. Off: drag "
                                       "a box of any size.")
        self._place_at_size.toggled.connect(lambda _on: self._on_tool(self._tool()))
        draw.addWidget(self._place_at_size)

        self._info = results_box()
        side.addWidget(self._info)
        self._error = error_label()
        side.addWidget(self._error)
        side.addStretch(1)
        self._accept_button = QPushButton("Accept ROI")
        self._back_button = QPushButton("‹  Back: segmentation type")
        self._accept_button.clicked.connect(self._on_accept)
        self._back_button.clicked.connect(self.back_requested.emit)
        side.addWidget(self._accept_button)
        side.addWidget(self._back_button)
        scroll = QScrollArea()
        scroll.setWidget(side_frame)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(SIDEBAR_WIDTH + 20)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        root.addWidget(scroll)

        main = QVBoxLayout()
        self._header = QLabel()
        self._header.setTextFormat(Qt.TextFormat.RichText)
        self._header.setWordWrap(True)
        self._header.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self._header.setStyleSheet(f"color: {TEXT}; font-size: 14px; padding: 4px 12px;")
        self._header.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        main.addWidget(self._header)
        main.addWidget(self._build_display_row(), 0, Qt.AlignmentFlag.AlignHCenter)
        self._fig = Figure(facecolor=BG)
        self._canvas = FigureCanvas(self._fig)
        self._zoom = WheelZoom(self._canvas, lambda: getattr(self, "_ax", None))   # scroll: zoom; right-click: all
        self._canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        main.addWidget(self._canvas, 1)
        main.addWidget(self._build_frame_panel())
        root.addLayout(main, 1)
        self._build_plot()
        self._canvas.mpl_connect("button_press_event", self._on_press)
        self._canvas.mpl_connect("motion_notify_event", self._on_motion)
        self._canvas.mpl_connect("button_release_event", self._on_release)
        self._canvas.mpl_connect("key_press_event", self._on_key)
        self._method.currentIndexChanged.connect(lambda _i: self._schedule_spectrum())
        self._canvas.mpl_connect("resize_event", lambda _e: self._match_heights())
        self._on_tool("box")

    def _build_bandpass_section(self, side) -> None:
        current = getattr(self._image, "rf_bandpass", None)
        fs = float(getattr(self._image, "sampling_frequency", 0) or 0) / 1e6
        nyquist = fs / 2 if fs > 0 else 100.0
        sec = CollapsibleSection("RF band-pass filter", "Butterworth band-pass on the RF before the spectra and the "
                                                        "analysis (e.g. to suppress coverslip artifacts)",
                                 opened=current is not None)
        side.addWidget(sec)
        self._bp_on = QCheckBox("Butterworth band-pass on the RF")
        self._bp_on.setToolTip("Filter every beam line of the RF (zero-phase: forward and backward, no depth shift) "
                               "before the ROI spectra here, Measured from the Data and the analysis. Applied when "
                               "you accept the ROI and saved in the ROI file.")
        sec.body.addWidget(self._bp_on)
        form = QFormLayout()
        self._bp_low, self._bp_high = QDoubleSpinBox(), QDoubleSpinBox()
        for sb, value, tip in ((self._bp_low, 5.0, "Lower cut-off, MHz (-6 dB after the forward and backward passes)"),
                               (self._bp_high, min(30.0, round(0.9 * nyquist, 1)),
                                "Upper cut-off, MHz (-6 dB after the forward and backward passes); below Nyquist "
                                f"({nyquist:.1f} MHz)")):
            sb.setRange(0.1, max(0.2, nyquist - 0.1))
            sb.setDecimals(1)
            sb.setSingleStep(0.5)
            sb.setSuffix(" MHz")
            sb.setKeyboardTracking(False)
            sb.setValue(value)
            sb.setToolTip(tip)
        self._bp_order = QSpinBox()
        self._bp_order.setRange(1, 10)
        self._bp_order.setValue(4)
        self._bp_order.setToolTip("Butterworth order (per pass; run forward and backward, so the roll-off is "
                                  "twice as steep). Higher = sharper edges, more ringing.")
        form.addRow("Low:", self._bp_low)
        form.addRow("High:", self._bp_high)
        form.addRow("Order:", self._bp_order)
        sec.body.addLayout(form)
        self._bp_ref = QCheckBox("Also filter the reference (recommended)")
        self._bp_ref.setChecked(True)
        self._bp_ref.setToolTip("Filter the reference phantom RF with the same filter, so the filter cancels in the "
                                "sample / reference spectral ratio. Filtering the sample only biases attenuation "
                                "and backscatter near the cut-offs.")
        sec.body.addWidget(self._bp_ref)
        sec.body.addWidget(hint("The B-mode, vessel outlines and ROI Spectra show the filtered RF (dashed line: the "
                                "filter response). Energy inside the pass band is not removed."))
        self._bp_box = results_box()
        sec.body.addWidget(self._bp_box)
        if current is not None:
            self._set_bandpass_controls(current)
        for w in (self._bp_on, self._bp_ref):
            w.toggled.connect(lambda _v: self._on_bandpass_changed())
        for w in (self._bp_low, self._bp_high, self._bp_order):
            w.valueChanged.connect(lambda _v: self._on_bandpass_changed())
        self._on_bandpass_changed(schedule=False)

    def _set_bandpass_controls(self, bp: Optional[RfBandpass]) -> None:
        widgets = (self._bp_on, self._bp_low, self._bp_high, self._bp_order, self._bp_ref)
        for w in widgets:
            w.blockSignals(True)
        self._bp_on.setChecked(bp is not None)
        if bp is not None:
            self._bp_low.setValue(bp.low_mhz)
            self._bp_high.setValue(bp.high_mhz)
            self._bp_order.setValue(bp.order)
            self._bp_ref.setChecked(bp.reference)
        for w in widgets:
            w.blockSignals(False)
        self._on_bandpass_changed()

    def _bandpass(self) -> Optional[RfBandpass]:
        """The band-pass set on the screen (None: off). Raises ValueError for invalid cut-offs."""
        if not self._bp_on.isChecked():
            return None
        bp = RfBandpass(self._bp_low.value(), self._bp_high.value(), self._bp_order.value(), self._bp_ref.isChecked())
        bp.sos(float(getattr(self._image, "sampling_frequency", 0) or 0) / 1e6)     # validate
        return bp

    def _on_bandpass_changed(self, schedule: bool = True) -> None:
        on = self._bp_on.isChecked()
        for w in (self._bp_low, self._bp_high, self._bp_order, self._bp_ref):
            w.setEnabled(on)
        try:
            bp = self._bandpass()
            self._bp_box.setText(f"<span style='color:{MUTED}'>{bp.describe()}</span>" if bp else
                                 f"<span style='color:{MUTED}'>Off: the RF is used as loaded.</span>")
        except ValueError as e:
            self._bp_box.setText(f"<span style='color:{UNUSABLE}'>{e}</span>")
        bp = self._preview_bandpass()
        if bp != self._display_bp:                         # the B-mode and vessel outlines follow the filter
            self._display_bp, self._bp_gen = bp, self._bp_gen + 1
            self._bmodes.clear()
            self._vessel_maps.clear()
            if hasattr(self, "_mesh"):
                self._mesh.set_array(self._bmode(self._frame))
                self._update_vessels()
        if schedule:
            self._schedule_spectrum()

    def _build_display_row(self) -> QWidget:
        """Above the B-mode (display only, as Guided ROI): brightness / contrast, Reset, vessel outlines."""
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        def slider(lo, hi, value, tip):
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(lo, hi)
            sl.setValue(value)
            sl.setFixedWidth(130)
            sl.setToolTip(tip)
            sl.valueChanged.connect(lambda _v: self._apply_bmode_display())
            return sl

        self._bright_slider = slider(-30, 30, 0, "B-mode brightness: shifts the gray scale (dB). Right: brighter.")
        self._contrast_slider = slider(20, 100, BMODE_DR_DEFAULT,
                                       "B-mode contrast: the dynamic range shown (dB). Left: more contrast.")
        for text, sl in (("B-mode brightness", self._bright_slider), ("Contrast", self._contrast_slider)):
            lay.addWidget(QLabel(text))
            lay.addWidget(sl)
            lay.addSpacing(10)
        self._display_label = QLabel()
        self._display_label.setStyleSheet(f"color: {MUTED};")
        lay.addWidget(self._display_label)
        reset = QPushButton("Reset")
        reset.setStyleSheet(TOGGLE_STYLE)
        reset.setToolTip(f"Brightness 0 dB, dynamic range {BMODE_DR_DEFAULT} dB")
        reset.clicked.connect(lambda: (self._bright_slider.setValue(0),
                                       self._contrast_slider.setValue(BMODE_DR_DEFAULT)))
        lay.addWidget(reset)
        lay.addSpacing(16)
        self._vessel_outline_button = QPushButton("Vessel outlines")
        self._vessel_outline_button.setCheckable(True)
        self._vessel_outline_button.setChecked(True)
        self._vessel_outline_button.setStyleSheet(TOGGLE_STYLE)
        self._vessel_outline_button.setToolTip("Show or hide the possible-vessel outlines on the B-mode. Display only: "
                                               "the vessel check still counts (turn it off with the box in the left "
                                               "panel)")
        self._vessel_outline_button.toggled.connect(lambda _on: self._update_vessels())
        lay.addWidget(self._vessel_outline_button)
        self._update_display_label()
        return row

    def _update_display_label(self) -> None:
        top = -float(self._bright_slider.value())
        self._display_label.setText(f"{top - self._contrast_slider.value():g} to {top:g} dB")

    def _apply_bmode_display(self) -> None:
        """B-mode gray scale from the brightness (top, dB) and contrast (dynamic range, dB) sliders."""
        top = -float(self._bright_slider.value())
        self._update_display_label()
        if getattr(self, "_mesh", None) is not None:
            self._mesh.set_clim(top - self._contrast_slider.value(), top)
            self._canvas.draw_idle()

    def _build_frame_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("framePanel")
        panel.setStyleSheet("QFrame#framePanel { border: 1px solid rgb(90, 90, 90); border-radius: 6px; }")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(10, 6, 10, 6)
        head = QHBoxLayout()
        title = QLabel("Cine Frames")
        tf = title.font()
        tf.setBold(True)
        tf.setPointSize(tf.pointSize() + 2)
        title.setFont(tf)
        sq = "&#9632;"
        key = QLabel(f"<span style='color:{HAS_ROI}'>{sq}</span> has an ROI (analysed) &nbsp; "
                     f"<span style='color:{UNUSABLE}'>{sq}</span> left out &nbsp; "
                     f"<span style='color:#5a5a5a'>{sq}</span> no ROI &nbsp; "
                     f"<span style='color:{OWN_ROI}'>&#9473;</span> its own ROI")
        head.addWidget(title)
        head.addSpacing(14)
        head.addWidget(key)
        head.addStretch(1)
        lay.addLayout(head)
        self._frame_label = QLabel()
        self._frame_label.setWordWrap(True)
        lay.addWidget(self._frame_label)
        self._strip = RoiFrameStrip(self._n)
        self._strip.frame_clicked.connect(self._set_frame)
        lay.addWidget(self._strip)
        nav = QHBoxLayout()
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, max(0, self._n - 1))
        self._slider.valueChanged.connect(self._set_frame)
        prev_b, next_b = QPushButton("◀"), QPushButton("▶")
        for b, step, tip in ((prev_b, -1, "Previous frame (Left arrow)"), (next_b, 1, "Next frame (Right arrow)")):
            b.setFixedWidth(36)
            b.setToolTip(tip)
            b.setAutoRepeat(True)
            b.setAutoRepeatDelay(400)
            b.setAutoRepeatInterval(150)
            b.clicked.connect(lambda _c, s=step: self._step(s))
        nav.addWidget(prev_b)
        nav.addWidget(self._slider, 1)
        nav.addWidget(next_b)
        lay.addLayout(nav)
        ctl = QHBoxLayout()
        ctl.addWidget(QLabel("ROI changes apply to:"))
        self._scope_group = QButtonGroup(panel)
        self._scope_group.setExclusive(True)
        self._scope_buttons = {}
        for key_, text, tip in SCOPES:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setStyleSheet(TOGGLE_STYLE)
            b.setToolTip(tip)
            self._scope_group.addButton(b)
            self._scope_buttons[key_] = b
            ctl.addWidget(b)
        self._scope_buttons["all"].setChecked(True)
        self._same_button = QPushButton("Same ROI on all frames")
        self._same_button.setToolTip("Use the ROI shown on every frame (drops the frames' own ROIs)")
        self._same_button.clicked.connect(self._same_on_all)
        ctl.addSpacing(8)
        ctl.addWidget(self._same_button)
        ctl.addStretch(1)
        self._use_button = QPushButton()
        self._use_button.setMinimumWidth(200)
        self._use_button.setToolTip("Leave the frame shown out of the analysis (its ROI is kept), or use it again")
        self._use_button.clicked.connect(self._toggle_use)
        ctl.addWidget(self._use_button)
        lay.addLayout(ctl)
        if self._n <= 1:          # hide only (shown before it is in a layout it flashes up as a window)
            panel.hide()
        return panel

    def _bmode(self, f: int) -> np.ndarray:
        """B-mode (dB) of frame f on the beam-line grid, decimated for drawing (as Guided ROI); cached. Without a
        band-pass on the screen: the display B-mode (the scanner's own image); with one: the band-passed RF with
        the removed TGC put back, so the filter's effect shows."""
        if f not in self._bmodes:
            if self._display_bp is None:
                self._bmodes[f] = display_bmode_db(self._image, f)[::self._d]
            else:
                self._bmodes[f] = bmode_db_as_recorded(self._image, self._display_rf(f), f)[::self._d]
        return self._bmodes[f]

    def _display_rf(self, f: int, bp: Optional[RfBandpass] = "shown") -> np.ndarray:
        """RF of frame f as shown: band-passed with the filter set on the screen (the B-mode, vessel outlines)."""
        bp = self._display_bp if bp == "shown" else bp
        rf = self._rf[f] if self._rf.ndim == 3 else self._rf
        if bp is None:
            return rf
        return bandpass_rf(rf, bp.sos(float(getattr(self._image, "sampling_frequency", 0) or 0) / 1e6))

    def _build_plot(self) -> None:
        self._fig.clear()
        gs = self._fig.add_gridspec(2, 1, height_ratios=[3.0, 1.25], hspace=0.32, left=0.07, right=0.80, top=0.97,
                                    bottom=0.08)
        ax = self._fig.add_subplot(gs[0])
        self._ax = ax
        self._ax_s = self._fig.add_subplot(gs[1])
        self._style_spectrum_axes()
        d = self._d
        self._mesh = ax.pcolormesh(self._lateral[::d] * CM, self._axial[::d] * CM, self._bmode(0), cmap="gray",
                                   vmin=-60, vmax=0, shading="nearest", rasterized=True)
        style_axes(ax, None, "Lateral (cm)", "Depth (cm)")
        ax.set_facecolor(IMAGE_BG)
        ax.grid(False)
        stroke = [patheffects.withStroke(linewidth=4.5, foreground="black")]       # as Guided ROI's outline
        (self._outline,) = ax.plot([], [], color=ROI_YELLOW, linewidth=2.5, path_effects=stroke)
        (self._windows_line,) = ax.plot([], [], color=WINDOWS_USED, linewidth=1.6, linestyle="--", zorder=4)
        self._windows_line.set_visible(False)        # (the analysis windows are shown on Measured from the Data)
        ax.plot([], [], color=ROI_YELLOW, linewidth=2.5, label="ROI")
        self._vessel_proxy = ax.fill([], [], facecolor=VESSEL, alpha=0.35, edgecolor=VESSEL, linewidth=1.3,
                                     label=f"Possible vessel: \u2265 {abs(VESSEL_DB_DEFAULT):g} dB darker than "
                                           "surroundings")[0]
        self._bmode_legend()
        (self._draft_line,) = ax.plot([], [], color=DRAFT, linewidth=2.0)
        (self._draft_pts,) = ax.plot([], [], "o", color=DRAFT, markersize=5, markeredgecolor="black")
        ax.set_aspect("equal", adjustable="box")
        bottom = probe_at_bottom(self._image)          # shown as the loader shows it (tilt 180: probe at the bottom)
        ax.set_xlim(float(np.nanmin(self._lateral)) * CM, float(np.nanmax(self._lateral)) * CM)
        ax.set_ylim(*depth_lim(float(min(np.nanmin(self._axial), 0)) * CM, float(np.nanmax(self._axial)) * CM, bottom))
        self._selector = RectangleSelector(          # the same box as Guided ROI
            ax, self._on_box, useblit=True, button=[1], minspanx=0.05, minspany=0.05, spancoords="data",
            interactive=True, drag_from_anywhere=True,   # drag inside the box to move it
            props=dict(edgecolor="white", facecolor="none", linewidth=1, linestyle="--"))

    # ------------------------------------------------------------------ ROIs per frame
    def _roi_for(self, f: int) -> Optional[_Roi]:
        return self._rois[f] if f in self._rois else self._base

    def _apply(self, roi: Optional[_Roi]) -> None:
        """New / moved / cleared ROI on the frames the scope gives."""
        scope = self._scope() if self._n > 1 else "all"
        if scope == "all":
            self._base, self._rois = roi, {}
        elif scope == "frame":
            self._rois[self._frame] = roi
        else:
            for g in range(self._frame, self._n):
                self._rois[g] = roi
        self._rois = {g: r for g, r in self._rois.items() if not _same(r, self._base)}
        self._changed = True
        self._stack_saved = None
        self._refresh()

    def _same_on_all(self) -> None:
        roi = self._roi_for(self._frame)
        if roi is None:
            self._show_error("Draw an ROI on this frame first.")
            return
        self._base, self._rois = roi, {}
        self._changed = True
        self._stack_saved = None
        self._refresh()

    def _clear_roi(self) -> None:
        self._draft = []
        self._apply(None)

    def _frames_with_roi(self) -> list:
        """The frames analysed: an ROI and not left out."""
        return [f for f in range(self._n) if self._roi_for(f) is not None and f not in self._left_out]

    def _toggle_use(self) -> None:
        f = self._frame
        if f in self._left_out:
            self._left_out.discard(f)
        else:
            self._left_out.add(f)
        self._changed = True
        self._stack_saved = None
        self._refresh()

    def _update_use_button(self) -> None:
        num = self._numbers[self._frame] if self._frame < len(self._numbers) else self._frame + 1
        if self._roi_for(self._frame) is None:
            self._use_button.setText(f"Frame {num}: no ROI")
            self._use_button.setStyleSheet(PENDING_STYLE)
            self._use_button.setEnabled(False)
        elif self._frame in self._left_out:
            self._use_button.setText(f"Use frame {num}")
            self._use_button.setStyleSheet(USE_STYLE)
            self._use_button.setEnabled(True)
        else:
            self._use_button.setText(f"Leave out frame {num}")
            self._use_button.setStyleSheet(LEAVE_OUT_STYLE)
            self._use_button.setEnabled(True)

    # ------------------------------------------------------------------ display
    def _set_frame(self, f: int) -> None:
        f = int(np.clip(f, 0, self._n - 1))
        self._frame = f
        if self._slider.value() != f:
            self._slider.blockSignals(True)
            self._slider.setValue(f)
            self._slider.blockSignals(False)
        self._mesh.set_array(self._bmode(f))
        self._update_vessels()
        self._refresh()

    def _step(self, d: int) -> None:
        self._set_frame(self._frame + d)

    def _refresh(self) -> None:
        roi = self._roi_for(self._frame)
        if roi is not None:
            c = np.vstack([roi.outline, roi.outline[:1]]) * CM
            self._outline.set_data(c[:, 0], c[:, 1])
        else:
            self._outline.set_data([], [])
        self._update_roi_colour()
        self._sync_selector()
        self._sync_size_boxes()
        self._draw_draft()
        has = self._frames_with_roi()
        self._strip.has_roi = set(has)
        self._strip.left_out = {f for f in self._left_out if self._roi_for(f) is not None}
        self._strip.own = {f for f, r in self._rois.items() if r is not None}
        self._update_use_button()
        self._strip.current = self._frame
        self._strip.update()
        num = self._numbers[self._frame] if self._frame < len(self._numbers) else self._frame + 1
        state = ("no ROI" if roi is None else "left out" if self._frame in self._left_out
                 else "its own ROI" if self._frame in self._rois
                 else "the ROI on all frames" if not self._rois else "the common ROI")
        self._frame_label.setText(f"Showing: frame <b>{num}</b> ({self._frame + 1} of {self._n} held) &nbsp; {state}")
        self._update_info(has)
        self._schedule_spectrum()
        self._canvas.draw_idle()

    # ------------------------------------------------------------------ possible vessels (as Guided ROI)
    def _vessel_db(self) -> float:
        """Possible vessel if the darkest line mean is below this (dB vs the surrounding tissue)."""
        return self._vessel_slider.value() / 2

    def _vessel_label_text(self) -> str:
        return f"Possible vessel (\u2265 {-self._vessel_db():.1f} dB darker)"

    def _update_vessel_label(self) -> None:
        self._vessel_label.setText(f"Possible vessel: darker than the tissue around it by "
                                   f"<b>{-self._vessel_db():.1f} dB</b> or more")
        self._vessel_proxy.set_label(self._vessel_label_text())

    def _bmode_legend(self) -> None:
        handles = [h for h in self._ax.get_lines() + self._ax.patches if h.get_label() and
                   not h.get_label().startswith("_")]
        if not self._vessel_outline_button.isChecked():
            handles = [h for h in handles if h is not self._vessel_proxy]
        style_legend(self._ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8,
                                     borderaxespad=0.0))

    def _vessel_mask(self, frame: int = None):
        """Possible-vessel mask (RF grid) of a frame at the slider's threshold; None if not built yet / failed."""
        frame = self._frame if frame is None else frame
        vm = self._vessel_maps.get(frame)
        if vm is None:
            return None
        key = (frame, self._vessel_db())
        cache = self.__dict__.setdefault("_vmask_cache", {})
        if key not in cache:
            try:
                cache.clear() if len(cache) > 24 else None
                cache[key] = vm.mask(self._vessel_db())
            except Exception:
                cache[key] = None
        return cache[key]

    def _roi_inside(self, roi):
        """The ROI on the RF grid (bool mask), cached per ROI."""
        cache = self.__dict__.setdefault("_inside_cache", {})
        if id(roi) not in cache:
            if roi.kind == "box":
                m = np.zeros(self._axial.shape, bool)
                (r1, r2), (l1, l2) = roi.sector.rows, roi.sector.lines
                m[r1:r2 + 1, l1:l2 + 1] = True
            else:
                m = MplPath(roi.outline).contains_points(
                    np.column_stack([self._lateral.ravel(), self._axial.ravel()])).reshape(self._axial.shape)
            if len(cache) > 8:
                cache.clear()
            cache[id(roi)] = (roi, m)                       # keep the ROI alive while its id is a key
        return cache[id(roi)][1]

    def _used_region(self, roi) -> np.ndarray:
        """The RF-grid region the spectra use (the windows inside the ROI: the orange outline); the ROI itself until
        the window size is known."""
        tiles = self._tiles(roi)
        if tiles is not None and tiles:
            w = self._win
            return tiles_mask(tiles, w["n_ax"], w["n_lines"], self._axial.shape)
        segs = self._segments(roi) if self._win_error else None
        if segs:
            return segments_mask(segs, self._axial.shape)
        return self._roi_inside(roi)

    def _vessel_share(self, roi):
        """Share of the ROI that is possible vessel (None if not ready). Information only (no limit)."""
        if roi is None:
            return None
        mask = self._vessel_mask()
        if mask is None:
            return None
        inside = self._roi_inside(roi)
        n = int(inside.sum())
        return float((mask & inside).sum() / n) if n else 0.0

    def _vessel_line(self, roi) -> str:
        if self._vessel_maps.get(self._frame, 0) is None:
            return f"<span style='color:{MUTED}'>Possible vessel: not available</span>"
        share = self._vessel_share(roi)
        if share is None:
            return f"<span style='color:{MUTED}'>Possible vessel: checking...</span>"
        if share <= 0:
            return "Possible vessel: none"
        pct = "&lt;1%" if share < 0.005 else f"{share:.0%}"
        return f"Possible vessel: {pct} of the ROI"                 # information only (no limit)

    def _update_roi_colour(self) -> None:
        """ROI outline: always yellow (Manual ROI has no pass / fail checks)."""
        self._outline.set_color(ROI_YELLOW)

    def _update_vessels(self) -> None:
        """Vessel outlines of the frame shown (the line filtering cached per frame, built in the background), the
        ROI's vessel share and colour."""
        for art in self._vessel_artists:
            try:
                art.remove()
            except Exception:
                pass
        self._vessel_artists = []
        if hasattr(self, "_vessel_proxy"):
            self._update_vessel_label()
            self._bmode_legend()
        if self._frame not in self._vessel_maps:
            self._start_vessel_map()
        mask = self._vessel_mask()
        if not self._vessel_outline_button.isChecked():
            mask = None                                # outlines hidden (display only: the vessel check still runs)
        if mask is not None and mask.any():
            d = self._d
            x, z, m = self._lateral[::d] * CM, self._axial[::d] * CM, mask[::d].astype(float)
            self._vessel_artists.append(self._ax.contourf(x, z, m, [0.5, 1.5], colors=[VESSEL], alpha=0.22))
            self._vessel_artists.append(self._ax.contour(x, z, m, [0.5], colors=[VESSEL], linewidths=1.3))
        self._update_roi_colour()
        if hasattr(self, "_info"):
            self._update_info(self._frames_with_roi())
        self._canvas.draw_idle()

    def _start_vessel_map(self) -> None:
        if getattr(self, "_shut_down", False):
            return
        if self._vessel_worker is not None and self._vessel_worker.isRunning():
            return                                          # _on_vessels starts the one for the new frame
        frame, bp, gen = self._frame, self._display_bp, self._bp_gen
        axial, lateral = self._axial, self._lateral
        if not hasattr(self, "_speckle_mm"):
            from src.qus.seg_loading.guided_roi.views.roi_band_page import reference_speckle_mm
            self._speckle_mm = reference_speckle_mm(self._image)
        speckle = self._speckle_mm

        def build():
            from src.qus.seg_loading.guided_roi.bmode_mask import DarkVesselMap
            rf = self._display_rf(frame, bp)               # band-passed as the B-mode shown
            # TGC put back: the vessel guide is tuned on RF as recorded
            return frame, DarkVesselMap(bmode_db_as_recorded(self._image, rf, frame), axial, lateral,
                                        speckle_mm=speckle), gen

        self._vessel_worker = Worker(build, self)
        self._vessel_worker.done.connect(self._on_vessels)
        self._vessel_worker.failed.connect(lambda _e, f=frame: self._on_vessels((f, None)))
        self._vessel_worker.start()

    def _on_vessels(self, result) -> None:
        frame, vm = result[:2]
        if len(result) > 2 and result[2] != self._bp_gen:   # built for a band-pass no longer shown
            self._update_vessels()                          # (starts the one for the filter shown)
            return
        self._vessel_maps[frame] = vm
        while len(self._vessel_maps) > 12:                  # keep the last few frames
            self._vessel_maps.pop(next(iter(self._vessel_maps)))
        self._update_vessels()

    # ------------------------------------------------------------------ quick spectrum check (always on)
    def _style_spectrum_axes(self, title: str = "ROI Spectra", color: str = TEXT) -> None:
        ax = self._ax_s
        style_axes(ax, None, "Frequency (MHz)", "Power (dB re peak)")
        ax.set_title(title.replace("\n", ": "), color=color, fontsize=10)

    def _rf_block(self, roi) -> Optional[tuple]:
        """RF sample rows and beam lines (inclusive) the ROI covers: a fan / rectangle exactly, a shape its
        bounding rows and lines."""
        if roi is None:
            return None
        if roi.kind == "box":
            return tuple(roi.sector.rows), tuple(roi.sector.lines)
        key = id(roi)
        cache = self.__dict__.setdefault("_block_cache", {})
        if key not in cache:
            inside = MplPath(roi.outline).contains_points(np.column_stack([self._lateral.ravel(),
                                                                           self._axial.ravel()]))
            r, c = np.nonzero(inside.reshape(self._axial.shape))
            cache.clear()
            cache[key] = None if r.size == 0 else ((int(r.min()), int(r.max())), (int(c.min()), int(c.max())))
        return cache[key]

    # ---- analysis-size windows (rectangular, fitted inside the ROI)
    def _start_window_size(self) -> None:
        """Window size as Guided ROI: from the correlation lengths on the reference phantom (probe preset), over the
        depths the preset allows; computed once in the background."""
        image = self._image

        def work():
            from engines.qus.quantus.seg_loading.correlation_length import correlation_lengths_from_image
            from src.qus.seg_loading.guided_roi.probe import detect_probe_preset
            from src.qus.seg_loading.guided_roi.windows import window_depth_range, window_over_depths
            preset = detect_probe_preset(image)
            result = correlation_lengths_from_image(image, source="phantom", preset=preset)
            w = window_over_depths(result, window_depth_range(None, preset))
            return float(w["ax_window_mm"]), float(w["lat_window_mm"]), preset

        self._win, self._win_error = None, None
        self._win_worker = Worker(work, self)
        self._win_worker.done.connect(self._on_window_size)
        self._win_worker.failed.connect(lambda e: self._on_window_size(None, e))
        self._win_worker.start()

    def _on_window_size(self, res, error=None) -> None:
        if res is None or not all(np.isfinite(res[:2])) or min(res[:2]) <= 0:
            self._win_error = str(error or "no window from the correlation lengths")
            self._win = None
        else:
            ax_mm, lat_mm, preset = res
            dz = float(np.nanmedian(np.diff(self._axial[:, self._axial.shape[1] // 2])))
            mid = self._axial.shape[0] // 2
            dx = float(np.nanmedian(np.abs(np.diff(self._lateral[mid]))))
            n_ax = max(16, int(round(ax_mm / dz)) | 1)              # odd number of samples
            n_lines = max(1, int(round(lat_mm / dx)))
            self._win = dict(ax_mm=ax_mm, lat_mm=lat_mm, n_ax=n_ax, n_lines=n_lines,
                             step_ax=max(1, int(round(0.25 * n_ax))),   # 75% axial overlap (as Guided ROI)
                             step_lines=max(1, int(round(n_lines / 2))),  # half-block steps (as Guided ROI)
                             source=f"correlation lengths, {preset} preset" if preset else "correlation lengths")
        self._tile_cache = {}
        self._refresh()

    def _tiles(self, roi):
        """Top-left (row, line) of the analysis-size windows lying entirely inside the ROI; None until the window
        size is known (or if it could not be found: then each line's depths inside the ROI are used)."""
        if roi is None or self._win is None:
            return None
        cache = self.__dict__.setdefault("_tile_cache", {})
        if id(roi) not in cache:
            if len(cache) > 8:
                cache.clear()
            w = self._win
            cache[id(roi)] = (roi, tuple(tile_windows(self._roi_inside(roi), w["n_ax"], w["n_lines"], w["step_ax"],
                                                      w["step_lines"])))
        return cache[id(roi)][1]

    def _segments(self, roi):
        """Drawn shape: (line, first row, last row) of the depths inside it on each beam line (the spectra's windows,
        inside the ROI); cached per ROI. None for a fan / rectangle (its whole rows x lines)."""
        if roi is None or roi.kind == "box":
            return None
        cache = self.__dict__.setdefault("_seg_cache", {})
        if id(roi) not in cache:
            if len(cache) > 8:
                cache.clear()
            cache[id(roi)] = (roi, tuple(inside_segments(self._roi_inside(roi))))
        return cache[id(roi)][1]

    def _spectrum_key(self):
        roi = self._roi_for(self._frame)
        block = self._rf_block(roi)
        if block is None:
            return None
        bp = self._preview_bandpass()
        if self._win is not None:
            w = self._win
            return (self._frame, ("tiles", (self._tiles(roi), w["n_ax"], w["n_lines"])), self._method.currentData(),
                    bp)
        if self._win_error is None:
            return ("waiting",)                        # window size still being computed
        segs = self._segments(roi)
        return (self._frame, ("box", block) if segs is None else ("segments", segs), self._method.currentData(), bp)

    def _preview_bandpass(self) -> Optional[RfBandpass]:
        """The band-pass for the spectra preview (None: off or invalid; the filter section shows the error)."""
        if not hasattr(self, "_bp_on"):
            return None
        try:
            return self._bandpass()
        except ValueError:
            return None

    def _filtered_reference(self, bp: Optional[RfBandpass], fs_mhz: float) -> np.ndarray:
        """Reference frames for the preview, band-passed as on Accept (cached per filter; runs in the worker)."""
        ref = self._reference_frames()
        if bp is None or not bp.reference:
            return ref
        cache = self.__dict__.setdefault("_ref_filtered", {})
        if bp not in cache:
            cache.clear()
            cache[bp] = bandpass_rf(ref, bp.sos(fs_mhz))
        return cache[bp]

    def _schedule_spectrum(self) -> None:
        """Recompute the ROI spectra shortly after the ROI / frame / method stops changing."""
        if not hasattr(self, "_method"):
            return
        if not hasattr(self, "_spec_timer"):
            self._spec_timer = QTimer(self)
            self._spec_timer.setSingleShot(True)
            self._spec_timer.setInterval(250)
            self._spec_timer.timeout.connect(self._run_spectrum)
        key = self._spectrum_key()
        if key == getattr(self, "_spec_key", "unset"):
            return
        if key is None:
            self._spec_key, self._spec = None, None
            self._draw_spectrum()
            return
        self._spec_timer.start()

    def _run_spectrum(self) -> None:
        if getattr(self, "_shut_down", False):
            return
        key = self._spectrum_key()
        if key is None or key == getattr(self, "_spec_key", "unset"):
            return
        if getattr(self, "_spec_worker", None) is not None and self._spec_worker.isRunning():
            self._spec_timer.start()                       # one at a time: try again shortly
            return
        if key[0] == "waiting":
            self._spec_box.setText(f"<span style='color:{MUTED}'>Computing window sizes...</span>")
            return
        frame, (kind, region), method, bp = key
        rf = self._rf                                      # as loaded; the band-pass (if on) is applied below
        raw = rf[frame] if rf.ndim == 3 else rf
        fs = float(getattr(self._image, "sampling_frequency", 0) or 0) / 1e6
        from src.qus.seg_loading.guided_roi.probe import known_spectral_nulls
        avoid = known_spectral_nulls(self._image)
        self._spec_box.setText(f"<span style='color:{MUTED}'>Computing the ROI spectra...</span>")

        def inputs():                                      # (worker thread) whole beam lines filtered, then the ROI
            smp = raw if bp is None else bandpass_rf(raw, bp.sos(fs))
            return smp, self._filtered_reference(bp, fs)

        passband = None if bp is None else {**bp.as_dict(), "fs_mhz": fs}   # band edges: corrected, inside it
        if kind == "tiles":
            tiles, n_ax, n_lines = region
            run = lambda: quick_spectra_tiles(*inputs(), tiles, n_ax, n_lines, fs, method, avoid_freq=avoid,
                                              passband=passband)
        else:
            if kind == "box":
                (rows, lines), segs = region, None
            else:
                rows = lines = None
                segs = region
            run = lambda: quick_spectra(*inputs(), rows, lines, fs, method, avoid_freq=avoid, segments=segs,
                                        passband=passband)
        self._spec_worker = Worker(run, self)
        self._spec_worker.done.connect(lambda res, k=key: self._on_spectrum(k, res))
        self._spec_worker.failed.connect(lambda e, k=key: self._on_spectrum(k, None, e))
        self._spec_worker.start()

    def _reference_frames(self) -> np.ndarray:
        if getattr(self, "_ref_frames", None) is None:
            self._ref_frames = unfiltered_phantom_frames(self._image)   # as loaded (band-pass applied per filter)
        return self._ref_frames

    def _on_spectrum(self, key, res, error=None) -> None:
        self._spec_key, self._spec, self._spec_error = key, res, error
        self._draw_spectrum()
        self._update_roi_colour()
        if key != self._spectrum_key():                    # changed meanwhile
            self._schedule_spectrum()

    def _draw_spectrum(self) -> None:
        ax = self._ax_s
        ax.clear()
        q = getattr(self, "_spec", None)
        if q is None:
            err = getattr(self, "_spec_error", None)
            self._style_spectrum_axes()
            self._spec_box.setText("Draw an ROI to see its spectra." if self._spectrum_key() is None
                                   else f"<span style='color:{UNUSABLE}'>No spectra: {err}</span>" if err else "")
            self._match_heights()
            self._canvas.draw_idle()
            return
        f = q.freq_mhz
        ax.plot(f, q.sample_db, color=SAMPLE_COLOR, linewidth=1.3, label="Sample (frame shown)")
        ax.plot(f, q.reference_db, color=REFERENCE_COLOR, linewidth=1.3,
                label=f"Reference ({q.n_reference_frames} frames)")
        for thr, color in zip(q.thresholds_db, (SAMPLE_COLOR, REFERENCE_COLOR)):
            ax.axhline(thr, color=color, linestyle=":", linewidth=1.2)
        ax.plot([], [], color="white", linestyle=":", linewidth=1.2,
                label=f"{q.above_noise_db:g} dB above the noise floor")
        if q.valid:
            ax.axvspan(*q.band, color=BAND_COLOR, alpha=0.2, label="Analysis band")
        edges = [e for e in (*q.sample_edges, *q.reference_edges) if np.isfinite(e)]
        ax.set_xlim(0, min(f[-1], 1.5 * max(edges)) if edges else f[-1])
        floors = [v for v in q.noise_floors_db if np.isfinite(v)]
        ax.set_ylim(min(floors + list(q.thresholds_db)) - 12, 3)
        bp = self._spec_key[3] if getattr(self, "_spec_key", None) and len(self._spec_key) > 3 else None
        if bp is not None:                                 # the filter's response (0 dB = passband)
            fs = float(getattr(self._image, "sampling_frequency", 0) or 0) / 1e6
            ax.plot(f, bp.response_db(f, fs), color="white", linestyle="--", linewidth=1.0, alpha=0.8,
                    label=f"Band-pass {bp.low_mhz:g}–{bp.high_mhz:g} MHz" + ("" if bp.reference else " (sample)"))
        self._style_spectrum_axes("ROI Spectra", TEXT if q.valid else UNUSABLE)
        style_legend(ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, borderaxespad=0.0))
        (sl, sh), (rl, rh) = q.sample_edges, q.reference_edges
        label = METHOD_LABELS[q.method]
        if q.valid:
            self._spec_box.setText(
                f"<b>Analysis band</b>: {q.band[0]:.2f} – {q.band[1]:.2f} MHz<br>"
                f"<b>Center frequency</b>: {(q.band[0] + q.band[1]) / 2:.2f} MHz<br>"
                f"<span style='color:{MUTED}'>Sample {sl:.2f}–{sh:.2f}, reference {rl:.2f}–{rh:.2f} MHz "
                f"({q.above_noise_db:g} dB above noise; {label})</span>{self._windows_note()}")
        else:
            self._spec_box.setText(f"<span style='color:{UNUSABLE}'>The sample and reference bands do not overlap"
                                   f"</span><br><span style='color:{MUTED}'>Sample {sl:.2f}–{sh:.2f}, reference "
                                   f"{rl:.2f}–{rh:.2f} MHz ({label})</span>")
        self._match_heights()
        self._canvas.draw_idle()

    def _match_heights(self) -> None:
        """Spectra plot as wide as the B-mode image above it (the B-mode keeps its aspect)."""
        try:
            self._ax.apply_aspect()
            b = self._ax.get_position()
            z = self._ax_s.get_subplotspec().get_position(self._fig)
            self._ax_s.set_position([b.x0, z.y0, b.width, z.height])
        except Exception:
            pass

    def _windows_note(self) -> str:
        """Which windows the spectra use (results box)."""
        roi = self._roi_for(self._frame)
        tiles = self._tiles(roi)
        if tiles is not None:
            w = self._win
            return (f"<br><span style='color:{MUTED}'>{len(tiles)} windows of {w['ax_mm']:.1f} × {w['lat_mm']:.1f} mm "
                    f"inside the ROI ({w['source']})</span>")
        if self._win_error:
            return (f"<br><span style='color:{MUTED}'>No window size ({self._win_error}): each line's depths inside "
                    "the ROI</span>")
        return ""

    def _roi_band(self):
        """The analysis band of the frame shown, for the config step (RoiBand), or None."""
        q = getattr(self, "_spec", None)
        if q is None or not q.valid or getattr(self, "_spec_key", None) != self._spectrum_key():
            return None
        from src.qus.config_loading.roi_band import RoiBand
        return RoiBand.from_mhz(*q.band)

    def shutdown(self) -> None:
        """The page is going: ignore running computations and start no new ones (a pending spectrum timer would
        otherwise start one whose result reaches deleted widgets)."""
        self._shut_down = True
        timer = getattr(self, "_spec_timer", None)
        if timer is not None:
            timer.stop()
        stop_worker(getattr(self, "_spec_worker", None))
        stop_worker(getattr(self, "_win_worker", None))
        stop_worker(getattr(self, "_vessel_worker", None))

    def _sync_selector(self) -> None:
        """Box tool: the box handles on the frame's fan / rectangle ROI (hidden on other ROIs / none)."""
        roi = self._roi_for(self._frame)
        on = self._tool() == "box"
        self._selector.set_active(on)
        if on and roi is not None and roi.kind == "box":
            self._selector.extents = tuple(v * CM for v in roi.box)
            self._selector.set_visible(True)
        else:
            self._selector.set_visible(False)

    def _update_info(self, has: list) -> None:
        roi = self._roi_for(self._frame)
        lines = []
        if self._load and self._loaded_path is not None:
            lines.append(f"<b>File</b>: {self._loaded_path.name}" + (" (changed: saved as a new file)"
                                                                     if self._changed else ""))
        if roi is None:
            lines.append("<b>No ROI</b> on this frame")
        else:
            o = roi.outline * CM
            z0, z1 = o[:, 1].min(), o[:, 1].max()
            if roi.kind == "box":                      # as Guided ROI and the size boxes: depth along the beam,
                d_cm, w_cm = self._roi_size_cm(roi.sector)   # width = arc at mid-depth
                what = f"<b>{self._box_name} ROI {d_cm:.1f} × {w_cm:.1f} cm</b> (depth × width)"
                (r1, r2), (l1, l2) = roi.sector.rows, roi.sector.lines
                self._info.setToolTip(f"Beam lines {l1}-{l2}, samples {r1}-{r2}")
            else:
                what = f"<b>ROI {z1 - z0:.2f} × {o[:, 0].max() - o[:, 0].min():.2f} cm</b> (depth × width)"
                self._info.setToolTip("")
            lines.append(f"{what}<br>{z0:.2f}-{z1:.2f} cm deep<br>{self._vessel_line(roi)}")
        if self._n > 1:
            own = sum(1 for r in self._rois.values() if r is not None)
            lines.append(f"<b>Frames with an ROI</b>: {len(has)} of {self._n}"
                         + (f" ({own} with their own)" if own else ""))
        self._info.setText("<br>".join(lines))

    def _draw_draft(self) -> None:
        if self._draft:
            p = np.asarray(self._draft) * CM
            curve = _open_spline(p) if self._tool() == "points" else p
            self._draft_line.set_data(curve[:, 0], curve[:, 1])
            if self._tool() == "points":
                self._draft_pts.set_data(p[:, 0], p[:, 1])
            else:
                self._draft_pts.set_data([], [])
        else:
            self._draft_line.set_data([], [])
            self._draft_pts.set_data([], [])

    def _tool(self) -> str:
        return next((k for k, b in self._tool_buttons.items() if b.isChecked()), "box")

    def _scope(self) -> str:
        return next((k for k, b in self._scope_buttons.items() if b.isChecked()), "all")

    def _on_tool(self, key: str) -> None:
        self._draft = []
        self._points_row.setVisible(key == "points")
        for w in (self._size_depth, self._size_width, self._place_at_size):   # fan / rectangle only
            w.setEnabled(key == "box")
        move = " Drag inside the ROI to move it."
        text = {"box": ((f"Click the B-mode to place a {self._box_name.lower()} of the size set in the left panel; "
                         "drag inside it to move it." if self._placing_at_size() else
                         "Drag to draw a "
                         + ("fan (whole beam lines over a depth range)" if self._curved else "rectangle")
                         +
                         "; drag inside it to move it, drag its handles to resize it.")),
                "points": "Click points around the region; click the first point (or double-click, Enter) to close."
                          + move,
                "freehand": "Press and drag around the region; release to close the ROI." + move}[key]
        if self._n > 1:
            text += " Step through the frames with the bar under the image (← →)."
        text += " Scroll to zoom; right-click for the whole image."
        self._header.setText(text)
        self._refresh()

    # ------------------------------------------------------------------ box (fan / rectangle): as Guided ROI
    def _on_box(self, press, release) -> None:
        x0, x1, z0, z1 = (v / CM for v in self._selector.extents)    # plot cm -> mm
        if abs(x1 - x0) < 1e-6 or abs(z1 - z0) < 1e-6:                # a click, not a drag: keep the ROI
            self._refresh()
            return
        self._error.hide()
        if self._placing_at_size():                    # fixed size: moved / resized, it keeps the size in the boxes
            self._apply(_Roi.from_box(self._axial, self._lateral, self._fit_box((x0 + x1) / 2, (z0 + z1) / 2)))
            return
        self._apply(_Roi.from_box(self._axial, self._lateral, (x0, x1, z0, z1)))

    # ------------------------------------------------------------------ ROI size (fan / rectangle): as Guided ROI
    def _placing_at_size(self) -> bool:
        b = getattr(self, "_place_at_size", None)
        return b is not None and b.isChecked() and b.isEnabled() and self._tool() == "box"

    def _roi_size_cm(self, sector) -> tuple:
        """Depth extent and width (at mid-depth, across the beam lines: the arc on a sector probe) in cm."""
        (r1, r2), (l1, l2) = sector.rows, sector.lines
        depth = abs(sector.depth_range_mm[1] - sector.depth_range_mm[0])
        rm = (r1 + r2) // 2
        xs, zs = self._lateral[rm, l1:l2 + 1], self._axial[rm, l1:l2 + 1]
        return depth * CM, float(np.sum(np.hypot(np.diff(xs), np.diff(zs)))) * CM

    def _fit_box(self, cx: float, cz: float) -> tuple:
        """Box (x0, x1, z0, z1 mm) centred at (cx, cz) whose ROI measures the size in the size boxes (the ROI snaps
        to beam lines / samples: adjusted a few times, the closest kept)."""
        target_d, target_w = self._size_depth.value() / CM, self._size_width.value() / CM
        zmin, zmax = float(np.nanmin(self._axial)), float(np.nanmax(self._axial))
        xmin, xmax = float(np.nanmin(self._lateral)), float(np.nanmax(self._lateral))
        bw, bd, best, best_err = target_w, target_d, None, np.inf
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

    def _sync_size_boxes(self) -> None:
        """Show the frame's fan / rectangle size in the size boxes (without resizing it)."""
        roi = self._roi_for(self._frame)
        if roi is None or roi.kind != "box":
            return
        for sb, v in zip((self._size_depth, self._size_width), self._roi_size_cm(roi.sector)):
            sb.blockSignals(True)
            sb.setValue(max(0.1, round(float(v), 1)))
            sb.blockSignals(False)

    def _on_size_box(self) -> None:
        """A size typed: resize the frame's fan / rectangle about its centre (create one mid-image if none)."""
        if self._tool() != "box":
            return
        roi = self._roi_for(self._frame)
        if roi is not None and roi.kind == "box":
            x0, x1, z0, z1 = roi.box
            cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
        else:
            cx, cz = float(np.nanmedian(self._lateral)), float(np.nanmedian(self._axial))
        self._apply(_Roi.from_box(self._axial, self._lateral, self._fit_box(cx, cz)))

    def _place_click(self, event) -> bool:
        """Click to place: a click outside the frame's ROI places a fan / rectangle of the set size centred there
        (the box selector paused for this press, resumed on the release). True if the click was used."""
        if not self._placing_at_size() or event.button != 1 or event.dblclick or self._draft:
            return False
        p = self._mm(event)
        roi = self._roi_for(self._frame)
        if p is None or (roi is not None and roi.contains(p)):
            return False
        self._selector.set_active(False)
        self._reactivate_selector = True
        self._error.hide()
        self._apply(_Roi.from_box(self._axial, self._lateral, self._fit_box(*p)))
        return True

    # ------------------------------------------------------------------ points / freehand; moving them
    def _mm(self, event):
        if event.inaxes is not self._ax or event.xdata is None:
            return None
        return float(event.xdata / CM), float(event.ydata / CM)

    def _on_press(self, event) -> None:
        if self._place_click(event):                   # "Click to place ... of this size"
            return
        tool = self._tool()
        p = self._mm(event)
        if tool == "box" or p is None or event.button != 1:
            return
        self._error.hide()
        roi = self._roi_for(self._frame)
        if not self._draft and roi is not None and roi.contains(p) and not event.dblclick:
            self._move, self._moved = (p, roi), False                 # may be a move (decided on motion)
            return
        self._press_draw(p, event.dblclick)

    def _press_draw(self, p, dblclick: bool = False) -> None:
        if self._tool() == "points":
            if dblclick:
                self._close_points()
                return
            if len(self._draft) >= 3 and self._near_first(p):
                self._close_points()
                return
            self._draft.append(p)
            self._draw_draft()
            self._canvas.draw_idle()
        else:                                                            # freehand
            self._dragging = True
            self._draft = [p]

    def _near_first(self, p) -> bool:
        x0, x1 = self._ax.get_xlim()
        tol = 0.02 * abs(x1 - x0) / CM
        return np.hypot(p[0] - self._draft[0][0], p[1] - self._draft[0][1]) < tol

    def _on_motion(self, event) -> None:
        p = self._mm(event)
        if p is None:
            return
        if self._move is not None:
            (x0, z0), roi = self._move
            if not self._moved and np.hypot(p[0] - x0, p[1] - z0) < MOVE_START_MM:
                return
            self._moved = True
            moved = roi.shifted(self._axial, self._lateral, p[0] - x0, p[1] - z0)
            c = np.vstack([moved.outline, moved.outline[:1]]) * CM
            self._outline.set_data(c[:, 0], c[:, 1])
            self._canvas.draw_idle()
        elif self._dragging:
            self._draft.append(p)
            self._draw_draft()
            self._canvas.draw_idle()

    def _on_release(self, event) -> None:
        if getattr(self, "_reactivate_selector", False):   # after a "Click to place" click: the box tool again
            self._reactivate_selector = False
            self._sync_selector()
            self._canvas.draw_idle()
            return
        if self._move is not None:
            (x0, z0), roi = self._move
            self._move = None
            p = self._mm(event)
            if self._moved and p is not None:
                self._apply(roi.shifted(self._axial, self._lateral, p[0] - x0, p[1] - z0))
            elif self._moved:
                self._refresh()
            elif self._tool() == "points":                               # a click inside: a point of a new ROI
                self._press_draw((x0, z0))
            return
        if not self._dragging:
            return
        self._dragging = False
        pts = np.asarray(self._draft)
        self._draft = []
        if len(pts) < 3:
            self._refresh()
            return
        self._apply(_Roi.from_shape(_densify(pts)))

    def _close_points(self) -> None:
        pts = np.asarray(self._draft)
        if len(pts) >= 2 and np.allclose(pts[-1], pts[-2]):              # double-click: one point twice
            pts = pts[:-1]
        if len(pts) < 3:
            self._show_error("Click at least 3 points around the region.")
            return
        self._draft = []
        self._apply(_Roi.from_shape(_densify(_closed_spline(pts))))

    def _undo_point(self) -> None:
        if self._draft:
            self._draft.pop()
            self._draw_draft()
            self._canvas.draw_idle()

    def _on_key(self, event) -> None:
        if event.key in ("enter", "return") and self._tool() == "points":
            self._close_points()
        elif event.key == "backspace":
            self._undo_point()
        elif event.key == "escape":
            self._draft = []
            self._refresh()
        elif event.key in ("left", "right"):
            self._step(-1 if event.key == "left" else 1)

    # ------------------------------------------------------------------ files
    def _default_save_path(self) -> Path:
        return default_roi_folder(self._image)

    @staticmethod
    def _outline_tuples(roi: _Roi) -> tuple:
        return (tuple(float(v) for v in np.round(roi.outline[:, 0], 3)),
                tuple(float(v) for v in np.round(roi.outline[:, 1], 3)))

    def _saved_xy(self, roi: _Roi) -> tuple:
        if roi.kind == "box":
            sx, sy = roi_spline_for_pkl(self._image, roi.sector)          # as Guided ROI saves it
            return tuple(float(v) for v in sx), tuple(float(v) for v in sy)
        return self._map.saved(roi.outline)

    def _box_from_rows_lines(self, rows, lines) -> tuple:
        """The box (mm) whose fan / rectangle is RF rows x lines (sector_roi_from_box finds them again)."""
        (r1, r2), (l1, l2) = sorted(int(v) for v in rows), sorted(int(v) for v in lines)
        n_lines = self._axial.shape[1]
        mid = int(np.sign(n_lines / 2) * np.floor(abs(n_lines / 2) + 0.5)) - 1
        rm = int(np.floor((r1 + r2) / 2 + 0.5))
        return (float(self._lateral[rm, l1]), float(self._lateral[rm, l2]),
                float(self._axial[r1, mid]), float(self._axial[r2, mid]))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._load and not self._asked_file:     # Load ROI: ask for the file straight away (once)
            self._asked_file = True
            QTimer.singleShot(0, self._ask_for_file)

    def _ask_for_file(self) -> None:
        """The file dialog, unless a file was opened meanwhile: open_roi_file, called by an image stack or batch
        analysis just after the page is shown (its logged ROI), comes before this queued call runs."""
        if self._loaded_path is None:
            self._open_file()

    def open_roi_file(self, path) -> bool:
        """Open this ROI file instead of asking for one (Load ROI in an image stack: the image's logged ROI)."""
        self._asked_file = True
        return self.load_file(path)

    def _open_file(self) -> None:
        start = str(self._default_save_path())
        path, _ = QFileDialog.getOpenFileName(self, "Open ROI file", start,
                                              "QuantUS ROI (*.pkl *.pickle);;pyqus / MATLAB draw_roi ROI (*.mat *.json)")
        if path:
            self.load_file(path)

    def load_file(self, path) -> bool:
        path = Path(path)
        imported = path.suffix.lower() in (".mat", ".json")
        try:
            if imported:                                  # a pyqus / MATLAB draw_roi ROI: its outline in QuantUS mm
                from src.qus.seg_loading.guided_roi.pyqus_roi import pyqus_outline_mm, read_pyqus_roi
                roi = read_pyqus_roi(path)
                outline = pyqus_outline_mm(roi, self._image, self._axial, self._lateral)
                info = {"ROI Outline mm": (outline[:, 0], outline[:, 1]), "Frame": roi["frame"],
                        "Frame Numbering": "cine"}
            else:
                with open(path, "rb") as f:
                    info = pickle.load(f)
            if not imported and (not isinstance(info, dict) or "Spline X" not in info):
                raise ValueError("not a QuantUS ROI file (no Spline X / Y)")
            try:
                info = roi_frames_to_positions(self._image, info)
            except ValueError:                            # the saved frame was excluded: keep the others
                info = roi_frames_to_positions(self._image, {k: v for k, v in info.items() if k != "Frame"})
            if info.get("ROI Outline mm") is not None:         # Guided ROI drawn by points / freehand
                base = _Roi.from_shape(np.column_stack([np.asarray(v, float) for v in info["ROI Outline mm"]]))
            elif info.get("RF Rows") is not None and info.get("RF Lines") is not None:   # Guided / fan ROI
                base = _Roi.from_box(self._axial, self._lateral,
                                     self._box_from_rows_lines(info["RF Rows"], info["RF Lines"]))
            else:
                base = _Roi.from_shape(self._map.mm(info["Spline X"], info["Spline Y"]))
            rois = {}
            if isinstance(info.get("Frame ROIs"), dict):  # Guided / Automatic / manual fan: a box per frame (mm)
                for f, r in info["Frame ROIs"].items():
                    rois[int(f)] = _Roi.from_box(self._axial, self._lateral, r["box_mm"])
                for f, r in (info.get("Frame ROI Shapes") or {}).items():   # Guided ROI frames drawn by hand
                    rois[int(f)] = _Roi.from_shape(np.column_stack([np.asarray(v, float) for v in r["outline_mm"]]))
            elif isinstance(info.get("Frame Splines"), dict):
                for f, (sx, sy) in info["Frame Splines"].items():
                    rois[int(f)] = _Roi.from_shape(self._map.mm(sx, sy))
            if rois:                                      # the ROI most frames share is the common one
                groups = []
                for r in rois.values():
                    for grp in groups:
                        if grp[0].same(r):
                            grp.append(r)
                            break
                    else:
                        groups.append([r])
                base = max(groups, key=len)[0]
            frames = info.get("Frames")
            left_out = {int(v) for v in info.get("Frames Left Out") or []}
            if frames is not None and self._n > 1:          # frames not listed were not analysed: no ROI
                for f in set(range(self._n)) - {int(v) for v in frames} - left_out:
                    rois[f] = None
        except Exception as e:
            self._show_error(f"Could not open {path.name}: {e}")
            return False
        self._base = base
        self._rois = {f: r for f, r in rois.items() if 0 <= f < self._n and not _same(r, base)}
        self._left_out = {f for f in left_out if 0 <= f < self._n}
        # an imported (pyqus) ROI counts as changed: Accept saves it as a QuantUS ROI file
        self._loaded_path, self._changed = path, imported
        self._stack_saved = None
        try:                                              # the file's RF band-pass (set on the screen)
            self._loaded_bandpass = RfBandpass.from_dict(info.get("RF Bandpass"))
        except (KeyError, TypeError, ValueError):
            self._loaded_bandpass = None
        self._set_bandpass_controls(self._loaded_bandpass)
        self._draft = []
        self._error.hide()
        if self._load:
            self._file_label.setText(f"Opened: {path.name}")
            self._file_label.setToolTip(str(path))
        frame = info.get("Frame")
        self._set_frame(int(frame) if frame is not None and 0 <= int(frame) < self._n else 0)
        return True

    def _on_accept(self) -> None:
        frames = self._frames_with_roi()
        if not frames:
            self._show_error("Draw an ROI first." if not self._load else "Open an ROI file or draw an ROI first.")
            return
        try:
            bp = self._bandpass()
        except ValueError as e:
            self._show_error(f"RF band-pass filter: {e}")
            return
        band = self._roi_band()
        extra = {"roi_band": band,
                 "sampling_frequency": float(getattr(self._image, "sampling_frequency", 0) or 0)} if band else {}
        if (self._loaded_path is not None and not self._changed     # loaded and unchanged: use the file itself
                and bp == getattr(self, "_loaded_bandpass", None)):
            if self._apply_bandpass(bp):
                self.roi_accepted.emit({"seg_path": str(self._loaded_path), "seg_loader_kwargs": {}, **extra})
            return
        path = self._write_roi(frames, bp, band)
        if path is None:
            return
        if self._apply_bandpass(bp):
            self.roi_accepted.emit({"seg_path": str(path), "seg_loader_kwargs": {}, **extra})

    def save_roi_for_stack(self):
        """Image stack, going to another image: the ROI drawn (or opened) here counts as accepted. Saved as Accept
        saves it, unless it is the opened file unchanged or was saved already and not changed since. Returns the ROI
        file's path, None if there is no ROI (nothing to save), or False if it could not be saved (stay here)."""
        frames = self._frames_with_roi()
        if not frames:
            return None
        try:
            bp = self._bandpass()
        except ValueError as e:
            self._show_error(f"RF band-pass filter: {e}")
            return False
        if self._loaded_path is not None and not self._changed and bp == getattr(self, "_loaded_bandpass", None):
            return str(self._loaded_path)
        if getattr(self, "_stack_saved", None) is not None and bp == self._stack_saved[1]:   # saved, no edit since
            return self._stack_saved[0]
        path = self._write_roi(frames, bp, self._roi_band())
        if path is None:
            return False
        self._stack_saved = (str(path), bp)        # cleared by the next edit (where _changed is set)
        return str(path)

    def _write_roi(self, frames, bp, band):
        """Save the ROI file (pkl, and .mat for a drawn outline): its path, or None (the error is shown)."""
        main = self._frame if self._frame in frames else frames[0]
        main_roi = self._roi_for(main)
        differ = any(not _same(self._roi_for(f), main_roi) for f in frames)
        all_boxes = all(self._roi_for(f).kind == "box" for f in frames)
        left_out = sorted(f for f in self._left_out if self._roi_for(f) is not None)
        info = {"Frame": int(main), "Frames": frames, "Number of Frames": self._n, "Frames Left Out": left_out,
                "Source": "QuantUS manual ROI" + (f" ({self._box_name.lower()})" if all_boxes else "")
                          + (f", changed from {self._loaded_path.name}" if self._loaded_path is not None else ""),
                "Created": datetime.now().isoformat(timespec="seconds"),
                "RF Bandpass": bp.as_dict() if bp is not None else None}
        info.update({"Vessel Dark Threshold dB": self._vessel_db(),          # (outlines: display only)
                     "Possible Vessel Share of ROI": self._vessel_share(main_roi) if main == self._frame else None})
        if band is not None:                              # the quick spectrum check's band (frame shown)
            info.update({"Band MHz": (band.f_min / 1e6, band.f_max / 1e6),
                         "Band Spectrum Method": self._method.currentData(), "Band Frame": int(self._frame)})
        if all_boxes and differ:                          # as Guided ROI: a box per frame
            info["Frame ROIs"] = {int(f): {"box_mm": self._roi_for(f).box} for f in frames}
        elif differ:
            info["Frame Splines"] = {int(f): self._saved_xy(self._roi_for(f)) for f in frames}
            # as Guided ROI: boxes and drawn shapes per frame, read by Measured from the Data
            info["Frame ROIs"] = {int(f): {"box_mm": self._roi_for(f).box} for f in frames
                                  if self._roi_for(f).kind == "box"}
            info["Frame ROI Shapes"] = {int(f): {"outline_mm": self._outline_tuples(self._roi_for(f))}
                                        for f in frames if self._roi_for(f).kind == "shape"}
        target = roi_file_path(self._save_path.text(), self._image, "Manual")
        try:
            info = roi_frames_to_cine(self._image, info)  # frames saved as original cine numbers
            if all_boxes:                                 # Guided ROI's format (RF rows / lines, depth range)
                path = save_roi_pkl(target, self._image, main_roi.sector, frame=info.pop("Frame"), extra=info)
            else:
                sx, sy = self._saved_xy(main_roi)
                info.update({"Spline X": sx, "Spline Y": sy, "Scan Name": getattr(self._image, "scan_name", ""),
                             "Phantom Name": getattr(self._image, "phantom_name", "")})
                # the RF rows / lines it spans and its outline, as Guided ROI saves a drawn ROI: Measured from
                # the Data then uses the windows entirely inside the shape (every frame's own, if they differ)
                rr = main_roi.sector if main_roi.kind == "box" else shape_roi(self._axial, self._lateral,
                                                                              *self._outline_tuples(main_roi))
                info.update({"RF Rows": tuple(int(v) for v in rr.rows), "RF Lines": tuple(int(v) for v in rr.lines),
                             "Depth Range mm": tuple(float(v) for v in rr.depth_range_mm),
                             **rf_spline_keys(self._image, rr)})         # outline in RF indices (pkl_roi uses it)
                if main_roi.kind == "shape":
                    info.update({"ROI Shape": "drawn", "ROI Outline mm": self._outline_tuples(main_roi)})
                # cine: each analysed frame's own RF mask ("Frame RF Masks")
                info.update(frame_rf_mask_keys(self._image, info, saved_rf_mask(info, rf_frame_shape(self._image))))
                target.parent.mkdir(parents=True, exist_ok=True)
                with open(target, "wb") as f:
                    pickle.dump(info, f)
                save_roi_mat(target, info)                  # <name>.mat for MATLAB (ROI struct)
                path = target
        except Exception as e:
            self._show_error(f"Could not save the ROI: {e}")
            return None
        self._error.hide()
        return path

    def _apply_bandpass(self, bp: Optional[RfBandpass]) -> bool:
        """Band-pass the image's RF (sample and, if chosen, reference) for the next steps; None: the RF as loaded."""
        from PyQt6.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            apply_rf_bandpass(self._image, bp)
        except Exception as e:
            self._show_error(f"Could not band-pass filter the RF: {e}")
            return False
        finally:
            QApplication.restoreOverrideCursor()
        return True

    # ------------------------------------------------------------------ view interface (coordinator)
    def _show_error(self, text: str) -> None:
        self._error.setText(text)
        self._error.show()

    def show_error(self, message: str) -> None:
        self._show_error(message)

    def clear_error(self) -> None:
        self._error.hide()

    def show_loading(self) -> None:
        pass

    def hide_loading(self) -> None:
        pass
