"""Measured from the Data config, over the whole ROI:

  correlation lengths inside the ROI -> final window; NW from the ROI's power check band;
  multitaper spectra on a window grid over the ROI (reference mean + sample); band in every
  window, shared by sample and reference -> analysis band.

Any 2D ROI works. A Guided ROI brings its power check band (and correlation settings) in its
pickle; for a hand-drawn / loaded ROI the ROI is the A-lines x depths bounding the segmentation and
its power check band is computed first (windows.first_pass_band_for_roi), with the probe's preset.

Accepting turns the result into a Custom analysis config (band, sampling frequency, windows,
overlaps), shown in the usual config preview."""

import warnings
from typing import Optional

import numpy as np
from matplotlib.figure import Figure
from matplotlib import patheffects
from matplotlib.transforms import ScaledTranslation
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QSlider,
    QWidget, QHBoxLayout, QVBoxLayout, QFormLayout, QFrame, QPushButton, QDoubleSpinBox, QComboBox, QLineEdit,
    QProgressBar, QLabel, QScrollArea, QToolButton, QStackedWidget, QGridLayout, QCheckBox, QDialog,
    QDialogButtonBox, QListWidget, QListWidgetItem,
)

from engines.qus.quantus.seg_loading.correlation_length import PROBE_PRESETS, positions_from_image
from engines.qus.quantus.seg_loading.correlation_length.roi import (
    sector_roi_from_box, sector_roi_from_rows_lines, shape_roi, valid_band,
)
from engines.qus.quantus.seg_loading.power_spectrum_mtm import (
    METHOD_LABELS, METHODS, add_frames_from_image, compare_acquisitions, power_spectral_estimation_from_image,
    recombine_frames, union_roi,
)
from engines.qus.quantus.analysis.paramap.precomputed import PrecomputedSpectra
from src.qus.seg_loading.guided_roi.windows import seg_bounding_roi
from src.qus.seg_loading.guided_roi import MEASURED_FROM_DATA
from src.qus.seg_loading.guided_roi.probe import detect_probe_preset, known_spectral_nulls
from src.qus.seg_loading.guided_roi.frame_precompute import n_workers
from src.qus.seg_loading.guided_roi.windows import first_pass_band_for_roi
from src.qus.seg_loading.guided_roi.views.roi_band_page import TOGGLE_STYLE
from src.qus.seg_loading.guided_roi.views.common import (
    CollapsibleSection,
    AXIAL, BG, LATERAL, LOADING_TITLE, MUTED, SIDEBAR_WIDTH, STARTING_TEXT, TEXT, UNUSABLE, USABLE,
    Worker, bmode_db, error_label, format_frames, frame_numbers,
    first_frame, heading, hint, results_box, stop_worker, style_axes, style_legend,
)

# analysis band: the strict shared band (valid in every window of the ROI); the 95th / 5th percentile
# band is still computed (in the details) but not offered
# legends sit below each plot, this far under its bottom edge: tick labels (8 pt) + x-axis title (9 pt)
# + padding. The figure uses matplotlib's constrained layout, which makes room for them at any size.
LEGEND_OFFSET_PT = 34
CM = 0.1                  # plots: positions / depths in cm (window sizes stay in mm), as the ROI steps
FAILING_SNAP_PX = 15                      # a click this close (pixels) to a failing window selects it
SAMPLE = "#4fe0d0"       # sample spectrum
REFERENCE = "#ffd166"    # reference spectrum
DIFFERS = "#ffb84d"      # sample / reference setting that differs
NOTE_YELLOW = "#ffd84d"  # the settings carry over to the analysis (as the Guided ROI screen's notes)
ACCEPTED_GREEN = "#3ddc84"
LEAVE_OUT_STYLE = ("QPushButton { color: white; font-weight: bold; background: rgb(170, 45, 45); border-radius: 10px; "
                   "padding: 5px 14px; }")
USE_STYLE = ("QPushButton { color: white; font-weight: bold; background: rgb(35, 135, 75); border-radius: 10px; "
             "padding: 5px 14px; }")
IDLE_STYLE = "QPushButton { color: #bdbdbd; background: rgb(60, 60, 60); border-radius: 10px; padding: 5px 14px; }"
ROI_YELLOW ="#ffd84d"   # ROI outline, as on the Guided ROI screen
WINDOWS_EDGE = "#ff4fd8"  # outer edge of the windows used: apart from the yellow ROI, grey grid extent, white window
METHOD_NOTES = {         # under the method choice on the confirm screen
    "multitaper": "Adaptive multitaper: NW is chosen from the ROI's power check band (Advanced: kappa).",
    "hann": "One Hann-tapered FFT per line, averaged over each window's lines (QuantUS's usual method).",
    "welch": "Hann segments of half the window, 50% overlap, averaged: lower variance, coarser resolution.",
    "rectangular": "No taper: finest resolution but noisy and leaky; the band edges may not be found.",
}


class SnapSpinBox(QDoubleSpinBox):
    """Arrow / wheel steps land on multiples of the step (92 -> 95 / 90, then 5 % steps); typed values
    are kept as typed."""

    def stepBy(self, steps: int) -> None:
        step = self.singleStep()
        v = self.value()
        if steps > 0:
            target = (np.floor(v / step + 1e-9) + steps) * step
        else:
            target = (np.ceil(v / step - 1e-9) + steps) * step
        self.setValue(min(max(target, self.minimum()), self.maximum()))


def _seg_mask_roi(seg_data, axial, lateral):
    """A ShapeROI of a 2D segmentation mask on the RF grid (a drawn ROI loaded from its file), or None if there is
    no such mask or it is just a block of rows x lines (then the A-line / depth range is the same thing)."""
    from engines.qus.quantus.seg_loading.correlation_length.roi import ShapeROI, mask_outline
    mask = getattr(seg_data, "seg_mask", None)
    if mask is None:
        return None
    mask = np.asarray(mask, bool)
    if mask.ndim != 2 or mask.shape != np.asarray(axial).shape or not mask.any():
        return None
    r, c = np.nonzero(mask)
    if mask[r.min():r.max() + 1, c.min():c.max() + 1].all():
        return None
    lines = mask_outline(mask, axial, lateral)
    if not lines:
        return None
    o = max(lines, key=len)
    return ShapeROI(rows=(int(r.min()), int(r.max())), lines=(int(c.min()), int(c.max())), x_mm=o[:, 0],
                    z_mm=o[:, 1], depth_range_mm=(float(o[:, 1].min()), float(o[:, 1].max())), rf_mask=mask)


def _roi_info_positions(image_data, roi_info):
    """ROI file frames (saved as original cine numbers) -> positions among the frames the image holds. A file
    whose shown frame was excluded keeps its frame list (the frames still held)."""
    if not roi_info:
        return roi_info
    from engines.qus.quantus.image_loading.frame_selection import roi_frames_to_positions
    try:
        return roi_frames_to_positions(image_data, roi_info)
    except ValueError:
        return roi_frames_to_positions(image_data, {k: v for k, v in roi_info.items() if k != "Frame"})


class SpectralEstimationPage(QWidget):
    """roi_info: the first-pass details saved with a Guided ROI (load_roi_pkl_info), or None;
    seg_data: the segmentation, used when there is no roi_info (any 2D ROI)."""

    params_accepted = pyqtSignal(dict)   # Custom config parameters
    back_requested = pyqtSignal()

    def __init__(self, image_data, roi_info: Optional[dict], parent: Optional[QWidget] = None, seg_data=None):
        super().__init__(parent)
        self._image = image_data
        roi_info = _roi_info_positions(image_data, roi_info)                  # saved cine numbers -> frames held
        self._info = roi_info
        self._numbers = frame_numbers(image_data)                             # original cine number of each frame
        self._frames = self._sample_frames(image_data, roi_info, seg_data)   # cine frames to check, 0-based
        rf_all = np.asarray(image_data.rf_data)
        rf = rf_all[self._frames[0]] if rf_all.ndim == 3 else first_frame(rf_all)
        self._axial, self._lateral = positions_from_image(image_data, *rf.shape)
        self._bmode = bmode_db(rf)
        self._roi = None
        self._band = None         # (fLow, fHigh) MHz first-pass band of the ROI (saved, or computed)
        if roi_info is not None:
            if roi_info.get("ROI Outline mm") is not None:      # drawn by points / freehand: the shape itself
                self._roi = shape_roi(self._axial, self._lateral, *roi_info["ROI Outline mm"])
            else:
                self._roi = sector_roi_from_rows_lines(self._axial, self._lateral, roi_info["RF Rows"],
                                                       roi_info["RF Lines"])
            band = self._frames_first_pass_band(roi_info, self._frames)
            if valid_band(band):   # a reversed / missing band (no shared band) is recomputed in the ROI
                self._band = tuple(float(v) for v in band)
        else:
            self._roi = _seg_mask_roi(seg_data, self._axial, self._lateral)   # the segmentation's own shape
            box = seg_bounding_roi(seg_data, rf.shape) if self._roi is None else None   # r0, r1, c0, c1 (half-open)
            if box is not None:
                r0, r1, c0, c1 = box
                self._roi = sector_roi_from_rows_lines(self._axial, self._lateral, (r0, r1 - 1), (c0, c1 - 1))
        # Automatic ROI: each chosen frame has its own ROI; the grid / reference cover all of them
        self._frame_rois = None
        own = self._frames_with_own_roi()
        if roi_info is not None and own and any(f in own for f in self._frames):
            self._frame_rois = {f: self._frame_roi(f) for f in self._frames if f in own}
            self._roi = union_roi(self._axial, self._lateral, list(self._frame_rois.values()))
        self._result = None
        self._keep: list = []      # per result frame: used in the combined band
        self._view = None          # None: all used frames combined; k: the k-th result frame alone
        self._comb_bw = None       # band shared by the used frames (recombine_frames)
        self._mean_ps = None       # their mean sample spectra (display)
        self._add_worker: Optional[Worker] = None
        self._worker: Optional[Worker] = None
        self._sel = None          # selected window (i, j)
        self._grid_view = None    # zoomed (xlim, ylim) of the window grid plot, None = whole ROI
        self._build_ui()
        self._prefill()   # the main frame starts on the parameter confirmation

    @staticmethod
    def _sample_frames(image_data, roi_info, seg_data) -> list:
        """Cine frames to check (0-based): the frames chosen in Guided ROI ("Frames"), else the
        segmentation's frame, else the saved / first frame. Stills: [0]."""
        rf = np.asarray(image_data.rf_data)
        n = rf.shape[0] if rf.ndim == 3 else 1
        frames = list((roi_info or {}).get("Frames") or [])
        if not frames and roi_info is not None and roi_info.get("Frame") is not None:
            frames = [roi_info["Frame"]]
        if not frames and seg_data is not None and getattr(seg_data, "frame", None) is not None:
            frames = [seg_data.frame]
        frames = sorted({int(f) for f in frames if 0 <= int(f) < n})
        return frames or [0]

    @staticmethod
    def _frames_first_pass_band(roi_info: dict, frames: list):
        """First-pass band for choosing NW: the band shared by the chosen frames' first-pass checks
        (Guided ROI "Frame Checks": highest low edge, lowest high edge), else the saved "Band MHz"."""
        checks = roi_info.get("Frame Checks") or {}
        los = [checks[f]["lo"] for f in frames if f in checks and checks[f].get("lo") is not None]
        his = [checks[f]["hi"] for f in frames if f in checks and checks[f].get("hi") is not None]
        if len(frames) > 1 and los and his and valid_band((max(los), min(his))):
            return max(los), min(his)
        return roi_info.get("Band MHz")

    def _frames_text(self) -> str:
        """Frames as shown in the GUI (original cine numbers), shortened to ranges: 1, 5-7, 13."""
        return format_frames(self._frames, self._numbers)

    def _num(self, f: int) -> int:
        """Original cine number (1-based) of frame position f."""
        return self._numbers[f] if 0 <= f < len(self._numbers) else f + 1

    def _frames_note_text(self) -> str:
        """Confirm screen: which cine frames are checked (empty for stills)."""
        rf = np.asarray(self._image.rf_data)
        if rf.ndim != 3 or rf.shape[0] <= 1:
            return ""
        n = len(self._frames)
        if n == 1:
            text = f"Cine: frame <b>{self._num(self._frames[0])}</b> of {self._numbers[-1]} is used."
        else:
            text = (f"Cine: <b>{n} frames</b> chosen in Guided ROI ({self._frames_text()}). Each frame gets its own "
                    f"spectra against the reference, and the analysis band is the one that works in every frame.")
        if self._frame_rois:
            text += (" Automatic ROI: each frame uses <b>its own ROI</b>; the window grid and the reference spectra "
                     "cover all of them.")
        return text

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        side_frame = QFrame()
        side_frame.setFixedWidth(SIDEBAR_WIDTH + 40)
        side = QVBoxLayout(side_frame)
        side.addWidget(heading(MEASURED_FROM_DATA))
        steps = QLabel(
            "<ul style='margin-left:-20px'>"
            "<li><b>Window size</b> from the correlation lengths inside your ROI</li>"
            "<li><b>Analysis band</b> from the power spectra in every window (multitaper or the method you "
            "choose), shared by sample and reference; the analysis uses these spectra</li>"
            "<li>Confirm the parameters, then compute</li>"
            "<li>Press <b>Use for Analysis Configuration</b>: the window sizes, overlaps, band and the "
            "<b>power spectra</b> are passed to the analysis step (it uses these windows and spectra, so they "
            "are computed once)</li></ul>")
        steps.setTextFormat(Qt.TextFormat.RichText)
        steps.setWordWrap(True)
        steps.setStyleSheet(f"font-size: 14px; color: {TEXT};")
        self._roi_label = hint("")
        self._roi_label.setStyleSheet("font-size: 13px; color: rgb(200, 200, 200);")
        side.addWidget(self._roi_label)
        how = CollapsibleSection("How this works", "The steps of this page and what is passed to the analysis")
        how.body.addWidget(steps)
        side.addWidget(how)

        # RESULTS (open; shown once computed): what the user needs to read (progress is shown in the main frame)
        self._results_sec = CollapsibleSection("Results", "The band and windows computed")
        self._results_sec.hide()
        side.addWidget(self._results_sec)
        res = self._results_sec.body
        self._results = results_box()
        self._results.hide()
        res.addWidget(self._results)
        self._error = error_label()
        side.addWidget(self._error)

        def spin(lo, hi, step, decimals, suffix="", cls=QDoubleSpinBox):
            s = cls()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(decimals)
            s.setSuffix(suffix)
            s.setKeyboardTracking(False)
            return s

        self._win_thresh = spin(1, 100, 5, 0, " %")
        self._win_thresh.setValue(100)                 # as the probe presets: windows fully inside the ROI
        self._win_thresh.setToolTip("A window is analysed only if at least this share of it lies inside the ROI "
                                    "(100 % = fully inside).")
        nav = QHBoxLayout()
        self._fail_prev = QToolButton()
        self._fail_prev.setArrowType(Qt.ArrowType.LeftArrow)
        self._fail_next = QToolButton()
        self._fail_next.setArrowType(Qt.ArrowType.RightArrow)
        self._fail_label = QLabel("")
        self._fail_label.setStyleSheet(f"color: {UNUSABLE}; font-weight: bold;")
        nav.addWidget(QLabel("Failing windows:"))
        nav.addWidget(self._fail_prev)
        nav.addWidget(self._fail_label)
        nav.addWidget(self._fail_next)
        nav.addStretch(1)
        self._fail_nav = QWidget()
        self._fail_nav.setLayout(nav)
        self._fail_nav.setToolTip("Step through the windows that are not usable in sample and reference")
        self._fail_nav.hide()
        res.addWidget(self._fail_nav)
        self._show_roi_box = QPushButton("Show ROI outline")
        self._show_roi_box.setCheckable(True)
        self._show_roi_box.setStyleSheet(TOGGLE_STYLE)
        self._show_roi_box.setChecked(True)
        self._show_roi_box.setToolTip("Untick to see only the region actually analysed: the outer edge of the windows "
                                      "(magenta dashed) at the overlap the analysis uses")
        self._show_roi_box.toggled.connect(lambda _on: self._result is not None and self._redraw())
        self._show_roi_box.hide()
        res.addWidget(self._show_roi_box)
        self._change_button = QPushButton("Change parameters and recompute...")
        self._change_button.hide()
        res.addWidget(self._change_button)

        # Advanced (collapsed): rarely changed settings and the full taper / grid details
        self._threshold = spin(0.05, 0.95, 0.05, 2)
        self._kappa = spin(0.01, 1.0, 0.05, 2)
        self._kappa.setToolTip("Target multitaper smoothing W as a fraction of the bandwidth (NW = kappa x B x T)")
        self._avoid = QLineEdit()
        self._avoid.setPlaceholderText("none (e.g. 7.5)")
        self._avoid.setToolTip("Known spectral nulls (MHz, comma separated) kept out of the band and the smoothing")
        self._settings_sec = CollapsibleSection("Spectral settings", "Rarely changed settings and the full taper / "
                                                "grid details")
        side.addWidget(self._settings_sec)
        adv = self._settings_sec.body
        adv.addWidget(hint("Uses appropriate presets for each probe. Changes apply the next time you compute "
                           "(window inclusion coverage: when you press Use for Analysis Configuration)."))
        form = QFormLayout()
        form.addRow("Correlation threshold:", self._threshold)
        form.addRow("Kappa (W / bandwidth):", self._kappa)
        form.addRow("Avoid frequencies (MHz):", self._avoid)
        form.addRow("Window inclusion coverage:", self._win_thresh)
        adv.addLayout(form)
        self._details = results_box()
        self._details.hide()
        adv.addWidget(self._details)
        side.addStretch()

        self._accept_button = QPushButton("Use for Analysis Configuration")
        self._back_button = QPushButton("‹  Back: config type")
        for b in (self._accept_button, self._back_button):
            side.addWidget(b)

        scroll = QScrollArea()
        scroll.setWidget(side_frame)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(SIDEBAR_WIDTH + 60)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        root.addWidget(scroll)

        # main frame: parameter confirmation -> progress while computing -> results figure
        self._main = QStackedWidget()

        # 1. confirm the parameters
        self._confirm = QWidget()
        conf = QVBoxLayout(self._confirm)
        conf.addStretch(1)
        title = QLabel("Confirm Parameters")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(f"font-size: 22px; font-weight: bold; color: {TEXT};")
        conf.addWidget(title)
        self._confirm_sub = QLabel("")
        self._confirm_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._confirm_sub.setWordWrap(True)
        self._confirm_sub.setStyleSheet(f"font-size: 14px; color: {MUTED};")
        conf.addWidget(self._confirm_sub)
        transfer = QLabel("These settings carry over to the analysis: <b>Use for Analysis Configuration</b> passes "
                          "the window sizes, overlaps, analysis band and the power spectra computed here to the "
                          "analysis step.")
        transfer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        transfer.setWordWrap(True)
        transfer.setTextFormat(Qt.TextFormat.RichText)
        transfer.setStyleSheet(f"font-size: 14px; color: {NOTE_YELLOW};")
        conf.addWidget(transfer)
        self._win_len = spin(0.1, 100, 0.5, 2, " mm")
        self._win_wid = spin(0.1, 200, 0.5, 2, " mm")
        self._ax_factor = spin(0.5, 50, 0.5, 1, " x")
        self._lat_factor = spin(0.5, 50, 0.5, 1, " x")
        self._ov_ax = spin(0, 95, 5, 0, " %", cls=SnapSpinBox)
        self._ov_lat = spin(0, 95, 5, 0, " %", cls=SnapSpinBox)
        self._win_len.setToolTip("Size of the region the correlation length is measured in, at each depth")
        self._win_wid.setToolTip("Size of the region the correlation length is measured in, at each depth")
        self._ax_factor.setToolTip("Window size = factor x correlation length (the largest over the ROI depths)")
        self._lat_factor.setToolTip("Window size = factor x correlation length (the largest over the ROI depths)")
        self._ov_ax.setToolTip("Minimum overlap between neighbouring windows")
        self._ov_lat.setToolTip("Minimum overlap between neighbouring windows")
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(10)
        for col, text in ((1, "Axial"), (2, "Lateral")):
            head = QLabel(text)
            head.setAlignment(Qt.AlignmentFlag.AlignCenter)
            head.setStyleSheet(f"font-size: 14px; font-weight: bold; color: {TEXT};")
            grid.addWidget(head, 0, col)
        for row, (text, ax_w, lat_w) in enumerate((
                ("Correlation measurement window", self._win_len, self._win_wid),
                ("Window size factor (x correlation length)", self._ax_factor, self._lat_factor),
                ("Minimum window overlap", self._ov_ax, self._ov_lat)), start=1):
            label = QLabel(text)
            label.setStyleSheet(f"font-size: 14px; color: {TEXT};")
            grid.addWidget(label, row, 0)
            for col, w in ((1, ax_w), (2, lat_w)):
                w.setMinimumWidth(120)
                grid.addWidget(w, row, col)
        grid_box = QFrame()
        grid_box.setObjectName("confirmBox")
        grid_box.setStyleSheet("QFrame#confirmBox { border: 1px solid rgb(90, 90, 90); border-radius: 8px; }")
        grid_box.setLayout(grid)
        grid_box.setMaximumWidth(760)
        conf.addSpacing(12)
        conf.addWidget(grid_box, 0, Qt.AlignmentFlag.AlignHCenter)
        # power spectrum estimator: every method uses the same window grid; the analysis uses these spectra
        method_label = QLabel("Power spectrum method")
        method_label.setStyleSheet(f"font-size: 14px; color: {TEXT};")
        self._method = QComboBox()
        for key in METHODS:
            self._method.addItem(METHOD_LABELS[key], key)
        self._method.setToolTip(
            "How each window's power spectrum is estimated (same windows for every method; the analysis uses "
            "these spectra, so they are computed once).\n"
            "Multitaper: adaptive Thomson multitaper (DPSS tapers): low variance, smooth over +/- W.\n"
            "Hann periodogram: one Hann-tapered FFT per line, as QuantUS's analysis used.\n"
            "Welch: Hann segments of half the window (50% overlap) averaged: lower variance, coarser.\n"
            "Rectangular periodogram: no taper: finest resolution, most leakage and variance.")
        grid.addWidget(method_label, 4, 0)                 # in the parameter box, under the window rows
        grid.addWidget(self._method, 4, 1, 1, 2)
        self._method_note = QLabel()
        self._method_note.setWordWrap(True)
        self._method_note.setStyleSheet(f"font-size: 13px; color: {MUTED};")
        grid.addWidget(self._method_note, 5, 0, 1, 3)
        self._method_note.setMinimumHeight(2 * self._method_note.fontMetrics().lineSpacing() + 6)   # two lines
        self._method.currentIndexChanged.connect(lambda _i: self._method_note.setText(METHOD_NOTES[self._method_key()]))
        self._method_note.setText(METHOD_NOTES["multitaper"])
        # the cine frames note: in the left panel under the ROI line (in the main frame it took the height the
        # Sample vs Reference table needs, which then got squashed)
        self._frames_note = QLabel(self._frames_note_text())
        self._frames_note.setWordWrap(True)
        self._frames_note.setTextFormat(Qt.TextFormat.RichText)
        self._frames_note.setStyleSheet("font-size: 13px; color: rgb(200, 200, 200);")
        side.insertWidget(side.indexOf(self._roi_label) + 1, self._frames_note)
        # only after it has a parent: shown before, it would flash up as its own window
        self._frames_note.setVisible(bool(self._frames_note.text()))
        conf.addSpacing(12)
        self._acq_box = self._build_acquisition_box()
        conf.addWidget(self._acq_box, 0, Qt.AlignmentFlag.AlignHCenter)
        conf.addSpacing(12)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self._cancel_change = QPushButton("Back to results")
        self._cancel_change.hide()
        buttons.addWidget(self._cancel_change)
        self._compute_button = QPushButton("Compute Window Sizes and Power Spectra")
        self._compute_button.setStyleSheet(
            "QPushButton { color: white; font-size: 15px; background: rgb(90, 37, 255); border-radius: 15px; "
            "padding: 8px 22px; } QPushButton:disabled { color: rgb(150, 150, 150); background: rgb(70, 70, 70); }")
        buttons.addWidget(self._compute_button)
        buttons.addStretch(1)
        conf.addLayout(buttons)
        conf.addStretch(2)
        self._main.addWidget(self._confirm)

        # 2. progress while computing
        self._busy = QWidget()
        busy = QVBoxLayout(self._busy)
        busy.addStretch(1)
        self._busy_title = QLabel(LOADING_TITLE)
        self._busy_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._busy_title.setStyleSheet(f"font-size: 22px; font-weight: bold; color: {TEXT};")
        busy.addWidget(self._busy_title)
        self._busy_sub = QLabel("The window sizes, overlaps, analysis band and these power spectra are then "
                                "passed to the analysis step.")
        self._busy_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._busy_sub.setWordWrap(True)
        self._busy_sub.setStyleSheet(f"font-size: 14px; color: {MUTED};")
        busy.addWidget(self._busy_sub)
        self._progress = QProgressBar()
        self._progress.setRange(0, 1000)
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(14)
        self._progress.setMinimumWidth(500)
        self._progress.setMaximumWidth(700)
        busy.addWidget(self._progress, 0, Qt.AlignmentFlag.AlignHCenter)
        # hidden (keeping its space) until the power spectra start: the first steps are quick and give
        # no useful progress, so they get a short text instead of a bar sitting at 0 %
        sp = self._progress.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        self._progress.setSizePolicy(sp)
        self._progress_label = QLabel("")
        self._progress_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._progress_label.setStyleSheet(f"font-size: 14px; color: {TEXT};")
        busy.addWidget(self._progress_label)
        busy.addStretch(2)
        self._main.addWidget(self._busy)

        # 3. results
        self._fig = Figure(facecolor=BG)
        self._canvas = FigureCanvas(self._fig)
        self._results_page = QWidget()                 # the plots, and for a cine the frame bar under them
        rp = QVBoxLayout(self._results_page)
        rp.setContentsMargins(0, 0, 0, 0)
        rp.addWidget(self._canvas, 1)
        self._frames_box = self._build_frames_box()
        rp.addWidget(self._frames_box)
        self._frames_box.hide()                        # hide only after it has a parent (no flash as a window)
        self._main.addWidget(self._results_page)
        root.addWidget(self._main, 1)

        self._compute_button.clicked.connect(self._compute)
        self._change_button.clicked.connect(self._show_confirm)
        self._fail_prev.clicked.connect(lambda: self._step_failing(-1))
        self._fail_next.clicked.connect(lambda: self._step_failing(+1))
        self._cancel_change.clicked.connect(lambda: self._main.setCurrentWidget(self._results_page))
        self._accept_button.clicked.connect(self._on_accept)
        self._back_button.clicked.connect(self.back_requested.emit)
        self._canvas.mpl_connect("button_press_event", self._on_click)
        self._canvas.mpl_connect("scroll_event", self._on_scroll)
        self._accept_button.setEnabled(False)

    def _build_acquisition_box(self) -> QFrame:
        """Sample vs reference settings (rf.yml) side by side, differences highlighted; when the RF
        sizes differ, a choice to trim both to the shared depth (needed for the multitaper grid)."""
        box = QFrame()
        box.setObjectName("acqBox")
        box.setStyleSheet("QFrame#acqBox { border: 1px solid rgb(90, 90, 90); border-radius: 8px; }")
        box.setMaximumWidth(760)
        lay = QVBoxLayout(box)
        title = QLabel("Sample vs Reference")
        title.setStyleSheet(f"font-size: 14px; font-weight: bold; color: {TEXT};")
        lay.addWidget(title)
        self._acq = None
        try:
            self._acq = compare_acquisitions(self._image)
        except Exception as e:   # never block the page on the comparison
            lay.addWidget(hint(f"Could not compare the acquisition settings: {e}"))
            self._trim = QCheckBox()
            self._trim.hide()
            return box
        c = self._acq
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(4)
        for col, text in ((1, "Sample"), (2, "Reference")):
            head = QLabel(text)
            head.setStyleSheet(f"font-weight: bold; color: {TEXT};")
            grid.addWidget(head, 0, col)
        for i, row in enumerate(c.rows, start=1):
            colour = DIFFERS if row.differs else TEXT
            for col, text in enumerate((row.name, row.sample, row.reference)):
                lab = QLabel(text)
                lab.setStyleSheet(f"color: {colour if col else (DIFFERS if row.differs else MUTED)};"
                                  + (" font-weight: bold;" if row.differs and col else ""))
                lab.setMinimumHeight(lab.fontMetrics().height() + 6)   # room for descenders
                grid.addWidget(lab, i, col)
        lay.addLayout(grid)
        if any(row.differs for row in c.rows):        # the key only when something is highlighted
            note = hint("Highlighted: differs (depth by > 0.005 cm, focus by > 0.1 cm, transmit frequency by > 0.05 "
                        "MHz). A different focus changes the beam, so the reference may not correct the sample "
                        "exactly.")
            note.setStyleSheet(f"color: {DIFFERS};")   # the colour of the highlighted rows it explains
            lay.addWidget(note)
        self._trim = QCheckBox()
        self._trim_note = QLabel("")
        self._trim_note.setWordWrap(True)
        if c.same_size:
            self._trim.hide()
            self._trim_note.hide()
        elif c.can_trim:
            self._trim.setText(f"Trim both to the shared depth ({c.common_depth_mm * CM:.2f} cm)")
            self._trim.setToolTip("RF sample i is at the same depth in both (same sampling rate, delay samples and "
                                  "lines), so the extra samples at the bottom of the deeper one are dropped. "
                                  "Only for this computation; the loaded data are unchanged.")
            self._trim_note.setStyleSheet(f"color: {MUTED};")
            self._trim_note.setText(f"The RF sizes differ, so the spectra cannot use the same window grid. "
                                    f"Trimming drops {abs(c.sample_shape[0] - c.reference_shape[0])} samples "
                                    f"({c.removed_mm:.2f} mm) at the bottom of the {c.deeper}.")
        else:
            self._trim.hide()
            self._trim_note.setStyleSheet(f"color: {UNUSABLE};")
            self._trim_note.setText(f"The RF sizes differ and cannot be trimmed to match: {c.trim_reason}. "
                                    "Choose a reference taken with the same settings.")
        lay.addWidget(self._trim)
        lay.addWidget(self._trim_note)
        self._trim.toggled.connect(self._update_compute_enabled)
        return box

    def _needs_trim(self) -> bool:
        return self._acq is not None and not self._acq.same_size

    def _update_compute_enabled(self, *_):
        """Compute needs a ROI and, if the RF sizes differ, the trim chosen (and possible)."""
        ok = self._roi is not None
        if ok and self._needs_trim():
            ok = self._acq.can_trim and self._trim.isChecked()
        self._compute_button.setEnabled(ok)
        if self._roi is not None and self._needs_trim():
            self._compute_button.setToolTip("" if ok else "Sample and reference RF sizes differ: tick the trim option "
                                            "under Sample vs Reference")

    def _failing(self) -> np.ndarray:
        """(row, col) of the windows not usable in sample and reference, top to bottom."""
        return np.argwhere(self._failing_mask())

    def _failing_mask(self) -> np.ndarray:
        """Windows evaluated (covered by at least one frame's ROI) but not usable."""
        bw = self._view_bw()
        return np.asarray(bw.mask, bool) & ~bw.shared_usable

    def _step_failing(self, step: int) -> None:
        fail = self._failing()
        if not len(fail):
            return
        here = np.flatnonzero((fail == np.asarray(self._sel)).all(axis=1))
        k = (here[0] + step) % len(fail) if len(here) else (0 if step > 0 else len(fail) - 1)
        self._select(fail[k])

    def _update_failing_nav(self) -> None:
        if self._result is None:
            self._fail_nav.hide()
            return
        fail = self._failing()
        self._fail_nav.setVisible(len(fail) > 0)
        here = np.flatnonzero((fail == np.asarray(self._sel)).all(axis=1)) if len(fail) else []
        self._fail_label.setText(f"{here[0] + 1} of {len(fail)}" if len(here) else f"{len(fail)}")

    def _show_confirm(self) -> None:
        """Parameter confirmation in the main frame ('Back to results' once there are results)."""
        self._cancel_change.setVisible(self._result is not None)
        self._main.setCurrentWidget(self._confirm)

    def _prefill(self) -> None:
        cs = dict((self._info or {}).get("Correlation Settings") or {})
        if not cs:   # not a Guided ROI: the probe's preset
            cs = {"preset": detect_probe_preset(self._image)}
        preset = PROBE_PRESETS.get(cs.get("preset") or "", {})
        name = cs.get("preset")
        self._confirm_sub.setText(
            (f"Defaults use the appropriate presets for the {name} probe. " if name in PROBE_PRESETS
             else "No preset for this probe: defaults are generic. ")
            + "Check them, then compute.")
        span = (self._roi.depth_range_mm[1] - self._roi.depth_range_mm[0]) if self._roi is not None else 10.0
        default_len = round(min(10.0, max(1.0, span / 3)), 1)
        self._win_len.setValue(cs.get("window_length_mm", preset.get("window_length_mm", default_len)))
        self._win_wid.setValue(cs.get("window_width_mm", preset.get("window_width_mm", default_len)))
        self._threshold.setValue(cs.get("threshold", preset.get("threshold", 0.2)))
        self._ax_factor.setValue(cs.get("ax_window_factor", 10.0))
        self._lat_factor.setValue(cs.get("lat_window_factor", 5.0))
        self._kappa.setValue(0.2)
        nulls = known_spectral_nulls(self._image)   # e.g. L20 on software 13.0.0: 7.5 MHz
        self._avoid.setText(", ".join(f"{v:g}" for v in nulls))
        if nulls:
            self._confirm_sub.setText(self._confirm_sub.text() + " The known spectral null of this probe / "
                                      f"software at {', '.join(f'{v:g}' for v in nulls)} MHz is kept out of the band "
                                      "(Advanced settings).")
        self._ov_ax.setValue(90)
        self._ov_lat.setValue(85)
        if self._roi is None:
            self._roi_label.setText("")
            self._error.setText("This config needs a 2D ROI on the RF data (the segmentation has no usable mask).")
            self._error.show()
            self._compute_button.setEnabled(False)
            return
        self._show_roi_label()
        self._update_compute_enabled()

    def _frames_with_own_roi(self) -> set:
        """Frames the ROI file gives their own ROI: a box ("Frame ROIs") or a drawn shape ("Frame ROI Shapes")."""
        info = self._info or {}
        return set((info.get("Frame ROIs") or {}).keys()) | set((info.get("Frame ROI Shapes") or {}).keys())

    def _frame_roi(self, f: int):
        """Frame f's own ROI from the file: a drawn shape (its windows: those entirely inside it) or a box."""
        info = self._info or {}
        shapes = info.get("Frame ROI Shapes") or {}
        if f in shapes:
            return shape_roi(self._axial, self._lateral, *shapes[f]["outline_mm"])
        return sector_roi_from_box(self._axial, self._lateral, *info["Frame ROIs"][f]["box_mm"])

    def _show_roi_label(self) -> None:
        l1, l2 = self._roi.lines
        d0, d1 = self._roi.depth_range_mm
        drawn = getattr(self._roi, "rf_mask", None) is not None
        source = ("drawn ROI: the windows entirely inside it" if drawn
                  else "bounding A-lines / depths of the segmentation" if self._info is None else "Guided ROI")
        if self._frame_rois:
            kind = "Automatic ROI" if (self._info or {}).get("Automatic ROI") else "ROI per frame"
            n_drawn = sum(1 for r in self._frame_rois.values() if getattr(r, "rf_mask", None) is not None)
            drawn = f" ({n_drawn} drawn: windows entirely inside them)" if n_drawn else ""
            self._roi_label.setText(f"{kind}: {len(self._frame_rois)} frame ROIs{drawn}, together A-lines {l1}-{l2}, "
                                    f"depth {d0 * CM:.1f}-{d1 * CM:.1f} cm")
            return
        self._roi_label.setText(f"ROI ({source}): A-lines {l1}-{l2}, depth {d0 * CM:.1f}-{d1 * CM:.1f} cm")

    def _method_key(self) -> str:
        return self._method.currentData() or "multitaper"

    def _avoid_freqs(self) -> tuple:
        text = self._avoid.text().replace(";", ",").strip()
        if not text:
            return ()
        return tuple(float(v) for v in text.split(",") if v.strip())

    # ------------------------------------------------------------------ compute
    def _compute(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        try:
            avoid = self._avoid_freqs()
        except ValueError:
            self._error.setText("Avoid frequencies: numbers in MHz, separated by commas.")
            self._error.show()
            return
        band = self._band
        ckw = dict(window_length_mm=self._win_len.value(), window_width_mm=self._win_wid.value(),
                   threshold=self._threshold.value(), ax_window_factor=self._ax_factor.value(),
                   lat_window_factor=self._lat_factor.value())
        kw = dict(kappa=self._kappa.value(), avoid_freq=avoid, min_overlap_ax=self._ov_ax.value() / 100,
                  min_overlap_lat=self._ov_lat.value() / 100,
                  trim_to_common=self._needs_trim() and self._trim.isChecked(),
                  sample_frames=list(self._frames), n_workers=n_workers(), frame_rois=self._frame_rois,
                  method=self._method_key(), full_windows=True)   # windows entirely inside each frame's ROI
        roi = self._roi
        if self._result is not None and len(self._result.frames) > 1 and any(self._keep):
            # recompute with the frames in use (left-out frames stay out, added frames stay in)
            self._frames = [f for f, k in zip(self._result.frames, self._keep) if k]
            kw["sample_frames"] = list(self._frames)

        def work(report):
            roi_band = band
            if roi_band is None:   # not saved with the ROI: first-pass band in this ROI first
                roi_band = first_pass_band_for_roi(self._image, roi, ckw,
                                                   report=lambda f, m: report(0.1 * f, m))
                self._band = roi_band
            return power_spectral_estimation_from_image(self._image, roi, roi_band_mhz=roi_band, correlation_kwargs=ckw,
                                                        progress=lambda f, m: report(0.1 + 0.9 * f, m)
                                                        if band is None else report(f, m), **kw)

        self._result = None
        self._error.hide()
        self._accept_button.setEnabled(False)
        self._compute_button.setEnabled(False)
        self._results_sec.hide()
        self._results.hide()
        self._details.hide()
        self._change_button.hide()
        self._show_roi_box.hide()
        self._fail_nav.hide()
        self._progress.setValue(0)
        self._progress.hide()
        self._progress_label.setText(STARTING_TEXT)
        self._set_busy(True)
        self._worker = Worker(work, self, with_progress=True)
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _set_busy(self, busy: bool) -> None:
        """Progress panel in the main frame while computing; afterwards the results figure if there
        are results, else back to the parameter confirmation."""
        if busy:
            self._main.setCurrentWidget(self._busy)
        elif self._result is not None:
            self._main.setCurrentWidget(self._results_page)
        else:
            self._show_confirm()

    def _on_progress(self, frac: float, msg: str) -> None:
        if not self._progress.isVisible():
            if "spectra" not in msg.lower():   # correlation lengths, first-pass band, tapers, grid
                return
            self._progress.show()                 # the power spectra have started
        self._progress.setValue(int(1000 * frac))
        self._progress_label.setText(f"{msg}  ({frac:.0%})")

    def _on_done(self, result) -> None:
        self._update_compute_enabled()
        self._result = result
        self._set_busy(False)
        self._results_sec.show()
        self._results.show()
        self._change_button.show()
        self._show_roi_box.show()
        self._show_roi_label()   # shows the first-pass band if it was computed in this run
        self._keep = [True] * len(result.frames)
        self._view = None
        self._comb_bw, self._mean_ps = result.bandwidth, result.sample_spectra
        self._fill_frames_table()
        self._refresh_results()
        self._sel = self._default_window()
        self._grid_view = None
        self._update_failing_nav()
        try:
            self._redraw()
        except Exception as e:  # never let a plotting problem take down the app
            self._error.setText(f"Could not draw the results: {e}")
            self._error.show()

    def _refresh_results(self) -> None:
        """Sidebar results and details for the band shared by the frames in use."""
        result = self._result
        p, g, bw = result.parameters, result.grid, self._comb_bw
        c = p.check
        rows = "".join(
            f"<tr><td>{nw:g}</td><td>{k}</td><td>{w:.2f}</td><td>{wb:.2f}</td><td>{s}</td></tr>"
            for nw, k, w, wb, s in zip(c.nw, c.k, c.w_mhz, c.w_over_b, c.status))
        note = (f"<br>{p.note}" if p.note else "") + (
            f"<br><span style='color:{DIFFERS}'>{p.warning}</span>" if getattr(p, "warning", "") else "")
        n_note = (f"<br><span style='color:{MUTED}'>Grid windows are {int(g.ax_lengths[0])} samples; NW chosen "
                  f"for N = {p.n}</span>" if int(g.ax_lengths[0]) != p.n else "")
        usable_colour = TEXT if bw.n_usable == bw.n_windows else UNUSABLE
        multi = sum(self._keep) > 1
        every = " in every frame" if multi else ""
        frames_line = self._frames_summary()
        method = getattr(result, "method", "multitaper")
        estimator = result.context.get("estimator") if result.context else None
        lo_s, hi_s = bw.shared_strict
        has_band = bool(np.isfinite(lo_s) and np.isfinite(hi_s) and hi_s > lo_s)
        band_line = (f"<b>Analysis band</b>: <b>{lo_s:.1f} - {hi_s:.1f} MHz</b> (valid in every window{every})"
                     if has_band else
                     f"<span style='color:{UNUSABLE}'><b>No shared band</b>: the edges found in the windows do not "
                     f"overlap" + (" (the rectangular periodogram is noisy: try Hann, Welch or multitaper)"
                                   if method == "rectangular" else "") + "</span>")
        self._results.setText(
            f"<b>Spectra</b>: {METHOD_LABELS.get(method, method)}<br>"
            f"<b>Window size</b>: <b>{result.ax_window_mm:.1f} mm</b> axial \u00d7 "
            f"<b>{result.lat_window_mm:.1f} mm</b> lateral<br>"
            f"{band_line}<br>"
            f"<span style='color:{usable_colour}'>{bw.n_usable} of {bw.n_windows} windows usable in sample and "
            f"reference{every}</span>{frames_line}{note}")
        self._details.show()
        if method == "multitaper":
            method_details = (
                f"<b>Band for NW</b>: {p.roi_band_mhz[0]:.2f}-{p.roi_band_mhz[1]:.2f} -> "
                f"{p.band_mhz[0]:.1f}-{p.band_mhz[1]:.1f} MHz<br>"
                f"<b>NW {p.nw:g}</b> (recommended {c.nw_recommended:.2f}), K = {p.k} tapers, W = {p.w_mhz:.2f} MHz "
                f"= {p.w_mhz / (p.band_mhz[1] - p.band_mhz[0]):.2f} x B{note}{n_note}<br>"
                f"<table cellspacing='4'><tr><td><b>NW</b></td><td><b>K</b></td><td><b>W (MHz)</b></td>"
                f"<td><b>W/B</b></td><td><b>Status</b></td></tr>{rows}</table>")
        else:
            method_details = (f"<b>{estimator.describe(p.fs_mhz) if estimator is not None else METHOD_LABELS[method]}"
                              f"</b> (band-edge guard {p.w_mhz:.2f} MHz)<br>")
        self._details.setText(
            f"<b>Final window</b> (correlation inside the ROI): <b>{result.ax_window_mm:.1f} mm</b> axial x "
            f"<b>{result.lat_window_mm:.1f} mm</b> lateral<br>"
            + method_details +
            f"<b>Grid</b>: {g.shape[0]} x {g.shape[1]} windows, {int(g.ax_lengths[0])} samples x "
            f"{int(g.lat_widths.min())}-{int(g.lat_widths.max())} lines, overlap {g.ax_overlap.min():.0%} axial / "
            f"{g.lat_overlap.min():.0%} lateral<br>"
            f"<span style='color:{usable_colour}'><b>{bw.n_usable} of {bw.n_windows}</b> windows usable in sample "
            f"and reference{every}</span><br>"
            f"<b>Shared band</b> (valid in every window{every}): "
            f"{bw.shared_strict[0]:.1f}-{bw.shared_strict[1]:.1f} MHz"
            + (f"<br><b>Trimmed</b>: sample and reference cut to {self._acq.common_samples} samples "
               f"({self._acq.common_depth_mm:.1f} mm)" if self._needs_trim() and self._trim.isChecked() else ""))
        self._accept_button.setEnabled(bool(np.all(np.isfinite(self._chosen_band()))) and any(self._keep))

    def _edge_frames(self):
        """(low-edge frames, high-edge frames, frames with no band): indices of the used frames that set
        the edges of the shared band. Compared on each frame's unrounded edges (the highest low edge
        and the lowest high edge over its usable windows), so ties from the 0.1 MHz rounding do not
        list every frame."""
        used = [k for k, keep in enumerate(self._keep) if keep]
        if len(used) <= 1:
            return [], [], []
        fbs = self._result.frame_bandwidths
        lows, highs, none = {}, {}, []
        lo_ref, hi_ref = {}, {}       # the edge comes from the reference band there (same in every frame)
        for k in used:
            b = fbs[k]
            u = np.asarray(b.shared_usable, bool)
            if not u.any():
                none.append(k)
                continue
            lo_w = np.where(u, b.shared_low, -np.inf)
            hi_w = np.where(u, b.shared_high, np.inf)
            i_lo, i_hi = np.unravel_index(np.argmax(lo_w), u.shape), np.unravel_index(np.argmin(hi_w), u.shape)
            lows[k], highs[k] = float(lo_w[i_lo]), float(hi_w[i_hi])
            lo_ref[k] = bool(b.ref_low[i_lo] >= b.shared_low[i_lo] - 1e-9)
            hi_ref[k] = bool(b.ref_high[i_hi] <= b.shared_high[i_hi] + 1e-9)
        if not lows:
            return [], [], none
        lo, hi = max(lows.values()), min(highs.values())
        lo_set = [k for k, v in lows.items() if v >= lo - 1e-9]
        hi_set = [k for k, v in highs.items() if v <= hi + 1e-9]
        # set by the reference: an empty list means "the reference" (see _frames_summary)
        lo_set = [] if all(lo_ref[k] for k in lo_set) else [k for k in lo_set if not lo_ref[k]]
        hi_set = [] if all(hi_ref[k] for k in hi_set) else [k for k in hi_set if not hi_ref[k]]
        return lo_set, hi_set, none

    def _frames_summary(self) -> str:
        """Results line for several cine frames ("" for one): which frames set the band edges."""
        n_all, n_used = len(self._result.frames), sum(self._keep)
        if n_all <= 1:
            return ""
        left_out = f" ({n_all - n_used} left out)" if n_used < n_all else ""
        line = f"<br>{n_used} cine frames used{left_out}"
        if n_used <= 1:
            return line
        lows, highs, none = self._edge_frames()
        names = lambda ks: ", ".join(str(self._num(self._result.frames[k])) for k in ks)
        lo, hi = self._comb_bw.shared_strict
        parts = []
        if np.isfinite(lo):
            parts.append(f"low edge {lo:.1f} MHz set by " + (
                f"frame{'s' if len(lows) > 1 else ''} <span style='color:{DIFFERS}'>{names(lows)}</span>"
                if lows else "the reference"))
        if np.isfinite(hi):
            parts.append(f"high edge {hi:.1f} MHz by " + (
                f"frame{'s' if len(highs) > 1 else ''} <span style='color:{DIFFERS}'>{names(highs)}</span>"
                if highs else "the reference"))
        if none:
            parts.append(f"<span style='color:{UNUSABLE}'>no band in frame{'s' if len(none) > 1 else ''} "
                         f"{names(none)}</span>")
        return line + ("; " + "; ".join(parts) if parts else "")

    # ------------------------------------------------------------------ frames (cine)
    def _build_frames_box(self) -> QFrame:
        """Cine frames under the plots (as on the Guided ROI screen): a bar across the cine (green: used, red:
        left out, grey: not computed; amber line: sets a band edge), click / arrows / slider to show a frame,
        All frames combined, Use / Don't use the frame shown, Add frames (accepted frames not computed yet)."""
        box = QFrame()
        box.setObjectName("framesBox")
        box.setStyleSheet("QFrame#framesBox { border: 1px solid rgb(90, 90, 90); border-radius: 6px; }")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(10, 6, 10, 6)
        head = QHBoxLayout()
        title = QLabel("Cine Frames")
        tf = title.font()
        tf.setBold(True)
        tf.setPointSize(tf.pointSize() + 2)
        title.setFont(tf)
        sq = "&#9632;"
        key = QLabel(f"<span style='color:{ACCEPTED_GREEN}'>{sq}</span> used &nbsp; "
                     f"<span style='color:{UNUSABLE}'>{sq}</span> left out &nbsp; "
                     f"<span style='color:{DIFFERS}'>&#9473;</span> sets a band edge &nbsp; "
                     f"<span style='color:#4a4a4a'>{sq}</span> not computed")
        head.addWidget(title)
        head.addSpacing(14)
        head.addWidget(key)
        head.addStretch(1)
        lay.addLayout(head)
        self._view_label = QLabel("")            # its own row, so it is never cut off
        self._view_label.setWordWrap(True)
        lay.addWidget(self._view_label)
        self._strip = _ResultStrip(max(1, self._n_image_frames()))
        self._strip.frame_clicked.connect(self._on_strip_clicked)
        lay.addWidget(self._strip)
        nav = QHBoxLayout()
        self._view_prev, self._view_next = QPushButton("\u25c0"), QPushButton("\u25b6")
        for b, step, tip in ((self._view_prev, -1, "Previous computed frame"),
                             (self._view_next, 1, "Next computed frame")):
            b.setFixedWidth(36)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c, s=step: self._step_view(s))
        self._view_slider = QSlider(Qt.Orientation.Horizontal)
        self._view_slider.setToolTip("Computed frames: the plots show the frame chosen")
        self._view_slider.valueChanged.connect(lambda v: self._set_view(v))
        self._all_button = QPushButton("All frames combined")
        self._all_button.setCheckable(True)
        self._all_button.setToolTip("Show the frames in use combined (mean spectra, the band shared by every frame)")
        self._all_button.clicked.connect(lambda on: self._set_view(None) if on else self._set_view(
            self._view_slider.value()))
        self._use_button = QPushButton("")
        self._use_button.setMinimumWidth(200)
        self._use_button.setToolTip("Use or leave out the frame shown (the band is the one shared by the frames used)")
        self._use_button.clicked.connect(self._toggle_use_frame)
        self._add_frames_button = QPushButton("Add frames...")
        self._add_frames_button.clicked.connect(self._on_add_frames)
        nav.addWidget(self._all_button)
        nav.addSpacing(8)
        nav.addWidget(self._view_prev)
        nav.addWidget(self._view_slider, 1)
        nav.addWidget(self._view_next)
        nav.addSpacing(12)
        nav.addWidget(self._use_button)
        nav.addWidget(self._add_frames_button)
        lay.addLayout(nav)
        self._add_progress = QProgressBar()
        self._add_progress.setRange(0, 1000)
        self._add_progress.setTextVisible(False)
        self._add_progress.setFixedHeight(10)
        self._add_progress_label = hint("")
        lay.addWidget(self._add_progress)
        lay.addWidget(self._add_progress_label)
        self._add_progress.hide()
        self._add_progress_label.hide()
        return box

    def _n_image_frames(self) -> int:
        rf = getattr(self._image, "rf_data", None)
        return int(rf.shape[0]) if rf is not None and np.ndim(rf) == 3 else 1

    def _fill_frames_table(self) -> None:
        """Refresh the cine bar (name kept from the frames table it replaced)."""
        r = self._result
        multi = r is not None and len(r.frames) > 1
        self._frames_box.setVisible(multi or bool(self._add_candidates()))
        if r is None:
            return
        lows, highs, none = self._edge_frames()
        edges = set(lows) | set(highs) | set(none)
        s = self._strip
        s.computed = {int(f): k for k, f in enumerate(r.frames)}
        s.used = {int(f) for f, keep in zip(r.frames, self._keep) if keep}
        s.edges = {int(r.frames[k]) for k in edges}
        s.selected = set(s.used)
        s.current = int(r.frames[self._view]) if self._view is not None else -1
        s.update()
        self._view_slider.blockSignals(True)
        self._view_slider.setRange(0, max(0, len(r.frames) - 1))
        if self._view is not None:
            self._view_slider.setValue(self._view)
        self._view_slider.blockSignals(False)
        self._all_button.setChecked(self._view is None)
        self._update_view_nav()
        cands = self._add_candidates()
        self._add_frames_button.setEnabled(bool(cands) and self._add_worker is None)
        self._add_frames_button.setToolTip(f"{len(cands)} more accepted frames from Guided ROI can be added" if cands
                                           else "No other accepted frames from Guided ROI")

    def _on_strip_clicked(self, pos: int) -> None:
        k = self._strip.computed.get(int(pos)) if self._result is not None else None
        if k is not None:
            self._set_view(k)

    def _toggle_use_frame(self) -> None:
        """Use / leave out the frame shown (at least one frame stays in use)."""
        k = self._view
        if self._result is None or k is None:
            return
        if self._keep[k] and sum(self._keep) <= 1:
            return
        self._keep[k] = not self._keep[k]
        self._recombine()

    def _recombine(self) -> None:
        """Band shared by the frames in use, from the stored per-frame bands (no recomputation)."""
        used = [k for k, keep in enumerate(self._keep) if keep]
        self._comb_bw, self._mean_ps = recombine_frames(self._result, used)
        self._fill_frames_table()
        self._refresh_results()
        self._after_view_change()

    def _set_view(self, k) -> None:
        if self._result is None:
            return
        if k == self._view:
            self._update_view_nav()
            return
        self._view = k
        self._strip.current = int(self._result.frames[k]) if k is not None else -1
        self._strip.update()
        self._all_button.setChecked(k is None)
        if k is not None:
            self._view_slider.blockSignals(True)
            self._view_slider.setValue(k)
            self._view_slider.blockSignals(False)
        self._update_view_nav()
        self._after_view_change()

    def _step_view(self, step: int) -> None:
        n = len(self._result.frames) if self._result is not None else 0
        if n <= 1:
            return
        k = (self._view_slider.value() if self._view is None else self._view) + step
        self._set_view(min(max(k, 0), n - 1))

    def _update_view_nav(self) -> None:
        r = self._result
        if r is None:
            return
        n = len(r.frames)
        k = self._view
        if k is None:
            lo, hi = self._comb_bw.shared_strict
            band = f"{lo:.1f}-{hi:.1f} MHz" if np.isfinite(lo) and hi > lo else "no shared band"
            self._view_label.setText(f"Showing: <b>all {sum(self._keep)} used frames combined</b> &nbsp; band {band}, "
                                     f"{self._comb_bw.n_usable} / {self._comb_bw.n_windows} windows usable")
            self._use_button.setEnabled(False)
            self._use_button.setText("Show a frame to use / leave it out")
            self._use_button.setStyleSheet(IDLE_STYLE)
        else:
            b = r.frame_bandwidths[k]
            lo, hi = b.shared_strict
            band = f"{lo:.1f}-{hi:.1f} MHz" if np.isfinite(lo) and hi > lo else "no band"
            lows, highs, none = self._edge_frames()
            sets = (" &nbsp;<span style='color:%s'>sets the %s</span>" % (DIFFERS, " and ".join(
                    w for w, ks in (("low edge", lows), ("high edge", highs), ("band (none)", none)) if k in ks))
                    if k in set(lows) | set(highs) | set(none) else "")
            state = "" if self._keep[k] else f" &nbsp;<span style='color:{UNUSABLE}'>left out</span>"
            self._view_label.setText(f"Showing: frame <b>{self._num(r.frames[k])}</b> ({k + 1} of {n} computed) "
                                     f"&nbsp; band {band}, {b.n_usable} / {b.n_windows} windows usable{sets}{state}")
            self._use_button.setEnabled(not (self._keep[k] and sum(self._keep) <= 1))
            self._use_button.setText(f"Leave out frame {self._num(r.frames[k])}" if self._keep[k]
                                     else f"Use frame {self._num(r.frames[k])}")
            self._use_button.setStyleSheet(LEAVE_OUT_STYLE if self._keep[k] else USE_STYLE)
        self._view_prev.setEnabled(k is None or k > 0)
        self._view_next.setEnabled(k is None or k < n - 1)

    def _after_view_change(self) -> None:
        m = np.asarray(self._view_bw().mask, bool)
        if self._sel is None or not m[self._sel]:
            self._sel = self._default_window()
        self._update_failing_nav()
        try:
            self._redraw()
        except Exception as e:  # never let a plotting problem take down the app
            self._error.setText(f"Could not draw the results: {e}")
            self._error.show()

    def _view_bw(self):
        """Bands shown in the plots: the frame selected in the frames table, or all used frames."""
        if self._view is None:
            return self._comb_bw
        return self._result.frame_bandwidths[self._view]

    def _view_sample(self, i: int, j: int) -> np.ndarray:
        if self._view is None:
            return self._mean_ps[i, j]
        ps = self._result.frame_spectrum(self._view, i, j)
        return np.full(self._result.freq.shape, np.nan) if ps is None else ps

    def _add_candidates(self) -> list:
        """Accepted frames from Guided ROI not computed yet (with their own ROI for Automatic ROI)."""
        info = self._info or {}
        acc = [int(f) for f in (info.get("Accepted Frames") or [])]
        if self._frame_rois is not None:
            own = self._frames_with_own_roi()
            acc = [f for f in acc if f in own]
        done = set(self._result.frames) if self._result is not None else set(self._frames)
        return [f for f in acc if f not in done]

    def _on_add_frames(self) -> None:
        cands = self._add_candidates()
        if not cands or self._result is None or self._add_worker is not None:
            return
        checks = (self._info or {}).get("Frame Checks") or {}
        dlg = AddFramesDialog(cands, checks, auto=self._frame_rois is not None, parent=self, numbers=self._numbers)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        frames = dlg.chosen()
        if not frames:
            return
        rois = None
        if self._frame_rois is not None:
            for f in frames:
                self._frame_rois[f] = self._frame_roi(f)
            rois = self._frame_rois
        est, grid_roi = self._result, self._roi

        def work(report):
            return add_frames_from_image(est, self._image, grid_roi, frames, frame_rois=rois, n_workers=n_workers(),
                                         full_windows=True,
                                         progress=report)

        self._add_frames_button.setEnabled(False)
        self._strip.setEnabled(False)
        self._change_button.setEnabled(False)
        self._accept_button.setEnabled(False)
        self._add_progress.setValue(0)
        self._add_progress.show()
        self._add_progress_label.setText(f"Adding {len(frames)} frame{'s' if len(frames) > 1 else ''}...")
        self._add_progress_label.show()
        self._add_worker = Worker(work, self, with_progress=True)
        self._add_worker.progress.connect(lambda f, m: (self._add_progress.setValue(int(1000 * f)),
                                                         self._add_progress_label.setText(m)))
        self._add_worker.done.connect(self._on_frames_added)
        self._add_worker.failed.connect(self._on_add_failed)
        self._add_worker.start()

    def _end_add(self) -> None:
        self._add_worker = None
        self._add_progress.hide()
        self._add_progress_label.hide()
        self._strip.setEnabled(True)
        self._change_button.setEnabled(True)

    def _on_frames_added(self, est) -> None:
        used = {f: k for f, k in zip(self._result.frames, self._keep)}   # frames come back in cine order
        shown = self._result.frames[self._view] if self._view is not None else None
        self._end_add()
        self._result = est
        self._keep = [used.get(f, True) for f in est.frames]
        self._view = list(est.frames).index(shown) if shown is not None else None
        self._frames = list(est.frames)
        self._frames_note.setText(self._frames_note_text())
        self._recombine()

    def _on_add_failed(self, error) -> None:
        self._end_add()
        self._fill_frames_table()
        self._refresh_results()
        self._error.setText(f"Could not add the frames: {error}")
        self._error.show()

    def _on_failed(self, error) -> None:
        self._update_compute_enabled()
        self._set_busy(False)
        self._results.hide()
        self._error.setText(str(error))
        self._error.show()
        self._settings_sec.set_open(True)        # the settings are the way to fix it

    def _chosen_band(self) -> tuple:
        """The analysis band: the strict shared band (valid in every window)."""
        return self._comb_bw.shared_strict

    def _default_window(self):
        """Deepest row, middle column; with per-frame ROIs the
        deepest evaluated row and its evaluated column nearest the middle."""
        n_ax, n_lat = self._result.grid.shape
        cov = np.asarray(self._view_bw().mask, bool)
        if cov.all() or not cov.any():
            return n_ax - 1, n_lat // 2
        i = int(np.flatnonzero(cov.any(axis=1))[-1])
        cols = np.flatnonzero(cov[i])
        return i, int(cols[np.argmin(np.abs(cols - n_lat // 2))])

    # ------------------------------------------------------------------ figure
    def _legend_below(self, ax, **kwargs) -> None:
        """Legend centred below the axes, LEGEND_OFFSET_PT under its bottom edge (clear of the x-axis
        tick labels and title at any figure size)."""
        off = ScaledTranslation(0, -LEGEND_OFFSET_PT / 72, ax.figure.dpi_scale_trans)
        style_legend(ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                               bbox_transform=ax.transAxes + off, **kwargs))

    def _redraw(self) -> None:
        r = self._result
        fig = self._fig
        fig.clear()
        # constrained layout: room for every title, axis label and legend, recomputed at each draw / resize
        fig.set_layout_engine("constrained", h_pad=0.08, w_pad=0.08, hspace=0.06, wspace=0.06)
        gs = fig.add_gridspec(2, 2)
        # top: window size and band vs depth; bottom: the window grid (click) and that window's spectra
        self._plot_correlation(fig.add_subplot(gs[0, 0]))
        self._plot_band_depth(fig.add_subplot(gs[0, 1]))
        self._ax_grid = fig.add_subplot(gs[1, 0])
        self._plot_grid(self._ax_grid)
        self._ax_spec = fig.add_subplot(gs[1, 1])
        self._plot_spectra(self._ax_spec)
        lo, hi = self._chosen_band()
        shown = ""
        if len(r.frames) > 1:
            shown = ("  |  Showing: all used frames combined" if self._view is None else
                     f"  |  Showing: frame {self._num(r.frames[self._view])}")
        method = getattr(r, "method", "multitaper")
        how = f"Multitaper Power Spectra in the ROI: NW {r.parameters.nw:g}" if method == "multitaper" else \
            f"{METHOD_LABELS.get(method, method)} Power Spectra in the ROI"
        fig.suptitle(f"{how}, {r.ax_window_mm:.1f} x "
                     f"{r.lat_window_mm:.1f} mm Windows\nAnalysis Band {lo:.1f} - {hi:.1f} MHz{shown}", color=TEXT,
                     fontsize=11)
        self._canvas.draw_idle()

    def _view_bmode(self) -> np.ndarray:
        """B-mode (dB) of the frame shown (all frames combined: the first frame), cached per frame."""
        r = self._result
        rf = np.asarray(self._image.rf_data)
        if self._view is None or rf.ndim != 3:
            return self._bmode
        f = int(r.frames[self._view])
        cache = self.__dict__.setdefault("_bmode_cache", {})
        if f not in cache:
            cache[f] = bmode_db(rf[f])
        return cache[f]

    def _freq_limits(self) -> tuple:
        """(band plot low, band plot high, spectra plot high) MHz over every computed frame, so the frequency axes
        stay the same while stepping through the frames."""
        r = self._result
        key = (id(r), len(r.frames))
        if getattr(self, "_freq_lim_key", None) != key:
            bws = list(r.frame_bandwidths) or [r.bandwidth]
            def vals(name):
                a = np.concatenate([np.ravel(getattr(b, name)) for b in bws])
                return a[np.isfinite(a)]
            lows, highs = vals("shared_low"), vals("shared_high")
            edges = np.r_[vals("sample_high"), vals("ref_high"), 0]
            f_top = float(r.freq[-1])
            lo = max(0.0, float(lows.min()) - 0.5) if lows.size else 0.0
            hi = min(f_top, float(highs.max()) + 0.5) if highs.size else f_top
            spec = min(f_top, 1.5 * float(edges.max())) if edges.max() > 0 else f_top
            self._freq_lim, self._freq_lim_key = (lo, hi, spec), key
        return self._freq_lim

    def _plot_correlation(self, ax) -> None:
        """Suggested window size (factor x correlation length) at each depth in the ROI; the window
        used is the largest of each (dashed)."""
        r = self._result
        c = r.correlation
        d = c.depths_mm * CM
        for values, final, colour, label in (
                (c.recommended_ax_window_mm, r.ax_window_mm, AXIAL, f"Axial ({c.ax_window_factor:g}x length)"),
                (c.recommended_lat_window_mm, r.lat_window_mm, LATERAL, f"Lateral ({c.lat_window_factor:g}x width)")):
            ax.step(values, d, where="mid", color=colour, linewidth=2, label=label)
            if np.isfinite(final):
                ax.axvline(final, color=colour, linestyle="--", linewidth=1.2,
                           label=f"{label.split(' (')[0]} used: {final:.1f} mm")
        ax.invert_yaxis()
        finals = [v for v in (r.ax_window_mm, r.lat_window_mm) if np.isfinite(v)]
        ax.set_xlim(0, 1.3 * max(finals) if finals else None)
        style_axes(ax, "Suggested Window Size vs. Depth", "Window size (mm)", "Depth (cm)")
        self._legend_below(ax, ncol=2)

    def _plot_windows_used(self, ax) -> None:
        """Outer edge of the windows used (magenta dashed, black edge): the frame shown's, or every used
        frame's together (all frames combined). Cached per view."""
        from engines.qus.quantus.seg_loading.correlation_length.roi import mask_outline
        r = self._result
        if r is None or not getattr(r, "frame_masks", None):
            return
        ks = [self._view] if self._view is not None else [k for k in range(len(r.frames))
                                                           if k < len(self._keep) and self._keep[k]]
        key = (id(r), tuple(ks), len(r.frames))
        if getattr(self, "_win_outline_key", None) != key:
            g = r.grid
            used = np.zeros(g.shape, bool)
            for k in ks:
                used |= np.asarray(r.frame_masks[k], bool)
            m = np.zeros(self._axial.shape, bool)
            for i, j in zip(*np.nonzero(used)):
                m[int(g.start_ax[i, j]):int(g.end_ax[i, j]) + 1, int(g.start_lat[i, j]):int(g.end_lat[i, j]) + 1] = True
            step = max(1, self._axial.shape[0] // 800)
            self._win_outline = mask_outline(m, self._axial, self._lateral, step) if m.any() else []
            self._win_outline_key = key
        for k, line in enumerate(self._win_outline):   # magenta: stands out against the yellow ROI and the grey grid
            ax.plot(line[:, 0] * CM, line[:, 1] * CM, color=WINDOWS_EDGE, linewidth=1.6, linestyle="--", zorder=4,
                    path_effects=[patheffects.withStroke(linewidth=3.0, foreground="black")],
                    label="Windows used (outer edge)" if k == 0 else None)

    def _plot_grid(self, ax) -> None:
        r = self._result
        ax.pcolormesh(self._lateral * CM, self._axial * CM, self._view_bmode(), cmap="gray", vmin=-60, vmax=0,
                      shading="nearest", rasterized=True)
        x, z = (v * CM for v in r.grid.centres_mm(self._axial, self._lateral))
        bad = self._failing_mask()
        u = ~bad
        # usable windows are not marked (they cover the ROI); only the failing ones are
        if bad.any():   # failing windows: large markers on top, easy to see and click
            ax.scatter(x[bad], z[bad], s=36, marker="x", color=UNUSABLE, linewidths=1.6, zorder=5,
                       label=f"Not usable ({int(bad.sum())})")
        roi = self._roi
        closed = lambda a: (np.r_[a.x_mm, a.x_mm[0]] * CM, np.r_[a.z_mm, a.z_mm[0]] * CM)
        if not self._show_roi_box.isChecked():
            pass                # ROI outlines hidden: only the windows analysed (magenta dashed) show the region
        elif self._frame_rois:   # each frame its own ROI; the grid covers their union
            ax.plot(*closed(roi), color=MUTED, linewidth=2.0, linestyle="--", label="Grid extent (all frame ROIs)")
            shown = r.frames[self._view] if self._view is not None else None
            if shown is not None and shown in self._frame_rois:      # one frame: only its ROI
                ax.plot(*closed(self._frame_rois[shown]), color=ROI_YELLOW, linewidth=3.2,
                        path_effects=[patheffects.withStroke(linewidth=5, foreground="black")],
                        label=f"Frame {self._num(shown)} ROI")
            else:                                                     # all frames: every ROI, faint
                for k, fr in enumerate(self._frame_rois.values()):
                    ax.plot(*closed(fr), color=ROI_YELLOW, linewidth=1.8, alpha=0.6,
                            label=f"Frame ROIs ({len(self._frame_rois)})" if k == 0 else None)
        else:
            ax.plot(*closed(roi), color=ROI_YELLOW, linewidth=3.2,
                    path_effects=[patheffects.withStroke(linewidth=5, foreground="black")], label="ROI")
        self._plot_windows_used(ax)
        i, j = self._sel
        g = r.grid
        rows = [g.start_ax[i, j], g.end_ax[i, j]]
        cols = np.arange(g.start_lat[i, j], g.end_lat[i, j] + 1)
        bx = np.r_[self._lateral[rows[0], cols], self._lateral[rows[1], cols[::-1]], self._lateral[rows[0], cols[0]]]
        bz = np.r_[self._axial[rows[0], cols], self._axial[rows[1], cols[::-1]], self._axial[rows[0], cols[0]]]
        ax.plot(bx * CM, bz * CM, color="white", linewidth=1.5, label="Selected window")
        ax.set_aspect("equal", adjustable="datalim")
        if self._grid_view is not None:   # keep the user's zoom across redraws
            ax.set_xlim(*self._grid_view[0])
            ax.set_ylim(*self._grid_view[1])
        else:
            pad = 5.0                                  # mm
            ax.set_xlim((roi.x_mm.min() - pad) * CM, (roi.x_mm.max() + pad) * CM)
            ax.set_ylim((roi.z_mm.max() + pad) * CM, max(roi.z_mm.min() - pad, float(np.nanmin(self._axial))) * CM)
        style_axes(ax, "Window Grid (Click a Window to Show Its Spectra)" if u.all() else
                   "Window Grid (Click a Window, e.g. a Red \u2715; Scroll to Zoom)", "Lateral (cm)", "Depth (cm)")
        ax.set_facecolor("black")
        ax.grid(False)
        self._legend_below(ax, ncol=2, markerscale=2)

    def _plot_spectra(self, ax) -> None:
        r = self._result
        i, j = self._sel
        bw, f = self._view_bw(), r.freq
        with np.errstate(divide="ignore", invalid="ignore"):
            s_db = 10 * np.log10(self._view_sample(i, j))
            r_db = 10 * np.log10(r.reference_spectra[i, j])
        n_f = sum(self._keep)
        label = ("Sample" if len(r.frames) <= 1 else f"Sample (frame {self._num(r.frames[self._view])})"
                 if self._view is not None else f"Sample (mean of {n_f} frames)")
        ax.plot(f, s_db, color=SAMPLE, linewidth=1.5, label=label)
        ax.plot(f, r_db, color=REFERENCE, linewidth=1.5, label="Reference (mean)")
        for lo, hi, colour in ((bw.sample_low[i, j], bw.sample_high[i, j], SAMPLE),
                               (bw.ref_low[i, j], bw.ref_high[i, j], REFERENCE)):
            for v in (lo, hi):
                if np.isfinite(v):
                    ax.axvline(v, color=colour, linestyle="--", linewidth=1)
        slo, shi = bw.shared_low[i, j], bw.shared_high[i, j]
        if np.isfinite(slo) and np.isfinite(shi):
            ax.axvspan(slo, shi, color=USABLE, alpha=0.15, label="Shared band")
        w = r.parameters.w_mhz
        lo, hi = self._chosen_band()
        if np.isfinite(lo):
            ax.axvspan(lo - w, lo, color="white", alpha=0.08)
            ax.axvspan(hi, hi + w, color="white", alpha=0.08, label=f"±W smoothing ({w:.2f} MHz)")
        top = float(np.nanmax(np.r_[s_db[np.isfinite(s_db)], r_db[np.isfinite(r_db)]]))
        ax.set_ylim(top - 70, top + 5)
        ax.set_xlim(0, self._freq_limits()[2])          # the same for every frame shown
        depth = r.depths_mm[i]
        ok = bool(bw.shared_usable[i, j])
        style_axes(ax, f"Spectra at {depth * CM:.2f} cm, Window Column {j + 1} of {r.grid.shape[1]}"
                       + ("" if ok else "  (Not Usable)"), "Frequency (MHz)", "Power (dB)")
        if not ok:
            ax.title.set_color(UNUSABLE)
        self._legend_below(ax, ncol=2)

    def _plot_band_depth(self, ax) -> None:
        r = self._result
        bw, d = self._view_bw(), r.depths_mm * CM
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN rows
            lo =np.nanmean(np.where(bw.shared_usable, bw.shared_low, np.nan), axis=1)
            hi = np.nanmean(np.where(bw.shared_usable, bw.shared_high, np.nan), axis=1)
            lo_min = np.nanmax(np.where(bw.shared_usable, bw.shared_low, np.nan), axis=1)
            hi_min = np.nanmin(np.where(bw.shared_usable, bw.shared_high, np.nan), axis=1)
        ax.fill_betweenx(d, lo_min, hi_min, color=USABLE, alpha=0.15, linewidth=0, label="Valid in every window of row")
        ax.plot(lo, d, color=USABLE, linewidth=2, label="Shared band, row mean")
        ax.plot(hi, d, color=USABLE, linewidth=2)
        for k, v in enumerate(bw.shared_strict):
            if np.isfinite(v):
                ax.axvline(v, color="white", linewidth=1.3, label="Analysis band" if k == 0 else None)
        bad_rows = self._failing_mask().any(axis=1)
        if bad_rows.any():
            ax.plot(np.full(bad_rows.sum(), 0.02 * max(np.nanmax(np.r_[hi, 1]), 1)), d[bad_rows], "x",
                    color=UNUSABLE, label="Row with unusable windows")
        ax.invert_yaxis()
        ax.set_xlim(*self._freq_limits()[:2])           # the same for every frame shown
        style_axes(ax, "Shared Band vs. Depth", "Frequency (MHz)", "Depth (cm)")
        self._legend_below(ax, ncol=2)

    def _on_scroll(self, event) -> None:
        """Scroll on the window grid: zoom in / out around the cursor."""
        ax = getattr(self, "_ax_grid", None)
        if self._result is None or event.inaxes is not ax or event.xdata is None:
            return
        f = 0.8 if event.step > 0 else 1.25
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        cx, cy = event.xdata, event.ydata
        self._grid_view = ((cx + (x0 - cx) * f, cx + (x1 - cx) * f), (cy + (y0 - cy) * f, cy + (y1 - cy) * f))
        ax.set_xlim(*self._grid_view[0])
        ax.set_ylim(*self._grid_view[1])
        self._canvas.draw_idle()

    def _on_click(self, event) -> None:
        if self._result is None or event.inaxes is not getattr(self, "_ax_grid", None) or event.xdata is None:
            return
        if event.dblclick:   # double-click: back to the whole ROI
            self._grid_view = None
            self._redraw()
            return
        x, z = (v * CM for v in self._result.grid.centres_mm(self._axial, self._lateral))
        # distances in screen pixels, so "near" means the same at any zoom / aspect
        pts = self._ax_grid.transData.transform(np.c_[x.ravel(), z.ravel()])
        d2 = (pts[:, 0] - event.x) ** 2 + (pts[:, 1] - event.y) ** 2
        d2[~np.asarray(self._view_bw().mask, bool).ravel()] = np.inf   # only evaluated windows
        failing = self._failing_mask().ravel()
        if failing.any() and d2[failing].min() <= FAILING_SNAP_PX ** 2:
            k = int(np.flatnonzero(failing)[np.argmin(d2[failing])])   # a failing window near the click wins
        else:
            k = int(np.argmin(d2))
        self._select(np.unravel_index(k, x.shape))

    def _select(self, sel) -> None:
        self._sel = tuple(int(v) for v in sel)
        self._update_failing_nav()
        try:
            self._redraw()
        except Exception as e:
            self._error.setText(f"Could not draw the results: {e}")
            self._error.show()

    # ------------------------------------------------------------------ accept
    def config_params(self) -> dict:
        """Custom config parameters from the result (custom config loader format)."""
        r = self._result
        lo, hi = self._chosen_band()
        fs_hz = int(round(r.parameters.fs_mhz * 1e6))
        return {
            "transducer_freq_band": [0, fs_hz // 2],
            "analysis_freq_band": [int(round(lo * 1e6)), int(round(hi * 1e6))],
            "center_frequency": int(round((lo + hi) / 2 * 1e6)),
            "sampling_frequency": fs_hz,
            "ax_win_size": float(r.ax_window_mm),
            # Lateral size in A-lines, not mm: the analysis would convert mm with image_data.lateral_res,
            # which for a curvilinear probe is the line spacing at the middle of the image depth, not in
            # the ROI. The mean spacing over the ROI's window rows (what the spectra used) gives the
            # count at the ROI; for a linear array it equals the pitch, so nothing changes there.
            "lat_win_size": float(self._lat_window_lines()),
            "ax_win_size_units": "mm",
            "lat_win_size_units": "A-Lines",
            "window_thresh": float(self._win_thresh.value() / 100),
            "axial_overlap": float(self._ov_ax.value() / 100),
            "lateral_overlap": float(self._ov_lat.value() / 100),
            "speed_of_sound": 1540.0,
            # the spectra computed here: the analysis uses their windows and spectra (computed once)
            "precomputed_spectra": PrecomputedSpectra(
                estimate=r, frames=[f for f, keep in zip(r.frames, self._keep) if keep] or list(r.frames),
                method=getattr(r, "method", "multitaper")),
        }

    def _lat_window_lines(self) -> int:
        """Lateral window in A-lines: lateral window mm / mean A-line spacing over the ROI's window rows
        (curvilinear arrays: the spacing grows with depth, so this is the count at the ROI's middle)."""
        r = self._result
        spacing = float(np.mean(r.grid.delta_lats))
        return max(1, int(round(float(r.lat_window_mm) / spacing)))

    def _on_accept(self) -> None:
        if self._result is None:
            return
        if not np.all(np.isfinite(self._chosen_band())):
            self._error.setText("No shared band - nothing to use for the analysis config.")
            self._error.show()
            return
        self.params_accepted.emit(self.config_params())

    @property
    def result(self):
        return self._result

    # BaseViewMixin-style hooks used by the config coordinator
    def show_error(self, message: str) -> None:
        self._error.setText(message)
        self._error.show()

    def clear_error(self) -> None:
        self._error.hide()

    def show_loading(self) -> None:
        self._accept_button.setEnabled(False)

    def hide_loading(self) -> None:
        self._accept_button.setEnabled(self._result is not None)

    def shutdown(self) -> None:
        stop_worker(self._worker)


def _result_strip_paint(self, _e) -> None:
    from PyQt6.QtGui import QColor, QPainter
    p = QPainter(self)
    w, h = self.width(), self.height()
    for f in range(self.n):
        x0, x1 = int(f * w / self.n), int((f + 1) * w / self.n)
        if f not in self.computed:
            c = QColor("#4a4a4a")
        else:
            c = QColor(ACCEPTED_GREEN if f in self.used else UNUSABLE)
        p.fillRect(x0, 2, max(1, x1 - x0), h - 4, c)
        if f in self.edges:
            p.fillRect(x0, h - 5, max(1, x1 - x0), 3, QColor(DIFFERS))
    from src.qus.seg_loading.guided_roi.views.common import draw_frame_dividers
    draw_frame_dividers(p, self.n, w, h)
    if 0 <= self.current < self.n:
        x0, x1 = int(self.current * w / self.n), int((self.current + 1) * w / self.n)
        p.setPen(QColor("white"))
        p.drawRect(x0, 0, max(2, x1 - x0) - 1, h - 1)
    p.end()


def _ResultStrip(n_frames: int):
    """The cine bar of the results (FrameStrip with used / left out / not computed and band-edge marks)."""
    from src.qus.seg_loading.guided_roi.views.roi_band_page import FrameStrip

    class ResultStrip(FrameStrip):
        def __init__(self, n):
            super().__init__(n)
            self.computed, self.used, self.edges = {}, set(), set()
            self.current = -1
            self.setToolTip("One cell per cine frame. Green: used. Red: left out. Grey: not computed (Add frames). "
                            "Amber line: sets a band edge. White box: frame shown. Click a computed frame to show it.")

        paintEvent = _result_strip_paint

    return ResultStrip(n_frames)


class AddFramesDialog(QDialog):
    """Accepted frames from Guided ROI not computed yet; the ticked ones are added."""

    def __init__(self, frames, checks: dict, auto: bool = False, parent=None, numbers=None):
        super().__init__(parent)
        self.setWindowTitle("Add frames")
        lay = QVBoxLayout(self)
        text = ("Accepted frames from Guided ROI that are not in the results yet. The ticked frames are computed on "
                "the same window grid against the same reference (a few seconds each); their bands then join the "
                "shared band.")
        if auto:
            text += (" Automatic ROI: a frame whose ROI reaches outside the current grid only uses the grid "
                     "windows inside it.")
        lab = QLabel(text)
        lab.setWordWrap(True)
        lay.addWidget(lab)
        self._list = QListWidget()
        for f in frames:
            c = checks.get(f) or {}
            band = (f"power check band {c['lo']:.2f}-{c['hi']:.2f} MHz"
                    if c.get("lo") is not None and c.get("hi") is not None else "")
            it = QListWidgetItem(f"Frame {numbers[f] if numbers else f + 1}" + (f"   ({band})" if band else ""))
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked)
            it.setData(Qt.ItemDataRole.UserRole, int(f))
            self._list.addItem(it)
        lay.addWidget(self._list)
        row = QHBoxLayout()
        for label, state in (("Tick all", Qt.CheckState.Checked), ("Clear", Qt.CheckState.Unchecked)):
            b = QPushButton(label)
            b.clicked.connect(lambda _c, st=state: [self._list.item(i).setCheckState(st)
                                                     for i in range(self._list.count())])
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Add ticked frames")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.resize(460, 420)

    def chosen(self) -> list:
        return [int(self._list.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self._list.count())
                if self._list.item(i).checkState() == Qt.CheckState.Checked]
