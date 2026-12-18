"""Page 1 of the Window Sizes & ROI step: speckle correlation lengths on the reference phantom ->
recommended QUS window (quantus.seg_loading.correlation_length)."""

from typing import Optional

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QFormLayout, QFrame, QComboBox, QDoubleSpinBox, QCheckBox, QPushButton,
    QScrollArea,
)

from engines.qus.quantus.seg_loading.correlation_length import (
    PROBE_PRESETS, correlation_lengths_from_image, positions_from_image,
)
from engines.qus.quantus.seg_loading.correlation_length.correlation import _central_region, _mround
from src.qus.seg_loading.guided_roi.windows import WINDOW_MAX_DEPTH_MM, window_depth_range, window_over_depths
CM = 0.1   # plots / depths in cm (window sizes stay in mm), as the ROI screens

from .common import (
    CollapsibleSection,
    AXIAL, BG, LATERAL, MUTED, REGION, SIDEBAR_WIDTH, TEXT, Worker, bmode_db, bmode_db_as_recorded, error_label, first_frame, heading, hint,
    results_box, stop_worker, style_axes, style_legend, depth_lim, probe_at_bottom,
)

CUSTOM = "Custom"


class CorrelationPage(QWidget):
    """Settings sidebar + depth-aligned plots of the correlation lengths and recommended windows."""

    next_requested = pyqtSignal(object)   # CorrelationLengths
    back_requested = pyqtSignal()
    computed = pyqtSignal(object)         # CorrelationLengths with a usable recommended window
    failed = pyqtSignal(str)              # error / no recommended window

    def __init__(self, image_data, parent: Optional[QWidget] = None, preset: Optional[str] = None):
        super().__init__(parent)
        self._image = image_data
        self._result = None
        self._worker: Optional[Worker] = None
        self._pending = False
        self._window_depths = None   # (top, bottom) mm the window is taken over (first-pass usable depths)
        self._gs = self._ax0 = None
        ref = first_frame(image_data.get_phantom_frames() if hasattr(image_data, "get_phantom_frames")
                          else image_data.phantom_rf_data)
        self._axial, self._lateral = positions_from_image(image_data, *ref.shape)
        self._bmode = bmode_db_as_recorded(image_data, ref, 0, phantom=True)   # the reference as recorded
        self._build_ui()
        self._set_custom_defaults()
        self._recompute_timer.stop()   # filling in the defaults is not an edit (it ran the result a second time)
        if preset in PROBE_PRESETS:
            self._preset.setCurrentText(preset)   # -> _on_preset -> _compute
        else:
            self._compute()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        side_frame = QFrame()
        side_frame.setFixedWidth(SIDEBAR_WIDTH)
        side = QVBoxLayout(side_frame)
        side.addWidget(heading("Window Sizes"))
        side.addWidget(hint(f"Reference phantom: {self._image.phantom_name}\n"
                            "Speckle correlation lengths vs. depth give the QUS window size "
                            "(factor x mean length, the largest over the depth range)."))

        # MEASUREMENT (open): where and how the correlation lengths are measured on the reference
        meas = CollapsibleSection("Measurement", "Where and how the correlation lengths are measured")
        side.addWidget(meas)
        form = QFormLayout()
        self._preset = QComboBox()
        self._preset.addItems([CUSTOM] + list(PROBE_PRESETS))
        form.addRow("Probe preset:", self._preset)

        def spin(lo, hi, step, decimals, suffix=""):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(decimals)
            s.setSuffix(suffix)
            s.setKeyboardTracking(False)
            return s

        max_depth = float(np.nanmax(self._axial))
        # depths in cm, window sizes in mm (as the ROI screens); settings() turns the depths back into mm
        self._top = spin(0, max_depth * CM, 0.1, 2, " cm")
        self._bottom = spin(0, max_depth * CM, 0.1, 2, " cm")
        self._win_len = spin(0.1, 100, 0.5, 2, " mm")
        self._win_wid = spin(0.1, 200, 0.5, 2, " mm")
        self._threshold = spin(0.05, 0.95, 0.05, 2)
        self._central = QCheckBox("Measure central part of image only")
        self._fraction = spin(5, 100, 5, 0, " % of width")
        central_tip = ("Measurement windows are placed every half window across the central part of the image "
                       "(e.g. 50% = the middle half of the A-lines), away from the image edges / sector walls, "
                       "and averaged with the frames. Unchecked: only the centre A-line.")
        self._central.setToolTip(central_tip)
        self._fraction.setToolTip(central_tip)
        self._ax_factor = spin(0.5, 50, 0.5, 1, " x")
        self._lat_factor = spin(0.5, 50, 0.5, 1, " x")
        form.addRow("Windows from:", self._top)
        form.addRow("Windows to:", self._bottom)
        form.addRow("Measurement window (axial):", self._win_len)
        form.addRow("Measurement window (lateral):", self._win_wid)
        form.addRow("Correlation threshold:", self._threshold)
        form.addRow(self._central)
        form.addRow("Central part:", self._fraction)
        meas.body.addLayout(form)
        self._meas_form = form                          # rows added by the dialog (add_measurement_row)

        # WINDOW SIZE (open): factor x correlation length, Recompute, the result
        size = CollapsibleSection("Window size", "Window size = factor x correlation length")
        side.addWidget(size)
        sform = QFormLayout()
        sform.addRow("Axial window factor:", self._ax_factor)
        sform.addRow("Lateral window factor:", self._lat_factor)
        size.body.addLayout(sform)
        # no Recompute button: any change recomputes once the editing pauses (_recompute_timer)
        self._results = results_box()
        size.body.addWidget(self._results)
        self._error = error_label()
        side.addWidget(self._error)
        side.addStretch()
        self._next_button = QPushButton("Next: power check && ROI  ›")
        self._back_button = QPushButton("‹  Back: segmentation type")
        for b in (self._next_button, self._back_button):
            side.addWidget(b)
        scroll = QScrollArea()                         # scrolls if the window is too short for the panel
        scroll.setWidget(side_frame)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(SIDEBAR_WIDTH + 20)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        root.addWidget(scroll)

        self._fig = Figure(facecolor=BG)
        self._canvas = FigureCanvas(self._fig)
        self._canvas.mpl_connect("resize_event", self._fit_bmode_width)
        root.addWidget(self._canvas, 1)

        self._preset.currentTextChanged.connect(self._on_preset)
        self._central.toggled.connect(self._fraction.setEnabled)
        self._recompute_timer = QTimer(self)           # a setting changed: recompute once the editing pauses
        self._recompute_timer.setSingleShot(True)
        self._recompute_timer.setInterval(500)
        self._recompute_timer.timeout.connect(self._compute)
        for sb in (self._top, self._bottom, self._win_len, self._win_wid, self._threshold, self._fraction,
                   self._ax_factor, self._lat_factor):
            sb.valueChanged.connect(lambda _v: self._recompute_timer.start())
        self._central.toggled.connect(lambda _on: self._recompute_timer.start())
        self._next_button.clicked.connect(lambda: self._result is not None and self.next_requested.emit(self._result))
        self._back_button.clicked.connect(self.back_requested.emit)

    def _set_full_depth(self) -> None:
        """Measure over the full depth of the image (windows still fit entirely inside it)."""
        self._top.setValue(0.0)
        self._bottom.setValue(self._bottom.maximum())

    def _set_custom_defaults(self) -> None:
        depth = float(np.nanmax(self._axial))
        self._set_full_depth()
        length = round(min(10.0, max(1.0, depth / 6)), 1)
        self._win_len.setValue(length)
        self._win_wid.setValue(length)
        self._threshold.setValue(0.2)
        self._central.setChecked(True)
        self._fraction.setValue(50)
        self._ax_factor.setValue(10.0)
        self._lat_factor.setValue(5.0)

    def _on_preset(self, name: str) -> None:
        if name == CUSTOM:
            return
        p = PROBE_PRESETS[name]
        # depth range: always the full image depth, not the preset's (editable in the form)
        self._set_full_depth()
        self._win_len.setValue(p["window_length_mm"])
        self._win_wid.setValue(p["window_width_mm"])
        self._threshold.setValue(p.get("threshold", 0.5))
        frac = p.get("lateral_fraction")
        self._central.setChecked(frac is not None)
        if frac is not None:
            self._fraction.setValue(100 * frac)
        self._recompute_timer.stop()                   # one run for the whole preset, now
        self._compute()

    def add_measurement_row(self, label: str, widget: QWidget) -> None:
        """A row at the end of the Measurement section (used by the Adjust dialog)."""
        self._meas_form.addRow(label, widget)

    def set_dialog_mode(self) -> None:
        """Shown inside the Adjust dialog of the Guided ROI screen, which has its own Done button."""
        self._back_button.hide()
        self._next_button.hide()

    def preset_name(self) -> Optional[str]:
        name = self._preset.currentText()
        return None if name == CUSTOM else name

    def settings(self) -> dict:
        return dict(window_length_mm=self._win_len.value(), window_width_mm=self._win_wid.value(),
                    depth_range_mm=(self._top.value() / CM, self._bottom.value() / CM),
                    threshold=self._threshold.value(),
                    lateral_fraction=self._fraction.value() / 100 if self._central.isChecked() else None,
                    ax_window_factor=self._ax_factor.value(), lat_window_factor=self._lat_factor.value())

    # ------------------------------------------------------------------ compute
    def _compute(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._pending = True   # settings changed mid-run (e.g. preset picked): rerun when it ends
            return
        self._pending = False
        kw = self.settings()
        self._error.hide()
        self._next_button.setEnabled(False)
        self._results.setText("Computing correlation lengths...")
        cache = getattr(self._image, "spectra_cache", None)      # image stack: computed before the ROIs
        if cache is not None:
            from src.qus.image_loading.image_stack.spectra_cache import correlation_key
            hit = cache.correlation.get(correlation_key(kw))
            if hit is not None:
                QTimer.singleShot(0, lambda: self._on_done(hit))
                return
        self._worker = Worker(lambda: correlation_lengths_from_image(self._image, source="phantom", **kw), self)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_done(self, result) -> None:
        if self._pending:
            self._compute()
            return
        self._result = result
        w = self.recommended_window()
        ok = np.isfinite(w["ax_window_mm"]) and np.isfinite(w["lat_window_mm"])
        self._next_button.setEnabled(bool(ok))
        self._show_window_text()
        if ok:
            self.computed.emit(result)
        else:
            self.failed.emit("No recommended window: the correlation never dropped below the threshold.")
        try:
            self._plot()
        except Exception as e:  # never let a plotting problem take down the app (exceptions in slots abort)
            self._error.setText(f"Could not draw the plots: {e}")
            self._error.show()

    # ------------------------------------------------------------------ window over usable depths
    def recommended_window(self) -> dict:
        """The window: largest per-depth recommendation over the first-pass usable depths (if known),
        cut at the preset's maximum window depth (WINDOW_MAX_DEPTH_MM)."""
        return window_over_depths(self._result, window_depth_range(self._window_depths, self.preset_name()))

    @property
    def window_depths(self):
        """First-pass usable depths (mm) the window is taken over, or None before the first pass."""
        return self._window_depths

    def set_window_depth_range(self, depth_range) -> None:
        """Take the window only over these depths (mm), e.g. where the first pass finds signal."""
        self._window_depths = None if depth_range is None else tuple(float(v) for v in depth_range)
        if self._result is None:
            return
        self._show_window_text()
        try:
            self._plot()
        except Exception as e:
            self._error.setText(f"Could not draw the plots: {e}")
            self._error.show()

    def _show_window_text(self) -> None:
        w = self.recommended_window()
        if not (np.isfinite(w["ax_window_mm"]) and np.isfinite(w["lat_window_mm"])):
            self._results.setText("No recommended window: the correlation never dropped below the threshold.")
            return
        lim = w.get("limited_to_mm")
        cap = WINDOW_MAX_DEPTH_MM.get(self.preset_name())
        if lim and self._window_depths is not None:
            over = (f"over the depths with usable signal in the power check, "
                    f"{max(lim[0], 0) * CM:.1f}-{lim[1] * CM:.1f} cm")
        elif lim:
            over = f"over the measured depths down to {lim[1] * CM:.1f} cm (power check not run yet)"
        else:
            over = "over all measured depths (power check not run yet)"
        if cap is not None:
            over += f"; {self.preset_name()} limit {cap * CM:g} cm"
        self._results.setText(
            f"<b>Suggested Window Size</b> ({over}):<br>"
            f"<b>Axial window</b>: {w['ax_window_mm']:.1f} mm ({w['ax_window_samples']:.0f} samples, "
            f"max at {w['ax_mm_at_depth_mm'] * CM:.2f} cm)<br>"
            f"<b>Lateral window</b>: {w['lat_window_mm']:.1f} mm (max at {w['lat_mm_at_depth_mm'] * CM:.2f} cm); "
            f"{w['lat_window_lines']:.0f} A-lines (max at {w['lat_at_depth_mm'] * CM:.2f} cm)<br>"
            f"<span style='color:{MUTED}'>{self._result._describe_data()}, measured "
            f"{w['depth_range_mm'][0] * CM:.1f}-{w['depth_range_mm'][1] * CM:.1f} cm</span>")

    def _on_failed(self, error) -> None:
        if self._pending:
            self._compute()
            return
        self._results.setText("")
        self._error.setText(str(error))
        self._error.show()
        self.failed.emit(str(error))

    # ------------------------------------------------------------------ plots
    def _region_outline(self, r):
        """Outline (mm) of the region the measurement windows covered: depth range x lines."""
        n_samples, n_lines = self._axial.shape
        mid0 = _mround(n_lines / 2) - 1
        if r.lateral_fraction is None:   # centre A-line only: the widest window around it
            half_lat = int((np.max(r.window_lines) - 1) // 2)
            first, last = max(mid0 - half_lat, 0), min(mid0 + half_lat, n_lines - 1)
        else:
            first, last = _central_region(n_lines, mid0, r.lateral_fraction)
        centre = self._axial[:, mid0]
        half = (r.window_samples[0] - 1) // 2
        r1 = int(np.argmin(np.abs(centre - r.depths_mm.min()))) - half
        r2 = int(np.argmin(np.abs(centre - r.depths_mm.max()))) + half
        r1, r2 = max(r1, 0), min(r2, n_samples - 1)
        cols, rows = np.arange(first, last + 1), np.arange(r1, r2 + 1)
        ax, lat = self._axial, self._lateral
        x = np.concatenate([lat[r1, cols], lat[rows, last], lat[r2, cols[::-1]], lat[rows[::-1], first]])
        z = np.concatenate([ax[r1, cols], ax[rows, last], ax[r2, cols[::-1]], ax[rows[::-1], first]])
        return x, z

    def _plot(self) -> None:
        r = self._result
        fig = self._fig
        fig.clear()
        gs = fig.add_gridspec(1, 4, width_ratios=[1.35, 1, 1, 1], wspace=0.08, left=0.05, right=0.985,
                              top=0.82, bottom=0.12)
        ax0 = fig.add_subplot(gs[0])
        axs = [fig.add_subplot(gs[i], sharey=ax0) for i in (1, 2, 3)]
        d = r.depths_mm * CM                           # plots: positions / depths in cm

        ax0.pcolormesh(self._lateral * CM, self._axial * CM, self._bmode, cmap="gray", vmin=-60, vmax=0,
                       shading="nearest", rasterized=True)
        x, z = self._region_outline(r)
        ax0.plot(np.r_[x, x[0]] * CM, np.r_[z, z[0]] * CM, color=REGION, linestyle="--", linewidth=1.5,
                 label="Measured region (window edges)")
        self._region_half_width = float(np.nanmax(np.abs(x)))      # mm (_fit_bmode_width)
        self._gs, self._ax0 = gs, ax0
        self._fit_bmode_width()
        style_axes(ax0, "Reference Phantom", "Lateral (cm)", "Depth (cm)")
        ax0.set_facecolor("black")
        style_legend(ax0.legend(loc="lower center", fontsize=8))

        for ax, mean, sd, color, name, unit_line in (
            (axs[0], r.lat_mean_lines, r.lat_std_lines, LATERAL, "Lateral Width", "A-lines"),
            (axs[1], r.ax_mean_samples, r.ax_std_samples, AXIAL, "Axial Length", "samples"),
        ):
            ax.fill_betweenx(d, mean - sd, mean + sd, color=color, alpha=0.25, linewidth=0, label="± 1 SD")
            ax.plot(mean, d, color=color, linewidth=2, marker="o", markersize=3, label="Mean")
            style_axes(ax, name, f"{name.capitalize()} ({unit_line})")
            style_legend(ax.legend(loc="lower right", fontsize=8))
            ax.tick_params(labelleft=False)
        axs[0].axvline(1, color=MUTED, linestyle=":", linewidth=1)

        w = self.recommended_window()
        ax = axs[2]
        lim = w.get("limited_to_mm")
        if lim:   # depths left out of the window (no usable first-pass signal / below the preset limit)
            top_img, bottom_img = min(float(np.nanmin(self._axial)), 0.0), float(np.nanmax(self._axial))
            for y0, y1 in ((top_img, max(lim[0], top_img)), (lim[1], bottom_img)):
                if y1 > y0:
                    ax.axhspan(y0 * CM, y1 * CM, color=MUTED, alpha=0.18, linewidth=0)
            ax.plot([], [], color=MUTED, alpha=0.5, linewidth=6, label="Not used for window")
        ax.step(r.recommended_lat_window_mm, d, where="mid", color=LATERAL, linewidth=2,
                label=f"Lateral ({r.lat_window_factor:g}x)")
        ax.step(r.recommended_ax_window_mm, d, where="mid", color=AXIAL, linewidth=2,
                label=f"Axial ({r.ax_window_factor:g}x)")
        for value, color in ((w["lat_window_mm"], LATERAL), (w["ax_window_mm"], AXIAL)):
            if np.isfinite(value):
                ax.axvline(value, color=color, linestyle="--", linewidth=1.2)
                ax.text(value, 0.99, f"{value:.1f} mm ", color=color, fontsize=9, fontweight="bold",
                        transform=ax.get_xaxis_transform(), rotation=90, va="top", ha="right")
        style_axes(ax, "Recommended Window", "Window (mm)")
        style_legend(ax.legend(loc="lower right", fontsize=8))
        ax.tick_params(labelleft=False)
        ax.set_xlim(left=0)

        ax0.set_ylim(*depth_lim(float(min(np.nanmin(self._axial), 0)) * CM, float(np.nanmax(self._axial)) * CM,
                               probe_at_bottom(self._image)))
        fig.suptitle(f"Speckle Correlation Lengths\n"
                     f"Threshold {r.threshold:g}, "
                     f"measurement window {r.window_length_mm:g} x {r.window_width_mm:g} mm\n"
                     f"{r._describe_data()}", color=TEXT, fontsize=11)
        self._canvas.draw_idle()

    def _fit_bmode_width(self, _event=None) -> None:
        """Size the B-mode panel for equal mm scaling with the same height (depth axis) as the other
        panels: the whole image width if it fits in ~half the figure, otherwise the measured region
        plus 40% either side (so the image visibly extends past the outline)."""
        gs = getattr(self, "_gs", None)
        if gs is None or self._ax0 is None:
            return
        w, h = self._fig.get_size_inches() * self._fig.dpi
        plot_h = (gs.top - gs.bottom) * h
        avail = (gs.right - gs.left) * w
        x0, x1 = float(np.nanmin(self._lateral)), float(np.nanmax(self._lateral))
        z_span = float(np.nanmax(self._axial) - min(np.nanmin(self._axial), 0))
        cap = 0.55 * avail
        fit_span = cap * z_span / max(plot_h, 1.0)      # widest lateral range that fits at equal mm
        if (x1 - x0) > fit_span:
            half = max(fit_span / 2, 1.1 * self._region_half_width)
            x0, x1 = max(x0, -half), min(x1, half)
        w0 = min(plot_h * (x1 - x0) / z_span, cap)
        rest = max((avail - w0) / 3, 1.0)
        gs.set_width_ratios([w0, rest, rest, rest])
        for ax in self._fig.axes:   # existing axes don't follow new ratios on their own
            spec = ax.get_subplotspec()
            if spec is not None:
                ax.set_position(spec.get_position(self._fig))
        self._ax0.set_xlim(x0 * CM, x1 * CM)          # (computed in mm; plotted in cm)
        self._ax0.set_aspect("auto")   # equal scaling by construction (up to the cap)
        if _event is not None:
            self._canvas.draw_idle()

    @property
    def result(self):
        return self._result

    def shutdown(self) -> None:
        stop_worker(self._worker)
