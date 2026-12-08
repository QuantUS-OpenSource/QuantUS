"""Cine frame selection page: shown after a cine is loaded, before the segmentation type.

The B-mode cine (step / play through it) with quick per-frame checks (frame_quality: motion, echo level)
plotted against the frame number; flagged frames are marked but never excluded automatically.
The user includes / excludes frames (click the strip, the 'Include frame shown' box or Space, a frames list,
'Exclude flagged'); accepting keeps only the included frames for the rest of the workflow
(subset_frames, done by the application model). Frame numbers are the original cine numbers.
"""

from typing import Optional, Sequence

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

from engines.qus.quantus.image_loading.frame_selection import frame_quality
from src.qus.seg_loading.guided_roi.views.common import (
    SLIDER_STYLE, section_rule,
    BG, IMAGE_BG, MUTED, SIDEBAR_WIDTH, TEXT, UNUSABLE, WheelZoom, Worker, error_label, format_frames, frame_numbers,
    heading, hint,
    parse_frames, probe_at_bottom, results_box, stop_worker, style_axes,
)
from src.qus.seg_loading.guided_roi.views.roi_band_page import TOGGLE_STYLE, FrameStrip

ACCEPT_STYLE = """
QPushButton { color: white; font-size: 15px; background: rgb(90, 37, 255); border-radius: 12px; padding: 8px; }
QPushButton:disabled { color: rgb(150, 150, 150); background: rgb(70, 70, 70); }
"""
METRIC = "#4fa3ff"         # metric lines
EXCLUDED_SHADE = "#8a8a8a"
EXCLUDE_STYLE = ("QPushButton { color: white; font-size: 14px; font-weight: bold; background: rgb(170, 45, 45); "
                 "border-radius: 10px; padding: 7px 16px; }")
INCLUDE_STYLE = ("QPushButton { color: white; font-size: 14px; font-weight: bold; background: rgb(35, 135, 75); "
                 "border-radius: 10px; padding: 7px 16px; }")
PLAY_FPS = 12


class SelectionStrip(FrameStrip):
    """Frame bar of the selection page: included frames green, excluded frames red; a red line under flagged
    frames (dark red on an excluded one); white box: frame shown."""

    def paintEvent(self, _e) -> None:
        from PyQt6.QtGui import QColor, QPainter
        p = QPainter(self)
        w, h = self.width(), self.height()
        for f in range(self.n):
            x0, x1 = int(f * w / self.n), int((f + 1) * w / self.n)
            flagged = self.status.get(f) is False
            included = f in self.selected
            p.fillRect(x0, 2, max(1, x1 - x0), h - 4, QColor("#3ddc84" if included else UNUSABLE))
            if flagged:                               # red line under flagged frames (dark red on an excluded one)
                p.fillRect(x0, h - 5, max(1, x1 - x0), 3, QColor(UNUSABLE if included else "#6e0f0f"))
        from src.qus.seg_loading.guided_roi.views.common import draw_frame_dividers
        draw_frame_dividers(p, self.n, w, h)
        x0, x1 = int(self.current * w / self.n), int((self.current + 1) * w / self.n)
        p.setPen(QColor("white"))
        p.drawRect(x0, 0, max(2, x1 - x0) - 1, h - 1)
        p.end()


class FrameSelectionPage(QWidget):
    """Choose the cine frames used for the rest of the workflow."""

    frames_accepted = pyqtSignal(list)   # 0-based positions in the image given (ascending)
    back_requested = pyqtSignal()

    def __init__(self, image_data, included: Optional[Sequence[int]] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._image = image_data
        rf = np.asarray(image_data.rf_data)
        self._n = rf.shape[0]
        self._numbers = frame_numbers(image_data)          # original cine numbers (1-based)
        sc = getattr(image_data, "sc_bmode", None)
        self._frames_img = np.asarray(sc if sc is not None and np.ndim(sc) == 3 else image_data.bmode)
        self._included = set(range(self._n)) if included is None else {int(f) for f in included}
        self._history = []          # earlier selections (Undo)
        self._section_start = None  # first frame of a section being marked
        self._frame = 0
        self._quality = None
        self._worker = None
        self.setStyleSheet(SLIDER_STYLE)  # sliders in the GUI's purple (as the ROI steps)
        self._build_ui()
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(int(1000 / PLAY_FPS))
        self._play_timer.timeout.connect(self._play_step)
        self._draw()
        self._refresh()
        self._start_checks()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        side_w = QWidget()
        side_w.setFixedWidth(SIDEBAR_WIDTH)
        side = QVBoxLayout(side_w)
        side.addWidget(heading("Cine Frames"))
        side.addWidget(hint(f"Sample: {self._image.scan_name}\nReference: {self._image.phantom_name}"))
        # the quick checks and the quick choices (shown directly: few settings)
        side.addWidget(section_rule())                 # few settings: shown directly, no section header
        intro = QLabel("Poor frames (motion, a change in echo level) are flagged in red; nothing is excluded "
                       "automatically.")
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {MUTED};")
        side.addWidget(intro)
        self._summary = results_box()
        side.addWidget(self._summary)

        buttons = QHBoxLayout()
        self._all_button = QPushButton("Include all")
        self._all_button.clicked.connect(lambda: self._set_included(range(self._n)))
        self._flagged_button = QPushButton("Exclude flagged")
        self._flagged_button.setToolTip("Exclude every frame with a red flag (the others stay as they are)")
        self._flagged_button.clicked.connect(self._exclude_flagged)
        self._flagged_button.setEnabled(False)
        self._undo_button = QPushButton("Undo")
        self._undo_button.setToolTip("Undo the last change (Ctrl+Z)")
        self._undo_button.clicked.connect(self._undo)
        self._undo_button.setEnabled(False)
        buttons.addWidget(self._all_button)
        buttons.addWidget(self._flagged_button)
        buttons.addWidget(self._undo_button)
        side.addLayout(buttons)

        # ... or type the frames (same section)
        typed = QLabel("Or type the frames to include, e.g. 1-40, 45-60, 70:")
        typed.setWordWrap(True)
        typed.setStyleSheet(f"color: {MUTED};")
        side.addSpacing(6)
        side.addWidget(typed)
        self._frames_edit = QLineEdit()
        self._frames_edit.setToolTip("Frame numbers or ranges, e.g. '1-40, 45-60, 70'. Press Apply (or Enter).")
        self._frames_edit.returnPressed.connect(self._on_frames_text)
        self._frames_edit.textEdited.connect(lambda _t: setattr(self, "_typing", True))   # not overwritten while typing
        apply_button = QPushButton("Apply")
        apply_button.setToolTip("Include exactly the frames typed")
        apply_button.clicked.connect(lambda _checked=False: self._on_frames_text())
        typed_row = QHBoxLayout()
        typed_row.setContentsMargins(0, 0, 0, 0)
        typed_row.addWidget(self._frames_edit, 1)
        typed_row.addWidget(apply_button)
        side.addLayout(typed_row)
        self._frames_error = error_label()
        side.addWidget(self._frames_error)
        side.addStretch(1)
        self._accept_button = QPushButton()
        self._accept_button.setStyleSheet(ACCEPT_STYLE)
        self._accept_button.clicked.connect(self._on_accept)
        side.addWidget(self._accept_button)
        back = QPushButton("‹  Back: image selection")
        back.clicked.connect(self.back_requested.emit)
        side.addWidget(back)
        root.addWidget(side_w)

        main = QVBoxLayout()
        header = QLabel("<span style='font-size:18px; font-weight:bold'>Select Cine Frames</span><br>"
                        f"<span style='color:{MUTED}'>Only the included frames are used from here on: ROI "
                        "selection, analysis parameters and analysis.</span>")
        header.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        main.addWidget(header)
        main.addWidget(self._build_display_row(), 0, Qt.AlignmentFlag.AlignHCenter)
        self._fig = Figure(facecolor=BG)
        self._canvas = FigureCanvas(self._fig)
        self._zoom = WheelZoom(self._canvas, lambda: getattr(self, "_ax_img", None))   # scroll: zoom; right-click
        self._canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._canvas.mpl_connect("button_press_event", self._on_plot_click)
        main.addWidget(self._canvas, 1)

        self._strip = SelectionStrip(self._n)
        self._strip.setToolTip("One cell per frame. Green: included. Red: excluded. Red line underneath: "
                               "flagged by the quick checks. White box: frame shown. Click to show a frame.")
        self._strip.frame_clicked.connect(self._show_frame)
        main.addWidget(self._strip)
        nav = QHBoxLayout()
        self._prev = QPushButton("◀")
        self._next = QPushButton("▶")
        for b, d in ((self._prev, -1), (self._next, 1)):
            b.setFixedWidth(36)
            b.setAutoRepeat(True)
            b.setAutoRepeatDelay(400)
            b.setAutoRepeatInterval(120)
            b.clicked.connect(lambda _c, d=d: self._show_frame(int(np.clip(self._frame + d, 0, self._n - 1))))
        self._play = QPushButton("Play")
        self._play.setCheckable(True)
        self._play.setStyleSheet(TOGGLE_STYLE)
        self._play.setFixedWidth(70)
        self._play.toggled.connect(self._on_play)
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, self._n - 1)
        self._slider.valueChanged.connect(self._show_frame)
        self._frame_label = QLabel()
        nav.addWidget(self._prev)
        nav.addWidget(self._play)
        nav.addWidget(self._slider, 1)
        nav.addWidget(self._next)
        nav.addSpacing(16)
        nav.addWidget(self._frame_label)
        main.addLayout(nav)
        act = QHBoxLayout()                   # under the bar: a section of the cine, and the frame shown
        self._section_start_button = QPushButton("Start section here")
        self._section_start_button.setToolTip("A section of the cine (e.g. collected outside the organ): step to its "
                                              "first frame and press Start, step to its last frame, then exclude or "
                                              "include the section")
        self._section_start_button.clicked.connect(self._start_section)
        self._section_exclude = QPushButton("Exclude section to here")
        self._section_exclude.clicked.connect(lambda: self._apply_section(False))
        self._section_include = QPushButton("Include section to here")
        self._section_include.clicked.connect(lambda: self._apply_section(True))
        self._end_exclude = QPushButton("Exclude to the end")
        self._end_include = QPushButton("Include to the end")
        for b, inc in ((self._end_exclude, False), (self._end_include, True)):
            b.setToolTip("From the section start (or the frame shown, if no section is started) to the last frame")
            b.clicked.connect(lambda _c, inc=inc: self._apply_to_end(inc))
        for w in (self._section_start_button, self._section_exclude, self._section_include):
            act.addWidget(w)
        act.addSpacing(8)
        act.addWidget(self._end_exclude)
        act.addWidget(self._end_include)
        act.addStretch(1)
        self._toggle_button = QPushButton()
        self._toggle_button.setMinimumWidth(260)
        self._toggle_button.setToolTip("Exclude or include the frame shown (Space)")
        self._toggle_button.clicked.connect(self._toggle_frame)
        act.addWidget(self._toggle_button)
        main.addLayout(act)
        root.addLayout(main, 1)

        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=lambda: self._toggle_button.click())
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=lambda: self._undo())
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self._prev.click())
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self._next.click())

    def _build_display_row(self) -> QWidget:
        """Above the image (display only, as the ROI steps): brightness / contrast of the 8-bit B-mode, Reset."""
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
            sl.valueChanged.connect(lambda _v: self._apply_display())
            return sl

        self._bright_slider = slider(-100, 100, 0, "B-mode brightness: shifts the gray scale. Right: brighter.")
        self._contrast_slider = slider(25, 300, 100, "B-mode contrast: the range of gray levels shown. Right: more "
                                                     "contrast.")
        for text, sl in (("B-mode brightness", self._bright_slider), ("Contrast", self._contrast_slider)):
            lay.addWidget(QLabel(text))
            lay.addWidget(sl)
            lay.addSpacing(10)
        self._display_label = QLabel()
        self._display_label.setStyleSheet(f"color: {MUTED};")
        lay.addWidget(self._display_label)
        reset = QPushButton("Reset")
        reset.setStyleSheet(TOGGLE_STYLE)
        reset.setToolTip("Brightness 0 %, contrast 100 %")
        reset.clicked.connect(lambda: (self._bright_slider.setValue(0), self._contrast_slider.setValue(100)))
        lay.addWidget(reset)
        self._update_display_label()
        return row

    def _display_limits(self) -> tuple:
        """Gray levels (0-255) at black and white: brightness moves the window, contrast narrows / widens it."""
        width = 255.0 * 100.0 / self._contrast_slider.value()
        centre = 127.5 - 1.275 * self._bright_slider.value()
        return centre - width / 2, centre + width / 2

    def _update_display_label(self) -> None:
        b = self._bright_slider.value()
        self._display_label.setText(f"brightness {b:+d} %, contrast {self._contrast_slider.value()} %")

    def _apply_display(self) -> None:
        self._update_display_label()
        if getattr(self, "_im", None) is not None:
            self._im.set_clim(*self._display_limits())
            self._canvas.draw_idle()

    # ------------------------------------------------------------------ quick checks
    def _start_checks(self) -> None:
        self._summary.setText("Checking the frames...")
        image = self._image
        self._worker = Worker(lambda: frame_quality(image), self)
        self._worker.done.connect(self._on_checks)
        self._worker.failed.connect(lambda e: self._summary.setText(f"Frame checks failed: {e}"))
        self._worker.start()

    def _on_checks(self, quality) -> None:
        self._quality = quality
        self._strip.status = {k: not quality.flags[k] for k in range(self._n)}
        self._flagged_button.setEnabled(bool(quality.flagged))
        self._draw()
        self._refresh()

    # ------------------------------------------------------------------ selection
    def _set_included(self, frames) -> None:
        new = {int(f) for f in frames}
        if new != self._included:
            self._history.append(set(self._included))
            del self._history[:-50]
        self._typing = False
        self._included = new
        self._frames_error.hide()
        self._refresh()
        self._draw()

    def show_error(self, message: str) -> None:
        self._frames_error.setText(message)
        self._frames_error.show()

    def _exclude_flagged(self) -> None:
        if self._quality is not None:
            self._set_included(self._included - set(self._quality.flagged))

    def _undo(self) -> None:
        if self._history:
            self._included = self._history.pop()
            self._typing = False
            self._frames_error.hide()
            self._refresh()
            self._draw()

    def _toggle_frame(self) -> None:
        """Exclude (or include again) the frame shown, then step to the next frame (go through the cine with
        Space; the left arrow goes back to a frame to change it again)."""
        k = self._frame
        self._set_included(self._included - {k} if k in self._included else self._included | {k})
        if k < self._n - 1:
            self._show_frame(k + 1)

    def _apply_to_end(self, include: bool) -> None:
        """From the section start (or the frame shown) to the last frame."""
        a = self._section_start if self._section_start is not None else self._frame
        section = set(range(a, self._n))
        self._set_included(self._included | section if include else self._included - section)
        self._section_start = None
        self._refresh()

    def _start_section(self) -> None:
        self._section_start = self._frame
        self._refresh()

    def _apply_section(self, include: bool) -> None:
        if self._section_start is None:
            return
        a, b = sorted((self._section_start, self._frame))
        section = set(range(a, b + 1))
        self._set_included(self._included | section if include else self._included - section)
        self._section_start = None
        self._refresh()

    def _on_frames_text(self) -> None:
        try:
            frames = parse_frames(self._frames_edit.text(), self._n, self._numbers)
        except ValueError as e:
            self._frames_error.setText(str(e))
            self._frames_error.show()
            return
        self._set_included(frames)

    def included(self) -> list:
        return sorted(self._included)

    def _on_accept(self) -> None:
        if self._included:
            self._play.setChecked(False)
            self.frames_accepted.emit(self.included())

    # ------------------------------------------------------------------ frame shown
    def _show_frame(self, k: int) -> None:
        k = int(np.clip(k, 0, self._n - 1))
        if k == self._frame and self._slider.value() == k and getattr(self, "_im", None) is not None:
            return
        self._frame = k
        self._slider.blockSignals(True)
        self._slider.setValue(k)
        self._slider.blockSignals(False)
        if getattr(self, "_im", None) is not None:
            self._im.set_data(self._frames_img[k])
            self._update_titles()
            for line in self._cursor_lines:
                line.set_xdata([self._numbers[k]] * 2)
            self._canvas.draw_idle()
        self._refresh()

    def _play_step(self) -> None:
        """Play goes through the cine once and stops on the last frame (no loop)."""
        if self._frame >= self._n - 1:
            self._play.setChecked(False)
            return
        self._show_frame(self._frame + 1)

    def _on_play(self, on: bool) -> None:
        if on and self._frame >= self._n - 1:       # at the end: play again from the first frame
            self._show_frame(0)
        self._play.setText("Pause" if on else "Play")
        (self._play_timer.start if on else self._play_timer.stop)()

    def _on_plot_click(self, event) -> None:
        if event.inaxes in getattr(self, "_metric_axes", []) and event.xdata is not None:
            k = int(np.argmin(np.abs(np.asarray(self._numbers) - event.xdata)))
            self._show_frame(k)

    def _refresh(self) -> None:
        n_in = len(self._included)
        q = self._quality
        flagged = q.flagged if q is not None else []
        lines = [f"<b>{n_in} of {self._n}</b> frames included"]
        if q is not None:
            if flagged:
                by_reason = {}
                for k in flagged:
                    for r in q.flags[k]:
                        by_reason.setdefault(r, []).append(k)
                parts = [f"{r}: frame{'s' if len(ks) > 1 else ''} {format_frames(ks, self._numbers)}"
                         for r, ks in by_reason.items()]
                lines.append(f"<span style='color:{UNUSABLE}'>{len(flagged)} flagged</span> ({'; '.join(parts)})")
                still = [k for k in flagged if k in self._included]
                if still:
                    lines.append(f"{len(still)} flagged frame{'s' if len(still) > 1 else ''} still included")
            else:
                lines.append("No frames flagged")
        self._summary.setText("<br>".join(lines))
        if not getattr(self, "_typing", False):
            self._frames_edit.setText(format_frames(self._included, self._numbers))
        self._strip.selected = set(self._included)
        self._strip.current = self._frame
        self._strip.update()
        num = self._numbers[self._frame]
        if self._frame in self._included:
            self._toggle_button.setText(f"Exclude frame {num}")
            self._toggle_button.setStyleSheet(EXCLUDE_STYLE)
        else:
            self._toggle_button.setText(f"Include frame {num}")
            self._toggle_button.setStyleSheet(INCLUDE_STYLE)
        self._undo_button.setEnabled(bool(self._history))
        s = self._section_start
        for b in (self._section_exclude, self._section_include):
            b.setEnabled(s is not None)
        a_end = self._numbers[s if s is not None else self._frame]
        self._end_exclude.setText(f"Exclude {a_end} to the end")
        self._end_include.setText(f"Include {a_end} to the end")
        if s is None:
            self._section_exclude.setText("Exclude section to here")
            self._section_include.setText("Include section to here")
        else:                                        # the buttons show the section's frames
            a, b2 = sorted((s, self._frame))
            span = f"{self._numbers[a]}" if a == b2 else f"{self._numbers[a]}-{self._numbers[b2]}"
            self._section_exclude.setText(f"Exclude frame{'s' if a != b2 else ''} {span}")
            self._section_include.setText(f"Include frame{'s' if a != b2 else ''} {span}")
        why = q.reasons(self._frame) if q is not None else ""
        self._frame_label.setText(f"Frame <b>{self._numbers[self._frame]}</b> of {self._numbers[-1]}"
                                  + (f" <span style='color:{UNUSABLE}'>flagged: {why}</span>" if why else ""))
        self._accept_button.setText(f"Use {n_in} frame{'s' if n_in != 1 else ''}")
        self._accept_button.setEnabled(n_in > 0)

    # ------------------------------------------------------------------ plots
    def _image_extent(self):
        im = self._frames_img
        if getattr(self._image, "sc_bmode", None) is not None and np.ndim(self._image.sc_bmode) == 3:
            w = im.shape[2] * float(self._image.sc_lateral_res) / 10
            h = im.shape[1] * float(self._image.sc_axial_res) / 10
        else:
            w = im.shape[2] * float(self._image.lateral_res) / 10
            h = im.shape[1] * float(self._image.axial_res) / 10
        if probe_at_bottom(self._image):         # the loader flipped the image top to bottom: depth runs upward
            return [-w / 2, w / 2, 0, h]
        return [-w / 2, w / 2, h, 0]

    def _update_titles(self) -> None:
        k = self._frame
        state = "included" if k in self._included else "excluded"
        why = self._quality.reasons(k) if self._quality is not None else ""
        self._ax_img.set_title(f"Frame {self._numbers[k]}: {state}" + (f" (flagged: {why})" if why else ""),
                               color=UNUSABLE if why or k not in self._included else TEXT, fontsize=11)

    def _draw(self) -> None:
        fig = self._fig
        fig.clear()
        gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], hspace=0.55, wspace=0.18, left=0.04, right=0.97,
                              top=0.93, bottom=0.08)
        self._ax_img = ax = fig.add_subplot(gs[:, 0])
        vmin, vmax = self._display_limits()
        self._im = ax.imshow(self._frames_img[self._frame], cmap="gray", vmin=vmin, vmax=vmax,
                             extent=self._image_extent(), aspect="equal", interpolation="nearest")
        style_axes(ax, None, "Lateral (cm)", "Depth (cm)")
        ax.set_facecolor(IMAGE_BG)
        ax.grid(False)
        self._zoom.apply(ax)
        self._update_titles()

        x = np.asarray(self._numbers)
        q = self._quality
        self._metric_axes, self._cursor_lines = [], []
        rows = [("motion", "Motion (1 - correlation\nwith neighbouring frames)", lambda q: q.motion,
                 lambda q: q.motion_limit),
                ("echo level", "Echo level (dB vs\nthe median frame)", lambda q: q.level_db,
                 lambda q: q.level_limit_db)]
        excluded = [k for k in range(self._n) if k not in self._included]
        for r, (reason, title, values, limit) in enumerate(rows):
            a = fig.add_subplot(gs[r, 1])
            self._metric_axes.append(a)
            style_axes(a, title, "Frame" if r == len(rows) - 1 else None, None)
            a.title.set_fontsize(9)
            for k in excluded:                                       # excluded frames shaded
                a.axvspan(x[k] - 0.5, x[k] + 0.5, color=EXCLUDED_SHADE, alpha=0.25, linewidth=0)
            if q is None:
                a.text(0.5, 0.5, "Checking...", color=MUTED, ha="center", va="center", transform=a.transAxes)
            else:
                v = values(q)
                a.plot(x, v, color=METRIC, linewidth=1.2)
                lim = limit(q)
                if np.isfinite(lim):
                    a.axhline(lim, color=UNUSABLE, linestyle="--", linewidth=0.9)
                    if reason == "echo level":
                        a.axhline(-lim, color=UNUSABLE, linestyle="--", linewidth=0.9)
                bad = [k for k in range(self._n) if reason in q.flags[k]]
                if bad:
                    a.plot(x[bad], v[bad], "o", color=UNUSABLE, markersize=5)
            a.set_xlim(x[0] - 0.5, x[-1] + 0.5)
            self._cursor_lines.append(a.axvline(x[self._frame], color="white", linewidth=1))
        self._canvas.draw_idle()

    # ------------------------------------------------------------------ cleanup
    def shutdown(self) -> None:
        self._play_timer.stop()
        stop_worker(self._worker)
