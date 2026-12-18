"""
Visualization Function Selection Widget for QuantUS GUI

This widget allows users to select visualization functions with recommendations
based on the analysis results.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from PyQt6.QtWidgets import QWidget, QHBoxLayout, QFileDialog, QMessageBox
from PyQt6.QtCore import pyqtSignal, Qt, QSize

from engines.qus.quantus.analysis.paramap.framework import ParamapAnalysis
from engines.qus.quantus.data_objs.analysis_config import RfAnalysisConfig
from engines.qus.quantus.data_objs.image import UltrasoundRfImage
from engines.qus.quantus.data_objs.seg import BmodeSeg
from engines.qus.quantus.data_objs.visualizations import ParamapDrawingBase
from ...mvc.base_view import BaseViewMixin
from ..ui.visualization_preview_2d_ui import Ui_visualization_preview_2d


class VisualizationPreview2DWidget(QWidget, BaseViewMixin):
    """Widget for displaying 2D visualization previews."""
    # Signals for communicating with controller
    export_requested = pyqtSignal()
    close_requested = pyqtSignal()
    back_requested = pyqtSignal()

    def __init__(self, image_data: UltrasoundRfImage, numerical_data: Dict[str, float], parent: Optional[QWidget] = None):
        QWidget.__init__(self, parent)
        self.__init_base_view__(parent)
        self._ui = Ui_visualization_preview_2d()
        self._image_data = image_data
        self._visualization_folder: Optional[Path] = None
        self.numerical_data = numerical_data
        self._vis = None              # the visualization object of the run (live map drawing), if given
        self._bmode_cache = {}        # id of the image -> (depth cm, lateral cm, B-mode dB); one per frame
        self._frames: List[int] = []  # cine: frames analysed (each with its own ROI); [] = one image
        self._frame_analyses: Dict[int, Any] = {}
        self._frame: Optional[int] = None
        self._ranges: Dict[str, tuple] = {}   # map -> (low, high) colour range typed by the user
        self._sub_roi = None          # drawn ROI: (N, 2) vertices (lateral cm, depth cm); None = whole ROI
        self._lasso = None
        self._current_param: Optional[str] = None
        # Setup UI
        self._setup_ui()
        self._connect_signals()
    
    def _setup_ui(self):
        """Setup the user interface."""
        self._ui.setupUi(self)

        # Configure stretch factors
        self._ui.full_screen_layout.setStretchFactor(self._ui.side_bar_layout, 1)
        self._ui.full_screen_layout.setStretchFactor(self._ui.preview_layout, 10)

        # Update image and phantom paths
        self._ui.image_path_input.setText(self._image_data.scan_name)
        self._ui.phantom_path_input.setText(self._image_data.phantom_name)

        self._setup_matplotlib_canvas()
        # plain-English averages (not the fixed-width code-name table)
        from PyQt6.QtGui import QFont
        self._ui.summary_label.setFont(QFont())
        self._ui.summary_label.setTextFormat(Qt.TextFormat.RichText)
        self._ui.summary_label.setWordWrap(True)
        self._ui.summary_label.setStyleSheet("color: rgb(220, 220, 220); font-size: 14px;")
        self._ui.summary_label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self._add_frame_row()
        self._add_map_tools_row()
        self._add_bmode_row()
        self._add_save_row()
        from src.qus.seg_loading.guided_roi.views.common import WheelZoom
        self._img_ax = None
        self._gray_mesh = None
        self._zoom = WheelZoom(self._matplotlib_canvas, lambda: self._img_ax)   # scroll: zoom; right-click: whole

    def _setup_matplotlib_canvas(self) -> None:
        """Setup matplotlib canvas for segmentation display."""
        # Create matplotlib figure and canvas
        fig, ax = plt.subplots(figsize=(8, 6))
        self._matplotlib_canvas = FigureCanvas(fig)
        self._matplotlib_canvas.figure.patch.set_facecolor((0, 0, 0, 0))
        ax.axis('off')

        # Add canvas to the preview frame widget
        layout = QHBoxLayout(self._ui.visualization_display_frame)
        layout.addWidget(self._matplotlib_canvas)
        self._ui.visualization_display_frame.setLayout(layout)
        self._matplotlib_canvas.draw()

    def set_visualization_obj(self, visualization_obj) -> None:
        """The run's visualization object: maps are then drawn live (B-mode and map on depth / lateral positions
        in cm, with a colour bar, like the ROI figures) instead of showing the saved images. A cine run (the
        analysis carries .frame_analyses) gets the frame slider."""
        self._vis = visualization_obj
        analysis = getattr(visualization_obj, "analysis_obj", None)
        per_frame = getattr(analysis, "frame_analyses", None) or {}
        self._frame_analyses = dict(per_frame)
        self._frames = sorted(self._frame_analyses)
        own = getattr(getattr(analysis, "seg_data", None), "frame", None)
        self._frame = own if own in self._frame_analyses else (self._frames[0] if self._frames else None)
        self._bmode_cache = {}
        self._sub_roi = None                         # a new run may have another ROI: no drawn region carried over
        self._clear_roi_button.setEnabled(False)
        self._update_frame_row()

    # ------------------------------------------------------------------ frames (cine)
    def _add_frame_row(self) -> None:
        """Frame slider with previous / next, shown only for a cine run (placed in the map tools row)."""
        from PyQt6.QtWidgets import QLabel, QPushButton, QSlider
        from src.qus.seg_loading.guided_roi.views.common import SLIDER_STYLE
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        self._prev_frame = QPushButton("\u25C0")
        self._next_frame = QPushButton("\u25B6")
        self._frame_slider = QSlider(Qt.Orientation.Horizontal)
        self._frame_slider.setStyleSheet(SLIDER_STYLE)
        self._frame_slider.setMinimumWidth(220)
        self._frame_label = QLabel("")
        self._frame_label.setStyleSheet("color: white;")
        self._frame_label.setMinimumWidth(130)
        for b in (self._prev_frame, self._next_frame):
            b.setStyleSheet("QPushButton { color: white; padding: 2px 10px; border: 1px solid rgb(110, 110, 110); "
                            "border-radius: 8px; }")
        self._prev_frame.clicked.connect(lambda: self._frame_slider.setValue(self._frame_slider.value() - 1))
        self._next_frame.clicked.connect(lambda: self._frame_slider.setValue(self._frame_slider.value() + 1))
        self._frame_slider.valueChanged.connect(self._on_frame_slider)
        for w in (self._frame_label, self._prev_frame, self._frame_slider, self._next_frame):
            lay.addWidget(w)
        lay.addSpacing(24)
        row.setToolTip("Each frame was analysed with its own ROI")
        self._frame_row = row
        row.hide()

    def _frame_number(self, frame: int) -> int:
        """Frame number shown: the clip's own frame number (frames may have been excluded), from 1."""
        indices = getattr(getattr(self._vis, "analysis_obj", None), "image_data", None)
        indices = getattr(indices, "frame_indices", None)
        if indices is not None and frame < len(indices):
            return int(indices[frame]) + 1
        return frame + 1

    def _update_frame_row(self) -> None:
        if len(self._frames) <= 1:
            self._frame_row.hide()
            return
        self._frame_slider.blockSignals(True)
        self._frame_slider.setRange(0, len(self._frames) - 1)
        self._frame_slider.setValue(self._frames.index(self._frame))
        self._frame_slider.blockSignals(False)
        self._set_frame_label()
        self._frame_row.show()

    def _set_frame_label(self) -> None:
        k = self._frames.index(self._frame)
        self._frame_label.setText(f"Frame {self._frame_number(self._frame)}  ({k + 1} of {len(self._frames)})")
        self._prev_frame.setEnabled(k > 0)
        self._next_frame.setEnabled(k < len(self._frames) - 1)

    def _on_frame_slider(self, k: int) -> None:
        if not self._frames:
            return
        self._frame = self._frames[k]
        self._set_frame_label()
        self._redraw_current()

    def _redraw_current(self) -> None:
        stem = self._current_stem() or self._ui.visualization_dropdown.currentData()
        if stem:
            self._on_dropdown_changed(stem)

    def _current_stem(self) -> str:
        b = getattr(self, "_map_group", None)
        b = b.checkedButton() if b is not None else None
        for stem, button in getattr(self, "_map_button_of", {}).items():
            if button is b:
                return stem
        return ""

    # ------------------------------------------------------------------ colour range and drawn ROI
    def _add_map_tools_row(self) -> None:
        """'Colour range [low] to [high] [Auto]' for the shown map, and 'Draw ROI' / 'Clear ROI': a region drawn
        on the map, inside which the map and its statistics are shown."""
        from PyQt6.QtWidgets import QLabel, QLineEdit, QPushButton
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addStretch(1)
        edit_style = ("QLineEdit { color: white; background: rgb(60, 60, 60); border: 1px solid rgb(100, 100, 100); "
                      "border-radius: 6px; padding: 3px 6px; }")
        button_style = ("QPushButton { color: white; padding: 4px 12px; border: 1px solid rgb(110, 110, 110); "
                        "border-radius: 10px; } QPushButton:checked { background: rgb(90, 37, 255); }")
        lay.addWidget(self._frame_row)
        label = QLabel("Colour range:")
        label.setStyleSheet("color: white;")
        self._range_lo, self._range_hi = QLineEdit(), QLineEdit()
        for e, tip in ((self._range_lo, "Lowest value of the colour scale (lower values get the end colour)"),
                       (self._range_hi, "Highest value of the colour scale (higher values get the end colour)")):
            e.setFixedWidth(90)
            e.setStyleSheet(edit_style)
            e.setToolTip(tip)
            e.editingFinished.connect(self._on_range_edited)
        to = QLabel("to")
        to.setStyleSheet("color: white;")
        self._range_unit = QLabel("")
        self._range_unit.setStyleSheet("color: rgb(170, 170, 170);")
        auto = QPushButton("Auto")
        auto.setStyleSheet(button_style)
        auto.setToolTip("The map's default colour range")
        auto.clicked.connect(self._on_range_auto)
        for w in (label, self._range_lo, to, self._range_hi, self._range_unit, auto):
            lay.addWidget(w)
        lay.addSpacing(24)
        self._draw_roi_button = QPushButton("Draw ROI")
        self._draw_roi_button.setCheckable(True)
        self._draw_roi_button.setStyleSheet(button_style)
        self._draw_roi_button.setToolTip("Drag on the map to outline a region: the map and its statistics are then "
                                         "shown inside it only (kept when switching maps and frames)")
        self._draw_roi_button.toggled.connect(self._on_draw_roi_toggled)
        self._clear_roi_button = QPushButton("Clear ROI")
        self._clear_roi_button.setStyleSheet(button_style)
        self._clear_roi_button.setEnabled(False)
        self._clear_roi_button.clicked.connect(self._clear_sub_roi)
        lay.addWidget(self._draw_roi_button)
        lay.addWidget(self._clear_roi_button)
        lay.addStretch(1)
        self._map_tools_row = row
        idx = self._ui.preview_layout.indexOf(self._ui.export_numerical_data_button)
        self._ui.preview_layout.insertWidget(idx, row)

    @staticmethod
    def _parse(text: str) -> Optional[float]:
        try:
            return float(text.strip())
        except ValueError:
            return None

    def _on_range_edited(self) -> None:
        param = self._current_param
        if param is None:
            return
        lo, hi = self._parse(self._range_lo.text()), self._parse(self._range_hi.text())
        if lo is None or hi is None or not hi > lo:   # unreadable or empty range: back to the one in use
            if self._map_mesh is not None:
                self._show_range(param, *self._map_mesh.get_clim())
            return
        if self._ranges.get(param) != (lo, hi):
            self._ranges[param] = (lo, hi)
            self._redraw_current()

    def _on_range_auto(self) -> None:
        if self._current_param is not None and self._ranges.pop(self._current_param, None) is not None:
            self._redraw_current()

    def _show_range(self, param: Optional[str], lo=None, hi=None) -> None:
        """Fill the range fields with the shown map's range (None: no live map, fields cleared)."""
        from engines.qus.quantus.visualizations.paramap.display import display_for, format_value
        if param is None or lo is None:
            for e in (self._range_lo, self._range_hi):
                e.setText("")
            self._range_unit.setText("")
            return
        for e, v in ((self._range_lo, lo), (self._range_hi, hi)):
            e.blockSignals(True)
            e.setText(format_value(param, v))
            e.blockSignals(False)
        self._range_unit.setText(display_for(param).unit)

    def _on_draw_roi_toggled(self, on: bool) -> None:
        self._set_lasso(on)

    def _set_lasso(self, on: bool) -> None:
        from matplotlib.widgets import LassoSelector
        if self._lasso is not None:
            self._lasso.disconnect_events()
            self._lasso = None
        if on and self._img_ax is not None:
            self._lasso = LassoSelector(self._img_ax, self._on_lasso, useblit=False,
                                        props=dict(color="cyan", linewidth=1.5))

    def _on_lasso(self, verts) -> None:
        import numpy as np
        verts = np.asarray(verts, float)
        if len(verts) < 3:
            return
        self._sub_roi = verts
        self._clear_roi_button.setEnabled(True)
        self._draw_roi_button.setChecked(False)         # one region per press
        self._redraw_current()

    def _clear_sub_roi(self) -> None:
        self._sub_roi = None
        self._clear_roi_button.setEnabled(False)
        self._redraw_current()

    def _region_mask(self, x, z):
        """RF-grid mask of the drawn ROI (None: none drawn). x, z: lateral / depth positions in cm."""
        import numpy as np
        from matplotlib.path import Path as MplPath
        if self._sub_roi is None:
            return None
        pts = np.column_stack([np.ravel(x), np.ravel(z)])
        return MplPath(self._sub_roi).contains_points(pts).reshape(np.shape(x))

    def _add_save_row(self) -> None:
        """'Save images to [folder] [Choose...] [Save]' under the figure: copies this run's images (maps with their
        legends, plots) from the internal results folder."""
        from PyQt6.QtWidgets import QLabel, QLineEdit, QPushButton
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        label = QLabel("Save images to:")
        label.setStyleSheet("color: white;")
        lay.addWidget(label)
        self._save_path = QLineEdit()
        self._save_path.setPlaceholderText("Choose a folder")
        self._save_path.setStyleSheet("QLineEdit { color: white; background: rgb(60, 60, 60); border: 1px solid "
                                      "rgb(100, 100, 100); border-radius: 6px; padding: 4px 6px; }")
        lay.addWidget(self._save_path, 1)
        choose = QPushButton("Choose...")
        save = QPushButton("Save")
        for b in (choose, save):
            b.setStyleSheet("QPushButton { color: white; background: rgb(90, 37, 255); border-radius: 10px; "
                            "padding: 6px 16px; }")
        choose.clicked.connect(self._choose_save_folder)
        save.clicked.connect(self._save_images)
        lay.addWidget(choose)
        lay.addWidget(save)
        self._save_status = QLabel("")
        self._save_status.setStyleSheet("color: rgb(190, 190, 190);")
        self._save_status.setMinimumWidth(120)           # room for "Saved n images" beside the long path
        lay.addWidget(self._save_status)
        idx = self._ui.preview_layout.indexOf(self._ui.export_numerical_data_button)
        self._ui.preview_layout.insertWidget(idx, row)

    def _choose_save_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Save images to", self._save_path.text() or "")
        if folder:
            self._save_path.setText(folder)

    def _save_images(self) -> None:
        """Copy this run's images to the chosen folder. Parametric maps are drawn again as shown (the selected
        frame, colour ranges typed, drawn ROI; zoom aside), with '_frame<n>' in the name for a cine run; a map
        that can't be drawn live, and the other plots, are copied from the internal results folder."""
        import shutil
        from matplotlib.figure import Figure
        dest = Path(self._save_path.text().strip()) if self._save_path.text().strip() else None
        if dest is None or self._visualization_folder is None:
            self._save_status.setText("Choose a folder first.")
            return
        stems = self._produced if self._produced is not None else [
            f.stem for f in self._visualization_folder.glob("*.png") if not f.name.endswith("_legend.png")]
        suffix = f"_frame{self._frame_number(self._frame)}" if len(self._frames) > 1 else ""
        try:
            dest.mkdir(parents=True, exist_ok=True)
            n = 0
            for stem in stems:
                if stem.endswith("_paramap"):
                    fig = Figure(figsize=(8, 6))
                    try:
                        drawn = self._render_map(fig, stem[:-len("_paramap")])
                    except Exception as e:
                        print(f"Map {stem} not redrawn ({e}); copying the saved image")
                        drawn = None
                    if drawn is not None:
                        fig.savefig(dest / f"{stem}{suffix}.png", dpi=150, facecolor=fig.get_facecolor(),
                                    bbox_inches="tight")
                        n += 1
                        continue
                names = [f"{stem}.png"]
                if stem.endswith("_paramap"):
                    names.append(f"{stem[:-len('_paramap')]}_legend.png")
                for name in names:
                    src = self._visualization_folder / name
                    if src.is_file():
                        shutil.copy2(src, dest / name)
                        n += 1
            self._save_status.setText(f"Saved {n} images")
            self._save_status.setToolTip(str(dest))
        except OSError as e:
            self._save_status.setText(f"Could not save: {e}")

    # ------------------------------------------------------------------ B-mode display controls
    def _add_bmode_row(self) -> None:
        """B-mode brightness / contrast (as on the ROI screens) and a zoom hint, under the figure."""
        from PyQt6.QtWidgets import QLabel, QPushButton, QSlider
        from src.qus.seg_loading.guided_roi.views.common import SLIDER_STYLE
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)

        def slider(lo, hi, value, tip):
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(lo, hi)
            s.setValue(value)
            s.setToolTip(tip)
            s.setStyleSheet(SLIDER_STYLE)
            s.setFixedWidth(160)
            s.valueChanged.connect(self._update_bmode_display)
            return s
        self._bright_slider = slider(-30, 30, 0, "B-mode brightness: shifts the gray scale (dB). Right: brighter.")
        self._contrast_slider = slider(20, 100, 60,
                                       "B-mode contrast: the dynamic range shown (dB). Left: more contrast.")
        from engines.qus.quantus.visualizations.paramap.display import PARAMAP_ALPHA
        self._opacity_slider = slider(0, 100, int(round(PARAMAP_ALPHA * 100)),
                                      "Map opacity (%): left shows the B-mode underneath, right the map only.")
        lay.addStretch(1)
        for text, s in (("B-mode brightness", self._bright_slider), ("Contrast", self._contrast_slider),
                        ("Map opacity", self._opacity_slider)):
            label = QLabel(text)
            label.setStyleSheet("color: white;")
            lay.addWidget(label)
            lay.addWidget(s)
            lay.addSpacing(12)
        reset = QPushButton("Reset")
        reset.setStyleSheet("QPushButton { color: white; padding: 4px 12px; border: 1px solid rgb(110, 110, 110); "
                            "border-radius: 10px; }")
        reset.setToolTip("Brightness 0 dB, dynamic range 60 dB, map opacity as saved, whole image")
        reset.clicked.connect(self._reset_bmode_display)
        lay.addWidget(reset)
        hint = QLabel("Scroll on the image to zoom, right-click for the whole image")
        hint.setStyleSheet("color: rgb(170, 170, 170);")
        lay.addSpacing(12)
        lay.addWidget(hint)
        lay.addStretch(1)
        idx = self._ui.preview_layout.indexOf(self._ui.export_numerical_data_button)
        self._ui.preview_layout.insertWidget(idx, row)

    def _bmode_clim(self) -> tuple:
        """(vmin, vmax) dB of the gray scale: brightness lowers the top, contrast is the range shown."""
        top = -float(self._bright_slider.value())
        return top - float(self._contrast_slider.value()), top

    def _update_bmode_display(self, *_) -> None:
        if self._gray_mesh is not None:
            self._gray_mesh.set_clim(*self._bmode_clim())
        if getattr(self, "_map_mesh", None) is not None:
            self._map_mesh.set_alpha(self._opacity())
        self._matplotlib_canvas.draw_idle()

    def _opacity(self) -> float:
        return self._opacity_slider.value() / 100.0

    def _reset_bmode_display(self) -> None:
        from engines.qus.quantus.visualizations.paramap.display import PARAMAP_ALPHA
        self._bright_slider.setValue(0)
        self._contrast_slider.setValue(60)
        self._opacity_slider.setValue(int(round(PARAMAP_ALPHA * 100)))
        self._zoom.reset()

    # ------------------------------------------------------------------ statistics of the shown map
    def _estimates(self, param: str, region=None):
        """(values, what they are) of a map's independent estimates: one per column for the whole-column
        attenuation (its value repeats on every window of the column), one per block for the depth profile, else
        one per window. region: RF-grid mask of a drawn ROI -- only windows whose centre lies inside count (and
        the depth profile then counts those windows, each the mean of the blocks covering it)."""
        import numpy as np
        analysis = self._analysis()
        windows = getattr(analysis, "windows", []) or []
        if region is not None:
            def inside(w):
                a, l = (w.ax_min + w.ax_max) // 2, (w.lat_min + w.lat_max) // 2
                return 0 <= a < region.shape[0] and 0 <= l < region.shape[1] and bool(region[a, l])
            windows = [w for w in windows if inside(w)]
        if param.startswith("att_blk_") and region is None:
            blocks = getattr(getattr(analysis, "aggregate_results", None), "att_blk_blocks", None)
            key = param[len("att_blk_"):]
            if blocks and key in blocks[0]:
                return np.array([b[key] for b in blocks], float), "blocks"
        if param.startswith("att_col_"):
            per_col = {}
            for w in windows:
                v = getattr(w.results, param, np.nan)
                col = w.grid_ij[1] if getattr(w, "grid_ij", None) is not None else w.lat_min
                if np.isfinite(v):
                    per_col.setdefault(col, v)
            return np.array(list(per_col.values()), float), "columns"
        return np.array([getattr(w.results, param, np.nan) for w in windows], float), "windows"

    def _stats_line(self, param: str, region=None) -> str:
        """Mean, median, SD and interquartile range of the map's independent estimates, and how many (inside the
        drawn ROI, if one is given)."""
        import numpy as np
        from engines.qus.quantus.visualizations.paramap.display import display_for
        vals, what = self._estimates(param, region)
        vals = vals[np.isfinite(vals)]
        prefix = "Drawn ROI: " if region is not None else ""
        if not vals.size:
            return prefix + ("no window centred inside" if region is not None else "no values")
        from engines.qus.quantus.visualizations.paramap.display import format_value
        unit = display_for(param).unit
        f = lambda v: format_value(param, v)
        sd = np.std(vals, ddof=1) if vals.size > 1 else 0.0
        q1, q3 = np.percentile(vals, [25, 75])
        return (f"{prefix}Mean {f(np.mean(vals))}   Median {f(np.median(vals))}   SD {f(sd)}   IQR {f(q1)} to {f(q3)}"
                f"{(' ' + unit) if unit else ''}   (n = {vals.size} {what})")

    def _analysis(self):
        """The analysis shown: the selected frame's (cine), else the run's."""
        if self._frame is not None and self._frame in self._frame_analyses:
            return self._frame_analyses[self._frame]
        return getattr(self._vis, "analysis_obj", None)

    def _roi_averages(self) -> Dict[str, float]:
        """ROI averages of the shown analysis (the selected frame's), as the model's numerical summary."""
        import numpy as np
        analysis = self._analysis()
        windows = getattr(analysis, "windows", None)
        if not windows or analysis is getattr(self._vis, "analysis_obj", None):
            return self.numerical_data
        out = {}
        for name, v in windows[0].results.__dict__.items():
            if isinstance(v, (str, list, np.ndarray)):
                continue
            vals = np.asarray([getattr(w.results, name, np.nan) for w in windows], float)
            out[name] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
        return out

    def set_visualization_folder(self, visualization_folder: str, produced=None) -> None:
        """Set the folder of visualization results and show one button per image of this run (produced: their file
        stems; None = every image in the folder): parametric maps by short plain-English names in a row per
        measurement (visualizations/paramap/display.py), like the Signal power / Shared bandwidth buttons."""
        from engines.qus.quantus.visualizations.paramap.display import group_and_short, order, title
        self._visualization_folder = Path(visualization_folder)
        self._produced = list(produced) if produced is not None else None
        if hasattr(self, "_zoom"):
            self._zoom.view = None                       # a new run starts from the whole image
        self._save_status.setText("")
        stems = produced if produced is not None else sorted(
            f.stem for f in self._visualization_folder.glob("*.png") if not f.name.endswith("_legend.png"))
        maps = sorted((s for s in stems if s.endswith("_paramap")), key=lambda s: (order(s[:-len("_paramap")]), s))
        others = sorted(s for s in stems if not s.endswith("_paramap"))

        # hidden dropdown kept as the selection model (same items: text = full name, data = file stem)
        dropdown = self._ui.visualization_dropdown
        dropdown.blockSignals(True)
        dropdown.clear()                                 # no duplicates when the page is shown again
        dropdown.addItem("", "")
        rows = {}                                        # group -> [(short, full name, stem)]
        for s in maps:
            param = s[:-len("_paramap")]
            group, short = group_and_short(param, self._analysis())
            rows.setdefault(group, []).append((short, title(param, self._analysis()), s))
            dropdown.addItem(title(param, self._analysis()), s)
        from engines.qus.quantus.visualizations.paramap.display import PLOT_LABELS
        for s in others:
            name = PLOT_LABELS.get(s, s.replace("_", " ").title())
            rows.setdefault("Plots", []).append((name, name, s))
            dropdown.addItem(name, s)
        dropdown.blockSignals(False)
        self._build_map_buttons(rows)
        first = next(iter(rows.values()), [None])[0]
        self._select(first[2] if first else "")         # a map shown straight away (clears the previous run's)

    def _build_map_buttons(self, rows: dict) -> None:
        from PyQt6.QtWidgets import QButtonGroup, QGridLayout, QLabel, QPushButton
        from src.qus.seg_loading.guided_roi.views.roi_band_page import TOGGLE_STYLE
        old = getattr(self, "_map_buttons", None)
        if old is not None:
            self._ui.preview_layout.removeWidget(old)
            old.deleteLater()
        box = QWidget()
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        self._map_group = QButtonGroup(box)
        self._map_group.setExclusive(True)
        self._map_button_of = {}
        for r, (group, items) in enumerate(rows.items()):
            label = QLabel(group)
            label.setStyleSheet("color: rgb(190, 190, 190); font-size: 13px; font-weight: bold;")
            grid.addWidget(label, r, 0)
            line = QHBoxLayout()
            line.setSpacing(8)
            for short, full, stem in items:
                b = QPushButton(short)
                b.setCheckable(True)
                b.setStyleSheet(TOGGLE_STYLE + "QPushButton { color: white; font-size: 13px; }")
                b.setToolTip(full)
                b.clicked.connect(lambda _c=False, s=stem: self._select(s))
                self._map_group.addButton(b)
                self._map_button_of[stem] = b
                line.addWidget(b)
            line.addStretch(1)                           # buttons keep their size; the block is centred
            grid.addLayout(line, r, 1)
        self._ui.visualization_dropdown.hide()
        idx = self._ui.preview_layout.indexOf(self._ui.visualization_dropdown)
        self._ui.preview_layout.insertWidget(idx + 1, box, 0, Qt.AlignmentFlag.AlignHCenter)   # centred
        self._map_buttons = box

    def _select(self, stem: str) -> None:
        """Show an image (file stem; "" = none) and check its button."""
        b = getattr(self, "_map_button_of", {}).get(stem)
        if b is not None and not b.isChecked():
            b.setChecked(True)
        self._on_dropdown_changed(stem)

    def _summary_text(self, stem: str) -> str:
        """ROI averages of the shown map's measurement: its name, then a row of short names over a row of values."""
        from engines.qus.quantus.visualizations.paramap.display import display_for, group_and_short
        averages = self._roi_averages()
        if not averages:
            return ""
        group = group_and_short(stem[:-len("_paramap")])[0] if stem.endswith("_paramap") else None
        cells = []
        for param, value in averages.items():
            g, short = group_and_short(param, self._analysis())
            if group is not None and g != group:
                continue
            from engines.qus.quantus.visualizations.paramap.display import format_value
            unit = display_for(param).unit
            cells.append((short, format_value(param, value), unit))
        if not cells:
            return ""
        pad = "padding: 0px 14px 0px 0px;"
        names = "".join(f'<td style="color: rgb(170,170,170); font-size: 12px; {pad}">{n}</td>' for n, _, _ in cells)
        values = "".join(f'<td style="{pad}"><b>{v}</b> <span style="color: rgb(170,170,170); font-size: 11px;">'
                         f'{u}</span></td>' for _, v, u in cells)
        where = f", frame {self._frame_number(self._frame)}" if len(self._frames) > 1 else ""
        head = (f'<div align="center" style="color: rgb(200,200,200); font-size: 12px;">{group or "ROI"} '
                f'&nbsp;(ROI average{where})</div>')
        return f"{head}<table align='center' cellspacing='0'><tr>{names}</tr><tr>{values}</tr></table>"

    def _connect_signals(self):
        """Connect signals."""
        self._ui.back_button.clicked.connect(self._on_back_clicked)
        self._ui.visualization_dropdown.currentIndexChanged.connect(
            lambda _i: self._on_dropdown_changed(self._ui.visualization_dropdown.currentData() or ""))
        self._ui.export_numerical_data_button.clicked.connect(self._on_export_clicked)

    def _on_dropdown_changed(self, text: str) -> None:
        """Handle dropdown selection change."""
        fig = self._matplotlib_canvas.figure
        fig.clear()
        self._img_ax, self._gray_mesh, self._map_mesh = None, None, None
        self._current_param = text[:-len("_paramap")] if text.endswith("_paramap") else None
        
        if not text:
            self._ui.summary_label.setText("")
            self._show_range(None)
            self._matplotlib_canvas.draw()
            return
        
        self._ui.summary_label.setText(self._summary_text(text))

        if text.endswith("_paramap") and self._draw_live(text[:-len("_paramap")]):
            return
        self._show_range(None)

        if text.endswith("_paramap"):
            legend_path = self._visualization_folder / f"{text[:-len('_paramap')]}_legend.png"
            legend_im = plt.imread(legend_path)
            ax_legend = fig.add_axes([0.8, 0.1, 0.1, 0.8])
            ax_legend.imshow(legend_im)
            ax_legend.axis('off')
            ax_legend.set_position([0.8, 0.1, 0.1, 0.8])
        
        image_path = self._visualization_folder / f"{text}.png"
        im = plt.imread(image_path)  # For testing if the image can be read
        
        ax = self._matplotlib_canvas.figure.add_subplot(111)
        if text.endswith("_paramap"):
            ax.set_position([0, 0, 0.8, 0.8])
        else:
            ax.set_position([0, 0, 1, 1])
        ax.imshow(im)
        ax.axis('off')
        self._matplotlib_canvas.draw()

    def _draw_live(self, param: str) -> bool:
        """Draw a 2D map on the canvas (see _render_map). False if it can't (no visualization object, 3D, ...):
        the saved image is shown instead."""
        try:
            out = self._render_map(self._matplotlib_canvas.figure, param)
        except Exception as e:                       # never lose the preview: fall back to the saved image
            print(f"Live map drawing failed ({e}); showing the saved image")
            return False
        if out is None:
            return False
        ax, gray, mesh, lo, hi = out
        self._img_ax, self._gray_mesh, self._map_mesh = ax, gray, mesh   # sliders change their clim / alpha
        self._show_range(param, lo, hi)
        self._zoom.apply(ax)                         # keep the zoom when switching maps
        if self._draw_roi_button.isChecked():
            self._set_lasso(True)                    # the axes are new: the lasso goes on them
        self._matplotlib_canvas.draw()
        return True

    def _frame_image(self, analysis):
        """(depth cm, lateral cm, B-mode dB) of an analysis's image, cached per image (one per frame)."""
        import numpy as np
        from engines.qus.quantus.seg_loading.correlation_length.correlation import positions_from_image
        from src.qus.seg_loading.guided_roi.views.common import bmode_db_as_recorded, display_bmode_db
        image = analysis.image_data
        key = id(image)
        if key not in self._bmode_cache:
            rf = np.asarray(image.rf_data)
            axial, lateral = positions_from_image(image, *rf.shape)
            # the display B-mode (Clarius: the scanner's image, on -60..0 dB: the default gray range); else made
            # from the RF with any removed TGC put back (100 dB, so the contrast slider has room)
            bm = (display_bmode_db(image, None, 60.0) if getattr(image, "bmode_on_rf_grid", False)
                  else bmode_db_as_recorded(image, rf, None, dynamic_range_db=100.0))
            self._bmode_cache[key] = (axial / 10, lateral / 10, bm)   # cm, dB
        return self._bmode_cache[key]

    @staticmethod
    def _average_map(analysis, param: str):
        """(samples, A-lines) map of an analysis: each pixel = mean of the windows covering it (as
        ParamapDrawingBase.average_paramap, for any frame's analysis)."""
        import numpy as np
        shape = np.asarray(analysis.image_data.rf_data).shape
        total, count = np.zeros(shape), np.zeros(shape)
        for w in analysis.windows:
            v = getattr(w.results, param, None)
            if v is None or not np.isfinite(v):
                continue
            sl = (slice(w.ax_min, w.ax_max + 1), slice(w.lat_min, w.lat_max + 1))
            total[sl] += v
            count[sl] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(count > 0, total / count, np.nan)

    def _render_map(self, fig, param: str):
        """Draw a 2D map like the ROI figures on fig: B-mode in gray and the map (averaged over overlapping
        windows) on the RF samples' depth / lateral positions in cm, a dark-styled colour bar with its unit -- for
        the selected frame, in the colour range typed for the map (else its default), and only inside the drawn
        ROI if there is one. Returns (axes, gray mesh, map mesh, low, high), or None if the map can't be drawn
        live (no visualization object, 3D)."""
        import numpy as np
        analysis = self._analysis()
        if self._vis is None or analysis is None or not getattr(analysis, "windows", None):
            return None
        if np.asarray(analysis.image_data.rf_data).ndim != 2:
            return None
        from engines.qus.quantus.visualizations.paramap.display import (COLORMAP, ROI_OUTLINE, display_for,
                                                                       title, value_range)
        from src.qus.seg_loading.guided_roi.views.common import BG, MUTED, TEXT, style_axes
        z, x, bm = self._frame_image(analysis)
        values = self._average_map(analysis, param)
        region = self._region_mask(x, z)
        lo, hi = self._ranges.get(param) or value_range(param, analysis, values[np.isfinite(values)])
        shown = values if region is None else np.where(region, values, np.nan)
        fig.clear()
        fig.patch.set_facecolor(BG)
        ax = fig.add_subplot(111)
        lo_g, hi_g = self._bmode_clim()
        gray = ax.pcolormesh(x, z, bm, cmap="gray", vmin=lo_g, vmax=hi_g, shading="nearest", rasterized=True)
        mesh = ax.pcolormesh(x, z, np.ma.masked_invalid(shown), cmap=COLORMAP, vmin=lo,
                             vmax=hi if hi > lo else lo + 1, alpha=self._opacity(), shading="nearest",
                             rasterized=True)
        mask = np.asarray(getattr(analysis.seg_data, "seg_mask", np.zeros(0)), float)
        if mask.shape == bm.shape and (mask > 0.5).any():   # the ROI as drawn (freehand shapes included)
            ax.contour(x, z, mask, levels=[0.5], colors=ROI_OUTLINE, linewidths=1.2)
        if self._sub_roi is not None:
            closed = np.vstack([self._sub_roi, self._sub_roi[:1]])
            ax.plot(closed[:, 0], closed[:, 1], color="cyan", linewidth=1.4)
        ax.set_aspect("equal")
        ax.set_ylim(float(np.nanmax(z)), float(np.nanmin(z)))
        ax.set_facecolor("black")
        style_axes(ax, xlabel="Lateral (cm)", ylabel="Depth (cm)")
        name = title(param, analysis)
        if len(self._frames) > 1:
            name += f"  \u2014  frame {self._frame_number(self._frame)}"
        ax.set_title(name, color=TEXT, fontsize=10, pad=22)
        ax.text(0.5, 1.012, self._stats_line(param, region), transform=ax.transAxes, ha="center", va="bottom",
                color=MUTED, fontsize=8)
        ax.grid(False)
        # colour bar attached beside the image (fig.colorbar(ax=...) would push the image to the right)
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.15)
        cb = fig.colorbar(mesh, cax=cax)
        cb.solids.set_alpha(1)
        cb.ax.tick_params(colors=TEXT, labelsize=8)
        cb.outline.set_edgecolor((0.55, 0.55, 0.55))
        unit = display_for(param).unit
        if unit:
            cb.set_label(unit, color=MUTED, fontsize=9)
        fig.subplots_adjust(left=0.08, right=0.92, top=0.9, bottom=0.08)
        ax.set_anchor("C")
        return ax, gray, mesh, lo, hi

    def _on_back_clicked(self) -> None:
        """Handle back button click."""
        self.back_requested.emit()

    def _on_export_clicked(self) -> None:
        """Handle export button click."""
        self.export_requested.emit()
