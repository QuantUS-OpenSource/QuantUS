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
        self._bmode_cache = None      # (id of the image, positions, B-mode dB)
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
        in cm, with a colour bar, like the ROI figures) instead of showing the saved images."""
        self._vis = visualization_obj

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
        import shutil
        dest = Path(self._save_path.text().strip()) if self._save_path.text().strip() else None
        if dest is None or self._visualization_folder is None:
            self._save_status.setText("Choose a folder first.")
            return
        stems = self._produced if self._produced is not None else [
            f.stem for f in self._visualization_folder.glob("*.png") if not f.name.endswith("_legend.png")]
        try:
            dest.mkdir(parents=True, exist_ok=True)
            n = 0
            for stem in stems:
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
    def _estimates(self, param: str):
        """(values, what they are) of a map's independent estimates: one per column for the whole-column
        attenuation (its value repeats on every window of the column), one per block for the depth profile, else
        one per window."""
        import numpy as np
        analysis = self._analysis()
        windows = getattr(analysis, "windows", []) or []
        if param.startswith("att_blk_"):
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

    def _stats_line(self, param: str) -> str:
        """Mean, median, SD and interquartile range of the map's independent estimates, and how many."""
        import numpy as np
        from engines.qus.quantus.visualizations.paramap.display import display_for
        vals, what = self._estimates(param)
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            return "no values"
        from engines.qus.quantus.visualizations.paramap.display import format_value
        unit = display_for(param).unit
        f = lambda v: format_value(param, v)
        sd = np.std(vals, ddof=1) if vals.size > 1 else 0.0
        q1, q3 = np.percentile(vals, [25, 75])
        return (f"Mean {f(np.mean(vals))}   Median {f(np.median(vals))}   SD {f(sd)}   IQR {f(q1)} to {f(q3)}"
                f"{(' ' + unit) if unit else ''}   (n = {vals.size} {what})")

    def _analysis(self):
        return getattr(self._vis, "analysis_obj", None)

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
        if not self.numerical_data:
            return ""
        group = group_and_short(stem[:-len("_paramap")])[0] if stem.endswith("_paramap") else None
        cells = []
        for param, value in self.numerical_data.items():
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
        head = (f'<div align="center" style="color: rgb(200,200,200); font-size: 12px;">{group or "ROI"} '
                f'&nbsp;(ROI average)</div>')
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
        
        if not text:
            self._ui.summary_label.setText("")
            self._matplotlib_canvas.draw()
            return
        
        self._ui.summary_label.setText(self._summary_text(text))

        if text.endswith("_paramap") and self._draw_live(text[:-len("_paramap")]):
            return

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
        """Draw a 2D map like the ROI figures: B-mode in gray and the map (averaged over overlapping windows) on
        the RF samples' depth / lateral positions in cm, a dark-styled colour bar with its unit. False if it can't
        (no visualization object, 3D, ...): the saved image is shown instead."""
        import numpy as np
        vis, analysis = self._vis, self._analysis()
        if vis is None or analysis is None or not hasattr(vis, "average_paramap"):
            return False
        try:
            from engines.qus.quantus.seg_loading.correlation_length.correlation import positions_from_image
            from engines.qus.quantus.visualizations.paramap.display import (COLORMAP, display_for, title,
                                                                           value_range)
            from src.qus.seg_loading.guided_roi.views.common import BG, MUTED, TEXT, bmode_db, style_axes
            image = analysis.image_data
            rf = np.asarray(image.rf_data)
            if rf.ndim != 2:
                return False
            if self._bmode_cache is None or self._bmode_cache[0] != id(image):
                axial, lateral = positions_from_image(image, *rf.shape)
                self._bmode_cache = (id(image), axial / 10, lateral / 10, bmode_db(rf, 100.0))   # cm, dB
            _, z, x, bm = self._bmode_cache
            values = vis.average_paramap(param)
            lo, hi = value_range(param, analysis, values[np.isfinite(values)])
            fig = self._matplotlib_canvas.figure
            fig.clear()
            fig.patch.set_facecolor(BG)
            ax = fig.add_subplot(111)
            lo_g, hi_g = self._bmode_clim()
            self._gray_mesh = ax.pcolormesh(x, z, bm, cmap="gray", vmin=lo_g, vmax=hi_g, shading="nearest",
                                            rasterized=True)
            mesh = ax.pcolormesh(x, z, np.ma.masked_invalid(values), cmap=COLORMAP, vmin=lo,
                                 vmax=hi if hi > lo else lo + 1,
                                 alpha=self._opacity(), shading="nearest", rasterized=True)
            self._map_mesh = mesh                         # the opacity slider changes its alpha
            from engines.qus.quantus.visualizations.paramap.display import ROI_OUTLINE
            mask = np.asarray(getattr(analysis.seg_data, "seg_mask", np.zeros(0)), float)
            if mask.shape == bm.shape and (mask > 0.5).any():   # the ROI as drawn (freehand shapes included)
                ax.contour(x, z, mask, levels=[0.5], colors=ROI_OUTLINE, linewidths=1.2)
            ax.set_aspect("equal")
            ax.set_ylim(float(np.nanmax(z)), float(np.nanmin(z)))
            ax.set_facecolor("black")
            style_axes(ax, xlabel="Lateral (cm)", ylabel="Depth (cm)")
            ax.set_title(title(param, analysis), color=TEXT, fontsize=10, pad=22)
            ax.text(0.5, 1.012, self._stats_line(param), transform=ax.transAxes, ha="center", va="bottom",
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
            self._img_ax = ax
            self._zoom.apply(ax)                         # keep the zoom when switching maps
            self._matplotlib_canvas.draw()
            return True
        except Exception as e:                       # never lose the preview: fall back to the saved image
            print(f"Live map drawing failed ({e}); showing the saved image")
            return False

    def _on_back_clicked(self) -> None:
        """Handle back button click."""
        self.back_requested.emit()

    def _on_export_clicked(self) -> None:
        """Handle export button click."""
        self.export_requested.emit()
