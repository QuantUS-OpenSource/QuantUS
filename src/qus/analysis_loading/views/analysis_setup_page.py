"""
Analysis setup page: one screen to choose what to measure and set it up.

Left: a card per measurement (attenuation, backscatter, envelope statistics, H-scan; plus "Other methods" for any
other analysis function, e.g. external plugins). A card is ticked to include it, and holds the method choice.
Right: the settings of the card clicked last (reference phantom on top when its methods use one).

Settings are kept in one store by name, so a setting shared by several methods (e.g. ref_atten for attenuation and
BSC) has one value, and switching cards keeps what was typed. Run emits the analysis functions of the ticked cards
and the settings they need.
"""
from typing import Any, Callable, Dict, List, Optional

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QHBoxLayout, QLabel,
                             QLineEdit, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from src.qus.mvc.base_view import BaseViewMixin
from src.qus.analysis_loading.ui.analysis_function_selection_ui import Ui_analysisFunctionSelection
from src.qus.seg_loading.views.option_cards import CARD_BG, CARD_BORDER, CARD_HOVER_BORDER, CARD_SELECTED_BG, \
    CARD_SELECTED_BORDER
from engines.qus.quantus.reference_phantoms import get_reference_phantoms

ACCENT = "rgb(90, 37, 255)"
MUTED = "rgb(190, 190, 190)"
CUSTOM_PHANTOM = "Custom (enter values below)"
SKIP_FUNCS = {"compute_power_spectra"}          # added automatically by the methods that need it

# measurement cards: (key, title, description, multi, [(method key, label, functions, note)])
MEASUREMENTS = [
    ("attenuation", "Attenuation",
     "How fast the signal weakens with depth (dB/cm), from the sample / reference spectral ratio against depth.",
     False, [
         ("attenuation_column", "Whole column", ["attenuation_column"],
          "One estimate per column of windows, fitted over the column's full depth: the most precise, no depth "
          "detail."),
         ("attenuation_block", "Depth profile", ["attenuation_block"],
          "Overlapping depth blocks in each column, at least the minimum block depth deep; every pixel averages the "
          "blocks covering it. The ROI should be about two blocks deep."),
         ("attenuation_coef", "Within each window", ["attenuation_coef", "ac_scan_stats"],
          "One estimate per window from sub-windows inside it: noisy unless the windows are tall; the scan average "
          "is reliable."),
     ]),
    ("bsc", "Backscatter coefficient",
     "How strongly the tissue scatters (1/cm-sr), from the sample / reference spectra and the reference's "
     "calibrated BSC.", False, [
         ("bsc_transmission_compensation", "Transmission compensated", ["bsc_transmission_compensation",
                                                                        "bsc_scan_stats"],
          "BSC curve per window with the phantom membrane's transmission compensated; scan-level slope, intercept "
          "and midband fit."),
         ("bsc_single_freq", "Single frequency", ["bsc_single_freq"],
          "BSC at one frequency with a scalar reference BSC; no membrane compensation."),
         ("bsc_stft", "Short-time Fourier", ["bsc_stft"], "BSC from a short-time Fourier transform of the whole ROI."),
     ]),
    ("envelope", "Envelope statistics",
     "Statistics of the echo envelope in each window (scatterer density and organisation).", True, [
         ("nakagami_mle", "Nakagami (MLE)", ["nakagami_mle"],
          "Nakagami shape (m) and scale (omega) per window, by maximum likelihood over all of the window's envelope "
          "samples (as MATLAB mle / NakagamiMLE.m)."),
         ("nakagami", "Nakagami (moments)", ["nakagami_params"],
          "Nakagami shape (m) and scale (omega) per window, from moments of each depth row, averaged over the rows."),
         ("homodyned_k", "Homodyned K", ["homodyned_k_params", "homodyned_k_scan_stats"],
          "Homodyned-K parameters per window and their scan averages."),
     ]),
    ("hscan", "H-scan", "Scatterer size information from matched Gaussian-derivative wavelets.", False, [
         ("hscan", "H-scan", ["hscan"], "H-scan colour channels over the whole ROI."),
     ]),
]

# friendlier labels / tooltips for known settings: name -> (label, tooltip)
LABELS = {
    "ref_atten": ("Reference attenuation coefficient", "dB/cm/MHz^exponent"),
    "ref_atten_exp": ("Reference attenuation exponent", "attenuation = coefficient x f^exponent + offset"),
    "ref_atten_offset": ("Reference attenuation offset", "dB/cm"),
    "att_wanted_freq_mhz": ("Report attenuation at (MHz)", "Starts at the config's centre frequency"),
    "att_block_wavelengths": ("Minimum block depth (wavelengths)",
                              "Distance from a block's top window to its bottom one, in wavelengths at the centre "
                              "frequency; at least one window length in any case"),
    "att_block_overlap": ("Block overlap (%)", "Overlap of consecutive blocks; 100 = a block at every row"),
    "n_secs": ("Sub-windows per window", ""),
    "sec_overlap": ("Sub-window overlap (fraction)", ""),
    "n_fft": ("FFT points", "Frequency samples of the zoom_hann spectra (and of the within-window sub-windows)"),
    "spectrum_method": ("Spectrum method", "zoom_hann: QuantUS's original Hann spectra; multitaper, hann, welch, "
                                           "rectangular: the estimators of Measured from the Data (1024-point FFT, "
                                           "multitaper NW from the band and window), for comparing with it"),
    "ref_bsc_path": ("Reference BSC file", ""),
}
CHOICES = {"CF_method": ["gaussian", "centroid", "peak"],
           "spectrum_method": ["zoom_hann", "multitaper", "hann", "welch", "rectangular"]}
ONE_DECIMAL = {"att_wanted_freq_mhz"}
# methods that compute their own spectra even with Measured from the Data spectra (n_fft matters for them)
OWN_SPECTRA = {"attenuation_coef", "bsc_transmission_compensation"}
GUI_N_FFT = 1024   # in-run spectra: within 0.04% of 8192 points on the S1 tests, 7-16x faster

CARD_STYLE = f"""
QFrame#analysisCard {{ background: {CARD_BG}; border: 2px solid {CARD_BORDER}; border-radius: 12px; }}
QFrame#analysisCard:hover {{ border: 2px solid {CARD_HOVER_BORDER}; }}
QFrame#analysisCard[included="true"] {{ background: {CARD_SELECTED_BG}; }}
QFrame#analysisCard[focused="true"] {{ border: 2px solid {CARD_SELECTED_BORDER}; }}
QLabel {{ background: transparent; border: 0px; }}
QCheckBox {{ background: transparent; color: white; font-size: 17px; font-weight: bold; spacing: 10px; }}
QCheckBox#methodCheck {{ font-size: 13px; font-weight: normal; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 2px solid rgb(150, 150, 150); border-radius: 4px;
                        background: rgb(55, 55, 55); }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border: 2px solid rgb(200, 180, 255); }}
QCheckBox#methodCheck::indicator {{ width: 13px; height: 13px; }}
QLabel#cardDescription {{ color: rgb(200, 200, 200); font-size: 13px; }}
QComboBox {{ color: white; background: rgb(60, 60, 60); border: 1px solid rgb(100, 100, 100); border-radius: 6px;
             padding: 3px 8px; font-size: 13px; }}
"""
PANEL_STYLE = f"""
QFrame#settingsPanel {{ background: {CARD_BG}; border: 2px solid {CARD_BORDER}; border-radius: 12px; }}
QScrollArea#settingsScroll, QWidget#settingsViewport, QWidget#panelContent {{ background: transparent; border: none; }}
QLabel {{ background: transparent; }}
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {{ color: white; background: rgb(60, 60, 60);
    border: 1px solid rgb(100, 100, 100); border-radius: 6px; padding: 3px 6px; }}
QLineEdit:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled {{ color: rgb(150, 150, 150); }}
"""
RUN_STYLE = f"""
QPushButton {{ color: white; font-size: 15px; background: {ACCENT}; border-radius: 12px; padding: 8px 26px; }}
QPushButton:disabled {{ color: rgb(150, 150, 150); background: rgb(70, 70, 70); }}
"""
BACK_STYLE = """
QPushButton { color: white; font-size: 15px; background: rgb(70, 70, 70); border: 1px solid rgb(110, 110, 110);
              border-radius: 12px; padding: 8px 22px; }
"""


def _label(text: str, style: str = "", wrap: bool = True) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(wrap)
    if style:
        lab.setStyleSheet(style)
    return lab


def _pretty(name: str) -> str:
    return name.replace("_", " ").strip().capitalize()


class AnalysisCard(QFrame):
    """One measurement: tick to include; method dropdown (or ticks for several methods). Clicking it shows its
    settings."""

    focused = pyqtSignal(str)          # card key
    changed = pyqtSignal(str)          # card key: included / method changed

    def __init__(self, key: str, title: str, description: str, multi: bool, methods: List[tuple],
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.key, self.multi, self.methods = key, multi, methods
        self.setObjectName("analysisCard")
        self.setStyleSheet(CARD_STYLE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(6)
        self.include = QCheckBox(title)
        self.include.toggled.connect(self._on_include)
        lay.addWidget(self.include)
        desc = _label(description)
        desc.setObjectName("cardDescription")
        lay.addWidget(desc)
        self.combo: Optional[QComboBox] = None
        self.method_checks: Dict[str, QCheckBox] = {}
        if multi:
            row = QHBoxLayout()
            for mkey, label, _funcs, note in methods:
                cb = QCheckBox(label)
                cb.setObjectName("methodCheck")
                cb.setToolTip(note)
                cb.toggled.connect(self._on_method)       # all start unticked
                self.method_checks[mkey] = cb
                row.addWidget(cb)
            row.addStretch(1)
            lay.addLayout(row)
        elif len(methods) > 1:
            row = QHBoxLayout()
            row.addWidget(_label("Method:", "color: rgb(200, 200, 200); font-size: 13px;", wrap=False))
            self.combo = QComboBox()
            for mkey, label, _funcs, note in methods:
                self.combo.addItem(label, mkey)
            self.combo.currentIndexChanged.connect(self._on_change)
            row.addWidget(self.combo, 1)
            lay.addLayout(row)
        self.set_focused(False)
        self._refresh()

    def _on_include(self, on: bool) -> None:
        """Card ticked: with several methods and none ticked, tick them all; card unticked: untick them."""
        if self.multi:
            boxes = list(self.method_checks.values())
            if on and not any(b.isChecked() for b in boxes):
                self._set_methods(boxes, True)
            elif not on:
                self._set_methods(boxes, False)
        self._on_change()

    def _on_method(self, _on: bool) -> None:
        """A method ticked ticks the card; the last one unticked unticks it."""
        any_on = any(b.isChecked() for b in self.method_checks.values())
        if self.include.isChecked() != any_on:
            self.include.blockSignals(True)
            self.include.setChecked(any_on)
            self.include.blockSignals(False)
        self._on_change()

    @staticmethod
    def _set_methods(boxes, on: bool) -> None:
        for b in boxes:
            b.blockSignals(True)
            b.setChecked(on)
            b.blockSignals(False)

    def _on_change(self, *_):
        self._refresh()
        self.focused.emit(self.key)
        self.changed.emit(self.key)

    def _refresh(self):
        self.setProperty("included", self.include.isChecked())
        self.style().unpolish(self)
        self.style().polish(self)

    def set_focused(self, on: bool) -> None:
        self.setProperty("focused", on)
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event):
        self.focused.emit(self.key)
        super().mousePressEvent(event)

    def current_methods(self) -> List[tuple]:
        """The method entries in use (the dropdown's choice, or the ticked ones)."""
        if self.multi:
            return [m for m in self.methods if self.method_checks[m[0]].isChecked()]
        if self.combo is not None:
            key = self.combo.currentData()
            return [m for m in self.methods if m[0] == key]
        return list(self.methods)

    def functions(self) -> List[str]:
        out = []
        for _mkey, _label_, funcs, _note in self.current_methods():
            out += [f for f in funcs if f not in out]
        return out


class AnalysisSetupPage(QWidget, BaseViewMixin):
    """Measurement cards + settings panel. run_requested(functions, settings)."""

    run_requested = pyqtSignal(list, dict)
    batch_run_requested = pyqtSignal(list, dict)   # image stack: the same measurements on every image with an ROI
    back_requested = pyqtSignal()
    close_requested = pyqtSignal()

    def __init__(self, image_data, config_data, available_functions: Dict[str, Any],
                 required_params: Callable[[List[str]], Dict[str, Dict[str, Any]]], parent: Optional[QWidget] = None):
        QWidget.__init__(self, parent)
        self.__init_base_view__(parent)
        self._image = image_data
        self._config = config_data
        self._available = set(available_functions) - SKIP_FUNCS
        self._required_params = required_params
        self._values: Dict[str, Any] = {}          # setting name -> value (shared by every card)
        self._defaults: Dict[str, Any] = {}
        self._inputs: Dict[str, QWidget] = {}      # settings shown now
        try:
            self._phantoms = get_reference_phantoms()
        except Exception as e:                     # a malformed phantom.yaml must not break the page
            print(f"Error loading reference phantoms: {e}")
            self._phantoms = {}
        self._phantom_key: Optional[str] = None
        self._cards: Dict[str, AnalysisCard] = {}
        self._focus: Optional[str] = None
        self._setup_ui()
        self._connect_signals()

    # ------------------------------------------------------------------ layout
    def _setup_ui(self) -> None:
        # the QUS step sidebar (image / phantom, workflow steps, Back) of the analysis step's .ui; the cards and
        # settings take the place of its function list
        self._ui = Ui_analysisFunctionSelection()
        self._ui.setupUi(self)
        self.setLayout(self._ui.full_screen_layout)
        self._ui.full_screen_layout.setStretchFactor(self._ui.side_bar_layout, 1)
        self._ui.full_screen_layout.setStretchFactor(self._ui.analysis_function_layout, 10)
        self._ui.image_path_input.setText(getattr(self._image, "scan_name", ""))
        self._ui.phantom_path_input.setText(getattr(self._image, "phantom_name", ""))
        for w in (self._ui.analysis_function_label, self._ui.funcs_list, self._ui.next_button):
            w.hide()
        main = QWidget()
        self._ui.analysis_function_layout.insertWidget(1, main, 10)
        outer = QVBoxLayout(main)
        outer.setContentsMargins(24, 18, 24, 18)
        outer.setSpacing(12)
        outer.addWidget(_label("Analysis", "font-size: 24px; font-weight: bold;"))
        outer.addWidget(_label(self._summary_line(), f"color: {MUTED}; font-size: 13px;"))

        body = QHBoxLayout()
        body.setSpacing(18)
        cards_box = QWidget()
        cards_lay = QVBoxLayout(cards_box)
        cards_lay.setContentsMargins(0, 0, 6, 0)
        cards_lay.setSpacing(10)
        used = set()
        for key, title, desc, multi, methods in MEASUREMENTS:
            methods = [m for m in methods if all(f in self._available for f in m[2])]
            if not methods:
                continue
            used.update(f for m in methods for f in m[2])
            self._add_card(cards_lay, key, title, desc, multi, methods)
        others = sorted(self._available - used)
        if others:
            self._add_card(cards_lay, "other", "Other methods",
                           "Analysis functions without a measurement card (e.g. added plugins).", True,
                           [(f, _pretty(f), [f], "") for f in others])
        cards_lay.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(cards_box)
        body.addWidget(scroll, 5)

        self._panel = QFrame()
        self._panel.setObjectName("settingsPanel")
        self._panel.setStyleSheet(PANEL_STYLE)
        panel_lay = QVBoxLayout(self._panel)
        panel_lay.setContentsMargins(16, 14, 16, 14)
        self._panel_scroll = QScrollArea()
        self._panel_scroll.setWidgetResizable(True)
        self._panel_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._panel_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)   # fit the width
        self._panel_scroll.setObjectName("settingsScroll")          # transparent: the panel's card colour shows
        self._panel_scroll.viewport().setObjectName("settingsViewport")
        panel_lay.addWidget(self._panel_scroll)
        body.addWidget(self._panel, 4)
        outer.addLayout(body, 1)

        bottom = QHBoxLayout()
        self._back = self._ui.back_button                 # the sidebar's Back
        bottom.addStretch(1)
        self._error = _label("", "color: rgb(255, 110, 110);")
        self._error.hide()
        bottom.addWidget(self._error, 3)
        self._running = _label("Running the analysis...", f"color: {MUTED};", wrap=False)
        self._running.hide()
        bottom.addWidget(self._running)
        self._run = QPushButton("Run analysis")
        self._run.setStyleSheet(RUN_STYLE)
        bottom.addWidget(self._run)
        self._batch_run = QPushButton("Run on all images")   # image stack batch analysis (set_batch)
        self._batch_run.setStyleSheet(RUN_STYLE)
        self._batch_run.hide()
        self._batch_run.clicked.connect(self._on_batch_run)
        bottom.addWidget(self._batch_run)
        outer.addLayout(bottom)

        first = next(iter(self._cards), None)
        if first is not None:
            self._set_focus(first)
        self._update_run_enabled()

    def _summary_line(self) -> str:
        """Two lines: sample / reference; analysis band / centre frequency / where the spectra come from."""
        cfg = self._config
        first = [f"Sample: {getattr(self._image, 'scan_name', '')}",
                 f"Reference: {getattr(self._image, 'phantom_name', '')}"]
        second = []
        try:
            lo, hi = (v / 1e6 for v in cfg.analysis_freq_band)
            second.append(f"Analysis band {lo:.2f}-{hi:.2f} MHz, centre {cfg.center_frequency / 1e6:.2f} MHz")
        except Exception:
            pass
        second.append("spectra from Measured from the Data" if self._precomputed()
                      else "spectra computed in the analysis")
        return "   ·   ".join(first) + "\n" + "   ·   ".join(second)

    def _precomputed(self) -> bool:
        return getattr(self._config, "precomputed_spectra", None) is not None

    def _add_card(self, lay, key, title, desc, multi, methods) -> None:
        card = AnalysisCard(key, title, desc, multi, methods)
        card.focused.connect(self._set_focus)
        card.changed.connect(lambda _k: self._update_run_enabled())
        self._cards[key] = card
        lay.addWidget(card)

    def _connect_signals(self) -> None:
        self._run.clicked.connect(self._on_run)
        self._back.clicked.connect(self.back_requested.emit)

    # ------------------------------------------------------------------ settings panel
    def _set_focus(self, key: str) -> None:
        if not hasattr(self, "_panel_scroll"):         # still building the page
            return
        try:
            self._store_inputs()
        except ValueError as e:                         # keep the panel; an exception in a Qt slot would abort
            self.show_error(f"Check the settings: {e}")
            return
        self._focus = key
        for k, card in self._cards.items():
            card.set_focused(k == key)
        self._build_panel()

    def _params_for(self, funcs: List[str]) -> Dict[str, Any]:
        """{setting: default} of the functions (and their dependencies), in order."""
        if not funcs:
            return {}
        out = {}
        for params in self._required_params(list(funcs)).values():
            out.update(params)
        return out

    def _wavelength_mm(self) -> Optional[float]:
        """Wavelength (mm) at the config's centre frequency."""
        try:
            c = float(getattr(self._config, "speed_of_sound", None) or 1540.0)
            return c / float(self._config.center_frequency) * 1e3
        except (AttributeError, TypeError, ValueError, ZeroDivisionError):
            return None

    def _with_mm(self, spin: QDoubleSpinBox) -> QWidget:
        """The wavelengths box with its length in mm beside it (at the centre frequency), kept up to date."""
        box = QWidget()
        box.setObjectName("panelContent")             # transparent, as the panel's content
        row = QVBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        row.addWidget(spin)
        mm = _label("", f"color: {MUTED}; font-size: 13px;", wrap=False)
        row.addWidget(mm)
        wl = self._wavelength_mm()

        def update(value):
            mm.setText(f"= {value * wl:.1f} mm" if wl else "")
            mm.setToolTip(f"Wavelength {wl:.3f} mm at the centre frequency, "
                          f"{self._config.center_frequency / 1e6:.2f} MHz" if wl else "")
        spin.valueChanged.connect(update)
        update(spin.value())
        return box

    def _gui_default(self, name: str, default: Any) -> Any:
        """Starting value shown for a setting: the frequency of the reported attenuation starts at the config's
        centre frequency (the methods' own default, 0, means the same)."""
        if name == "att_wanted_freq_mhz" and not default:
            try:   # nearest 0.1 MHz, halves up (3.05 -> 3.1), from the integer Hz to avoid float rounding
                return int(float(self._config.center_frequency) / 1e5 + 0.5) / 10
            except (AttributeError, TypeError, ValueError):
                return default
        if name == "n_fft" and default == 8192:
            return GUI_N_FFT
        return default

    def _phantom_values(self) -> Dict[str, Any]:
        if self._phantom_key is None or self._phantom_key not in self._phantoms:
            return {}
        return self._phantoms[self._phantom_key].to_analysis_kwargs()

    def _build_panel(self) -> None:
        card = self._cards.get(self._focus)
        content = QWidget()
        content.setObjectName("panelContent")
        lay = QVBoxLayout(content)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self._inputs = {}
        if card is None:
            self._set_panel(content)
            return
        lay.addWidget(_label(f"{card.include.text().upper()} SETTINGS",
                             f"color: {MUTED}; font-size: 12px; font-weight: bold; letter-spacing: 1px;"))
        notes = [m[3] for m in card.current_methods() if m[3]]
        if notes:
            lay.addWidget(_label("\n".join(notes), "color: rgb(200, 200, 200); font-size: 12px;"))
        params = self._params_for(card.functions())
        for name, default in params.items():
            default = self._gui_default(name, default)
            self._defaults.setdefault(name, default)
            self._values.setdefault(name, default)
        phantom_fills = {k for k in self._phantom_values() if k in params}
        if self._phantoms and any(k in params for p in self._phantoms.values() for k in p.to_analysis_kwargs()):
            lay.addLayout(self._phantom_row())
        if not params:
            lay.addWidget(_label("No settings for this measurement.", f"color: {MUTED};"))
        form = QFormLayout()
        form.setSpacing(10)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        for name, default in params.items():
            if self._precomputed() and (name == "spectrum_method" or
                                        (name == "n_fft" and not (set(card.functions()) & OWN_SPECTRA))):
                continue                # the Measured from the Data spectra are used: these do nothing
            label, tip = LABELS.get(name, (_pretty(name), ""))
            # not word-wrapped: a wrapped label in a form layout inside a resizable scroll area can make Qt's
            # height-for-width layout recurse until the process crashes
            lab = _label(label, "color: white; font-size: 13px;", wrap=False)
            widget = self._input_for(name, default, self._values[name])
            if tip:
                lab.setToolTip(tip)
                widget.setToolTip(tip)
            if name in phantom_fills:
                widget.setEnabled(False)
                widget.setToolTip(f"From the reference phantom ({self._phantoms[self._phantom_key].display_name})")
            self._inputs[name] = widget
            if name == "att_block_wavelengths" and isinstance(widget, QDoubleSpinBox):
                widget = self._with_mm(widget)
            form.addRow(lab, widget)
        lay.addLayout(form)
        lay.addStretch(1)
        self._set_panel(content)

    def _set_panel(self, content: QWidget) -> None:
        """Show new panel content; the old one is deleted later (it may hold the widget whose signal got us here)."""
        old = self._panel_scroll.takeWidget()
        self._panel_scroll.setWidget(content)
        if old is not None:
            old.deleteLater()

    def _phantom_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(_label("Reference phantom", "color: white; font-size: 13px; font-weight: bold;", wrap=False))
        combo = QComboBox()
        combo.addItem(CUSTOM_PHANTOM, None)
        for name, phantom in self._phantoms.items():
            combo.addItem(phantom.display_name, name)
        idx = combo.findData(self._phantom_key)
        combo.setCurrentIndex(max(idx, 0))
        combo.currentIndexChanged.connect(lambda _i, c=combo: self._on_phantom(c.currentData()))
        row.addWidget(combo, 1)
        return row

    def _on_phantom(self, key: Optional[str]) -> None:
        try:
            self._store_inputs()
        except ValueError as e:
            self.show_error(f"Check the settings: {e}")
            return
        self._phantom_key = key
        for name, value in self._phantom_values().items():
            self._values[name] = value
        # rebuilt after this signal returns: the rebuild deletes the dropdown that is sending it
        QTimer.singleShot(0, self._build_panel)

    def _input_for(self, name: str, default: Any, value: Any) -> QWidget:
        if name in CHOICES:
            w = QComboBox()
            w.addItems(CHOICES[name])
            if str(value) in CHOICES[name]:
                w.setCurrentText(str(value))
            return w
        if isinstance(default, bool):
            w = QCheckBox()
            w.setChecked(bool(value))
            return w
        if isinstance(default, int):
            w = QSpinBox()
            w.setRange(-1_000_000, 1_000_000)
            w.setValue(int(value))
            return w
        if isinstance(default, float) and (default == 0 or 1e-3 <= abs(default) < 1e4):
            w = QDoubleSpinBox()
            w.setRange(-1e6, 1e6)
            # large whole-number defaults (35 wavelengths, 75 %) need 1 decimal; coefficients and exponents (0.4011,
            # 1.1132) need 4
            w.setDecimals(1 if name in ONE_DECIMAL or (float(default).is_integer() and abs(default) >= 10) else 4)
            w.setSingleStep(0.1 if abs(default) < 10 else 1.0)
            try:
                w.setValue(float(value))
            except (TypeError, ValueError):
                w.setValue(float(default))
            return w
        w = QLineEdit()
        w.setText(f"{value:.6e}" if isinstance(value, float) else ("" if value is None else str(value)))
        return w

    @staticmethod
    def _read(widget: QWidget, default: Any) -> Any:
        if isinstance(widget, QComboBox):
            return widget.currentText()
        if isinstance(widget, QCheckBox):
            return widget.isChecked()
        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            return widget.value()
        text = widget.text().strip()
        if isinstance(default, (int, float)) and not isinstance(default, bool):
            try:
                return type(default)(float(text)) if isinstance(default, int) else float(text)
            except ValueError:
                raise ValueError(f"not a number: '{text}'")
        return text

    def _store_inputs(self) -> None:
        """Keep the values shown in the panel (raises ValueError for an unreadable number)."""
        for name, widget in self._inputs.items():
            if widget.isEnabled():
                self._values[name] = self._read(widget, self._defaults.get(name))

    # ------------------------------------------------------------------ run
    def selected_functions(self) -> List[str]:
        out = []
        for card in self._cards.values():
            if card.include.isChecked():
                out += [f for f in card.functions() if f not in out]
        return out

    def _update_run_enabled(self) -> None:
        self._run.setEnabled(bool(self.selected_functions()))
        self._run.setToolTip("" if self._run.isEnabled() else "Tick at least one measurement")
        self._batch_run.setEnabled(self._run.isEnabled())

    def set_batch(self, n_images: int) -> None:
        """Image stack batch analysis: show "Run on all n images" (this image is the example whose config and
        measurements are repeated on every image with an ROI); "Run analysis" still runs this image alone."""
        self._batch_run.setText(f"Run on all {n_images} images")
        self._batch_run.setToolTip("The same config choice and measurements on every image of the stack that has "
                                   "an ROI. Run analysis runs this image alone, to check the results first.")
        self._batch_run.setVisible(n_images > 0)

    def _collect(self):
        """(functions, settings) to run, or None (the error is shown)."""
        self.clear_error()
        try:
            self._store_inputs()
        except ValueError as e:
            self.show_error(f"Check the settings: {e}")
            return None
        funcs = self.selected_functions()
        if not funcs:
            self.show_error("Tick at least one measurement.")
            return None
        params = {}
        phantom = self._phantom_values()
        for name, default in self._params_for(funcs).items():
            params[name] = phantom.get(name, self._values.get(name, self._gui_default(name, default)))
        return funcs, params

    def _on_run(self) -> None:
        got = self._collect()
        if got is not None:
            self.run_requested.emit(*got)

    def _on_batch_run(self) -> None:
        got = self._collect()
        if got is not None:
            self.batch_run_requested.emit(*got)

    # ------------------------------------------------------------------ BaseViewMixin
    def show_loading(self) -> None:
        super().show_loading()
        self._run.setEnabled(False)
        self._running.setText("Running the analysis...")
        self._running.show()

    def set_progress(self, n_done: int, n_total: int) -> None:
        """Cine clip: each frame is analysed with its own ROI (several frames at once)."""
        self._running.setText(f"Running the analysis: {n_done} of {n_total} frames done...")

    def hide_loading(self) -> None:
        super().hide_loading()
        self._running.hide()
        self._update_run_enabled()

    def show_error(self, error_message: str) -> None:
        self._error.setText(error_message)
        self._error.show()

    def clear_error(self) -> None:
        self._error.clear()
        self._error.hide()
