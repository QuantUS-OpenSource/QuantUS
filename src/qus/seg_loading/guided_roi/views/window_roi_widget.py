"""Guided ROI (a segmentation type), on one screen: the probe preset is detected from
the scan, the correlation lengths on the reference phantom give the window size, and the first-pass
power check runs with it automatically, so the user just draws the ROI and accepts.
'Adjust window sizes...' opens the correlation-length settings / plots and first-pass options in a
dialog; any change there reruns the first pass. The accepted ROI is saved as a QuantUS ROI pickle
and loaded with pkl_roi.

Window depth range: the correlation lengths are measured over the full image depth, but the window
is the largest recommendation only over the depths where the first pass finds usable signal. The
first pass needs a window, so: first pass with the window over all depths -> usable depths ->
window over those -> first pass again if the window changed (a few rounds at most)."""

from typing import Optional

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from src.qus.mvc.base_view import BaseViewMixin
from src.qus.seg_loading.guided_roi.probe import detect_probe_preset
from src.qus.seg_loading.guided_roi.windows import (
    WINDOW_MAX_DEPTH_MM, usable_depth_range, window_depth_range, window_over_depths,
)

MAX_WINDOW_ROUNDS = 3   # first pass -> usable depths -> window -> first pass ...
from .correlation_page import CorrelationPage
from .roi_band_page import RoiBandPage


class WindowRoiWidget(QWidget, BaseViewMixin):
    roi_accepted = pyqtSignal(dict)   # {'seg_path', 'seg_loader_kwargs', 'roi', 'intersect', 'correlation'}
    back_requested = pyqtSignal()     # back to the segmentation type choice
    close_requested = pyqtSignal()
    user_action = pyqtSignal(str, object)

    def __init__(self, image_data, parent: Optional[QWidget] = None, auto: bool = False):
        QWidget.__init__(self, parent)
        self.__init_base_view__(parent)
        self._detected_preset = detect_probe_preset(image_data)
        self._rounds = 0
        self._tried = set()               # windows used in this run of rounds: one coming back ends them
        self._applied_settings = None     # correlation settings the rounds started from

        self._roi = RoiBandPage(image_data, auto=auto)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._roi)

        self._dialog = self._build_dialog()
        # starts computing right away (with the detected preset, if any)
        self._correlation = CorrelationPage(image_data, preset=self._detected_preset)
        self._correlation.set_dialog_mode()
        self._correlation.add_measurement_row("Power check depth step:", self._roi.step_box)
        self._dialog_layout.insertWidget(0, self._correlation, 1)

        self._correlation.computed.connect(self._apply_correlation)
        self._correlation.failed.connect(self._roi.show_window_error)
        self._roi.adjust_requested.connect(self._open_adjust)
        self._roi.back_requested.connect(self.back_requested.emit)
        self._roi.accepted.connect(self._on_accepted)
        self._roi.first_pass_done.connect(self._on_first_pass)

    def _build_dialog(self) -> QDialog:
        dialog = QDialog(self)
        dialog.setWindowTitle("Window sizes (correlation lengths) & power check")
        dialog.setModal(True)
        dialog.resize(1350, 800)
        self._dialog_layout = QVBoxLayout(dialog)
        bottom = QHBoxLayout()                         # power check / save: sections in the left panel (below)
        bottom.addStretch(1)
        done = QPushButton("Done")
        done.clicked.connect(dialog.accept)
        bottom.addWidget(done)
        self._dialog_layout.addLayout(bottom)
        return dialog

    def _open_adjust(self) -> None:
        self._dialog.show()
        self._dialog.raise_()

    def _apply_correlation(self, correlation) -> None:
        """New correlation lengths: window over the current usable depths (all depths the first time). The same
        settings again (the page can report a result twice, e.g. a stack's cached one) do not restart the rounds:
        they would end on another window than the stack's precomputed spectra (spectra_cache.precompute_image)."""
        settings = self._correlation.settings()
        if settings == self._applied_settings and self._roi._windows is not None:
            return
        self._applied_settings = settings
        self._rounds = 0
        self._tried = set()
        if self._start_from_stack_cache(settings):
            return
        self._apply_window()

    def _start_from_stack_cache(self, settings) -> bool:
        """Image stack: the window rounds already ran in the background (spectra_cache.precompute_image) with these
        correlation settings: start on their final window, over the depths it was taken over, instead of running the
        rounds again (one power check and one drawing instead of two or three). False: run them as usual."""
        cache = getattr(self._roi._image, "spectra_cache", None)
        if cache is None or getattr(cache, "windows", None) is None or not getattr(cache, "correlation_key", ""):
            return False
        from src.qus.image_loading.image_stack.spectra_cache import correlation_key
        if correlation_key(settings) != cache.correlation_key:
            return False
        self._correlation.set_window_depth_range(cache.window_depths)
        w = self._correlation.recommended_window()
        if (w["ax_window_mm"], w["lat_window_mm"]) != tuple(cache.windows):   # not the same window: compute
            self._correlation.set_window_depth_range(None)
            return False
        self._rounds = MAX_WINDOW_ROUNDS              # no more rounds after the first power check
        self._apply_window()
        return True

    def _on_first_pass(self, intersect) -> None:
        """Window over the depths this first pass found usable; rerun the first pass if it changed."""
        if self._correlation.result is None or self._rounds >= MAX_WINDOW_ROUNDS:
            return
        depths = usable_depth_range(intersect)
        if depths is None:
            return
        # the window can flip between two sizes (each one's usable depths give the other): stop at the first
        # window that comes back, so the screen and the stack precompute end on the same one
        w = window_over_depths(self._correlation.result,
                               window_depth_range(depths, self._correlation.preset_name()))
        if (w["ax_window_mm"], w["lat_window_mm"]) in self._tried:
            return
        self._rounds += 1
        self._correlation.set_window_depth_range(depths)
        self._apply_window()   # set_windows reruns the first pass only if the window changed

    def _apply_window(self) -> None:
        w = self._correlation.recommended_window()
        preset = self._correlation.preset_name()
        if preset is None:
            source = "custom settings"
        elif preset == self._detected_preset:
            source = f"{preset} preset, detected from the probe"
        else:
            source = f"{preset} preset"
        lim = w.get("limited_to_mm")
        cap = WINDOW_MAX_DEPTH_MM.get(preset)
        if lim and self._correlation.window_depths is not None:   # displayed in cm (settings stay in mm)
            depths = f"max over the usable depths {max(lim[0], 0) / 10:.1f}-{lim[1] / 10:.1f} cm"
        elif lim:
            depths = f"max down to {lim[1] / 10:.1f} cm; narrowing to the usable depths after the power check..."
        else:
            depths = "all depths; narrowing to the usable depths after the power check..."
        if cap is not None:
            depths += f", {preset} limit {cap / 10:g} cm"
        self._roi.set_window_summary(
            f"<b>Window</b>: {w['ax_window_mm']:.1f} × {w['lat_window_mm']:.1f} mm (axial × lateral)",
            f"<b>Window</b>: {w['ax_window_mm']:.1f} mm axial × {w['lat_window_mm']:.1f} mm lateral<br>"
            f"From correlation lengths on the reference phantom ({source}; {depths})")
        # saved with the ROI: the Measured from the Data config re-measures inside the ROI with these
        self._roi.correlation_settings = dict(self._correlation.settings(), preset=preset)
        self._tried.add((w["ax_window_mm"], w["lat_window_mm"]))
        self._roi.set_windows(w["ax_window_mm"], w["lat_window_mm"])

    def _on_accepted(self, data: dict) -> None:
        self.roi_accepted.emit(dict(data, seg_loader_kwargs={}, correlation=self._correlation.result,
                                    **self._band_for_config(data.get("roi"))))

    def show_saved_roi(self, path) -> None:
        """Image stack: draw this image's saved ROI again (RoiBandPage.show_saved_roi)."""
        self._roi.show_saved_roi(path)

    def save_roi_for_stack(self):
        """Image stack, going to another image: the drawn ROI is saved as if accepted (RoiBandPage.save_roi_for_stack):
        its path, None (no ROI drawn) or False (a check question answered No: stay)."""
        return self._roi.save_roi_for_stack()

    def _band_for_config(self, roi) -> dict:
        """The ROI's band (shared by sample and reference in every depth row) for the config step, as Manual
        Segmentation / Load ROI send theirs."""
        from engines.qus.quantus.seg_loading.correlation_length.roi import valid_band
        from src.qus.config_loading.roi_band import RoiBand
        b = getattr(roi, "band", None)
        if b is None or not valid_band((b.f_low_roi, b.f_high_roi)):
            return {}
        fs = float(getattr(self._roi._image, "sampling_frequency", 0) or 0)
        return {"roi_band": RoiBand.from_mhz(b.f_low_roi, b.f_high_roi), "sampling_frequency": fs}

    def shutdown(self) -> None:
        """Wait for any running computation before the widget is deleted."""
        self._correlation.shutdown()
        self._roi.shutdown()

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)

    # BaseViewMixin
    def show_error(self, error_message: str) -> None:
        self._roi.show_error(error_message)

    def hide_loading(self) -> None:
        pass

    def show_loading(self) -> None:
        pass
