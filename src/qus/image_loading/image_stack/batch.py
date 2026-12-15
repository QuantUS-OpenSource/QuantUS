"""Batch analysis of an image stack: the same config choice and measurements on every image that has an ROI.

The first image with an ROI goes through the usual config and analysis setup screens; what was chosen there (a
BatchRecipe) is then repeated on every image with an ROI in the stack log:

    load the image with its reference -> open its ROI file (and the RF band-pass saved with it)
    -> the config, made as for the example image:
         probe preset / config file: loaded again for this image; the band saved with this image's ROI replaces the
             analysis band (as the ROI screens do for one image)
         Custom: the same values
         Measured from the Data: computed on this image's ROI with the same settings (its own windows and band)
    -> the analysis (a cine: every frame of its ROI, when the backend can analyse frame by frame)

Outputs: one study CSV in the stack folder (a row per image, per frame for a cine: ROI mean / median of every
per-window value and every whole-ROI value) and the parametric maps of each image in a folder next to it.
The analysis runs in a worker thread (BatchWorker); maps are drawn on the GUI thread (matplotlib).
"""

import csv
import os
import pickle
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

STUDY_CSV_PREFIX = "QuantUS_QUS_results"
MAPS_SUFFIX = "_QUS_maps"
PKL_ROI = "pkl_roi"
MEASURED = "measured"


@dataclass
class BatchRecipe:
    """What the example image was analysed with, to repeat on every image."""
    scan_type: str                      # scan loader (e.g. clarius)
    scan_loader_kwargs: dict
    config_type: str                    # config loader key (custom, clarius_C3_config, ...)
    config_path: str
    config_kwargs: dict                 # loader arguments (Custom: its values; no spectra)
    measured_settings: Optional[dict]   # Measured from the Data: its page settings (then config_type is custom)
    analysis_type: str
    analysis_funcs: List[str]
    analysis_params: dict
    config_label: str = ""              # shown / written in the study CSV

    @property
    def measured(self) -> bool:
        return self.measured_settings is not None

    @property
    def uses_roi_band(self) -> bool:
        """Presets and config files: the band saved with each image's ROI replaces the analysis band, as on the
        ROI screens for one image. Not Custom (its typed values are kept) or Measured from the Data (own band)."""
        return not self.measured and self.config_type != "custom"


@dataclass
class BatchItem:
    index: int                # in the stack
    image_path: str
    reference: Any            # path or list of paths
    roi_file: str
    reference_label: str = ""


@dataclass
class ImageResult:
    item: BatchItem
    analysis: Any                        # the analysis of the ROI's own frame (maps)
    frame_analyses: Optional[dict]       # frame -> analysis for a cine analysed frame by frame, else None
    frame_numbers: list                  # 1-based cine number of each frame position
    info: dict = field(default_factory=dict)   # config / band / notes for the study CSV
    seconds: float = 0.0


def batch_items(stack) -> List[BatchItem]:
    """Every image of the stack logged done with an ROI file that exists."""
    items = []
    for i, e in enumerate(stack.entries):
        if e.status == "done" and e.roi_file and os.path.exists(e.roi_file):
            items.append(BatchItem(i, str(e.path), stack.reference_for(i), e.roi_file, e.reference_label))
    return items


def maps_folder(image_path) -> Path:
    p = Path(image_path)
    return p.parent / f"{p.stem}{MAPS_SUFFIX}"


def read_roi_file(path) -> dict:
    with open(path, "rb") as f:
        info = pickle.load(f)
    return info if isinstance(info, dict) else {}


def _per_frame_backend():
    """(analysis_frames, analysis_step_frames) if the backend analyses cine frames one by one, else None."""
    try:
        from engines.qus.quantus.entrypoints import analysis_frames, analysis_step_frames
        return analysis_frames, analysis_step_frames
    except ImportError:
        return None


def _band_of(roi_info: dict):
    band = roi_info.get("Band MHz")
    try:
        lo, hi = float(band[0]), float(band[1])
    except (TypeError, ValueError, IndexError):
        return None
    return (lo, hi) if np.isfinite(lo) and np.isfinite(hi) and hi > lo else None


def make_config(recipe: BatchRecipe, image, seg, roi_file: str, roi_info: dict, info: dict,
                progress: Callable[[float, str], None], n_workers: Optional[int] = None):
    """The config for one image, made as for the example image (see the module docstring)."""
    from engines.qus.quantus.entrypoints import analysis_config_step
    if recipe.measured:
        from engines.qus.quantus.seg_loading.correlation_length.roi import load_roi_pkl_info
        from src.qus.config_loading.measured_config import (
            MeasuredSettings, compute_measured, measured_config_params, measured_inputs,
        )
        settings = MeasuredSettings.from_dict(recipe.measured_settings)
        inputs = measured_inputs(image, load_roi_pkl_info(roi_file), seg)
        result, _ = compute_measured(image, inputs, settings, n_workers=n_workers, progress=progress)
        params = measured_config_params(result, settings)
        info["band_source"] = "Measured from the Data (this image)"
        return analysis_config_step("custom", "", image.scan_path, image.phantom_path, **params)
    config = analysis_config_step(recipe.config_type, recipe.config_path, image.scan_path, image.phantom_path,
                                  **dict(recipe.config_kwargs))
    if recipe.uses_roi_band:
        band = _band_of(roi_info)
        if band is not None:
            from src.qus.config_loading.roi_band import RoiBand, apply_band_to_config
            apply_band_to_config(config, RoiBand.from_mhz(*band))
            info["band_source"] = "saved with the ROI"
        else:
            info["band_source"] = "config (no band saved with the ROI)"
    else:
        info["band_source"] = "config"
    return config


def analyse_item(recipe: BatchRecipe, item: BatchItem, progress: Callable[[float, str], None],
                 n_workers: Optional[int] = None) -> ImageResult:
    """Load, configure and analyse one image of the stack (worker thread)."""
    from engines.qus.quantus.entrypoints import analysis_step, scan_loading_step, seg_loading_step
    from engines.qus.quantus.image_loading.rf_bandpass import RfBandpass, apply_rf_bandpass
    from src.qus.seg_loading.guided_roi.views.common import frame_numbers
    t0 = time.time()
    notes = []
    progress(0.0, "loading the image")
    image = scan_loading_step(recipe.scan_type, item.image_path, item.reference, **dict(recipe.scan_loader_kwargs))
    mismatches = list(getattr(image, "reference_mismatches", None) or [])
    if mismatches:
        notes.append("reference differs: " + "; ".join(str(m) for m in mismatches))
    roi_info = read_roi_file(item.roi_file)
    bandpass = RfBandpass.from_dict(roi_info.get("RF Bandpass"))
    if bandpass is not None:                    # the RF band-pass chosen with this ROI (Manual / Load ROI)
        apply_rf_bandpass(image, bandpass)
        notes.append(bandpass.describe())
    progress(0.1, "opening the ROI")
    seg = seg_loading_step(PKL_ROI, image, item.roi_file, image.scan_path, image.phantom_path)
    info: Dict[str, Any] = {}
    progress(0.15, "making the config")
    config = make_config(recipe, image, seg, item.roi_file, roi_info, info,
                         progress=lambda f, m: progress(0.15 + 0.45 * f, m), n_workers=n_workers)
    progress(0.6, "running the analysis")
    frame_analyses = None
    per_frame = _per_frame_backend()
    frames = per_frame[0](image, seg) if per_frame else []
    if len(frames) > 1:
        frame_analyses = per_frame[1](recipe.analysis_type, image, config, seg, list(recipe.analysis_funcs),
                                      frames=frames, n_workers=n_workers, **dict(recipe.analysis_params))
        own = getattr(seg, "frame", None)
        analysis = frame_analyses[own] if own in frame_analyses else next(iter(frame_analyses.values()))
    else:
        rf = np.asarray(image.rf_data)
        if rf.ndim == 3 and rf.shape[0] > 1 and per_frame is None:
            notes.append("cine: only the ROI's own frame analysed (frame-by-frame analysis not in this backend)")
        analysis = analysis_step(recipe.analysis_type, image, config, seg, list(recipe.analysis_funcs),
                                 **dict(recipe.analysis_params))
    info.update(config_summary(config))
    info["notes"] = notes
    return ImageResult(item=item, analysis=analysis, frame_analyses=frame_analyses,
                       frame_numbers=frame_numbers(image), info=info, seconds=time.time() - t0)


def config_summary(config) -> dict:
    out = {}
    try:
        lo, hi = (float(v) / 1e6 for v in config.analysis_freq_band)
        out.update(band_low_MHz=round(lo, 3), band_high_MHz=round(hi, 3))
    except Exception:
        pass
    for key, attr, scale in (("center_MHz", "center_frequency", 1e-6), ("ax_win_size", "ax_win_size", 1),
                             ("lat_win_size", "lat_win_size", 1), ("window_thresh", "window_thresh", 1),
                             ("axial_overlap", "axial_overlap", 1), ("lateral_overlap", "lateral_overlap", 1)):
        v = getattr(config, attr, None)
        if isinstance(v, (int, float, np.integer, np.floating)):
            out[key] = round(float(v) * scale, 4)
    for key, attr in (("ax_win_units", "ax_win_size_units"), ("lat_win_units", "lat_win_size_units")):
        v = getattr(config, attr, None)
        if v:
            out[key] = str(v)
    return out


# ---------------------------------------------------------------------------------------------- study CSV
def _scalar(v) -> Optional[float]:
    if isinstance(v, (bool, np.bool_)):
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    if isinstance(v, np.ndarray) and v.size == 1 and np.issubdtype(v.dtype, np.number):
        return float(v.reshape(-1)[0])
    return None


def roi_values(analysis) -> Dict[str, float]:
    """ROI values of one analysis: mean and median over the ROI's windows of every per-window number
    (NaN windows left out), the number of windows, and every whole-ROI number (aggregate results)."""
    out: Dict[str, float] = {}
    windows = list(getattr(analysis, "windows", None) or [])
    out["n_windows"] = len(windows)
    names = []
    for w in windows:
        res = getattr(w, "results", None)
        for k in (vars(res) if res is not None and hasattr(res, "__dict__") else {}):
            if k not in names:
                names.append(k)
    for k in names:
        raw = [_scalar(getattr(w.results, k, None)) for w in windows]
        if all(v is None for v in raw):
            continue                           # not a number (spectra, strings, arrays)
        vals = np.array([np.nan if v is None else v for v in raw], dtype=float)
        with np.errstate(all="ignore"):
            out[f"{k}_mean"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
            out[f"{k}_median"] = float(np.nanmedian(vals)) if np.isfinite(vals).any() else float("nan")
    agg = getattr(analysis, "aggregate_results", None)
    if agg is not None:
        for k, v in vars(agg).items():
            s = _scalar(v)
            if s is not None:
                out[k] = s
    return out


LEAD_FIELDS = ["image", "frame", "status", "roi_file", "roi_method", "reference", "config", "band_source",
               "band_low_MHz", "band_high_MHz", "center_MHz", "ax_win_size", "ax_win_units", "lat_win_size",
               "lat_win_units", "window_thresh", "axial_overlap", "lateral_overlap", "n_windows", "maps_folder",
               "seconds", "note"]


def study_rows(result: ImageResult, stack, recipe: BatchRecipe, maps: str = "") -> List[dict]:
    """Rows of one image: one per analysed frame (stills: one)."""
    item = result.item
    entry = stack.entries[item.index]
    base = {"image": stack._key(item.image_path), "status": "analysed", "roi_file": item.roi_file,
            "roi_method": entry.roi_method, "reference": item.reference_label or entry.reference_label,
            "config": recipe.config_label, "maps_folder": maps, "seconds": round(result.seconds, 1),
            "note": "; ".join(result.info.get("notes") or [])}
    base.update({k: v for k, v in result.info.items() if k != "notes"})
    nums = result.frame_numbers
    if result.frame_analyses:
        rows = []
        for f, a in sorted(result.frame_analyses.items()):
            rows.append({**base, "frame": nums[f] if 0 <= f < len(nums) else f + 1, **roi_values(a)})
        return rows
    frame = getattr(getattr(result.analysis, "seg_data", None), "frame", None)
    shown = nums[frame] if isinstance(frame, (int, np.integer)) and 0 <= frame < len(nums) else ""
    return [{**base, "frame": shown, **roi_values(result.analysis)}]


def failed_row(stack, item: BatchItem, message: str, recipe: BatchRecipe) -> dict:
    entry = stack.entries[item.index]
    return {"image": stack._key(item.image_path), "status": "failed", "roi_file": item.roi_file,
            "roi_method": entry.roi_method, "reference": item.reference_label or entry.reference_label,
            "config": recipe.config_label, "note": message}


def write_study_csv(path, rows: List[dict]) -> None:
    fields = list(LEAD_FIELDS)
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    os.replace(tmp, path)


def study_csv_path(stack) -> Path:
    return stack.folder / f"{STUDY_CSV_PREFIX}_{time.strftime('%Y%m%d-%H%M%S')}.csv"


# ---------------------------------------------------------------------------------------------- maps
def save_maps(analysis, folder: Path, analysis_type_vis: str = "paramap") -> int:
    """Parametric maps of one analysis as PNGs in folder (its earlier PNGs removed first; GUI thread: matplotlib).
    Returns the number of images written."""
    from engines.qus.quantus.entrypoints import visualization_step
    folder.mkdir(parents=True, exist_ok=True)
    for p in folder.glob("*.png"):
        try:
            p.unlink()
        except OSError:
            pass
    import matplotlib.pyplot as plt
    try:
        visualization_step(analysis_type_vis, analysis, ["paramaps"], paramap_folder_path=str(folder),
                           hide_all_visualizations=False)
    finally:
        plt.close("all")
    return len(list(folder.glob("*.png")))


def failure_text(e: Exception) -> str:
    """Why an image could not be analysed, in words (the raw error kept after it)."""
    text = str(e)
    if "No windows generated" in text:
        return "no analysis window fits inside the ROI with this config (the ROI is smaller than one window)"
    if "No full" in text and "window fits inside" in text:
        return f"the ROI is too small for the correlation-length window ({text})"
    return f"{type(e).__name__}: {text}"


# ---------------------------------------------------------------------------------------------- worker
class BatchWorker(QThread):
    """Analyses the items one after another. item_done(position, ImageResult) / item_failed(position, message)
    after each; progress(position, fraction of this image, text). cancel() stops after the image in progress."""
    item_started = pyqtSignal(int)
    item_done = pyqtSignal(int, object)
    item_failed = pyqtSignal(int, str)
    progress = pyqtSignal(int, float, str)

    def __init__(self, recipe: BatchRecipe, items: List[BatchItem], n_workers: Optional[int] = None):
        super().__init__()
        self.recipe = recipe
        self.items = list(items)
        self.n_workers = n_workers
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def run(self) -> None:
        for k, item in enumerate(self.items):
            if self._cancel.is_set():
                return
            self.item_started.emit(k)
            try:
                result = analyse_item(self.recipe, item, lambda f, m, k=k: self.progress.emit(k, float(f), str(m)),
                                      n_workers=self.n_workers)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.item_failed.emit(k, failure_text(e))
                continue
            self.item_done.emit(k, result)
