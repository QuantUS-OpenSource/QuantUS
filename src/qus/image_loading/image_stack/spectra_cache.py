"""Power spectra of every image of a stack, computed before any ROI is drawn (one progress bar for the stack), so
the Guided / Automatic ROI screen opens at once on each image.

For each image (with its reference) this runs what the Guided ROI screen runs when it opens, with the screen's
default settings: correlation lengths on the reference (probe preset detected from the scan) -> window size, taken
over the depths the power check finds usable (a few rounds, as WindowRoiWidget) -> the reference's power check and
every frame's (scan first pass) -> every frame's possible-vessel mask.

The results are pickled per image in a local cache folder (not the stack folder: it may be synced, and a cine's
spectra take ~1 MB per frame), keyed by the image, its reference captures (paths, sizes, times) and the loader
options, so a resumed stack does not compute them again. When an image is loaded, attach_spectra_cache() puts its
cache on the image data (image_data.spectra_cache); the correlation page and the ROI screen use an entry when its
settings are the ones they need (other settings: computed as before, and added to the cache in memory)."""

import hashlib
import json
import logging
import os
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

CACHE_VERSION = 3              # 2: window_depths (the screen starts on the final window, no rounds); 3: Clarius RF with TGC removed
CM = 0.1


def cache_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(Path.home(), ".cache")
    return Path(base) / "QuantUS" / "stack_spectra"


@dataclass
class SpectraCache:
    """Precomputed Guided ROI inputs of one image. Frames are ORIGINAL cine indices (0-based), so the cache
    still applies after frames were excluded (image.frame_indices)."""
    correlation: Dict[str, object] = field(default_factory=dict)           # settings key -> CorrelationLengths
    ref_fp: Dict[tuple, object] = field(default_factory=dict)              # (windows, step) -> reference FirstPass
    frame_fp: Dict[tuple, Dict[int, object]] = field(default_factory=dict)  # (windows, step) -> {frame: FirstPass}
    vessel: Dict[float, Dict[int, np.ndarray]] = field(default_factory=dict)  # threshold dB -> {frame: mask}
    windows: Optional[tuple] = None                                        # the default window (ax, lat) mm
    window_depths: Optional[tuple] = None    # usable depths (mm) that window was taken over (None: all depths)
    correlation_key: str = ""                # correlation settings of that window (correlation_key)
    seconds: float = 0.0

    def frames_for(self, ref_key) -> Dict[int, object]:
        return self.frame_fp.get(ref_key, {})


def correlation_key(settings: dict) -> str:
    """The correlation page's settings() as a key (floats rounded: spin box values)."""
    def norm(v):
        if isinstance(v, (tuple, list)):
            return [norm(x) for x in v]
        if isinstance(v, float):
            return round(v, 4)
        return v
    return json.dumps({k: norm(v) for k, v in sorted(settings.items())})


def _file_id(p) -> list:
    try:
        st = os.stat(p)
        return [os.path.normcase(os.path.abspath(str(p))), st.st_size, int(st.st_mtime)]
    except OSError:
        return [os.path.normcase(os.path.abspath(str(p))), None, None]


def cache_file(image_path, phantom_path, scan_loader_kwargs: Optional[dict] = None) -> Path:
    refs = phantom_path if isinstance(phantom_path, (list, tuple)) else [phantom_path]
    key = json.dumps([CACHE_VERSION, _file_id(image_path), [_file_id(r) for r in refs if r],
                      sorted((str(k), repr(v)) for k, v in (scan_loader_kwargs or {}).items())])
    name = f"{Path(str(image_path)).stem[:40]}_{hashlib.sha1(key.encode()).hexdigest()[:16]}.pkl"
    return cache_dir() / name


def load_cache(image_path, phantom_path, scan_loader_kwargs=None) -> Optional[SpectraCache]:
    f = cache_file(image_path, phantom_path, scan_loader_kwargs)
    if not f.is_file():
        return None
    try:
        with open(f, "rb") as fh:
            c = pickle.load(fh)
        return c if isinstance(c, SpectraCache) else None
    except Exception as e:
        logging.warning(f"Stack spectra cache {f.name} unreadable ({e}); computing again")
        return None


def save_cache(cache: SpectraCache, image_path, phantom_path, scan_loader_kwargs=None) -> Path:
    f = cache_file(image_path, phantom_path, scan_loader_kwargs)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, f)
    return f


def attach_spectra_cache(image_data, image_path, phantom_path, scan_loader_kwargs=None) -> None:
    """image_data.spectra_cache = the image's precomputed spectra (None if there are none)."""
    try:
        image_data.spectra_cache = load_cache(image_path, phantom_path, scan_loader_kwargs)
    except Exception:
        pass


# ---------------------------------------------------------------------- the screen's defaults
def default_correlation_settings(image_data, preset: Optional[str]) -> dict:
    """CorrelationPage.settings() as the page starts (custom defaults, then the detected probe preset), spin box
    rounding included."""
    from engines.qus.quantus.seg_loading.correlation_length import PROBE_PRESETS, positions_from_image
    from src.qus.seg_loading.guided_roi.views.common import first_frame
    ref = first_frame(image_data.get_phantom_frames() if hasattr(image_data, "get_phantom_frames")
                      else image_data.phantom_rf_data)
    axial, _ = positions_from_image(image_data, *ref.shape)
    depth = float(np.nanmax(axial))
    bottom = round(depth * CM, 2)                   # spin box: range rounded to 2 decimals, value = maximum
    length = round(min(10.0, max(1.0, depth / 6)), 1)
    s = dict(window_length_mm=round(length, 2), window_width_mm=round(length, 2),
             depth_range_mm=(0.0 / CM, bottom / CM), threshold=0.2, lateral_fraction=50 / 100,
             ax_window_factor=10.0, lat_window_factor=5.0)
    if preset in PROBE_PRESETS:
        p = PROBE_PRESETS[preset]
        frac = p.get("lateral_fraction")
        s.update(window_length_mm=round(p["window_length_mm"], 2), window_width_mm=round(p["window_width_mm"], 2),
                 threshold=round(p.get("threshold", 0.5), 2),
                 lateral_fraction=None if frac is None else round(100 * frac) / 100)
    return s


def _first_pass_kw(image_data, windows, step) -> dict:
    fs = getattr(image_data, "sampling_frequency", None)
    return dict(window_length_mm=windows[0], block_width_mm=windows[1], ax_step_mm=step,
                sampling_frequency_mhz=float(fs) / 1e6 if fs else None)


def precompute_image(image_data, progress: Callable[[float, str], None] = lambda f, m: None,
                     cancelled: Callable[[], bool] = lambda: False,
                     vessel_db: Optional[float] = None) -> Optional[SpectraCache]:
    """The Guided ROI screen's start-up computations for one loaded image, with its default settings.
    progress(fraction of this image, text). None if cancelled."""
    from engines.qus.quantus.seg_loading.correlation_length import (
        correlation_lengths_from_image, positions_from_image,
    )
    from engines.qus.quantus.seg_loading.correlation_length.first_pass import (
        calc_first_pass_from_image, intersect_first_pass,
    )
    from src.qus.seg_loading.guided_roi.probe import detect_probe_preset
    from src.qus.seg_loading.guided_roi.views.common import first_frame
    from src.qus.seg_loading.guided_roi.views.window_roi_widget import MAX_WINDOW_ROUNDS
    from src.qus.seg_loading.guided_roi.views.roi_band_page import VESSEL_DB_DEFAULT, reference_speckle_mm
    from src.qus.seg_loading.guided_roi.windows import usable_depth_range, window_depth_range, window_over_depths

    t0 = time.time()
    vessel_db = VESSEL_DB_DEFAULT if vessel_db is None else vessel_db
    cache = SpectraCache()
    preset = detect_probe_preset(image_data)

    progress(0.0, "correlation lengths")
    settings = default_correlation_settings(image_data, preset)
    corr = correlation_lengths_from_image(image_data, source="phantom", **settings)
    cache.correlation[correlation_key(settings)] = corr
    if cancelled():
        return None

    # window rounds (WindowRoiWidget): window over all depths -> power check on the first frame -> usable depths
    # -> window over them -> power check again if the window changed
    rf_all = np.asarray(image_data.rf_data)
    n_frames = rf_all.shape[0] if rf_all.ndim == 3 else 1
    frame_idx = getattr(image_data, "frame_indices", None)
    originals = [int(i) for i in frame_idx] if frame_idx is not None else list(range(n_frames))
    depths, windows, intersect, rounds, tried, win_depths = None, None, None, 0, set(), None
    while True:
        w = window_over_depths(corr, window_depth_range(depths, preset))
        new = (w["ax_window_mm"], w["lat_window_mm"])
        if not (np.isfinite(new[0]) and np.isfinite(new[1])):
            raise ValueError("no recommended window: the correlation never dropped below the threshold")
        if new in tried and intersect is not None:   # unchanged, or flipping back to an earlier one: as the screen
            if new == windows and depths is not None:
                win_depths = depths                  # the same window over the usable depths: those depths
            break
        tried.add(new)
        windows, win_depths = new, depths
        step = round(0.25 * windows[0], 2)
        ref_key = (windows, round(step, 4))
        kw = _first_pass_kw(image_data, windows, step)
        progress(0.1, "reference power check")
        ref = cache.ref_fp.get(ref_key) or calc_first_pass_from_image(image_data, "phantom", **kw)
        cache.ref_fp[ref_key] = ref
        smp = calc_first_pass_from_image(image_data, "scan", frames=[0], block_lines=ref.block_lines, **kw)
        cache.frame_fp.setdefault(ref_key, {})[originals[0]] = smp
        intersect = intersect_first_pass(smp, ref)
        if cancelled():
            return None
        if rounds >= MAX_WINDOW_ROUNDS:
            break
        d = usable_depth_range(intersect)
        if d is None:
            break
        rounds += 1
        depths = d
    cache.windows = windows
    cache.window_depths = None if win_depths is None else tuple(float(v) for v in win_depths)
    cache.correlation_key = correlation_key(settings)
    step = round(0.25 * windows[0], 2)
    ref_key = (windows, round(step, 4))
    ref = cache.ref_fp[ref_key]
    # the earlier rounds' entries are kept: the screen runs the same rounds when it opens (~2 MB)

    # every frame's power check and vessel mask (worker processes, as the screen)
    kw = _first_pass_kw(image_data, windows, step)
    rf0 = first_frame(image_data.rf_data)
    axial, lateral = positions_from_image(image_data, *rf0.shape)
    speckle = reference_speckle_mm(image_data)
    frames_fp = cache.frame_fp[ref_key]
    vmasks = cache.vessel.setdefault(float(vessel_db), {})
    todo = [(p, originals[p] not in frames_fp, True) for p in range(n_frames)]
    done = [0]

    def on_result(p, fp, vm, _bm=None):
        if fp is not None:
            frames_fp[originals[p]] = fp
        if vm is not None:
            vmasks[originals[p]] = vm
        done[0] += 1
        progress(0.2 + 0.8 * done[0] / max(1, len(todo)), f"frame {done[0]} of {len(todo)}")

    from src.qus.seg_loading.guided_roi.frame_precompute import precompute_frames
    rf_frames = rf_all if rf_all.ndim == 3 else rf_all[None]
    gains = getattr(image_data, "rf_tgc_db", None)            # TGC removed by the loader (vessel masks put it back)
    try:
        if not precompute_frames(rf_frames, todo, axial, lateral, kw, ref.block_lines, vessel_db, on_result,
                                 cancelled, speckle_mm=speckle, gains_db=gains):
            return None
    except Exception as e:                                # processes unavailable: here, one frame at a time
        logging.warning(f"Stack spectra in worker processes failed ({type(e).__name__}: {e}); one at a time")
        from src.qus.seg_loading.guided_roi.frame_precompute import _init, compute_frame
        _init(axial, lateral, kw, ref.block_lines, vessel_db, speckle)
        for p, need_fp, need_v in todo:
            if cancelled():
                return None
            if originals[p] in frames_fp and originals[p] in vmasks:
                continue
            on_result(*compute_frame(p, rf_frames[p], originals[p] not in frames_fp, originals[p] not in vmasks,
                                     False, None if gains is None else np.asarray(gains)[p]))
    cache.seconds = time.time() - t0
    return cache


def precompute_stack(stack, scan_type: str, entries: Sequence[int], progress: Callable[[float, str], None],
                     cancelled: Callable[[], bool]) -> dict:
    """Load each image (with its reference) and precompute its spectra into the cache folder. Images already
    cached are passed. progress(fraction of the whole stack, text). Returns {"done", "cached", "failed": {name:
    error}, "cancelled"}."""
    from engines.qus.quantus.entrypoints import scan_loading_step
    out = {"done": 0, "cached": 0, "failed": {}, "cancelled": False}
    n = len(entries)
    for k, i in enumerate(entries):
        if cancelled():
            out["cancelled"] = True
            break
        e = stack.entries[i]
        name = stack._key(e.path)
        ref = stack.reference_for(i)
        kwargs = stack.scan_loader_kwargs
        head = f"Image {k + 1} of {n}: {name}"
        if cache_file(e.path, ref, kwargs).is_file():
            out["cached"] += 1
            progress((k + 1) / n, f"{head}\nalready computed")
            continue
        try:
            progress(k / n, f"{head}\nloading the image and its reference...")
            image = scan_loading_step(scan_type, str(e.path), ref, **kwargs)
            cache = precompute_image(image, lambda f, m: progress((k + f) / n, f"{head}\n{m}"), cancelled)
            if cache is None:
                out["cancelled"] = True
                break
            save_cache(cache, e.path, ref, kwargs)
            out["done"] += 1
        except Exception as ex:
            logging.exception(f"Stack spectra for {name} failed")
            out["failed"][name] = f"{type(ex).__name__}: {ex}"
    return out
