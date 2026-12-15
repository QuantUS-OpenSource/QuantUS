"""Measured from the Data without the screen: the ROI, frames and band of an image's ROI, the spectra over it and
the Custom config they give.

The Measured from the Data page (views/spectral_estimation_page.py) and the image stack batch analysis
(src/qus/image_loading/image_stack/batch.py) both use these, so a batch run computes exactly what the page does
for one image with the same settings.

Settings (a plain dict, as MeasuredSettings.as_dict gives it):
    window_length_mm, window_width_mm, threshold   correlation-length measurement window and threshold
    ax_window_factor, lat_window_factor            window size = factor x correlation length
    kappa, avoid_freq                              band settings (avoid_freq: MHz values kept out of the band)
    overlap_ax, overlap_lat                        minimum window overlaps, 0-1
    method                                         power spectrum method (multitaper, hann, welch, rectangular)
    window_thresh                                  analysis window threshold, 0-1 (share of a window inside the ROI)
    trim                                           True / False, or "auto": trim sample and reference to the
                                                   shared depth when their RF sizes differ and that is possible
"""

from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import numpy as np

from engines.qus.quantus.seg_loading.correlation_length import positions_from_image
from engines.qus.quantus.seg_loading.correlation_length.roi import (
    sector_roi_from_box, sector_roi_from_rows_lines, shape_roi, valid_band,
)
from engines.qus.quantus.seg_loading.power_spectrum_mtm import (
    compare_acquisitions, power_spectral_estimation_from_image, union_roi,
)
from engines.qus.quantus.analysis.paramap.precomputed import PrecomputedSpectra


@dataclass
class MeasuredSettings:
    window_length_mm: float = 10.0
    window_width_mm: float = 10.0
    threshold: float = 0.2
    ax_window_factor: float = 10.0
    lat_window_factor: float = 5.0
    kappa: float = 0.2
    avoid_freq: tuple = ()
    overlap_ax: float = 0.90
    overlap_lat: float = 0.85
    method: str = "multitaper"
    window_thresh: float = 1.0
    trim: object = "auto"
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MeasuredSettings":
        known = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        if "avoid_freq" in known:
            known["avoid_freq"] = tuple(float(v) for v in known["avoid_freq"] or ())
        return cls(**known)

    def correlation_kwargs(self) -> dict:
        return dict(window_length_mm=self.window_length_mm, window_width_mm=self.window_width_mm,
                    threshold=self.threshold, ax_window_factor=self.ax_window_factor,
                    lat_window_factor=self.lat_window_factor)


# ---------------------------------------------------------------------------------------------- ROI and frames
def roi_info_positions(image_data, roi_info):
    """ROI file frames (saved as original cine numbers) -> positions among the frames the image holds. A file
    whose shown frame was excluded keeps its frame list (the frames still held)."""
    if not roi_info:
        return roi_info
    from engines.qus.quantus.image_loading.frame_selection import roi_frames_to_positions
    try:
        return roi_frames_to_positions(image_data, roi_info)
    except ValueError:
        return roi_frames_to_positions(image_data, {k: v for k, v in roi_info.items() if k != "Frame"})


def seg_mask_roi(seg_data, axial, lateral):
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


def sample_frames(image_data, roi_info, seg_data) -> list:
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


def frames_first_pass_band(roi_info: dict, frames: list):
    """First-pass band for choosing NW: the band shared by the chosen frames' first-pass checks
    (Guided ROI "Frame Checks": highest low edge, lowest high edge), else the saved "Band MHz"."""
    checks = roi_info.get("Frame Checks") or {}
    los = [checks[f]["lo"] for f in frames if f in checks and checks[f].get("lo") is not None]
    his = [checks[f]["hi"] for f in frames if f in checks and checks[f].get("hi") is not None]
    if len(frames) > 1 and los and his and valid_band((max(los), min(his))):
        return max(los), min(his)
    return roi_info.get("Band MHz")


def frames_with_own_roi(roi_info) -> set:
    """Frames the ROI file gives their own ROI: a box ("Frame ROIs") or a drawn shape ("Frame ROI Shapes")."""
    info = roi_info or {}
    return set((info.get("Frame ROIs") or {}).keys()) | set((info.get("Frame ROI Shapes") or {}).keys())


def frame_roi(axial, lateral, roi_info: dict, f: int):
    """Frame f's own ROI from the file: a drawn shape (its windows: those entirely inside it) or a box."""
    shapes = roi_info.get("Frame ROI Shapes") or {}
    if f in shapes:
        return shape_roi(axial, lateral, *shapes[f]["outline_mm"])
    return sector_roi_from_box(axial, lateral, *roi_info["Frame ROIs"][f]["box_mm"])


@dataclass
class MeasuredInputs:
    """What Measured from the Data works on, for one image and its ROI."""
    info: Optional[dict]            # the ROI file's details (frames as positions in the image), or None
    frames: list                    # frames whose spectra are computed (0-based positions)
    axial: np.ndarray               # RF grid positions, mm
    lateral: np.ndarray
    roi: object                     # SectorROI / ShapeROI (the union of the frame ROIs if they differ), or None
    band: Optional[tuple]           # (low, high) MHz first-pass band saved with the ROI, or None (computed)
    frame_rois: Optional[dict]      # frame -> its own ROI (Automatic ROI / ROI per frame), or None


def measured_inputs(image_data, roi_info: Optional[dict], seg_data=None) -> MeasuredInputs:
    """The ROI, frames and saved band of an image's ROI. roi_info: load_roi_pkl_info of the ROI file (None: any
    other 2D segmentation, whose own shape, else its bounding A-lines / depths, is the ROI)."""
    from src.qus.seg_loading.guided_roi.windows import seg_bounding_roi
    from src.qus.seg_loading.guided_roi.views.common import first_frame
    info = roi_info_positions(image_data, roi_info)                 # saved cine numbers -> frames held
    frames = sample_frames(image_data, info, seg_data)
    rf_all = np.asarray(image_data.rf_data)
    rf = rf_all[frames[0]] if rf_all.ndim == 3 else first_frame(rf_all)
    axial, lateral = positions_from_image(image_data, *rf.shape)
    roi, band = None, None
    if info is not None:
        if info.get("ROI Outline mm") is not None:        # drawn by points / freehand: the shape itself
            roi = shape_roi(axial, lateral, *info["ROI Outline mm"])
        else:
            roi = sector_roi_from_rows_lines(axial, lateral, info["RF Rows"], info["RF Lines"])
        saved = frames_first_pass_band(info, frames)
        if valid_band(saved):   # a reversed / missing band (no shared band) is recomputed in the ROI
            band = tuple(float(v) for v in saved)
    else:
        roi = seg_mask_roi(seg_data, axial, lateral)       # the segmentation's own shape
        box = seg_bounding_roi(seg_data, rf.shape) if roi is None else None   # r0, r1, c0, c1 (half-open)
        if box is not None:
            r0, r1, c0, c1 = box
            roi = sector_roi_from_rows_lines(axial, lateral, (r0, r1 - 1), (c0, c1 - 1))
    # Automatic ROI: each chosen frame has its own ROI; the grid / reference cover all of them
    rois = None
    own = frames_with_own_roi(info)
    if info is not None and own and any(f in own for f in frames):
        rois = {f: frame_roi(axial, lateral, info, f) for f in frames if f in own}
        roi = union_roi(axial, lateral, list(rois.values()))
    return MeasuredInputs(info=info, frames=frames, axial=axial, lateral=lateral, roi=roi, band=band,
                          frame_rois=rois)


# ---------------------------------------------------------------------------------------------- compute
def resolve_trim(image_data, trim) -> bool:
    """trim True / False as given; "auto": trim when sample and reference RF sizes differ (ValueError if they
    cannot be trimmed to match)."""
    if trim != "auto":
        return bool(trim)
    acq = compare_acquisitions(image_data)
    if acq.same_size:
        return False
    if not acq.can_trim:
        raise ValueError(f"the sample and reference RF sizes differ and cannot be trimmed to match: "
                         f"{acq.trim_reason}")
    return True


def compute_measured(image_data, inputs: MeasuredInputs, settings: MeasuredSettings,
                     frames: Optional[list] = None, n_workers: Optional[int] = None,
                     progress: Optional[Callable[[float, str], None]] = None, trim: Optional[bool] = None):
    """Spectra over the ROI's window grid (power_spectral_estimation_from_image), as the page's Compute.
    Returns (result, band): band is the first-pass band used for NW (the saved one, else computed in the ROI).
    trim: overrides settings.trim when given."""
    from src.qus.seg_loading.guided_roi.windows import first_pass_band_for_roi
    if inputs.roi is None:
        raise ValueError("Measured from the Data needs a 2D ROI on the RF data (the segmentation has no usable mask).")
    report = progress or (lambda f, m: None)
    ckw = settings.correlation_kwargs()
    kw = dict(kappa=settings.kappa, avoid_freq=tuple(settings.avoid_freq), min_overlap_ax=settings.overlap_ax,
              min_overlap_lat=settings.overlap_lat,
              trim_to_common=resolve_trim(image_data, settings.trim if trim is None else trim),
              sample_frames=list(frames if frames is not None else inputs.frames),
              frame_rois=inputs.frame_rois, method=settings.method,
              full_windows=True)   # windows entirely inside each frame's ROI
    if n_workers is not None:
        kw["n_workers"] = n_workers
    band = inputs.band
    if band is None:   # not saved with the ROI: first-pass band in this ROI first
        band = first_pass_band_for_roi(image_data, inputs.roi, ckw, report=lambda f, m: report(0.1 * f, m))
        result = power_spectral_estimation_from_image(image_data, inputs.roi, roi_band_mhz=band, correlation_kwargs=ckw,
                                                      progress=lambda f, m: report(0.1 + 0.9 * f, m), **kw)
    else:
        result = power_spectral_estimation_from_image(image_data, inputs.roi, roi_band_mhz=band, correlation_kwargs=ckw,
                                                      progress=report, **kw)
    return result, band


def lat_window_lines(result) -> int:
    """Lateral window in A-lines: lateral window mm / mean A-line spacing over the ROI's window rows
    (curvilinear arrays: the spacing grows with depth, so this is the count at the ROI's middle)."""
    spacing = float(np.mean(result.grid.delta_lats))
    return max(1, int(round(float(result.lat_window_mm) / spacing)))


def measured_config_params(result, settings: MeasuredSettings, band_mhz: Optional[tuple] = None,
                           frames_used: Optional[list] = None) -> dict:
    """Custom config parameters (custom config loader format) from a result. band_mhz: the analysis band
    (default: the strict band shared by every window, result.bandwidth.shared_strict); frames_used: the result
    frames the analysis uses (default: all). Raises ValueError when there is no shared band."""
    lo, hi = band_mhz if band_mhz is not None else result.bandwidth.shared_strict
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        raise ValueError("no band shared by sample and reference in every window of the ROI")
    fs_hz = int(round(result.parameters.fs_mhz * 1e6))
    return {
        "transducer_freq_band": [0, fs_hz // 2],
        "analysis_freq_band": [int(round(lo * 1e6)), int(round(hi * 1e6))],
        "center_frequency": int(round((lo + hi) / 2 * 1e6)),
        "sampling_frequency": fs_hz,
        "ax_win_size": float(result.ax_window_mm),
        # Lateral size in A-lines, not mm: the analysis would convert mm with image_data.lateral_res,
        # which for a curvilinear probe is the line spacing at the middle of the image depth, not in
        # the ROI. The mean spacing over the ROI's window rows (what the spectra used) gives the
        # count at the ROI; for a linear array it equals the pitch, so nothing changes there.
        "lat_win_size": float(lat_window_lines(result)),
        "ax_win_size_units": "mm",
        "lat_win_size_units": "A-Lines",
        "window_thresh": float(settings.window_thresh),
        "axial_overlap": float(settings.overlap_ax),
        "lateral_overlap": float(settings.overlap_lat),
        "speed_of_sound": 1540.0,
        # the spectra computed here: the analysis uses their windows and spectra (computed once)
        "precomputed_spectra": PrecomputedSpectra(
            estimate=result, frames=list(frames_used) if frames_used else list(result.frames),
            method=getattr(result, "method", "multitaper")),
    }
