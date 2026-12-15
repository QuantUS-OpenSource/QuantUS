"""ROIs drawn in pyqus / its MATLAB code (draw_roi.m): a ``roi`` struct in a .mat, or a "pyqus-roi" .json, with
vertices_mm, mask, x_axis, y_axis, image_size, frame (1-based), space ("curvilinear" or "rectilinear").

Their mm are not QuantUS's. pyqus draws on the old QuantUS Clarius geometry:
  * curvilinear: apex-referenced Cartesian [x, y] mm on a fan of width (probe radius x 2) degrees whose samples run
    from imaging depth / 4 to imaging depth from the apex (90 degrees, 37.5-150 mm for a C3 at 150 mm), however
    the probe really is;
  * rectilinear: [lateral, axial] mm on the RF grid: axial = (delay samples + sample) x c / (2 fs), lateral = the
    line's angle on that same (radius x 2)-degree fan x the mid depth (curved), or the element position (linear).
So the outline is taken back to what it covers -- RF line and sample -- with pyqus's own mapping (case.py
curv_to_index / rect_to_index: a line / sample sits at the centre of the fan cell its scan conversion fills with it),
and from there to QuantUS's real geometry (the RF data analysed under the outline is the same).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

LUT_CENTER_OFFSET = 0.5      # pyqus case.py: line / sample j sits at the centre of the fan cell (j, j + 1]
SPEED_OF_SOUND = 1540.0


def is_pyqus_roi(path) -> bool:
    """A pyqus ROI file (.mat with a roi struct holding vertices_mm, or a pyqus-roi .json)."""
    try:
        read_pyqus_roi(path)
        return True
    except Exception:
        return False


def read_pyqus_roi(path) -> dict:
    """The roi struct: vertices_mm (n, 2), space, frame (0-based here), image_size, x_axis, y_axis, title."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("format") != "pyqus-roi":
            raise ValueError("not a pyqus ROI file")
        get = d.get
        axes = {}
        for k in ("x_axis", "y_axis"):
            v = d.get(k)
            if isinstance(v, dict) and "linspace" in v:
                a, b, n = v["linspace"]
                v = np.linspace(float(a), float(b), int(n))
            axes[k] = None if v is None else np.asarray(v, float)
        roi = dict(vertices_mm=np.asarray(get("vertices_mm"), float), space=get("space"), frame=get("frame"),
                   image_size=get("image_size"), title=get("title"), **axes)
    elif path.suffix.lower() == ".mat":
        roi = _read_mat_struct(path)
    else:
        raise ValueError("not a .mat or .json file")
    v = np.asarray(roi.get("vertices_mm"), float)
    if v.size < 6:
        raise ValueError("no ROI outline (vertices_mm)")
    roi["vertices_mm"] = v.reshape(-1, 2)
    space = str(roi.get("space") or "rectilinear").strip().lower()       # older ROIs have no space: rectilinear
    if space not in ("curvilinear", "rectilinear"):
        raise ValueError(f"unknown ROI space {space!r}")
    roi["space"] = space
    frame = roi.get("frame")
    try:
        roi["frame"] = max(0, int(np.ravel(frame)[0]) - 1) if frame is not None and np.size(frame) else 0
    except (TypeError, ValueError):
        roi["frame"] = 0
    return roi


def _read_mat_struct(path: Path) -> dict:
    import scipy.io as sio
    try:
        m = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    except NotImplementedError:                       # MATLAB v7.3 (HDF5)
        import h5py
        with h5py.File(str(path), "r") as f:
            if "roi" not in f:
                raise ValueError("no roi struct")
            g = f["roi"]
            out = {}
            for k in g.keys():
                a = np.array(g[k])
                if k in ("space", "title", "created") and a.dtype.kind in "iu":
                    out[k] = "".join(chr(int(c)) for c in a.ravel())
                else:
                    out[k] = a.T if a.ndim == 2 else a        # HDF5 stores MATLAB arrays transposed
            return out
    if "roi" not in m:
        raise ValueError("no roi struct")
    s = m["roi"]
    names = getattr(s, "_fieldnames", None)
    if not names or "vertices_mm" not in names:
        raise ValueError("the roi struct has no vertices_mm")
    return {k: getattr(s, k) for k in names}


def pyqus_rf_index(roi: dict, acq: dict) -> np.ndarray:
    """The outline as fractional (line, sample) of the recorded RF (0-based; samples without the delay ones),
    through pyqus's geometry for this acquisition. acq: the Clarius loader's clarius_acquisition (rf.yml)."""
    v = roi["vertices_mm"]
    n_lines, n_samples = int(acq["lines"]), int(acq["samples_per_line"])
    radius, depth = float(acq.get("radius_mm") or 0), float(acq.get("imaging_depth_mm") or 0)
    dz = float(acq["sample_spacing_mm"])
    if roi["space"] == "curvilinear":
        if radius <= 0 or depth <= 0:
            raise ValueError("a curvilinear pyqus ROI needs a curved probe with an imaging depth in rf.yml")
        width = np.deg2rad(radius * 2)                # pyqus: sector width [deg] = radius x 2
        start, stop = depth / 4, depth                # mm from the apex
        start_angle = np.mod(np.deg2rad(270) - width / 2, np.pi)
        theta = np.arctan2(v[:, 1], -v[:, 0])
        r = np.hypot(v[:, 0], v[:, 1])
        line = (theta - start_angle) / (width / (n_lines - 1)) - LUT_CENTER_OFFSET
        sample = (r - start) / ((stop - start) / (n_samples - 1)) - LUT_CENTER_OFFSET
        _check_display_grid(roi, radius, depth, n_lines, n_samples)
    else:
        axial0 = float(acq.get("delay_samples") or 0) * dz
        sample = (v[:, 1] - axial0) / dz
        if radius > 0:                                # lateral = mid depth x line angle on the (radius x 2) fan
            mid = axial0 + (n_samples - 1) * dz / 2
            angle_deg = np.degrees(v[:, 0] / mid)
            line = (angle_deg + radius) / (2 * radius / (n_lines - 1))
        else:
            pitch = float(acq.get("pitch_um") or 0) / 1000
            if pitch <= 0:
                raise ValueError("a rectilinear pyqus ROI on a linear probe needs the pitch in rf.yml")
            line = v[:, 0] / pitch + (n_lines - 1) / 2
    if acq.get("lines_reversed"):                     # QuantUS reverses a V1 probe's lines; pyqus does not
        line = (n_lines - 1) - line
    return np.column_stack([line, sample])


def _check_display_grid(roi: dict, radius: float, depth: float, n_lines: int, n_samples: int) -> None:
    """The ROI's x / y axes must be pyqus's fan for this acquisition (else it was drawn on another image)."""
    x, y = roi.get("x_axis"), roi.get("y_axis")
    if x is None or y is None or np.size(x) < 2 or np.size(y) < 2:
        return
    half = np.deg2rad(radius)                         # half the (radius x 2)-degree sector
    x_max = depth * np.sin(half)
    y_max = depth
    if not (np.isclose(np.nanmax(np.abs(x)), x_max, rtol=0.01) and np.isclose(np.nanmax(y), y_max, rtol=0.01)):
        raise ValueError(f"the ROI was drawn on a {2 * np.nanmax(np.abs(x)):.0f} x {np.nanmax(y):.0f} mm display, "
                         f"but this image's would be {2 * x_max:.0f} x {y_max:.0f} mm: is it the right image?")


def pyqus_outline_mm(roi: dict, image_data, axial_mm: np.ndarray, lateral_mm: np.ndarray) -> np.ndarray:
    """The outline (lateral, depth mm) in QuantUS's coordinates (positions_from_image grids): pyqus's RF line /
    sample positions, read off the grids (delay rows included in QuantUS's RF)."""
    from scipy.ndimage import map_coordinates
    acq = getattr(image_data, "clarius_acquisition", None)
    if not acq:
        raise ValueError("pyqus ROIs can be opened on Clarius images only")
    ls = pyqus_rf_index(roi, acq)
    rows = ls[:, 1] + float(acq.get("delay_samples") or 0)
    n_rows, n_lines = axial_mm.shape
    outside = (ls[:, 0] < -1) | (ls[:, 0] > n_lines) | (rows < -1) | (rows > n_rows)
    if np.mean(outside) > 0.5:
        raise ValueError("the ROI lies outside this image (drawn on another image?)")
    coords = np.vstack([np.clip(rows, 0, n_rows - 1), np.clip(ls[:, 0], 0, n_lines - 1)])
    x = map_coordinates(np.asarray(lateral_mm, float), coords, order=1)
    z = map_coordinates(np.asarray(axial_mm, float), coords, order=1)
    return np.column_stack([x, z])
