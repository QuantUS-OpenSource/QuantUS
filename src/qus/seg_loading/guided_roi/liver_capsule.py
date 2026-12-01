"""Liver capsule (in vivo): where the body wall ends, so ROIs can be kept a set distance below it.

Guideline: the upper edge of the measurement box 2 cm below the liver capsule.

detect_capsule(bmode_db, axial, lateral) -> CapsuleLine
    Works on the RF grid (sample rows along each beam line x lines). Two steps:
      1. the end of the layered body wall: the depth (per line, a smooth path across the lines) below which the
         laterally averaged B-mode stops showing bright bands (skin, fat septa, fascia, muscle sheaths);
      2. the capsule: below that, the strongest drop in echo level (the brighter wall above, the more homogeneous,
         darker liver below), again a smooth path across the lines.
    Only for in vivo images: an ex vivo sample has no body wall and the result is meaningless there.

CapsuleLine.limit_mask(axial, lateral, gap_mm, offset_mm) -> RF-grid mask of what lies above the limit (the capsule,
moved by offset_mm, plus gap_mm along each beam line): ROIs stay out of it.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

CAPSULE_GAP_MM = 20.0         # guideline: the ROI's upper edge at least 2 cm below the capsule
ROW_STEP = 4                  # detection on every 4th sample row (speed)
WALL_MIN_MM = 3.0             # depths searched for the end of the layered wall
WALL_MAX_MM = 60.0
CAPSULE_MAX_MM = 70.0         # deepest capsule looked for
CAPSULE_BELOW_WALL_MM = 2.0   # the capsule lies at least this far below the end of the layered wall
STEP_HALF_MM = 6.0            # echo level compared over this depth above / below a candidate
LAYER_WINDOW_MM = 15.0        # layering measured over this depth above / below a candidate
MAX_SLOPE_MM = 0.6            # the path's depth changes at most this much from one beam line to the next
LINES_SMOOTH = 15             # beam lines averaged (speckle) for the echo-level step
PATH_SMOOTH_LINES = 21        # the capsule path: median over this many beam lines (the capsule is smooth),
PATH_SMOOTH_SIGMA = 8.0       # then a Gaussian of this many beam lines
_NEG = -1e9


@dataclass
class CapsuleLine:
    rows: np.ndarray          # (lines,) sample row of the capsule on each beam line
    wall_rows: np.ndarray     # (lines,) end of the layered wall (step 1), for display / checks

    def depth_mm(self, axial) -> np.ndarray:
        axial = np.asarray(axial, float)
        return axial[self.rows, np.arange(axial.shape[1])]

    def points_mm(self, axial, lateral, offset_mm: float = 0.0, extra_mm: float = 0.0) -> tuple:
        """(lateral, depth) mm of the capsule moved offset_mm + extra_mm along each beam line (down: positive)."""
        rows = self._rows_at(axial, lateral, offset_mm + extra_mm)
        cols = np.arange(np.asarray(axial).shape[1])
        return np.asarray(lateral, float)[rows, cols], np.asarray(axial, float)[rows, cols]

    def _rows_at(self, axial, lateral, dist_mm: float) -> np.ndarray:
        """Sample row on each beam line dist_mm along the line from the capsule (clipped to the image)."""
        axial, lateral = np.asarray(axial, float), np.asarray(lateral, float)
        n_s, n_l = axial.shape
        cols = np.arange(n_l)
        r = np.clip(self.rows, 0, n_s - 1)
        # along-line distance per sample (the beam line is straight: its sample spacing in mm)
        seg = np.hypot(np.diff(axial, axis=0), np.diff(lateral, axis=0))
        per = np.nanmedian(seg, axis=0)
        per = np.where(np.isfinite(per) & (per > 0), per, np.nanmedian(per[per > 0]) if np.any(per > 0) else 1.0)
        return np.clip(np.round(r + dist_mm / per).astype(int), 0, n_s - 1)[cols]

    def limit_mask(self, axial, lateral, gap_mm: float = CAPSULE_GAP_MM, offset_mm: float = 0.0) -> np.ndarray:
        """RF-grid mask: True above the limit (the capsule moved offset_mm, plus gap_mm along each beam line)."""
        shape = np.asarray(axial).shape
        lim = self._rows_at(axial, lateral, offset_mm + gap_mm)
        return np.arange(shape[0])[:, None] < lim[None, :]


def _best_path(score: np.ndarray, k: int) -> np.ndarray:
    """Row per column maximising the summed score, the row changing by at most k between neighbouring columns."""
    n_d, n_l = score.shape
    acc = score[:, 0].copy()
    back = np.zeros(score.shape, int)
    idx = np.arange(n_d)
    for c in range(1, n_l):
        best = np.full(n_d, _NEG)
        arg = idx.copy()
        for d in range(-k, k + 1):
            sh = np.roll(acc, d)
            if d > 0:
                sh[:d] = _NEG
            elif d < 0:
                sh[d:] = _NEG
            better = sh > best
            best[better] = sh[better]
            arg[better] = (idx - d)[better]
        acc = best + score[:, c]
        back[:, c] = arg
    path = np.zeros(n_l, int)
    path[-1] = int(np.argmax(acc))
    for c in range(n_l - 1, 0, -1):
        path[c - 1] = back[path[c], c]
    return path


def _window_means(b: np.ndarray, w: int) -> tuple:
    """Mean of the w rows above (excluding) and below (excluding) each row; NaN where the window leaves the image."""
    n = b.shape[0]
    cs = np.cumsum(np.r_[np.zeros((1, b.shape[1])), b], axis=0)
    above = np.full(b.shape, np.nan)
    below = np.full(b.shape, np.nan)
    i = np.arange(n)
    ok_a = i - w >= 0
    above[ok_a] = (cs[i[ok_a]] - cs[i[ok_a] - w]) / w
    ok_b = i + 1 + w <= n
    below[ok_b] = (cs[i[ok_b] + 1 + w] - cs[i[ok_b] + 1]) / w
    return above, below


def detect_capsule(bmode_db, axial, lateral) -> CapsuleLine:
    """The liver capsule on each beam line (see the module docstring)."""
    bm = np.asarray(bmode_db, float)
    axial = np.asarray(axial, float)
    n_s, n_l = bm.shape
    z = axial[::ROW_STEP, n_l // 2]
    dz = float(np.nanmedian(np.diff(z)))
    b = np.where(np.isfinite(bm[::ROW_STEP]), bm[::ROW_STEP], -60.0)
    k = max(1, int(round(MAX_SLOPE_MM / dz)))

    # 1. end of the layered wall: bright bands (rows relative to their lateral median, so the depth trend - no TGC,
    #    attenuation - does not count) above, little banding below
    rel = b - np.median(b, axis=1, keepdims=True)
    bs = ndi.gaussian_filter1d(ndi.uniform_filter1d(rel, 9, axis=1), 0.4 / dz, axis=0)
    ridge = bs - ndi.median_filter(bs, size=(int(6.0 / dz) | 1, 1))
    lay = np.abs(ndi.uniform_filter1d(ridge, 15, axis=1))
    above, below = _window_means(lay, max(1, int(LAYER_WINDOW_MM / dz)))
    s1 = ridge + 2.0 * (above - below)
    s1[(z < WALL_MIN_MM) | (z > WALL_MAX_MM)] = _NEG
    s1 = np.where(np.isfinite(s1), s1, _NEG)
    wall = _best_path(s1, k)

    # 2. capsule: the largest drop in echo level below the wall
    bl = ndi.uniform_filter1d(b, LINES_SMOOTH, axis=1)
    above, below = _window_means(bl, max(1, int(STEP_HALF_MM / dz)))
    s2 = above - below
    s2[z > CAPSULE_MAX_MM] = _NEG
    rows = np.arange(len(z))[:, None]
    s2[rows < (wall + int(round(CAPSULE_BELOW_WALL_MM / dz)))[None, :]] = _NEG
    s2 = np.where(np.isfinite(s2), s2, _NEG)
    cap = _best_path(s2, k)
    # the capsule is smooth: a median over PATH_SMOOTH_LINES lines (drops short jumps), then a Gaussian
    cap = ndi.median_filter(cap.astype(float), PATH_SMOOTH_LINES, mode="nearest")
    cap = np.round(ndi.gaussian_filter1d(cap, PATH_SMOOTH_SIGMA, mode="nearest")).astype(int)
    return CapsuleLine(rows=np.minimum(cap * ROW_STEP, n_s - 1), wall_rows=np.minimum(wall * ROW_STEP, n_s - 1))
