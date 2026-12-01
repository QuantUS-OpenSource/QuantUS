"""Automatic ROI: find the best position (and optionally the largest size) for an ROI, using the Guided ROI rules.

A candidate ROI passes on a frame if (the same rules as the Guided ROI screen):
  - every first-pass block inside it is usable in sample and reference (strict row rule),
  - the blocks share a band (max f_low < min f_high),
  - its possible-vessel share is within the limit,
  - (per-frame search) it stays inside the usable outline (the pink contour of the usable blocks on the screen),
    its bright-structure share (diaphragm, capsule: DarkVesselMap.bright_mask) is within the limit, and it contains
    the anchor point the user clicked in the organ.
Candidates are ranked by the number of frames they pass on (a still has one frame), then the mean band width and
the mean weakest power margin over those frames. Scoring uses the per-block first-pass results (fast); the screen
then runs its exact per-frame check on the chosen ROI. No Qt here.
"""
import logging
import time
import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from engines.qus.quantus.seg_loading.correlation_length.first_pass import intersect_first_pass, with_usable_level
from engines.qus.quantus.seg_loading.correlation_length.roi import sector_roi_from_box

log = logging.getLogger("quantus.auto_roi")   # timing of the per-frame search (handlers: the Guided ROI screen)
TIMING = 25                                   # above INFO: the Clarius parser switches INFO off (logging.disable)
logging.addLevelName(TIMING, "TIMING")


@dataclass
class Candidate:
    box_mm: tuple                 # (x0, x1, z0, z1) as the ROI selector takes it (mm)
    size_cm: tuple                # (depth, width) measured like the screen (width = arc at mid-depth)
    rows: tuple
    lines: tuple
    n_accepted: int = 0
    accepted: np.ndarray = field(default=None, repr=False)   # per frame
    bw_mhz: float = np.nan        # mean (approximate) ROI band over the accepted frames
    power_db: float = np.nan      # mean weakest block power margin over the accepted frames
    usable_frac: float = 0.0      # share of usable blocks inside (all frames): ranks candidates when none passes
    vessel_share: float = 0.0     # mean possible-vessel share (all frames)

    @property
    def depth_range_cm(self) -> tuple:
        return self.box_mm[2] / 10, self.box_mm[3] / 10

    def score(self) -> tuple:
        num = lambda v: v if np.isfinite(v) else -np.inf
        # passes on more frames, then wider band, stronger signal; if none passes: more usable blocks, less vessel
        return self.n_accepted, num(self.bw_mhz), num(self.power_db), self.usable_frac, -self.vessel_share


def roi_size_mm(axial, lateral, roi) -> tuple:
    """Depth extent and width (across the beam lines at mid-depth: the arc on a sector probe), mm."""
    (r1, r2), (l1, l2) = roi.rows, roi.lines
    rm = (r1 + r2) // 2
    xs, zs = lateral[rm, l1:l2 + 1], axial[rm, l1:l2 + 1]
    return abs(roi.depth_range_mm[1] - roi.depth_range_mm[0]), float(np.sum(np.hypot(np.diff(xs), np.diff(zs))))


def _candidates(axial, lateral, z_range_mm, depth_mm, width_mm, step_frac=0.25):
    """ROI boxes of (about) depth_mm x width_mm on a grid of centres inside z_range_mm, the box width adjusted per
    depth so the measured width matches (sector probes); boxes clipped by the image edge are dropped."""
    z0, z1 = z_range_mm
    out = []
    if z1 - z0 < depth_mm:
        return out
    dz = max(depth_mm * step_frac, 0.5)
    centres_z = np.arange(z0 + depth_mm / 2, z1 - depth_mm / 2 + 1e-9, dz)
    x_min, x_max = float(np.nanmin(lateral)), float(np.nanmax(lateral))
    for cz in centres_z:
        bw = width_mm                                  # calibrate the box width at this depth (centre line)
        for _ in range(3):
            roi = sector_roi_from_box(axial, lateral, -bw / 2, bw / 2, cz - depth_mm / 2, cz + depth_mm / 2)
            _, w = roi_size_mm(axial, lateral, roi)
            if w <= 0:
                break
            bw *= width_mm / w
        dx = max(bw * step_frac, 0.5)
        for cx in np.arange(x_min + bw / 2, x_max - bw / 2 + 1e-9, dx):
            box = (cx - bw / 2, cx + bw / 2, cz - depth_mm / 2, cz + depth_mm / 2)
            roi = sector_roi_from_box(axial, lateral, *box)
            d, w = roi_size_mm(axial, lateral, roi)
            if d < 0.9 * depth_mm or w < 0.9 * width_mm:    # clipped at the edge of the image
                continue
            out.append((box, roi, (d / 10, w / 10)))
    return out


ROW_STEP = 4                      # search-only masks (bright, outline) keep every 4th sample row (memory)
OUTSIDE_TOL = 0.002               # share of the ROI allowed outside the usable outline (edge pixels)


def _integral(mask) -> np.ndarray:
    return np.pad(np.cumsum(np.cumsum(np.asarray(mask).astype(np.int32), 0), 1), ((1, 0), (1, 0)))


def _box_share(integ, roi, step: int = 1) -> np.ndarray:
    """Share of the ROI's sample x line rectangle that is masked, per frame (integral images of masks that
    keep every step-th sample row)."""
    (r1, r2), (l1, l2) = roi.rows, roi.lines
    i1, i2 = -(-r1 // step), r2 // step
    if i2 < i1:
        i1 = i2 = r1 // step
    area = (i2 - i1 + 1) * (l2 - l1 + 1)
    return np.array([(I[i2 + 1, l2 + 1] - I[i1, l2 + 1] - I[i2 + 1, l1] + I[i1, l1]) / area for I in integ])


EDGE_DB_DEFAULT = 3.0        # edge zone: reference power differs from the image centre by more than this (dB)
RING_SEARCH_MM = 15.0        # the ring-down dip is looked for this far below the first depth row


def _nearest_index(fp, shape, step: int = 1) -> tuple:
    """(depth row, lateral block) of the first-pass window nearest each RF-grid pixel (every step-th sample row)."""
    n_s, n_l = shape
    rows = np.asarray(fp.rows, dtype=int).ravel()
    centres = np.asarray(fp.block_centre, dtype=float).ravel()
    r = np.arange(0, n_s, step)
    ri = np.abs(r[:, None] - rows[None, :]).argmin(axis=1)
    ci = np.abs(np.arange(n_l)[:, None] - centres[None, :]).argmin(axis=1)
    return ri, ci


@dataclass
class SystemZones:
    """Where the system, not the tissue, limits the data, measured on the (homogeneous) reference phantom:
    edge = first-pass blocks, counted in from each side, whose reference power differs from the central third at
    the same depth by more than edge_db (the receive aperture is cut off by the end of the array, which widens with
    depth; also brighter edge artefacts in the near-field band; below it only darker edges count), made symmetric
    with the wider side, as a full fan: one fixed number of A-lines from each side at every depth, at the limiting
    location (the FAN_PCTL percentile of the per-depth widths, so one noisy depth does not set it); ring-down = the
    depth rows from the top down to where the central reference power stops falling (transducer ring-down / lens
    reverberation), if it falls by at least edge_db (excluded over the whole width)."""
    excluded_2d: np.ndarray       # (depths, blocks) on the reference's first-pass grid
    edge_db: float
    ring_down_rows: int           # rows from the top in the ring-down (0: none found)
    ring_down_mm: float           # centre-line depth where the ring-down ends (nan: none)
    fp: object = field(repr=False)
    near_field_mm: float = float("nan")   # where the near-field band (edges brighter than the centre) ends

    def mask(self, shape, step: int = 1) -> np.ndarray:
        """RF-grid pixels (every step-th sample row) nearest an excluded block."""
        ri, ci = _nearest_index(self.fp, shape, step)
        return self.excluded_2d[ri][:, ci]


def system_zones(ref_fp, edge_db: float = EDGE_DB_DEFAULT, symmetric: bool = True) -> SystemZones:
    """Edge and ring-down zones of the reference phantom's first pass (see SystemZones). symmetric=False keeps
    each side's own width (to compare reference captures: poor contact shows on one side)."""
    from scipy.ndimage import median_filter
    p = np.asarray(ref_fp.signal_power_2d, dtype=float)       # dB above the noise floor, (depths, blocks)
    nd, nb = p.shape
    third = max(1, nb // 3)
    c0 = (nb - third) // 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        centre = np.nanmedian(p[:, c0:c0 + third], axis=1)
    signed = p - centre[:, None]
    signed[~np.isfinite(signed)] = np.inf                     # no power estimate: counts as differing
    dev = np.abs(signed)

    def run(row, ok) -> int:                                  # blocks from this side, never into the centre third
        k = 0
        while k < c0 and ok(row[k]):
            k += 1
        return k

    def side_widths(rows, ok) -> tuple:
        # symmetric (conservative): the aperture cut-off is the same at both ends of the array, so a
        # side that falls off less (e.g. better contact on that side of the reference) takes the other side's width
        smooth = (lambda w: median_filter(w, size=3, mode="nearest")) if nd >= 3 else (lambda w: w)
        wl = smooth(np.array([run(r, ok) for r in rows]))   # one noisy row does not open / close the zone
        wr = smooth(np.array([run(r[::-1], ok) for r in rows]))
        if symmetric:
            wl = wr = np.maximum(wl, wr)
        return wl, wr

    b_left, b_right = side_widths(signed, lambda v: v > edge_db)   # edges BRIGHTER than the centre: near field
    n_bright = np.maximum(b_left, b_right)
    depths = np.asarray(ref_fp.depths, dtype=float)
    ring = _ring_down_rows(centre, depths, edge_db)
    near = ring                                               # where the near-field band (brighter edges) ends
    while near < nd and n_bright[near] > 0:
        near += 1
    # widths per depth: either direction in the near-field band (bright edge artefacts); below it only DARKER
    # edges (the aperture cut-off): an edge brighter than the centre there means better contact, not a system limit
    n_left, n_right = side_widths(dev, lambda v: v > edge_db)
    d_left, d_right = side_widths(signed, lambda v: v < -edge_db)
    for n_side, d_side in ((n_left, d_left), (n_right, d_right)) if n_left is not n_right else ((n_left, d_left),):
        n_side[near:] = d_side[near:]
    # a full fan: one fixed number of blocks (= A-lines, radial on a sector probe) from each side at
    # every depth, at the limiting location: the FAN_PCTL percentile of the widths over the depths below the
    # ring-down where the reference's centre is clearly above its noise floor (FAN_MIN_SIGNAL x edge_db). A
    # percentile, not the maximum: one noisy depth (a single capture is one frame of speckle) does not set it.
    ok = np.arange(nd) >= ring
    ok &= np.isfinite(centre) & (centre >= FAN_MIN_SIGNAL * edge_db)
    for n_side in ((n_left,) if n_left is n_right else (n_left, n_right)):   # symmetric: one shared array
        w = int(np.ceil(np.percentile(n_side[ok], FAN_PCTL))) if ok.any() else 0
        n_side[:] = int(np.clip(w, 1, c0))                                    # at least 1: never at the edge
    excluded = np.zeros((nd, nb), bool)
    for d in range(nd):
        excluded[d, :n_left[d]] = True
        excluded[d, nb - n_right[d]:] = True
    excluded[:ring] = True
    return SystemZones(excluded_2d=excluded, edge_db=float(edge_db), ring_down_rows=int(ring),
                       ring_down_mm=float(depths[ring]) if ring else float("nan"), fp=ref_fp,
                       near_field_mm=float(depths[min(near, nd - 1)]) if near > ring else float("nan"))


@dataclass
class WeakCapture:
    """A reference capture whose edge (outer A-lines on one side) is weaker than in the other captures."""
    capture: int                  # 0-based index into image.get_phantom_frames()
    side: str                     # "left" / "right"
    db: float                     # average difference from the median capture (negative: weaker)


WEAK_EDGE_FRACTION = 1 / 12      # outer share of the A-lines compared on each side
WEAK_BANDS = 5                   # depth bands averaged (below the near field)


def weak_reference_captures(frames: np.ndarray, depth_mm: np.ndarray, start_mm: float,
                            limit_db: float = EDGE_DB_DEFAULT) -> list:
    """Reference captures with a weak side (likely poor contact): for each capture, the echo power of the outer
    WEAK_EDGE_FRACTION of the A-lines relative to its OWN central third at the same depth (so overall gain and
    coupling level cancel), in WEAK_BANDS depth bands from start_mm down; each band compared with the median
    capture; flagged if the average over the bands is more than limit_db weaker. Needs at least 3 captures (with 2
    there is no telling which is off). frames: (n, samples, lines); depth_mm: depth of each sample (centre line)."""
    frames = np.asarray(frames)
    n, n_s, n_l = frames.shape
    if n < 3:
        return []
    depth_mm = np.asarray(depth_mm, float)[:n_s]
    top = int(np.searchsorted(depth_mm, start_mm)) if np.isfinite(start_mm) else 0
    if n_s - top < WEAK_BANDS * 4:
        return []
    edges = np.linspace(top, n_s, WEAK_BANDS + 1).astype(int)
    k = max(1, int(round(n_l * WEAK_EDGE_FRACTION)))
    c0 = n_l // 3
    prof = np.zeros((n, WEAK_BANDS, 2))
    for i, f in enumerate(frames):
        p = np.abs(np.asarray(f, float)) ** 2
        for b, (r0, r1) in enumerate(zip(edges[:-1], edges[1:])):
            band = p[r0:r1]
            centre = band[:, c0:2 * c0].mean()
            with np.errstate(divide="ignore", invalid="ignore"):
                prof[i, b] = 10 * np.log10(band[:, :k].mean() / centre), 10 * np.log10(band[:, -k:].mean() / centre)
    diff = np.nanmean(prof - np.median(prof, axis=0), axis=1)          # (captures, 2) average over the bands
    return [WeakCapture(capture=i, side=s, db=float(diff[i, j]))
            for i in range(n) for j, s in enumerate(("left", "right")) if diff[i, j] < -limit_db]


def _ring_down_rows(centre: np.ndarray, depths: np.ndarray, edge_db: float) -> int:
    """Depth rows from the top in the ring-down: the top is brighter, by at least edge_db, than the dip below it
    (the lowest central reference power within RING_SEARCH_MM). 0 if none. (A local "keep falling" walk stopped
    early on noise with fine depth steps.)"""
    from scipy.ndimage import median_filter
    nd = centre.size
    cs = median_filter(np.nan_to_num(centre, nan=np.inf), size=3, mode="nearest") if nd >= 3 else centre
    near = np.nonzero(depths <= depths[0] + RING_SEARCH_MM)[0]
    i = int(near[np.argmin(cs[near])]) if near.size else 0
    return i if i > 0 and np.isfinite(cs[0]) and np.isfinite(cs[i]) and cs[0] - cs[i] >= edge_db else 0


REGION_REPAIR_TRIES = 8       # Free shape: times the region is searched again when its outline encloses a window
                              # that is not usable (the screen's check would turn the ROI red)
FAN_PCTL = 90                # fan width: this percentile of the per-depth widths (the limiting location, robust)
FAN_MIN_SIGNAL = 2.0         # fan width: only depths where the reference centre is >= this x edge_db above noise


def checked_masks(fp, usable_2d, shape, step: int = 1, excluded: Optional[np.ndarray] = None) -> tuple:
    """(checked, usable) RF-grid masks, every step-th sample row. checked: inside at least one first-pass window
    (its samples x lines), i.e. where the power check looked; usable: checked, the nearest window (depth row,
    lateral block) usable in sample and reference, and not in `excluded` (SystemZones.mask: edge / ring-down).
    The screen draws exactly these and the search keeps every ROI inside usable."""
    n_s, n_l = shape
    rows = np.asarray(fp.rows, dtype=int).ravel()
    half = (int(fp.window_samples) - 1) // 2
    starts = np.asarray(fp.block_start, dtype=int).ravel()
    nl = int(fp.block_lines)
    cov_r = np.zeros(n_s, bool)
    for r in rows:
        cov_r[max(0, r - half):min(n_s, r + half + 1)] = True
    cov_l = np.zeros(n_l, bool)
    for b in starts:
        cov_l[max(0, b):min(n_l, b + nl)] = True
    r = np.arange(0, n_s, step)
    checked = cov_r[r][:, None] & cov_l[None, :]
    ri, ci = _nearest_index(fp, shape, step)
    usable = checked & np.asarray(usable_2d, bool)[ri][:, ci]
    if excluded is not None:
        usable &= ~np.asarray(excluded, bool)
    return checked, usable


def _prepare(frame_fps, ref_fp, axial, lateral, level_db, vessel_masks, bright_masks=None,
             full_windows: bool = True) -> dict:
    """Per-frame block results stacked (F, depths, blocks), and the vessel / bright masks as integral images."""
    axial = np.asarray(axial, dtype=float)
    lateral = np.asarray(lateral, dtype=float)
    m = level_db - frame_fps[0].above_noise_db
    ref_l = with_usable_level(ref_fp, m)
    inters = [intersect_first_pass(with_usable_level(fp, m), ref_l) for fp in frame_fps]
    s0 = frame_fps[0]
    prep = dict(axial=axial, lateral=lateral, F=len(frame_fps), bx=s0.block_x, bz=s0.block_z, depths=s0.depths,
                # each block's sample row and centre line: "block inside a candidate ROI" is then two range checks
                # (the ROI is a range of rows x lines) instead of a point-in-polygon test (that took ~90% of the time)
                brow=np.asarray(s0.rows, dtype=int), bcol=np.asarray(s0.block_centre, dtype=int),
                # full_windows: a block counts only if its whole window (samples x lines) is inside the ROI
                full=bool(full_windows), half=(int(s0.window_samples) - 1) // 2,
                bstart=np.asarray(s0.block_start, dtype=int).ravel(), nl=int(s0.block_lines),
                U=np.stack([it.usable_both_2d for it in inters]), FL=np.stack([it.f_low_both_2d for it in inters]),
                FH=np.stack([it.f_high_both_2d for it in inters]),
                P=np.stack([it.signal_power_min_2d for it in inters]),
                integ=None, integ_b=None, integ_out=None, inters=inters)
    if vessel_masks is not None:                      # inside the evaluated depths, as the screen
        depth_ok = (axial >= float(np.nanmin(s0.block_z))) & (axial <= float(np.nanmax(s0.block_z)))
        prep["integ"] = [_integral(np.asarray(vm) & depth_ok) for vm in vessel_masks]
    if bright_masks is not None:
        # each kept row also holds the bright pixels within ROW_STEP - 1 rows of it, so a thin bright edge between
        # the kept rows is not missed (a window then reads its share as > 0, as the screen does)
        from scipy.ndimage import maximum_filter1d
        prep["integ_b"] = [_integral(maximum_filter1d(np.asarray(bm, np.uint8), 2 * ROW_STEP - 1, axis=0)[::ROW_STEP])
                           for bm in bright_masks]
    return prep


def _add_outline(prep, frame_fps, ref_fp=None, edge_db: Optional[float] = None, exclude_masks=None) -> None:
    """Integral images of the pixels outside each frame's usable area (checked_masks: what the screen shows as
    neither red nor dimmed / hatched), every ROW_STEP-th row. edge_db (and the reference): also outside the
    reference's edge and ring-down zones (system_zones); None: no such zones. exclude_masks: per frame, RF-grid
    areas also kept out (e.g. above the liver capsule limit); None: none."""
    from scipy.ndimage import maximum_filter1d
    s0 = frame_fps[0]
    shape = prep["axial"].shape
    excl = system_zones(ref_fp, edge_db).mask(shape, ROW_STEP) if (edge_db is not None and ref_fp is not None) \
        else None
    out = []
    for j, u in enumerate(prep["U"]):
        ex = excl
        if exclude_masks is not None and exclude_masks[j] is not None:
            # a kept row stands for the rows around it: any excluded pixel within ROW_STEP - 1 rows counts
            e = maximum_filter1d(np.asarray(exclude_masks[j], np.uint8), 2 * ROW_STEP - 1, axis=0)[::ROW_STEP] > 0
            ex = e if ex is None else (ex | e)
        out.append(_integral(~checked_masks(s0, u, shape, ROW_STEP, ex)[1]))
    prep["integ_out"] = out


def _subset(prep, idx) -> dict:
    """prep for some of the frames only (the per-frame search scores just the frames still without an ROI)."""
    sub = dict(prep, F=len(idx), inters=[prep["inters"][i] for i in idx],
               U=prep["U"][idx], FL=prep["FL"][idx], FH=prep["FH"][idx], P=prep["P"][idx])
    for k in ("integ", "integ_b", "integ_out"):
        if prep[k] is not None:
            sub[k] = [prep[k][i] for i in idx]
    return sub


def _z_range(prep, depth_range_cm) -> tuple:
    z_eval = (float(np.nanmin(prep["depths"])), float(np.nanmax(prep["depths"])))   # evaluated depths, centre line
    if depth_range_cm is None:
        return z_eval
    lo, hi = depth_range_cm
    return (max(z_eval[0], lo * 10) if lo is not None else z_eval[0],
            min(z_eval[1], hi * 10) if hi is not None else z_eval[1])


def _anchor_index(prep, anchor_mm) -> tuple:
    """(sample row, line) nearest the clicked point (lateral, depth mm), cached in prep."""
    key = ("anchor_ij", tuple(float(v) for v in anchor_mm))
    if key not in prep:
        d = (prep["lateral"] - anchor_mm[0]) ** 2 + (prep["axial"] - anchor_mm[1]) ** 2
        prep[key] = tuple(int(v) for v in np.unravel_index(int(np.nanargmin(d)), d.shape))
    return prep[key]


def _score_size(prep, d_mm, w_mm, z_range, vessel_limit, bright_limit=0.0, anchor_mm=None,
                min_bw_mhz: float = 0.0) -> list:
    """Every candidate of this size, scored on every frame (per-frame arrays on the Candidate). anchor_mm:
    (lateral, depth) point every candidate must contain (None: any). min_bw_mhz: narrowest shared band that
    passes (MHz; 0: any band)."""
    U, FL, FH, P, integ, F = prep["U"], prep["FL"], prep["FH"], prep["P"], prep["integ"], prep["F"]
    brow, bcol = prep["brow"], prep["bcol"]
    anchor_ij = _anchor_index(prep, anchor_mm) if anchor_mm is not None else None
    out = []
    for box, roi, size in _candidates(prep["axial"], prep["lateral"], z_range, d_mm, w_mm):
        (r1, r2), (l1, l2) = roi.rows, roi.lines
        if anchor_ij is not None and not (r1 <= anchor_ij[0] <= r2 and l1 <= anchor_ij[1] <= l2):
            continue                                  # must contain the clicked point
        if prep["full"]:                              # windows entirely inside the ROI (roi.blocks_in_roi)
            h, bs, nl = prep["half"], prep["bstart"], prep["nl"]
            inside = (((brow - h >= r1) & (brow + h <= r2))[:, None]
                      & ((bs >= l1) & (bs + nl - 1 <= l2))[None, :])
        else:                                         # window centres inside the ROI
            inside = ((brow >= r1) & (brow <= r2))[:, None] & ((bcol >= l1) & (bcol <= l2))[None, :]
        if not inside.any():
            continue
        u = U[:, inside]
        ok = u.all(axis=1)
        fails = {"rows": ~ok}                         # per check, per frame: True = this check fails
        # band, close to the exact check (which averages each depth row's blocks first): the median block band
        # edge per depth row, then the highest low edge / lowest high edge over the rows. Single-block extremes
        # are too pessimistic with small (speckly) windows, e.g. L20.
        rows_in = np.nonzero(inside.any(axis=1))[0]
        cols_in = np.nonzero(inside.any(axis=0))[0]          # inside is a rectangle of depth rows x blocks
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ix = np.ix_(np.arange(U.shape[0]), rows_in, cols_in)
            u_in = U[ix]
            row_lo = np.nanmedian(np.where(u_in, FL[ix], np.nan), axis=2)    # (F, rows)
            row_hi = np.nanmedian(np.where(u_in, FH[ix], np.nan), axis=2)
            bw = np.nanmin(row_hi, axis=1) - np.nanmax(row_lo, axis=1)
            fails["band"] = ~(np.isfinite(bw) & (bw > 0) & (bw >= min_bw_mhz - 1e-9))
            ok &= ~fails["band"]
            pw = np.nanmin(P[:, inside], axis=1)
        if integ is not None:
            share = _box_share(integ, roi)
            fails["vessel"] = share > vessel_limit + 1e-9
            ok &= ~fails["vessel"]
        else:
            share = np.zeros(F)
        bright = _box_share(prep["integ_b"], roi, ROW_STEP) if prep["integ_b"] is not None else np.zeros(F)
        fails["bright"] = bright > bright_limit + 1e-9
        ok &= ~fails["bright"]
        if prep["integ_out"] is not None:                 # inside the pink usable outline
            fails["outline"] = _box_share(prep["integ_out"], roi, ROW_STEP) > OUTSIDE_TOL
            ok &= ~fails["outline"]
        c = Candidate(box_mm=tuple(float(v) for v in box), size_cm=size, rows=tuple(roi.rows),
                      lines=tuple(roi.lines), n_accepted=int(ok.sum()), accepted=ok,
                      usable_frac=float(u.mean()), vessel_share=float(np.mean(share)))
        c.bw_f, c.pw_f, c.share_f, c.bright_f, c.fails = bw, pw, share, bright, fails
        if ok.any():
            c.bw_mhz, c.power_db = float(np.nanmean(bw[ok])), float(np.nanmean(pw[ok]))
        out.append(c)
    return out


@dataclass
class FrameROI:
    """The largest passing ROI found on one frame."""
    frame: int
    box_mm: tuple
    size_cm: tuple
    rows: tuple
    lines: tuple
    bw_mhz: float
    power_db: float
    vessel_share: float
    bright_share: float
    scale: float                  # size as a fraction of the largest tried (common size: the smallest kept)


FAIL_TEXT = {"rows": "signal not usable", "band": "shared band too narrow", "vessel": "possible vessel",
             "bright": "bright structure", "outline": "outside the usable outline"}


def _pct(v) -> str:
    return "<1%" if 0 < v < 0.005 else f"{100 * v:.0f}%"


def _why_no_roi(cands, f, d_mm, w_mm, anchor_mm) -> str:
    """Why frame f has no ROI at the smallest size: the checks failed by the position that fails the fewest
    (ties: the one with the most usable blocks), with the vessel / bright shares."""
    size = f"{d_mm / 10:.1f} × {w_mm / 10:.1f} cm"
    if not cands:
        where = "around the point" if anchor_mm is not None else ""
        return f"no {size} ROI fits {where} within the search depths".replace("  ", " ")
    best = min(cands, key=lambda c: (sum(int(v[f]) for v in c.fails.values()), -c.usable_frac))
    out = []
    for k, v in best.fails.items():
        if not v[f]:
            continue
        if k == "vessel":
            out.append(f"possible vessel {_pct(best.share_f[f])}")
        elif k == "bright":
            out.append(f"bright structure {_pct(best.bright_f[f])}")
        else:
            out.append(FAIL_TEXT[k])
    return ", ".join(out) + f" (smallest size, {size})"


def usable_extent_mm(frame_fps, ref_fp, level_db) -> tuple:
    """(depth, width) extent of the magenta usable outline (blocks usable in sample and reference) over all frames,
    centre-line depth and lateral width of the usable blocks, plus a window / block on each side."""
    m = level_db - frame_fps[0].above_noise_db
    ref_l = with_usable_level(ref_fp, m)
    union = np.zeros_like(frame_fps[0].block_x, dtype=bool)
    for fp in frame_fps:
        union |= intersect_first_pass(with_usable_level(fp, m), ref_l).usable_both_2d
    s0 = frame_fps[0]
    if not union.any():
        return 0.0, 0.0
    rows = np.nonzero(union.any(axis=1))[0]
    depth = float(s0.depths[rows.max()] - s0.depths[rows.min()]) + s0.window_length_mm
    xs = s0.block_x[union]
    width = float(np.nanmax(xs) - np.nanmin(xs)) + s0.block_width_mm
    return depth, width


SIZE_STEP = 0.1          # depth and width each from 100% of the usable extent down to the minimum, in 10% steps
MAX_ASPECT = 4.0         # depth:width between 1:4 and 4:1 (no strips a window or two thick)


def _sizes_by_area(d_max: float, w_max: float, d_min: float, w_min: float) -> list:
    """(depth, width) mm to try, largest area first: depth and width shrink independently (so long or wide ROIs
    are found, not only the usable region's shape), rounded to 1 mm, aspect within MAX_ASPECT."""
    fr = np.arange(1.0, 0.0, -SIZE_STEP)
    ds = sorted({round(max(d_min, d_max * f), 0) for f in fr} | {round(d_min, 0)}, reverse=True)
    ws = sorted({round(max(w_min, w_max * f), 0) for f in fr} | {round(w_min, 0)}, reverse=True)
    sizes = [(d, w) for d in ds for w in ws if 1 / MAX_ASPECT <= d / max(w, 1e-9) <= MAX_ASPECT]
    if not sizes:
        sizes = [(round(d_min, 0), round(w_min, 0))]
    return sorted(sizes, key=lambda dw: (-dw[0] * dw[1], -min(dw) / max(dw)))   # area, then the squarer first


def vessel_shadows(vessel_masks, prep, z_top_mm: float, wall_masks=None):
    """Per frame: each possible vessel and every pixel below it on its beam line (shadowing / enhancement below a
    vessel changes the spectra there: an ROI is never directly below one). Only vessels from z_top_mm down count (the
    searched depths: dark near-field speckle above them would shadow almost every line), and none inside wall_masks
    (per frame, e.g. the body wall above the liver capsule). None if vessel_masks is None."""
    if vessel_masks is None:
        return None
    axial = prep["axial"]
    depth_ok = axial >= z_top_mm
    out = []
    for j, vm in enumerate(vessel_masks):
        v = np.asarray(vm, bool) & depth_ok
        if wall_masks is not None and wall_masks[j] is not None:
            v &= ~np.asarray(wall_masks[j], bool)
        out.append(np.maximum.accumulate(v, axis=0))
    return out


def _shadow_note(shadows, prep, frame_fps, j) -> str:
    """For a frame without an ROI: how much of its usable area lies directly below a possible vessel (those lines
    are ruled out), when that is a large part ("" otherwise)."""
    if shadows is None:
        return ""
    s0 = frame_fps[0]
    usable = checked_masks(s0, prep["U"][j], prep["axial"].shape, ROW_STEP)[1]
    n = int(usable.sum())
    share = float((np.asarray(shadows[j], bool)[::ROW_STEP] & usable).sum() / n) if n else 0.0
    if share < SHADOW_NOTE_SHARE:
        return ""
    return (f"; {100 * share:.0f}% of the usable area is directly below a possible vessel (ruled out; in vivo, dark "
            "spots in the body wall: turn on the liver capsule limit, or start the search below the body wall)")


SHADOW_NOTE_SHARE = 0.25      # a frame without an ROI says so when this share of its usable area is below a vessel


def _with_shadows(exclude_masks, vessel_masks, prep, frame_fps, z_range, wall_masks, n_frames):
    """exclude_masks (per frame, or None) plus the vessels' shadows (vessel_shadows), from the top of the shallowest
    window searched."""
    s0 = frame_fps[0]
    ax_c = prep["axial"][:, prep["axial"].shape[1] // 2]
    half_mm = 0.5 * float(s0.window_samples) * float(np.nanmedian(np.abs(np.diff(ax_c))))
    z_top = max(float(np.nanmin(s0.block_z)), z_range[0] - half_mm)
    sh = vessel_shadows(vessel_masks, prep, z_top, wall_masks)
    prep["shadows"] = sh
    if sh is None:
        return exclude_masks
    out = []
    for j in range(n_frames):
        e = None if exclude_masks is None else exclude_masks[j]
        out.append(sh[j] if e is None else (np.asarray(e, bool) | sh[j]))
    return out


FAN_VERIFY_MAX = 25            # Fan / Rectangle search: candidates checked as the screen does, per frame and size
VESSEL_BUFFER_MM = 1.0        # Automatic ROI (no possible vessel allowed): ROIs stay at least this far from one (the
                              # vessel map's edge is approximate; wall / partial-volume echoes reach past it)


def buffer_vessels(vessel_masks, axial, lateral, mm: float = VESSEL_BUFFER_MM):
    """Possible-vessel masks (RF grid) grown by mm in true distance (lateral, depth mm: on a curvilinear probe the
    beam lines spread with depth). None stays None; mm <= 0: unchanged."""
    if vessel_masks is None or mm <= 0:
        return vessel_masks
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    axial, lateral = np.asarray(axial, float), np.asarray(lateral, float)
    n_s, n_l = axial.shape
    dz = float(np.nanmedian(np.abs(np.diff(axial[:, n_l // 2]))))
    dxs = np.abs(np.diff(lateral, axis=1))
    dx_min = float(np.nanmin(dxs[dxs > 0]))
    ry, rx = int(np.ceil(mm / max(dz, 1e-9))) + 1, int(np.ceil(mm / max(dx_min, 1e-9))) + 1
    out = []
    for vm in vessel_masks:
        vm = np.asarray(vm, bool)
        if not vm.any():
            out.append(vm)
            continue
        near = ndi.maximum_filter(vm, size=(2 * ry + 1, 2 * rx + 1)) & ~vm     # candidates (pixel box)
        grown = vm.copy()
        if near.any():
            edge = vm & ~ndi.binary_erosion(vm)                                   # nearest vessel pixel is on its edge
            tree = cKDTree(np.c_[lateral[edge], axial[edge]])
            ci = np.nonzero(near)
            d, _ = tree.query(np.c_[lateral[ci], axial[ci]], distance_upper_bound=mm + 1e-9)
            ok = np.isfinite(d)
            grown[ci[0][ok], ci[1][ok]] = True
        out.append(grown)
    return out


def largest_roi_per_frame(frame_fps: Sequence, ref_fp, axial, lateral, level_db: float, min_size_mm: tuple,
                          max_size_mm: Optional[tuple] = None, vessel_masks: Optional[Sequence] = None,
                          vessel_limit: float = 0.0, depth_range_cm: Optional[tuple] = None,
                          bright_masks: Optional[Sequence] = None, bright_limit: float = 0.0,
                          anchor_mm: Optional[tuple] = None, step: float = 0.05, progress=None,
                          cancelled=None, full_windows: bool = True, min_bw_mhz: float = 0.0,
                          edge_db: Optional[float] = None, exclude_masks: Optional[Sequence] = None,
                          wall_masks: Optional[Sequence] = None) -> dict:
    """The largest passing ROI (by area) on each frame. Depth and width shrink independently (_sizes_by_area: 10%
    steps from max_size_mm -- default the extent of the usable outline -- down to min_size_mm, e.g. 2 x the analysis
    window, depth:width within 1:4 - 4:1), tried largest area first, so long or wide regions are found; at each
    size every position is scored on every frame, and a frame still without an ROI takes the passing position with
    the widest band (then strongest signal). Stops when every frame has one; "why_none" gives, for each frame
    without one, the checks the closest position at the smallest size fails. Every ROI stays inside the frame's
    usable outline (the pink contour on the screen). progress(fraction of the size steps, info) after each size:
    info = {"found": frames with an ROI so far, "frames", "size_cm", "step", "steps"}. bright_masks / bright_limit:
    per-frame bright-structure masks and the allowed share (0-1); anchor_mm: (lateral, depth) point each ROI must
    contain (the user's click in the organ), which keeps the ROIs off the body wall and the diaphragm.
    Returns {"frames": {frame index in frame_fps: FrameROI}, "sizes_tried": n, "max_size_mm", "min_size_mm"}."""
    t_start = time.perf_counter()
    if vessel_limit <= 0:                              # none allowed: also keep VESSEL_BUFFER_MM away from them
        vessel_masks = buffer_vessels(vessel_masks, axial, lateral)
    prep = _prepare(frame_fps, ref_fp, axial, lateral, level_db, vessel_masks, bright_masks,
                    full_windows=full_windows)
    F, z_range = prep["F"], _z_range(prep, depth_range_cm)
    if vessel_limit <= 0:                              # never directly below a possible vessel
        exclude_masks = _with_shadows(exclude_masks, vessel_masks, prep, frame_fps, z_range, wall_masks, F)
    _add_outline(prep, frame_fps, ref_fp, edge_db, exclude_masks)   # also off the edge / ring-down zones,
    #                                                  below possible vessels, e.g. above the liver capsule limit
    log.log(TIMING, "search: %d frames, prepared in %.2f s", len(frame_fps), time.perf_counter() - t_start)
    if max_size_mm is None:
        max_size_mm = usable_extent_mm(frame_fps, ref_fp, level_db)
    d_max = min(max_size_mm[0], z_range[1] - z_range[0])
    w_max = max_size_mm[1]
    d_min, w_min = min_size_mm
    found = {}
    sizes = _sizes_by_area(d_max, w_max, d_min, w_min)
    from engines.qus.quantus.seg_loading.correlation_length.roi import check_sector_roi, roi_from_spec

    def screen_passes(f, c) -> bool:
        """The candidate passes the screen's band check (check_sector_roi, every row usable, band >= min_bw_mhz)."""
        roi = check_sector_roi(prep["inters"][f], roi_from_spec(axial, lateral, c.box_mm), require_all_blocks=True,
                               full_windows=full_windows)
        b = roi.band
        return (b is not None and bool(b.all_rows_usable) and bool(np.isfinite(b.bw_mhz))
                and float(b.bw_mhz) >= max(min_bw_mhz, 0.0) - 1e-9)

    n_tried = 0
    n_steps = len(sizes)                              # sizes tried at most (for the progress bar)
    cands, d_mm, w_mm, remaining = [], d_min, w_min, list(range(F))
    for i, (d_mm, w_mm) in enumerate(sizes):
        s = float(np.sqrt(d_mm * w_mm / max(d_max * w_max, 1e-9)))    # size as a fraction (area) of the largest
        if cancelled is not None and cancelled():
            return None
        n_tried += 1
        t_size = time.perf_counter()
        remaining = [f for f in range(F) if f not in found]       # score only these (fast near the end)
        sub = prep if len(remaining) == F else _subset(prep, remaining)
        cands = _score_size(sub, round(d_mm, 1), round(w_mm, 1), z_range, vessel_limit, bright_limit, anchor_mm,
                            min_bw_mhz)
        t_scored = time.perf_counter()
        for j, f in enumerate(remaining):
            ok = [c for c in cands if c.accepted[j]]
            if not ok:
                continue
            ok.sort(key=lambda c: (c.bw_f[j], c.pw_f[j] if np.isfinite(c.pw_f[j]) else -np.inf), reverse=True)
            # the score estimates each row's band from its windows' bands (median); the screen averages the row's
            # spectra first, which can give a narrower band: take the best candidate that passes the screen's check
            best = next((c for c in ok[:FAN_VERIFY_MAX] if screen_passes(f, c)), None)
            if best is None:
                continue
            found[f] = FrameROI(frame=f, box_mm=best.box_mm, size_cm=best.size_cm, rows=best.rows, lines=best.lines,
                                bw_mhz=float(best.bw_f[j]), power_db=float(best.pw_f[j]),
                                vessel_share=float(best.share_f[j]), bright_share=float(best.bright_f[j]),
                                scale=float(s))
        log.log(TIMING, "search: size %.1f x %.1f cm: %d positions on %d frames scored in %.2f s, picked in %.2f s; "
                 "%d of %d frames have an ROI", d_mm / 10, w_mm / 10, len(cands), len(remaining),
                 t_scored - t_size, time.perf_counter() - t_scored, len(found), F)
        if progress is not None:
            progress(n_tried / n_steps, {"found": sorted(found), "frames": F, "size_cm": (d_mm / 10, w_mm / 10),
                                         "step": n_tried, "steps": n_steps})
        if len(found) == F:
            break
    why = {f: _why_no_roi(cands, j, d_mm, w_mm, anchor_mm) + _shadow_note(prep.get("shadows"), prep, frame_fps, f)
           for j, f in enumerate(remaining) if f not in found}
    log.log(TIMING, "search: done in %.2f s, %d sizes, ROI on %d of %d frames", time.perf_counter() - t_start, n_tried,
             len(found), F)
    return {"frames": found, "why_none": why, "sizes_tried": n_tried, "max_size_mm": (d_max, w_max),
            "min_size_mm": (d_min, w_min)}


# ---------------------------------------------------------------------------------------------------------------
# Irregular ROI: the largest region of connected windows that pass (each depth row one continuous run, so a vessel
# can never sit inside the region), drawn as a smooth outline just outside those windows.
REGION_MIN_RUN = 2            # at least this many lateral windows in each depth row of the region


def _rect_shares(integ, r0, r1, c0, c1, step: int = 1) -> np.ndarray:
    """Masked share of each rectangle rows r0..r1 x lines c0..c1 (arrays, inclusive) from an integral image that
    keeps every step-th sample row."""
    i0 = -(-r0 // step)
    i1 = np.maximum(r1 // step, i0)
    i1 = np.minimum(i1, integ.shape[0] - 2)
    i0 = np.minimum(i0, i1)
    area = (i1 - i0 + 1) * (c1 - c0 + 1)
    s = integ[i1 + 1, c1 + 1] - integ[i0, c1 + 1] - integ[i1 + 1, c0] + integ[i0, c0]
    return s / np.maximum(area, 1)


def _good_windows(prep, j, vessel_limit, bright_limit, z_range) -> np.ndarray:
    """(depths, blocks) windows that pass on frame j: usable, possible vessel / bright structure within the limits,
    inside the usable outline and the search depths (the whole window)."""
    U = prep["U"][j]
    h, bs, nl = prep["half"], prep["bstart"], prep["nl"]
    n_s, n_l = prep["axial"].shape
    ones_b = np.ones((1, bs.size), int)
    ones_d = np.ones((U.shape[0], 1), int)
    r0 = np.clip(prep["brow"] - h, 0, n_s - 1)[:, None] * ones_b
    r1 = np.clip(prep["brow"] + h, 0, n_s - 1)[:, None] * ones_b
    c0 = ones_d * np.clip(bs, 0, n_l - 1)[None, :]
    c1 = ones_d * np.clip(bs + nl - 1, 0, n_l - 1)[None, :]
    good = np.asarray(U, bool).copy()
    if prep["integ"] is not None:
        good &= _rect_shares(prep["integ"][j], r0, r1, c0, c1) <= vessel_limit + 1e-9
    if prep["integ_b"] is not None:
        good &= _rect_shares(prep["integ_b"][j], r0, r1, c0, c1, ROW_STEP) <= bright_limit + 1e-9
    if prep["integ_out"] is not None:
        good &= _rect_shares(prep["integ_out"][j], r0, r1, c0, c1, ROW_STEP) <= OUTSIDE_TOL
    zc = prep["axial"][:, n_l // 2]
    good &= (zc[r0] >= z_range[0] - 1e-6) & (zc[r1] <= z_range[1] + 1e-6)
    return good


REGION_MAX_STEP = 1           # each side of the region moves at most this many windows from one depth row to the next


def best_region(good: np.ndarray, anchor_cells=None, min_run: int = REGION_MIN_RUN,
                max_step: int = REGION_MAX_STEP) -> Optional[np.ndarray]:
    """The largest set of windows (depths x blocks) made of one run of passing windows per depth row, in consecutive
    rows, each side moving at most max_step windows from one row to the next: a compact region with no holes (a
    failing window - e.g. on a vessel - can only be beside it, never inside it) and no thin arms. anchor_cells:
    windows (d, b), one of which the region must contain (None: any). None if no region qualifies."""
    from scipy.ndimage import maximum_filter
    good = np.asarray(good, bool)
    D, L = good.shape
    if D == 0 or L < min_run:
        return None
    a_idx, b_idx = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")   # state (a, b): run a..b
    length = (b_idx - a_idx + 1).astype(float)
    NEG = -1e9
    valid = []
    for d in range(D):                                # (a, b) valid if every window a..b passes
        c = np.r_[0, np.cumsum(good[d].astype(int))]
        cnt = c[np.minimum(b_idx + 1, L)] - c[a_idx]
        valid.append((b_idx >= a_idx) & (cnt == length) & (length >= min_run))
    if not any(v.any() for v in valid):
        return None
    size = 2 * max_step + 1

    def sweep(order):
        out = {}
        prev = None
        for d in order:
            reach = 0.0 if prev is None else np.maximum(maximum_filter(prev, size=size, mode="constant", cval=NEG), 0.0)
            cur = np.where(valid[d], length + reach, NEG)
            out[d] = cur
            prev = cur
        return out

    down = sweep(range(D))                            # best region ending at row d with run (a, b), from above
    up = sweep(range(D - 1, -1, -1))                  # ... starting at row d, going down
    best, at = -1.0, None
    for d in range(D):
        tot = np.where(valid[d], down[d] + up[d] - length, NEG)
        if anchor_cells is not None:
            ok = np.zeros((L, L), bool)
            for dd, bb in anchor_cells:
                if dd == d:
                    ok |= (a_idx <= bb) & (b_idx >= bb)
            tot = np.where(ok, tot, NEG)
        k = int(np.argmax(tot))
        if tot.flat[k] > best:
            best, at = float(tot.flat[k]), (d, k // L, k % L)
    if at is None or best <= 0:
        return None
    region = np.zeros((D, L), bool)

    def follow(d, a, b, table, step):
        while True:
            region[d, a:b + 1] = True
            rest = table[d][a, b] - (b - a + 1)        # what the next row contributes
            nd = d + step
            if rest <= 0 or nd < 0 or nd >= D:
                return
            a0, a1 = max(0, a - max_step), min(L - 1, a + max_step)
            b0, b1 = max(0, b - max_step), min(L - 1, b + max_step)
            win = table[nd][a0:a1 + 1, b0:b1 + 1]
            i = np.unravel_index(int(np.argmax(np.where(np.isclose(win, rest), 1, 0))), win.shape)
            if not np.isclose(win[i], rest):
                return
            d, a, b = nd, a0 + i[0], b0 + i[1]

    d, a, b = at
    follow(d, a, b, down, -1)                          # this row and the rows above
    follow(d, a, b, up, +1)                            # and the rows below
    return region


REGION_ROUND_MM = 1.5         # the windows' stair-step edge is smoothed over about this length (mm): small, so the
                              # outline follows the windows (near-square corners; 5 mm rounded them into a bowl)
REGION_AVOID_TOL = 0.001      # share of the ROI that may touch a possible vessel / bright structure (edge pixels)


def region_outline(window_mask: np.ndarray, axial, lateral, avoid: Optional[np.ndarray] = None, accept=None):
    """A smooth outline (lateral, depth mm) around the windows' union (RF-grid mask): its stair-step corners filled
    in with rounded edges (a morphological closing), kept off `avoid` (possible vessels, bright structures), always
    containing every window. A tighter rounding if needed, else the union's own stair-step edge.
    accept: also required of the outline (accept(outline) -> bool, e.g. the screen's check); if no outline passes
    it, (None, stairs).
    Returns (outline (N, 2) or None, [stair-step polylines of the union])."""
    from engines.qus.quantus.seg_loading.correlation_length.roi import mask_outline, roi_from_spec
    m = np.asarray(window_mask, bool)
    axial, lateral = np.asarray(axial, float), np.asarray(lateral, float)
    stairs = mask_outline(m, axial, lateral)
    for radius in (REGION_ROUND_MM, REGION_ROUND_MM / 2):
        o = _smooth_outline(m, axial, lateral, radius, avoid)
        if o is None:
            continue
        roi_mask = roi_from_spec(axial, lateral, _outline_spec(o)).rf_mask     # cached: the search reuses it
        if ((avoid is None or (roi_mask & avoid).sum() <= REGION_AVOID_TOL * max(1, roi_mask.sum()))
                and (accept is None or accept(o))):
            return o, stairs
    if not stairs:
        return None, stairs
    o = _thin(max(stairs, key=len))                   # the windows' own edge: never reaches a vessel
    return (o if accept is None or accept(o) else None), stairs


OUTLINE_POINTS = 400        # vertices of a smooth region outline (~1 mm apart: the polygon test scales with them)


def _outline_spec(o: np.ndarray) -> tuple:
    """The ("shape", x mm, z mm) spec of an outline, rounded as the search stores it (so the mask cache hits)."""
    return ("shape", tuple(float(v) for v in np.round(o[:, 0], 3)), tuple(float(v) for v in np.round(o[:, 1], 3)))


def _thin(o: np.ndarray, n: int = 600) -> np.ndarray:
    return o if len(o) <= n else o[np.unique(np.linspace(0, len(o) - 1, n).round().astype(int))]


def _smooth_outline(window_mask, axial, lateral, radius_mm, avoid=None):
    """The windows' stair-step edge smoothed along its length (Gaussian, radius_mm), then grown outward just enough
    to hold every window again (so the outline is smooth and outside the windows), kept off `avoid`."""
    from scipy import ndimage as ndi
    from engines.qus.quantus.seg_loading.correlation_length.roi import inside_outline, mask_outline
    mid_c, mid_r = axial.shape[1] // 2, axial.shape[0] // 2
    dz = float(np.nanmedian(np.abs(np.diff(axial[:, mid_c]))))
    dx = float(np.nanmedian(np.abs(np.diff(lateral[mid_r]))))
    step = max(1, int(round(dx / max(dz, 1e-9) / 4)))       # a coarser axial grid (speed)
    m = np.asarray(window_mask, bool)
    edges = mask_outline(m, axial, lateral, step)
    if not edges:
        return None
    e = max(edges, key=len)
    seg = np.hypot(*np.diff(np.vstack([e, e[:1]]), axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    spacing = 0.25                                     # mm along the edge
    u = np.arange(0, s[-1], spacing)
    if u.size < 8:
        return None
    ec = np.vstack([e, e[:1]])
    xs = ndi.gaussian_filter1d(np.interp(u, s, ec[:, 0]), radius_mm / spacing, mode="wrap")
    zs = ndi.gaussian_filter1d(np.interp(u, s, ec[:, 1]), radius_mm / spacing, mode="wrap")
    ax_c, lat_c = axial[::step], lateral[::step]
    inside = inside_outline(xs, zs, lat_c, ax_c)
    samp = (dz * step, dx)
    mc = m[::step]
    reach = float(ndi.distance_transform_edt(~inside, sampling=samp)[mc].max()) if mc.any() else 0.0
    grown = ndi.distance_transform_edt(~inside, sampling=samp) <= reach + 0.3   # every window inside, rounded
    full = np.repeat(grown, step, axis=0)[:m.shape[0]]
    if avoid is not None:                              # off possible vessels / bright structures (with a 0.5 mm gap)
        av = np.asarray(avoid, bool)[::step]
        av = ndi.distance_transform_edt(~av, sampling=samp) <= 0.5
        full &= ~np.repeat(av, step, axis=0)[:m.shape[0]]
    full |= m                                          # every window inside
    lab, n = ndi.label(full)
    if n > 1:                                          # the piece holding the windows
        keep = np.bincount(lab[m].ravel(), minlength=n + 1)
        keep[0] = 0
        full = lab == int(np.argmax(keep))
    lines = mask_outline(full, axial, lateral, step)
    if not lines:
        return None
    return _thin(max(lines, key=len), OUTLINE_POINTS)


REGION_BAND_STEP = 0.1        # MHz: grid of the shared band's low edge tried by the region search


def _nan_median3(a: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Median of each window and its 8 neighbours (depth x blocks) over the windows in `keep` (NaN if none): the
    band edges with the speckle scatter of single windows smoothed out."""
    D, L = a.shape
    p = np.pad(np.where(keep, a, np.nan), 1, constant_values=np.nan)
    stack = np.stack([p[i:i + D, k:k + L] for i in range(3) for k in range(3)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(stack, axis=0)


def region_band(fl: np.ndarray, fh: np.ndarray, region: np.ndarray) -> tuple:
    """(low, high) MHz shared band of the region's windows, like the box search and the screen's check: the median
    band edge in each depth row, then the highest low edge / lowest high edge over the rows."""
    rows = np.nonzero(region.any(axis=1))[0]
    if rows.size == 0:
        return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = np.array([np.nanmedian(np.where(region[d], fl[d], np.nan)) for d in rows])
        hi = np.array([np.nanmedian(np.where(region[d], fh[d], np.nan)) for d in rows])
        return float(np.nanmax(lo)), float(np.nanmin(hi))


def _band_lows(edges, goods, min_bw_mhz: float) -> np.ndarray:
    """Low edges (MHz) to try: a REGION_BAND_STEP grid over the smoothed low edges of the passing windows, where a
    band min_bw_mhz wide can still fit under some window's high edge."""
    lows, highs = [], []
    for (fl, fh), g in zip(edges, goods):
        ok = g & np.isfinite(fl) & np.isfinite(fh)
        lows.append(fl[ok])
        highs.append(fh[ok])
    lows, highs = np.concatenate(lows), np.concatenate(highs)
    if lows.size == 0:
        return np.zeros(0)
    top = float(np.max(highs)) - min_bw_mhz
    start = np.floor(float(np.min(lows)) / REGION_BAND_STEP) * REGION_BAND_STEP
    return np.arange(start, top + 1e-9, REGION_BAND_STEP)


def _largest_region_for_bands(goods, edges, raw, lows, min_bw_mhz, anchor):
    """The largest region (best_region on the AND of goods) over the bands lo..lo + min_bw_mhz: each window must
    pass and its smoothed band (edges) cover the band; the region's own shared band (region_band, raw edges) must
    be at least min_bw_mhz wide. Ties: the wider band. Returns (region, band width) or (None, nan)."""
    best, best_key, seen, masks = None, (-1, -np.inf), set(), []
    for lo in lows:
        with np.errstate(invalid="ignore"):
            g = np.logical_and.reduce([gd & (fl <= lo + 1e-9) & (fh >= lo + min_bw_mhz - 1e-9)
                                       for gd, (fl, fh) in zip(goods, edges)])
        key = g.tobytes()
        if key in seen or not g.any():
            continue
        seen.add(key)
        masks.append(g)
    masks.sort(key=lambda m: -int(m.sum()))            # most passing windows first
    for g in masks:
        if int(g.sum()) < best_key[0]:                 # a region has at most this many windows: none can win now
            break
        region = best_region(g, anchor)
        if region is None:
            continue
        bws = [np.subtract(*region_band(fl, fh, region)[::-1]) for fl, fh in raw]
        bw = float(np.min(bws))
        if not (np.isfinite(bw) and bw > 0 and bw >= min_bw_mhz - 1e-9):
            continue
        k = (int(region.sum()), bw)
        if k > best_key:
            best, best_key = region, k
    return (best, best_key[1]) if best is not None else (None, np.nan)


def largest_region_per_frame(frame_fps: Sequence, ref_fp, axial, lateral, level_db: float,
                             vessel_masks: Optional[Sequence] = None, vessel_limit: float = 0.0,
                             depth_range_cm: Optional[tuple] = None, bright_masks: Optional[Sequence] = None,
                             bright_limit: float = 0.0, anchor_mm: Optional[tuple] = None,
                             min_size_mm: Optional[tuple] = None, same_region: bool = False, progress=None,
                             cancelled=None, min_bw_mhz: float = 0.0,
                             edge_db: Optional[float] = None, exclude_masks: Optional[Sequence] = None,
                             wall_masks: Optional[Sequence] = None) -> dict:
    """Irregular Automatic ROI: on each frame (same_region: one region passing on every frame), the largest region of
    connected passing windows (best_region: one continuous run per depth row, so no vessel inside), containing the
    window at the clicked point if anchor_mm is given, as a smooth outline just outside the windows (region_outline).
    Shared band: every band min_bw_mhz wide (low edge on a REGION_BAND_STEP grid) is tried; a window takes part if
    its band, smoothed over its neighbours (speckle), covers it; the largest region whose own shared band is at
    least min_bw_mhz wide wins.
    Returns the dict of largest_roi_per_frame, its FrameROI.box_mm being a ("shape", x mm, z mm) spec, plus
    "windows_outline": {frame index: stair-step polylines of the region's windows}."""
    from engines.qus.quantus.seg_loading.correlation_length.roi import (
        check_sector_roi, roi_from_spec, used_windows_mask,
    )
    t_start = time.perf_counter()
    if vessel_limit <= 0:                              # none allowed: also keep VESSEL_BUFFER_MM away from them
        vessel_masks = buffer_vessels(vessel_masks, axial, lateral)
    prep = _prepare(frame_fps, ref_fp, axial, lateral, level_db, vessel_masks, bright_masks, full_windows=True)
    F, z_range = prep["F"], _z_range(prep, depth_range_cm)
    if vessel_limit <= 0:                              # never directly below a possible vessel
        exclude_masks = _with_shadows(exclude_masks, vessel_masks, prep, frame_fps, z_range, wall_masks, F)
    _add_outline(prep, frame_fps, ref_fp, edge_db, exclude_masks)   # also off the edge / ring-down zones,
    #                                                  below possible vessels, e.g. above the liver capsule limit
    s0 = frame_fps[0]
    # possible vessels: none inside the region's windows (vessel_limit) and, none allowed, the region never directly
    # below one (its shadow is in exclude_masks, with the 1 mm buffer)
    vmasks = None if vessel_masks is None else [np.asarray(vm, bool) for vm in vessel_masks]
    anchor = None
    if anchor_mm is not None:
        ar, al = _anchor_index(prep, anchor_mm)
        h, bs, nl = prep["half"], prep["bstart"], prep["nl"]
        rows_ok = np.nonzero((prep["brow"] - h <= ar) & (prep["brow"] + h >= ar))[0]
        blocks_ok = np.nonzero((bs <= al) & (bs + nl - 1 >= al))[0]
        anchor = [(int(d), int(b)) for d in rows_ok for b in blocks_ok]
    goods = [_good_windows(prep, j, vessel_limit, bright_limit, z_range) for j in range(F)]
    # a shared band at least min_bw_mhz wide: the region search runs for each band that wide, on the windows whose
    # (neighbour-smoothed) band covers it, and keeps the largest region - a single per-window target band split
    # homogeneous tissue into speckle-sized holes, and stopped regions where attenuation narrows the band
    raw = [(np.asarray(prep["FL"][j], float), np.asarray(prep["FH"][j], float)) for j in range(F)]
    edges = [(_nan_median3(fl, goods[j]), _nan_median3(fh, goods[j])) for j, (fl, fh) in enumerate(raw)]
    min_bw = max(float(min_bw_mhz), 0.0)
    shape = np.asarray(axial).shape
    zone = system_zones(ref_fp, edge_db).mask(shape) if (edge_db is not None and ref_fp is not None) else None
    # the windows' rectangles (as _good_windows): to find the windows lying entirely inside a drawn outline
    h_, bs_, nl_ = prep["half"], prep["bstart"], prep["nl"]
    n_s, n_l = shape
    one_b, one_d = np.ones((1, bs_.size), int), np.ones((prep["brow"].size, 1), int)
    wr0 = np.clip(prep["brow"] - h_, 0, n_s - 1)[:, None] * one_b
    wr1 = np.clip(prep["brow"] + h_, 0, n_s - 1)[:, None] * one_b
    wc0 = one_d * np.clip(bs_, 0, n_l - 1)[None, :]
    wc1 = one_d * np.clip(bs_ + nl_ - 1, 0, n_l - 1)[None, :]
    step_rows = float(np.median(np.diff(prep["brow"]))) if prep["brow"].size > 1 else 1.0
    overlap_rows = int(np.ceil((2 * h_ + 1) / max(step_rows, 1.0)))     # depth rows a window overlaps
    from scipy.ndimage import binary_dilation
    enclose = np.ones((2 * overlap_rows + 1, 3), bool)   # region windows that can enclose a window: these rows / blocks

    def outline_for(region, frames_k, accept=None):
        """Smooth outline of the region's windows, kept off what is not usable on these frames."""
        wmask = used_windows_mask(s0, region, shape)
        avoid = None                         # same region: off every frame's vessels / bright structures
        for k in frames_k:
            # the smooth outline reaches ~1 mm past its windows: keep that off what is not usable too
            # (red, the probe's edge / ring-down zones, not checked), not only off vessels
            zk = zone
            if exclude_masks is not None and exclude_masks[k] is not None:     # e.g. above the capsule limit
                zk = np.asarray(exclude_masks[k], bool) if zk is None else (zk | np.asarray(exclude_masks[k], bool))
            out = ~checked_masks(s0, prep["U"][k], shape, 1, zk)[1]
            avoid = out if avoid is None else (avoid | out)
        for masks in (vmasks, bright_masks):  # (the vessels and bright structures themselves)
            if masks is not None:
                for k in frames_k:
                    avoid |= np.asarray(masks[k], bool)
        outline, stairs = region_outline(wmask, axial, lateral, avoid, accept)
        return None if outline is None else (outline, stairs)

    def failing_windows(roi, frames_k) -> np.ndarray:
        """The windows that turn the ROI's depth rows red on the screen (check_sector_roi, as the screen runs it) on
        any of these frames: the screen counts every window lying entirely inside the drawn outline, not only the
        region's, and a row also needs its averaged spectrum to clear the usable level. In a failing row: its
        windows that are not usable, or all its windows inside when each is usable but their average is not."""
        inside = _rect_shares(_integral(~np.asarray(roi.rf_mask, bool)), wr0, wr1, wc0, wc1) <= 0.0
        bad = np.zeros(inside.shape, bool)
        for k in frames_k:
            check_sector_roi(prep["inters"][k], roi, require_all_blocks=True, full_windows=True)
            b = roi.band
            if b is None:
                continue
            ru = np.asarray(b.row_usable, bool)
            for r in np.asarray(b.rows)[~ru]:
                unusable = inside[r] & ~np.asarray(prep["U"][k][r], bool)
                bad[r] |= unusable if unusable.any() else inside[r]
            if ru.all() and min_bw > 0 and not (np.isfinite(b.bw_mhz) and b.bw_mhz >= min_bw - 1e-9):
                # every row usable but the shared band (rows' averaged spectra) narrower than the minimum: the rows
                # that set its low and high edges go (usually the deepest, where attenuation narrows the band)
                lo = np.where(ru, np.asarray(b.f_low_row, float), -np.inf)
                hi = np.where(ru, np.asarray(b.f_high_row, float), np.inf)
                for i in {int(np.nanargmax(lo)), int(np.nanargmin(hi))}:
                    r = int(np.asarray(b.rows)[i])
                    bad[r] |= inside[r]
        return bad

    s_depth = (prep["axial"] >= float(np.nanmin(s0.block_z))) & (prep["axial"] <= float(np.nanmax(s0.block_z)))

    def shares_ok(m, frames_k) -> bool:
        """The ROI's possible-vessel / bright-structure share within the limits, as the screen computes it (vessels
        inside the evaluated depths)."""
        n = max(int(m.sum()), 1)
        for k in frames_k:
            if vmasks is not None and (vmasks[k] & s_depth & m).sum() / n > vessel_limit + 1e-9:
                return False
            if bright_masks is not None and (np.asarray(bright_masks[k], bool) & m).sum() / n > bright_limit + 1e-9:
                return False
            if exclude_masks is not None and exclude_masks[k] is not None and (np.asarray(exclude_masks[k], bool)
                                                                                  & m).any():
                return False                       # e.g. above the liver capsule limit
        return True

    def search(g, frames_k):
        lows = _band_lows([edges[k] for k in frames_k], [g] * len(frames_k), min_bw)
        return _largest_region_for_bands([g] * len(frames_k), [edges[k] for k in frames_k],
                                         [raw[k] for k in frames_k], lows, min_bw, anchor)[0]

    def solve(good, frames_k):
        """The largest region and its outline that passes the screen's check: the region's windows are usable, but
        their outline (overlapping windows plus the smoothing margin) can enclose a window that is not; then the
        region windows around it are left out and the search runs again (REGION_REPAIR_TRIES times at most)."""
        g = np.asarray(good, bool).copy()
        for _try in range(REGION_REPAIR_TRIES + 1):
            region = search(g, frames_k)
            if region is None:
                return None, "no region"
            last = {}

            def passes(o):                         # the outline passes the screen's check (else: why, kept)
                roi = roi_from_spec(axial, lateral, _outline_spec(o))
                last["bad"] = failing_windows(roi, frames_k)
                # and it takes in no more possible vessel / bright structure than allowed (the screen's share: an edge
                # pixel at 0% is red), nothing below a vessel or above the capsule limit (exclude_masks)
                return not last["bad"].any() and shares_ok(roi.rf_mask, frames_k)

            res = outline_for(region, frames_k, passes)   # a tighter rounding / the windows' own edge if needed
            if res is not None:
                return (region,) + res, ""
            bad = last.get("bad")
            if bad is None or not bad.any():
                return None, "no outline"
            log.log(TIMING, "region search: %d window(s) inside the outline fail the screen's check; leaving out "
                     "the windows around them and searching again", int(bad.sum()))
            g &= ~binary_dilation(bad, structure=enclose)
        return None, "repair"

    found, why, outlines = {}, {}, {}
    shared = solve(np.logical_and.reduce(goods), list(range(F))) if same_region else None
    for j in range(F):
        if cancelled is not None and cancelled():
            return None
        res, fail = shared if same_region else solve(goods[j], [j])
        if res is None:
            why[j] = ("no connected passing windows" + (" containing the point" if anchor is not None else "")
                      + f" (usable, a shared band at least {min_bw:.1f} MHz wide, no possible vessel / bright "
                        "structure in them, none directly below a possible vessel, inside the outline and "
                      "search depths)"
                      + ("; its outline kept taking in depth rows that are not usable or too narrow a band"
                         if fail == "repair" else "")
                      + _shadow_note(prep.get("shadows"), prep, frame_fps, j))
        else:
            region, outline, stairs = res
            spec = _outline_spec(outline)
            roi = roi_from_spec(axial, lateral, spec)
            d_mm = float(outline[:, 1].max() - outline[:, 1].min())
            w_mm = float(outline[:, 0].max() - outline[:, 0].min())
            if min_size_mm is not None and (d_mm < min_size_mm[0] or w_mm < min_size_mm[1]):
                why[j] = (f"the largest region ({d_mm / 10:.1f} x {w_mm / 10:.1f} cm) is smaller than the minimum "
                          f"({min_size_mm[0] / 10:.1f} x {min_size_mm[1] / 10:.1f} cm)")
            else:
                lo, hi = region_band(raw[j][0], raw[j][1], region)
                bw = hi - lo
                pw = float(np.nanmin(prep["P"][j][region])) if region.any() else np.nan
                found[j] = FrameROI(frame=j, box_mm=spec, size_cm=(d_mm / 10, w_mm / 10), rows=roi.rows,
                                    lines=roi.lines, bw_mhz=bw, power_db=pw, vessel_share=0.0, bright_share=0.0,
                                    scale=1.0)
                outlines[j] = [max(stairs, key=len)] if stairs else []   # the outer edge only
        if progress is not None:
            progress((j + 1) / F, {"found": sorted(found), "frames": F, "size_cm": (0.0, 0.0), "step": j + 1,
                                   "steps": F})
    log.log(TIMING, "region search: done in %.2f s, region on %d of %d frames", time.perf_counter() - t_start,
            len(found), F)
    return {"frames": found, "why_none": why, "sizes_tried": 1, "max_size_mm": None,
            "min_size_mm": min_size_mm, "windows_outline": outlines}
