"""Quick spectrum check of an ROI: the sample spectrum averaged over the ROI's beam lines (one window over
the ROI's depth range on each line -- a fan / rectangle: the same depths on every line; a drawn shape:
only the depths inside it on each line, segments) and the reference phantom's at the same depths and
lines (averaged over its frames), with the band where both stay 10 dB above their noise floor
(find_bw_edges, the Guided ROI band-edge rule) and its overlap.

Any of the spectrum estimators of the window grid (multitaper, Hann, Welch, rectangular; power_spectrum_mtm)."""

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

from engines.qus.quantus.seg_loading.correlation_length.first_pass import ABOVE_NOISE_DB, find_bw_edges
from engines.qus.quantus.seg_loading.power_spectrum_mtm.estimators import make_estimator

MAX_REFERENCE_FRAMES = 20     # reference frames averaged (evenly spread over all phantom frames)
MIN_SAMPLES = 16              # shortest depth range (RF samples) a spectrum is computed over
MAX_SAMPLE_COLUMNS = 1200     # sample lines averaged at most (evenly spread; the mean spectrum barely changes)
MAX_REFERENCE_COLUMNS = 3000  # reference lines x frames averaged at most


@dataclass
class QuickSpectra:
    freq_mhz: np.ndarray
    sample_db: np.ndarray            # dB re its own peak
    reference_db: np.ndarray
    sample_edges: Tuple[float, float]
    reference_edges: Tuple[float, float]
    band: Tuple[float, float]        # overlap (MHz); NaN, NaN if none
    thresholds_db: Tuple[float, float]   # band-edge level of each (dB re its peak)
    method: str
    rows: Tuple[int, int]
    lines: Tuple[int, int]
    n_reference_frames: int
    above_noise_db: float = ABOVE_NOISE_DB
    info: dict = field(default_factory=dict, repr=False)
    noise_floors_db: Tuple[float, float] = (np.nan, np.nan)   # noise floor of each (dB re its peak)

    @property
    def valid(self) -> bool:
        return bool(np.isfinite(self.band[0]) and np.isfinite(self.band[1]) and self.band[1] > self.band[0])


def _mean_spectrum(block: np.ndarray, method: str, fs_mhz: float, nfft: int) -> np.ndarray:
    """Mean one-sided spectrum of the columns of block (n_samples, n_columns)."""
    est = make_estimator(method, block.shape[0])
    return np.asarray(est(block, fs_mhz, nfft), float).mean(axis=1)


def inside_segments(mask: np.ndarray, min_len: int = MIN_SAMPLES) -> list:
    """(line, first row, last row) of every run of mask (samples x lines) along each beam line at least min_len
    samples long: the depths of a drawn ROI on each line."""
    out = []
    m = np.asarray(mask, bool)
    for line in np.nonzero(m.any(axis=0))[0]:
        col = np.r_[False, m[:, line], False].astype(np.int8)
        d = np.diff(col)
        for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1):
            if b - a + 1 >= min_len:
                out.append((int(line), int(a), int(b)))
    return out


def segments_mask(segments, shape) -> np.ndarray:
    m = np.zeros(shape, bool)
    for line, a, b in segments:
        m[a:b + 1, line] = True
    return m


def quick_spectra(sample_rf: np.ndarray, reference_frames: np.ndarray, rows: Sequence[int] = None,
                  lines: Sequence[int] = None, fs_mhz: float = 0.0, method: str = "hann",
                  above_noise_db: float = ABOVE_NOISE_DB, avoid_freq: Sequence[float] = (),
                  segments: Optional[Sequence[Tuple[int, int, int]]] = None,
                  passband: Optional[dict] = None) -> QuickSpectra:
    """sample_rf: one RF frame (samples, lines); reference_frames: (frames, samples, lines); rows / lines: RF sample
    and beam-line range of the ROI (inclusive), or segments: (line, first row, last row) per beam line (a drawn ROI:
    the depths inside it on each line). The reference uses the same rows (cut to its depth) and lines."""
    smp = np.asarray(sample_rf)
    ref = np.asarray(reference_frames)
    if ref.ndim == 2:
        ref = ref[None]
    if segments is None:
        r0, r1 = sorted(int(v) for v in rows)
        l0, l1 = sorted(int(v) for v in lines)
        segments = [(line, r0, r1) for line in range(l0, l1 + 1)]
    h = min(smp.shape[0], ref.shape[1])
    segs = [(int(l), int(a), int(min(b, h - 1))) for l, a, b in segments
            if l < min(smp.shape[1], ref.shape[2]) and min(b, h - 1) - a + 1 >= MIN_SAMPLES]
    if not segs:
        raise ValueError("the ROI is too shallow for a spectrum (or deeper than the reference)")
    if len(segs) > MAX_SAMPLE_COLUMNS:                           # evenly spread subset (speed: the multitaper)
        segs = [segs[i] for i in np.unique(np.linspace(0, len(segs) - 1, MAX_SAMPLE_COLUMNS).round().astype(int))]
    nfft = max(512, 1 << int(np.ceil(np.log2(2 * max(b - a + 1 for _l, a, b in segs)))))
    n_ref = max(1, min(MAX_REFERENCE_FRAMES, ref.shape[0], MAX_REFERENCE_COLUMNS // len(segs)))
    pick = np.unique(np.linspace(0, ref.shape[0] - 1, n_ref).round().astype(int))
    by_rows: dict = {}                                            # same depths -> one call over all their lines
    for l, a, b in segs:
        by_rows.setdefault((a, b), []).append(l)
    s_sum = p_sum = 0.0
    for (a, b), ls in by_rows.items():
        s_sum = s_sum + _mean_spectrum(smp[a:b + 1][:, ls], method, fs_mhz, nfft) * len(ls)
        blk = ref[pick][:, a:b + 1][:, :, ls]                      # (frames, samples, lines)
        blk = blk.transpose(1, 0, 2).reshape(b - a + 1, -1)       # (samples, frames * lines)
        p_sum = p_sum + _mean_spectrum(blk, method, fs_mhz, nfft) * len(ls)
    s, p = s_sum / len(segs), p_sum / len(segs)
    r0, r1s = min(a for _l, a, _b in segs), max(b for _l, _a, b in segs)
    l0, l1s = min(l for l, _a, _b in segs), max(l for l, _a, _b in segs)
    f = np.arange(nfft // 2 + 1) * fs_mhz / nfft
    edges, thr, floors, infos = [], [], [], {}
    for name, ps in (("sample", s), ("reference", p)):
        peak = float(np.nanmax(ps)) if np.any(ps > 0) else 1.0
        lo, hi, info = find_bw_edges(ps / peak, f, above_noise_db=above_noise_db, avoid_freq=avoid_freq,
                                     passband=passband)    # band-pass filtered RF: bands inside its passband
        edges.append((float(lo), float(hi)))
        thr.append(float(info["threshold_db"]))
        floors.append(float(info["noise_floor_db"]))
        infos[name] = info
    lo, hi = max(edges[0][0], edges[1][0]), min(edges[0][1], edges[1][1])
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        lo = hi = np.nan
    with np.errstate(divide="ignore"):
        s_db = 10 * np.log10(s / np.nanmax(s))
        p_db = 10 * np.log10(p / np.nanmax(p))
    return QuickSpectra(f, s_db, p_db, edges[0], edges[1], (lo, hi), (thr[0], thr[1]), method, (r0, r1s), (l0, l1s),
                        int(pick.size), above_noise_db, infos, (floors[0], floors[1]))


def tile_windows(mask: np.ndarray, n_ax: int, n_lines: int, step_ax: int, step_lines: int) -> list:
    """Top-left (row, line) of every n_ax x n_lines window, on a grid of step_ax x step_lines, lying entirely inside
    mask (samples x lines): rectangular windows fitted inside a drawn ROI (a stair-step inside its outline)."""
    m = np.asarray(mask, bool)
    if not m.any() or n_ax > m.shape[0] or n_lines > m.shape[1]:
        return []
    integ = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.int64)
    integ[1:, 1:] = m.cumsum(0).cumsum(1)
    rows_any, lines_any = np.nonzero(m.any(axis=1))[0], np.nonzero(m.any(axis=0))[0]
    r_starts = np.arange(rows_any.min(), rows_any.max() - n_ax + 2, max(1, step_ax))
    l_starts = np.arange(lines_any.min(), lines_any.max() - n_lines + 2, max(1, step_lines))
    if r_starts.size == 0 or l_starts.size == 0:
        return []
    r0, l0 = np.meshgrid(r_starts, l_starts, indexing="ij")
    r1, l1 = r0 + n_ax, l0 + n_lines
    total = integ[r1, l1] - integ[r0, l1] - integ[r1, l0] + integ[r0, l0]
    ok = total == n_ax * n_lines
    return [(int(r), int(l)) for r, l in zip(r0[ok], l0[ok])]


def tiles_mask(tiles, n_ax: int, n_lines: int, shape) -> np.ndarray:
    m = np.zeros(shape, bool)
    for r, l in tiles:
        m[r:r + n_ax, l:l + n_lines] = True
    return m


def quick_spectra_tiles(sample_rf: np.ndarray, reference_frames: np.ndarray, tiles, n_ax: int, n_lines: int,
                        fs_mhz: float, method: str = "hann", above_noise_db: float = ABOVE_NOISE_DB,
                        avoid_freq: Sequence[float] = (), passband: Optional[dict] = None) -> QuickSpectra:
    """quick_spectra over rectangular windows (tile_windows): each window's lines are one column each (n_ax
    samples); the sample and reference spectra are the mean over every window's lines (the reference at the same
    rows and lines, over its frames)."""
    smp = np.asarray(sample_rf)
    ref = np.asarray(reference_frames)
    if ref.ndim == 2:
        ref = ref[None]
    tiles = [(r, l) for r, l in tiles if r + n_ax <= min(smp.shape[0], ref.shape[1])
             and l + n_lines <= min(smp.shape[1], ref.shape[2])]
    if not tiles:
        raise ValueError("no analysis window fits inside the ROI - draw a larger ROI")
    segments = [(l + j, r, r + n_ax - 1) for r, l in tiles for j in range(n_lines)]
    q = quick_spectra(smp, ref, fs_mhz=fs_mhz, method=method, above_noise_db=above_noise_db, avoid_freq=avoid_freq,
                      segments=segments, passband=passband)
    return q
