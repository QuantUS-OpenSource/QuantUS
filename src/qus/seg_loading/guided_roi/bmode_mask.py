"""Dark-region detection on the B-mode: the possible-vessel guide of the Guided / Automatic / Manual ROI screens.

DarkVesselMap works on the native RF grid with sizes in speckle sizes (speckle_size_mm) and a thin oriented
line filter, so thin vessels are found as well as round ones.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal.windows import hamming


# ------------------------------------------------------------------------------- vessel guide (native grid)
def speckle_size_mm(bmode_db, axial_mm) -> float:
    """Axial speckle size (mm): FWHM of the axial intensity autocorrelation over 10-50 % of the depth, each beam
    line normalised on its own and the median taken over lines. (Averaging the raw autocorrelations let lines
    through a bright structure, e.g. the diaphragm, dominate: the size nearly doubled on such frames.)"""
    I = 10.0 ** (np.asarray(bmode_db, dtype=float) / 10.0)
    ax = np.asarray(axial_mm, dtype=float)
    H, W = I.shape
    dz = float(np.nanmedian(np.abs(np.diff(ax[:, W // 2]))))
    seg = I[int(0.1 * H):max(int(0.5 * H), int(0.1 * H) + 16)]
    seg = seg - seg.mean(axis=0, keepdims=True)
    F = np.fft.rfft(seg, n=2 * seg.shape[0], axis=0)
    acl = np.fft.irfft(np.abs(F) ** 2, axis=0)[:seg.shape[0] // 2]
    ac = np.median(acl / np.maximum(acl[:1], 1e-30), axis=1)
    k = int(np.argmax(ac < 0.5))
    fw = 2 * (k - 1 + (ac[k - 1] - 0.5) / max(ac[k - 1] - ac[k], 1e-12)) * dz if k > 0 else 0.1
    return float(np.clip(fw, 2 * dz, 2.0))


class DarkVesselMap:
    """Possible vessels: regions darker than the tissue around them, found on the native RF grid.

    Unlike generate_mask_from_bmode (pixel kernels on a resampled square grid), every size here is in mm, so
    the non-square RF grid (e.g. 0.013 mm axial x 0.13 mm lateral) is used as is. Sizes scale with the
    axial speckle size measured on the image (FWHM of the intensity autocorrelation; ~0.11 mm on an L20
    liver, ~0.45 mm on C3), so the same settings work for every probe:
      1. intensity / background, background = depth profile (mean of the central half of the lines, bright
         outliers > 5 x left out, smoothed over profile_mm) x per-line gain (median over depth, smoothed
         over 2 mm; takes out the darkening towards the array edges);
      2. mean of that ratio along a thin line (default 9 x 2.5 speckle sizes, ~1.0 x 0.3 mm on L20) at
         n_angles orientations; the darkest
         orientation is kept. A vessel is long and thin, so averaging along it keeps its contrast while the
         speckle averages out (a 0.36 mm, -6.5 dB vessel stays visible; a square box would blur it);
      3. mask(threshold_db, min_area_mm2): response below the threshold, regions smaller than the minimum
         area (default 25 speckle sizes squared, ~0.3 mm^2 on L20) dropped.
    The response is computed once (~0.2 s); mask() only thresholds, so a slider can drive it.
    Curvilinear arrays: the line spacing grows with depth, so the filter runs in depth bands with the
    band's own spacing.
    """

    LENGTH_SPECKLES, WIDTH_SPECKLES, AREA_SPECKLES2 = 9.0, 2.5, 25.0
    NEAR_FIELD_FRAC = 0.06

    def __init__(self, bmode_db, axial_mm, lateral_mm, length_mm: float = None, width_mm: float = None,
                 n_angles: int = 12, profile_speckles: float = 18.0, local_mm: tuple = (10.0, 25.0),
                 keep_bright_db: float = 3.0, keep_dark_db: float = 5.0,
                 speckle_mm: float = None):
        from scipy.signal import fftconvolve
        b = np.asarray(bmode_db, dtype=float)
        ax = np.asarray(axial_mm, dtype=float)
        lat = np.asarray(lateral_mm, dtype=float)
        I = 10.0 ** (b / 10.0)
        H, W = I.shape
        dz = float(np.nanmedian(np.abs(np.diff(ax[:, W // 2]))))
        dx_row = np.nanmean(np.hypot(np.diff(lat, axis=1), np.diff(ax, axis=1)), axis=1)    # line spacing
        self.pixel_area = (dz * dx_row)[:, None] * np.ones((1, W))

        # axial speckle size: given (e.g. measured once on the reference phantom: the same size for every
        # frame), else measured on this image (speckle_size_mm)
        self.speckle_mm = float(speckle_mm) if speckle_mm else speckle_size_mm(b, ax)
        length_mm = self.LENGTH_SPECKLES * self.speckle_mm if length_mm is None else length_mm
        width_mm = self.WIDTH_SPECKLES * self.speckle_mm if width_mm is None else width_mm
        self.length_mm, self.width_mm = length_mm, width_mm
        profile_mm = profile_speckles * self.speckle_mm
        axial_step_mm = self.speckle_mm / 2

        def odd(n):
            n = max(1, int(round(n)))
            return n if n % 2 else n + 1

        # 1. background: depth profile x line gain
        c = slice(W // 4, 3 * W // 4)
        win = hamming(odd(profile_mm / dz))
        keep = np.ones_like(I, dtype=bool)
        for _ in range(4):
            v = keep[:, c]
            n = v.sum(axis=1)
            sa = np.where(n > 0, (I[:, c] * v).sum(axis=1) / np.maximum(n, 1), 0.0)
            prof = np.convolve(sa, win, "same") / np.maximum(np.convolve((n > 0).astype(float), win, "same"), 1e-12)
            keep = I < 5.0 * prof[:, None]
        prof = np.maximum(prof, 1e-30)[:, None]
        # tissue depths, not deep noise
        gain = np.median((I / prof)[int(0.05 * H):max(int(0.5 * H), int(0.05 * H) + 16)], axis=0)
        gain = ndi.uniform_filter1d(gain, odd(2.0 / float(np.nanmedian(dx_row))), mode="nearest")
        gain = np.maximum(gain / np.median(gain), 1e-6)
        ratio = I / (prof * gain[None, :])

        # 2. darkest oriented line mean, axially averaged to ~axial_step_mm first (speed)
        f = max(1, int(round(axial_step_mm / dz)))
        Hd = -(-H // f)
        pad = np.vstack([ratio, np.repeat(ratio[-1:], Hd * f - H, axis=0)])
        rd = pad.reshape(Hd, f, W).mean(axis=1)
        dzd = dz * f
        dx_d = np.r_[dx_row, np.repeat(dx_row[-1:], Hd * f - H)].reshape(Hd, f).mean(axis=1)
        best = np.full(rd.shape, np.inf)
        # depth bands with near-constant line spacing (one band for a linear array)
        edges = [0]
        for i in range(1, Hd):
            if abs(dx_d[i] / dx_d[edges[-1]] - 1) > 0.15:
                edges.append(i)
        edges.append(Hd)

        # 1b. local background: the depth profile is one number per depth, so a large bright structure across
        # part of a depth (e.g. the diaphragm / liver capsule) or other tissue below it makes the liver at those
        # depths look dark. Divide by the local mean over local_mm (axial x lateral, 10 x 25 mm: anatomy sized,
        # not speckle sized, so a vessel does not set its own background; shorter in depth to follow the near
        # field and attenuation), leaving out
        # bright structures (> keep_bright_db above the background after a small smoothing, widened by that
        # smoothing so their blurred edges are left out too) and very dark regions (> keep_dark_db below).
        # Means are normalised by the in-image part of each window (no padding at the image edges).
        def box(arr, size):
            return ndi.uniform_filter(arr, size=size, mode="constant", cval=0.0)

        if local_mm:
            (wz, wx), ws = local_mm, 4 * self.speckle_mm
            lo_k, hi_k = 10 ** (-keep_dark_db / 10), 10 ** (keep_bright_db / 10)
            mg = int(np.ceil(wz / 2 / dzd)) + 1
            bg = np.ones_like(rd)
            plain_bg = np.ones_like(rd)
            kept = np.zeros_like(rd)
            for a, e in zip(edges[:-1], edges[1:]):
                dx = float(np.mean(dx_d[a:e]))
                lo, hi = max(0, a - mg), min(Hd, e + mg)
                sub = rd[lo:hi]
                ones = np.ones_like(sub)
                small, big = (odd(ws / dzd), odd(ws / dx)), (odd(wz / dzd), odd(wx / dx))
                sm = box(sub, small) / np.maximum(box(ones, small), 1e-12)
                nb = np.maximum(box(ones, big), 1e-12)
                # start from the local geometric mean (log domain): a plain mean is pulled up by a bright band
                b_ = np.exp(box(np.log(np.maximum(sm, 1e-30)), big) / nb)
                for _ in range(4):
                    bright = ndi.binary_dilation(sm > hi_k * b_, structure=np.ones(small, dtype=bool))
                    keep = (~bright & (sm > lo_k * b_)).astype(float)
                    den = box(keep, big) / nb
                    num = box(sub * keep, big) / nb
                    b_ = np.where(den > 0.2, num / np.maximum(den, 1e-12), b_)
                bg[a:e] = b_[a - lo:e - lo]
                plain_bg[a:e] = (box(sub, big) / nb)[a - lo:e - lo]
                kept[a:e] = den[a - lo:e - lo]
            # leaving out the brighter pixels biases the background low by about the same factor everywhere in
            # ordinary tissue: rescale so it matches the plain local mean there, i.e. where nearly every pixel
            # of the window was kept (no bright band or dark region near), one median over the image
            q = plain_bg / np.maximum(bg, 1e-30)
            sel = kept >= np.quantile(kept, 0.75)
            bg = bg * float(np.nanmedian(q[sel]))
            rd = rd / np.maximum(bg, 1e-30)
            self.background = np.repeat(bg, f, axis=0)[:H]
        self._norm = np.repeat(rd, f, axis=0)[:H]          # intensity / background on the RF grid (edge test)
        valley = np.full(rd.shape, np.inf)
        margin = int(np.ceil(length_mm / 2 / dzd)) + 1
        for a, e in zip(edges[:-1], edges[1:]):
            dx = float(np.mean(dx_d[a:e]))
            lo, hi = max(0, a - margin), min(Hd, e + margin)
            sub = rd[lo:hi]
            hz, hx = int(np.ceil(length_mm / 2 / dzd)), int(np.ceil(length_mm / 2 / dx))
            oz, ox = np.meshgrid(np.arange(-hz, hz + 1) * dzd, np.arange(-hx, hx + 1) * dx, indexing="ij")
            ones = np.ones_like(sub)
            for th in np.linspace(0.0, np.pi, n_angles, endpoint=False):
                u = ox * np.cos(th) + oz * np.sin(th)
                v = -ox * np.sin(th) + oz * np.cos(th)
                half_w = max(width_mm / 2, 0.5 * np.hypot(dx * np.sin(th), dzd * np.cos(th)))   # >= one pixel
                along = np.abs(u) <= length_mm / 2
                k = (along & (np.abs(v) <= half_w)).astype(float)
                kf1 = (along & (v > half_w) & (v <= 3 * half_w)).astype(float)       # strip on one side
                kf2 = (along & (v < -half_w) & (v >= -3 * half_w)).astype(float)     # and on the other
                m = fftconvolve(sub, k, mode="same") / np.maximum(fftconvolve(ones, k, mode="same"), 1e-9)
                mf = np.minimum(  # darker than BOTH sides (not just next to a bright band)
                    fftconvolve(sub, kf1, mode="same") / np.maximum(fftconvolve(ones, kf1, mode="same"), 1e-9),
                    fftconvolve(sub, kf2, mode="same") / np.maximum(fftconvolve(ones, kf2, mode="same"), 1e-9))
                best[a:e] = np.minimum(best[a:e], m[a - lo:e - lo])
                valley[a:e] = np.minimum(valley[a:e], (m / np.maximum(mf, 1e-30))[a - lo:e - lo])
        resp = 10.0 * np.log10(np.maximum(best, 1e-12))
        self.response_db = np.repeat(resp, f, axis=0)[:H]                  # back on the RF grid
        # valley: darkest centre line / the strips right beside it (a lumen between bright walls, e.g. a
        # portal vein, is only a little darker than the area around it but much darker than its walls)
        self.valley_db = np.repeat(10.0 * np.log10(np.maximum(valley, 1e-12)), f, axis=0)[:H]
        self._dz, self._dx = dz, float(np.nanmedian(dx_row))
        # near field: the background cannot be estimated next to the transducer face (reverberation, the
        # dark zone under the lens): leave out the top NEAR_FIELD_FRAC of the imaging depth
        self._near = ax < self.NEAR_FIELD_FRAC * float(np.nanmax(ax))

    EDGE_SPECKLES = 3.0

    def mask(self, threshold_db: float = -6.0, min_area_mm2: float = None, valley_db: float = None,
             edge_db: float = 3.0):
        """Possible vessels:
          - darkest line mean below threshold_db relative to the local background, OR darkest line below
            valley_db (default: threshold_db or -6 dB, whichever is stricter; it is noisier, so it does not
            loosen with the slider) relative to the strips on both sides (lumen between walls);
          - regions of at least min_area_mm2 (default 25 speckle sizes squared);
          - regions with a sharp edge: the ring just outside (3 speckle sizes) is at least edge_db brighter
            than the region (a vessel wall), which drops broad gradual darkening (shadowing, near field)."""
        if min_area_mm2 is None:
            min_area_mm2 = self.AREA_SPECKLES2 * self.speckle_mm ** 2
        if valley_db is None:
            valley_db = min(threshold_db, -6.0)
        m = ((self.response_db < threshold_db) | (self.valley_db < valley_db)) & ~self._near
        lab, k = ndi.label(m)
        if k == 0:
            return m
        idx = np.arange(1, k + 1)
        area = ndi.sum(self.pixel_area, lab, index=idx)
        keep = area >= min_area_mm2
        if edge_db is not None and keep.any():
            dist, (ri, ci) = ndi.distance_transform_edt(lab == 0, sampling=(self._dz, self._dx), return_indices=True)
            ring = (lab == 0) & (dist <= self.EDGE_SPECKLES * self.speckle_mm)
            owner = np.where(ring, lab[ri, ci], 0)
            inside = ndi.mean(self._norm, lab, index=idx)
            outside = ndi.mean(self._norm, owner, index=idx)
            with np.errstate(divide="ignore", invalid="ignore"):
                step = 10 * np.log10(outside / inside)
            keep &= ~(step < edge_db)
        return np.r_[False, keep][lab]

    BRIGHT_SMOOTH_SPECKLES = 6.0
    BRIGHT_AREA_SPECKLES2 = 200.0

    def bright_mask(self, threshold_db: float = 6.0, min_area_mm2: float = None):
        """Bright structures (e.g. the diaphragm, the liver capsule): regions whose intensity, smoothed over
        BRIGHT_SMOOTH_SPECKLES speckle sizes, is at least threshold_db above the local tissue background (the same
        background as the vessel check, which leaves bright structures out), larger than min_area_mm2 (default
        200 speckle sizes squared: much larger than a vessel wall or a bright speckle)."""
        if min_area_mm2 is None:
            min_area_mm2 = self.BRIGHT_AREA_SPECKLES2 * self.speckle_mm ** 2
        n = self.BRIGHT_SMOOTH_SPECKLES * self.speckle_mm
        size = (max(1, int(round(n / self._dz))) | 1, max(1, int(round(n / self._dx))) | 1)
        sm = ndi.uniform_filter(self._norm, size=size, mode="nearest")
        m = (sm > 10 ** (threshold_db / 10)) & ~self._near
        lab, k = ndi.label(m)
        if k == 0:
            return m
        area = ndi.sum(self.pixel_area, lab, index=np.arange(1, k + 1))
        return np.r_[False, area >= min_area_mm2][lab]
