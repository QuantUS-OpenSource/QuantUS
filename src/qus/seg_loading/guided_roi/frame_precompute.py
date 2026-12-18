"""Per-frame precompute for the Guided ROI screen, run in worker processes.

For each cine frame: the scan's first pass (power spectra, band edges per depth and block) and the possible-vessel
mask. The band-edge search is Python-heavy, so threads do not speed it up (the GIL); separate processes do. Each
task gets one RF frame (~1 MB); positions and settings are sent once per worker (initializer). No Qt imports here:
the workers are plain Python processes.
"""
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Callable, Iterable, Optional

import numpy as np

_G = {}


def _init(axial, lateral, first_pass_kw: dict, block_lines: int, vessel_thr: Optional[float],
          speckle_mm: Optional[float] = None) -> None:
    _G.update(axial=axial, lateral=lateral, kw=first_pass_kw, block_lines=block_lines, thr=vessel_thr,
              speckle_mm=speckle_mm)


def compute_frame(frame: int, rf_frame: np.ndarray, need_fp: bool, need_vessel: bool, need_bright: bool = False,
                  gain_db: Optional[np.ndarray] = None):
    """(frame, FirstPass or None, vessel mask or None, bright-structure mask or None) for one RF frame
    (samples, lines). The bright mask (Automatic ROI) does not depend on the vessel threshold. gain_db: the TGC the
    loader removed from this frame (dB per sample), put back for the vessel / bright masks (tuned on RF as
    recorded); the power check (first pass) uses the RF as given."""
    from engines.qus.quantus.seg_loading.correlation_length.first_pass import calc_first_pass
    fp = vm = bm = None
    if need_fp:
        fp = calc_first_pass(np.asarray(rf_frame)[None], _G["axial"], _G["lateral"],
                             block_lines=_G["block_lines"], **_G["kw"])
    need_vessel = need_vessel and _G["thr"] is not None
    if need_vessel or need_bright:
        from src.qus.seg_loading.guided_roi.bmode_mask import DarkVesselMap
        from src.qus.seg_loading.guided_roi.views.common import bmode_db, rf_as_recorded
        dm = DarkVesselMap(bmode_db(rf_as_recorded(rf_frame, gain_db)), _G["axial"], _G["lateral"],
                           speckle_mm=_G.get("speckle_mm"))
        vm = dm.mask(_G["thr"]) if need_vessel else None
        bm = dm.bright_mask() if need_bright else None
    return frame, fp, vm, bm


def n_workers() -> int:
    """Leave a core or two for the GUI; at most 6 (each worker holds its own copy of the positions)."""
    return max(1, min(6, (os.cpu_count() or 2) - 2))


def precompute_frames(rf_frames, todo: Iterable[tuple], axial, lateral, first_pass_kw: dict, block_lines: int,
                      vessel_thr: Optional[float], on_result: Callable, cancelled: Callable[[], bool],
                      speckle_mm: Optional[float] = None, gains_db=None) -> bool:
    """todo: (frame, need_fp, need_vessel[, need_bright]). gains_db: (frames, samples) TGC removed from each frame
    (image.rf_tgc_db), or None. on_result(frame, fp, vm, bm) is called as each
    frame finishes (in the calling thread). Returns False if cancelled. Raises if the worker processes
    cannot start."""
    todo = list(todo)
    with ProcessPoolExecutor(max_workers=n_workers(), initializer=_init,
                             initargs=(axial, lateral, first_pass_kw, block_lines, vessel_thr, speckle_mm)) as ex:
        pending = set()
        it = iter(todo)

        def submit_next():
            item = next(it, None)
            if item is not None:
                f, *needs = item
                needs = (list(needs) + [False] * 3)[:3]           # need_fp, need_vessel, need_bright
                gain = None if gains_db is None else np.asarray(gains_db)[f]
                pending.add(ex.submit(compute_frame, f, np.asarray(rf_frames[f]), *needs, gain))

        for _ in range(2 * n_workers()):              # a few tasks queued per worker, the rest as they finish
            submit_next()
        while pending:
            if cancelled():
                for fut in pending:
                    fut.cancel()
                ex.shutdown(wait=False, cancel_futures=True)
                return False
            done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            for fut in done:
                on_result(*fut.result())
                submit_next()
    return True
