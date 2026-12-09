"""Review the cine frames checked with the drawn ROI and choose which to analyse (Guided ROI screen)."""

from typing import Callable, Optional

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSpinBox,
    QSplitter, QTabBar, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from .common import BG, MUTED, SPEC_CMAP, TEXT, UNUSABLE, USABLE, depth_lim, style_axes

ROI_YELLOW = "#ffd84d"
VESSEL = "#3fe0ff"
BRIGHT = "#ff9f1a"
POINT = "#39ff6a"

ACCEPTED = "#3ddc84"
COLUMNS = ["Use", "Frame", "Status", "Reason", "ROI band\n(MHz)", "Bandwidth\n(MHz)", "Peak above\nnoise (dB)",
           "Rows\nusable", "Possible\nvessel (%)"]
REASON_COL = 3
TIPS = {
    "Peak above\nnoise (dB)": "Sample spectrum peak above the noise floor, weakest ROI depth row (the usable "
                              "signal slider's measure; a row is usable from noise floor + the slider value)",
    "Rows\nusable": "ROI depth rows usable / all ROI depth rows",
    "Possible\nvessel (%)": "Share of the ROI that is possible vessel",
    "Reason": "Why a frame is not accepted",
    "ROI size\n(cm)": "This frame's ROI, depth x width (Automatic ROI: each frame has its own)",
}
SIZE_COLUMN = "ROI size\n(cm)"
GROUP_COLUMN = "Group"
GROUP_MIN_OVERLAP = 0.9       # frames in a position group: every pair of ROIs overlaps at least this much (IoU)
TIPS[GROUP_COLUMN] = ("Accepted frames whose ROIs all overlap each other by at least "
                      f"{GROUP_MIN_OVERLAP:.0%} (area of overlap / area covered by both); 1 = the group with the "
                      "most frames. Frames in one group have a similar analysis position (e.g. the same breathing "
                      "phase).")


def roi_overlap(rects) -> np.ndarray:
    """Pairwise overlap (intersection / union) of ROIs given as (first sample, last sample, first line, last
    line) on the RF grid."""
    R = np.asarray(rects, dtype=float)
    def inter(a, b):
        return np.clip(np.minimum(R[:, b][:, None], R[:, b][None]) - np.maximum(R[:, a][:, None], R[:, a][None]) + 1,
                       0, None)
    i = inter(0, 1) * inter(2, 3)
    area = (R[:, 1] - R[:, 0] + 1) * (R[:, 3] - R[:, 2] + 1)
    return i / (area[:, None] + area[None] - i)


def position_groups(status: dict, min_overlap: float = GROUP_MIN_OVERLAP) -> dict:
    """{frame: group} for the accepted frames with an ROI: complete-linkage clusters, so every pair of ROIs in a
    group overlaps by at least min_overlap. Groups are numbered by size (1 = most frames)."""
    frames = sorted(f for f, v in status.items() if v.get("ok") and v.get("rect"))
    if len(frames) < 2:
        return {f: 1 for f in frames}
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    d = 1.0 - roi_overlap([status[f]["rect"] for f in frames])
    np.fill_diagonal(d, 0.0)
    lab = fcluster(linkage(squareform(np.clip(d, 0, 1), checks=False), "complete"), t=1.0 - min_overlap,
                   criterion="distance")
    members = {}
    for f, g in zip(frames, lab):
        members.setdefault(g, []).append(f)
    order = sorted(members, key=lambda g: (-len(members[g]), members[g][0]))
    return {f: i + 1 for i, g in enumerate(order) for f in members[g]}


def frame_reason(info: dict, vessel_limit_pct: float = 0.0) -> str:
    """Why a frame is not accepted ("" if it is): rows not usable, no / too narrow a shared band, ROI in the probe's
    edge / ring-down zone, vessel over the limit."""
    if info.get("ok"):
        return ""
    if info.get("no_roi"):
        why = info.get("why")
        return f"no ROI: {why}" if why else "no ROI found that passes"
    out = []
    rows, rows_ok = info.get("rows", 0), info.get("rows_ok", 0)
    if rows == 0:
        out.append("no power-check blocks in the ROI")
    elif rows_ok < rows:
        n = rows - rows_ok
        out.append(f"{n} depth row{'' if n == 1 else 's'} not usable")
    bw = info.get("bw")
    if rows and (bw is None or not np.isfinite(bw)):
        out.append("no shared band")
    elif rows and info.get("min_bw") and bw < info["min_bw"] - 1e-9:
        out.append(f"shared band {bw:.2f} < {info['min_bw']:g} MHz")
    if info.get("zone_over"):
        z = info.get("zone") or 0.0
        out.append(f"{'<1%' if z < 0.01 else f'{100 * z:.0f}%'} in the probe edge / ring-down zone")
    if info.get("cap_over"):
        c = info.get("cap") or 0.0
        out.append(f"{'<1%' if c < 0.01 else f'{100 * c:.0f}%'} above the liver capsule limit")
    sh = info.get("share")
    if sh is not None and sh > vessel_limit_pct / 100 + 1e-9:
        pct = "<1%" if sh < 0.005 else f"{100 * sh:.0f}%"
        out.append(f"possible vessel {pct} > {vessel_limit_pct:g}%")
    return "; ".join(out) or "not accepted"


class _NumItem(QTableWidgetItem):
    """Sorts by its number, not its text (blank = lowest)."""

    def __init__(self, text: str, value: Optional[float]):
        super().__init__(text)
        self._v = -np.inf if value is None or not np.isfinite(value) else float(value)
        self.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

    def __lt__(self, other):
        return self._v < getattr(other, "_v", -np.inf)


def frame_score(info: dict) -> tuple:
    """Ranking for "Select best": accepted first, then the ROI bandwidth (wider band), then the sample's power
    margin (dB above the band level, lowest ROI row). The reference is the same for every frame, so only the
    sample's numbers tell frames apart."""
    def num(v):
        return v if v is not None and np.isfinite(v) else -np.inf
    return (bool(info.get("ok")), num(info.get("bw")), num(info.get("p_s")))


class FrameReviewDialog(QDialog):
    """status: {frame: {ok, share, lo, hi, bw, p_s, p_r, rows_ok, rows}} (0-based frames);
    selected: frames ticked at the start; show_frame(frame) shows a frame on the main screen;
    numbers: original cine number of each frame (shown instead of position + 1)."""

    def _num(self, f: int) -> int:
        """Original cine number (1-based) of frame position f."""
        numbers = getattr(self, "_numbers", None)
        return numbers[f] if numbers is not None and 0 <= f < len(numbers) else f + 1

    def __init__(self, status: dict, n_frames: int, selected=None, show_frame: Callable[[int], None] = None,
                 checking: str = "", parent=None, rule: str = "no possible vessel", vessel_limit_pct: float = 0.0,
                 preview: Optional[Callable[[int], Optional[dict]]] = None,
                 common_size: Optional[Callable[[list], Optional[dict]]] = None, numbers=None):
        super().__init__(parent)
        self._numbers = list(numbers) if numbers is not None else None   # original cine number of each frame
        self.setWindowTitle("Review frames")
        self.resize(1750, 820)
        self._preview = preview
        self._common_size = common_size                # Automatic ROI: per-frame ROIs -> one size for the ticked
        # frames with their own ROIs (Automatic ROI, or a Guided ROI moved on some frames): only when the ROIs differ
        self._per_frame = len({tuple(v["rect"]) for v in status.values() if v.get("rect")}) > 1
        self._columns = COLUMNS + ([SIZE_COLUMN, GROUP_COLUMN] if self._per_frame else [])
        self._groups = position_groups(status) if self._per_frame else {}
        self._best_note = ""
        self._vessel_limit_pct = vessel_limit_pct
        self._status, self._n = status, n_frames
        self._show_frame = show_frame
        self._selected = set(selected)
        lay = QVBoxLayout(self)
        n_ok = sum(1 for v in status.values() if v.get("ok"))
        each = "each frame's own ROI" if self._per_frame else "same ROI on each"
        intro = QLabel(f"Frames checked with the {'ROI found on each frame' if self._per_frame else 'drawn ROI'}: "
                       f"<b style='color:{ACCEPTED}'>{n_ok}</b> of {n_frames} "
                       f"accepted (all ROI depth rows usable, {rule}).{checking}<br>"
                       f"<span style='color:{MUTED}'>Select the frames to analyse in the Use column ({each}). "
                       "Click a row to show that frame; click a column header to sort.</span>")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        top = QHBoxLayout()
        n_bad = len(status) - n_ok
        self._tabs = QTabBar()                         # which frames the table lists
        self._tabs.addTab(f"Accepted ({n_ok})")
        self._tabs.addTab(f"Not accepted ({n_bad})")
        self._tabs.setToolTip("Accepted: every ROI depth row usable and possible vessel within the limit. "
                              "Not accepted: the frames that fail, to see why (rows usable, vessel %).")
        self._tabs.currentChanged.connect(lambda _i: self._on_tab())
        top.addWidget(self._tabs)
        self._update_tabs()
        top.addSpacing(16)
        # one choice: Best (N frames, options on a second row) or Passing (all accepted); the selection follows it
        from PyQt6.QtWidgets import QButtonGroup, QRadioButton
        top.addWidget(QLabel("Select:"))
        self._mode_best = QRadioButton("Best")
        self._mode_pass = QRadioButton("Passing")
        self._mode_best.setToolTip("The N accepted frames with the widest ROI band, then the strongest sample "
                                   "signal" + (" (optionally from one similar position group)" if self._per_frame
                                               else ""))
        self._mode_pass.setToolTip("Every accepted frame")
        self._modes = QButtonGroup(self)
        self._modes.addButton(self._mode_best)
        self._modes.addButton(self._mode_pass)
        top.addWidget(self._mode_best)
        top.addWidget(self._mode_pass)
        top.addStretch()
        if common_size is not None:
            same = QPushButton("Common size for selected frames")
            same.setToolTip("Shrink each selected frame's ROI about its centre to the smallest depth and the smallest "
                            "width among them, so every analysed frame uses the same ROI size; the frames are "
                            "checked again")
            same.clicked.connect(self._on_common_size)
            top.addWidget(same)

        self._best_opts = QWidget()                    # Best's options: their own row, shown only for Best
        bo = QHBoxLayout(self._best_opts)
        bo.setContentsMargins(0, 0, 0, 0)
        bo.addWidget(QLabel("Best:"))
        self._n_best = QSpinBox()
        self._n_best.setRange(1, max(1, n_frames))
        self._n_best.setValue(min(10, max(1, n_ok)))
        self._n_best.setSuffix(" frames")
        self._n_best.setKeyboardTracking(False)
        bo.addWidget(self._n_best)
        self._group_pick = self._match_pos = self._group_info = None
        if self._per_frame:                            # Automatic ROI: each frame has its own ROI position
            bo.addSpacing(12)
            self._match_pos = QCheckBox("Similar position:")
            self._match_pos.setChecked(True)
            self._match_pos.setToolTip("On: the N frames come from one similar position group (ROIs that all "
                                       "overlap by at least the min overlap). Off: the best N anywhere.")
            bo.addWidget(self._match_pos)
            self._group_pick = QComboBox()
            self._group_pick.setToolTip("Best group: the group with at least N frames whose best N have the widest "
                                        "band, then strongest signal. A group: the best N of that group (the table "
                                        "lists only it).")
            self._group_pick.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            self._fill_group_pick()
            bo.addWidget(self._group_pick)
            self._group_info = QLabel()                # the group in use: frames and depths
            self._group_info.setStyleSheet(f"color: {TEXT}; font-weight: bold;")
            bo.addWidget(self._group_info)
            bo.addSpacing(12)
            bo.addWidget(QLabel("min overlap"))
            self._overlap = QSpinBox()
            self._overlap.setRange(50, 100)
            self._overlap.setSingleStep(5)
            self._overlap.setValue(int(round(GROUP_MIN_OVERLAP * 100)))
            self._overlap.setSuffix(" %")
            self._overlap.setKeyboardTracking(False)
            self._overlap.setToolTip("Every pair of ROIs in a similar position group overlaps by at least this much "
                                     "(area of overlap / area covered by both). Higher: fewer, tighter groups.")
            bo.addWidget(self._overlap)
        bo.addSpacing(12)
        best_note = QLabel("best = widest ROI band, then strongest sample signal")
        best_note.setStyleSheet(f"color: {MUTED};")
        best_note.setToolTip("Among the accepted frames: the widest ROI band first (more usable frequencies), "
                             "then the largest sample power above the band level (the reference is the same "
                             "for every frame)")
        bo.addWidget(best_note)
        bo.addStretch()
        # the starting selection: Passing if it is every accepted frame (the screen's default), else no choice yet
        accepted = {f for f, v in status.items() if v.get("ok")}
        if self._selected == accepted:
            self._mode_pass.setChecked(True)
        self._best_opts.setVisible(self._mode_best.isChecked())
        self._mode_best.toggled.connect(self._on_mode)
        self._mode_pass.toggled.connect(self._on_mode)
        self._n_best.valueChanged.connect(lambda _v: self._reselect())
        if self._group_pick is not None:
            self._group_pick.currentIndexChanged.connect(lambda _i: self._reselect())
            self._overlap.valueChanged.connect(lambda _v: self._regroup())
            self._match_pos.toggled.connect(self._on_match_pos)
        lay.addLayout(top)
        lay.addWidget(self._best_opts)

        self._table = QTableWidget(0, len(self._columns))
        self._table.setHorizontalHeaderLabels(self._columns)
        for i, name in enumerate(self._columns):
            if name in TIPS:
                self._table.horizontalHeaderItem(i).setToolTip(TIPS[name])
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setStretchLastSection(True)
        if self._per_frame:                            # show Group next to Frame (visible on narrow windows)
            hdr = self._table.horizontalHeader()
            hdr.moveSection(hdr.visualIndex(self._columns.index(GROUP_COLUMN)), 2)
        self._table.itemChanged.connect(self._on_item_changed)
        self._table.currentCellChanged.connect(self._on_row)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self._table)
        if preview is not None:                        # the clicked frame: ROI on the B-mode + ROI spectra
            pane = QWidget()
            pl = QVBoxLayout(pane)
            pl.setContentsMargins(6, 0, 0, 0)
            self._pfig = Figure(facecolor=BG)
            self._pcanvas = FigureCanvas(self._pfig)
            pl.addWidget(self._pcanvas, 1)
            nav = QHBoxLayout()                        # step through the listed frames
            self._prev_btn, self._next_btn = QPushButton("◀"), QPushButton("▶")
            self._nav_label = QLabel()
            self._nav_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            for btn, d, tip in ((self._prev_btn, -1, "Previous frame in the list"),
                                (self._next_btn, 1, "Next frame in the list")):
                btn.setFixedWidth(48)
                fnt = btn.font()
                fnt.setPointSize(14)
                btn.setFont(fnt)
                btn.setToolTip(tip)
                btn.setAutoRepeat(True)
                btn.setAutoRepeatDelay(400)
                btn.setAutoRepeatInterval(300)
                btn.clicked.connect(lambda _c, d=d: self._step_row(d))
            nav.addWidget(self._prev_btn)
            nav.addWidget(self._nav_label, 1)
            nav.addWidget(self._next_btn)
            self._nav_ticked = QCheckBox("Selected frames only")
            self._nav_ticked.setChecked(True)
            self._nav_ticked.setToolTip("◀ ▶ cycle through the selected frames (from any tab); off, or "
                                        "nothing selected: step through the rows listed in the table")
            self._nav_ticked.toggled.connect(lambda _on: self._update_nav())
            pl.addWidget(self._nav_ticked)
            pl.addLayout(nav)
            split.addWidget(pane)
            split.setSizes([1150, 600])
        lay.addWidget(split, 1)

        bottom = QHBoxLayout()
        self._count = QLabel()
        bottom.addWidget(self._count)
        bottom.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        ok = QPushButton("Use selected frames")
        ok.setDefault(True)
        ok.clicked.connect(self._on_ok)
        bottom.addWidget(cancel)
        bottom.addWidget(ok)
        lay.addLayout(bottom)
        self._fill()
        if preview is not None and self._table.rowCount():
            self._table.selectRow(0)                   # preview the first listed frame
    # ------------------------------------------------------------------ table
    def _fill(self) -> None:
        t = self._table
        t.blockSignals(True)
        t.setSortingEnabled(False)
        tab = self._tabs.currentIndex()                # 0 accepted, 1 not accepted, 2 all
        frames = sorted(f for f, v in self._status.items()
                        if tab == 2 or (tab == 0 and v.get("ok")) or (tab == 1 and not v.get("ok")))
        g = getattr(self, "_listed_group", None)
        if tab == 0 and g is not None and self._mode_best.isChecked():   # Best from a group: list only it
            frames = [f for f in frames if self._groups.get(f) == g]
        self._update_tabs()
        t.setRowCount(len(frames))
        for r, f in enumerate(frames):
            v = self._status[f]
            use = _NumItem("", 1.0 if f in self._selected else 0.0)
            use.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            use.setCheckState(Qt.CheckState.Checked if f in self._selected else Qt.CheckState.Unchecked)
            use.setData(Qt.ItemDataRole.UserRole, f)
            t.setItem(r, 0, use)
            t.setItem(r, 1, _NumItem(str(self._num(f)), f))
            status = _NumItem("accepted" if v.get("ok") else "not accepted", 1.0 if v.get("ok") else 0.0)
            status.setForeground(Qt.GlobalColor.green if v.get("ok") else Qt.GlobalColor.red)
            t.setItem(r, 2, status)
            lo, hi, bw = v.get("lo"), v.get("hi"), v.get("bw")
            band_ok = lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi)
            reason = QTableWidgetItem(frame_reason(v, self._vessel_limit_pct) or "—")
            if not v.get("ok"):
                reason.setForeground(Qt.GlobalColor.red)
            t.setItem(r, 3, reason)                     # next to Status: stays visible beside the preview
            t.setItem(r, 4, _NumItem(f"{lo:.2f} - {hi:.2f}" if band_ok else "none", lo if band_ok else None))
            t.setItem(r, 5, _NumItem(f"{bw:.2f}" if bw is not None and np.isfinite(bw) else "-", bw))
            p = v.get("peak")
            t.setItem(r, 6, _NumItem(f"{p:.1f}" if p is not None and np.isfinite(p) else "-", p))
            t.setItem(r, 7, _NumItem(f"{v.get('rows_ok', 0)} / {v.get('rows', 0)}",
                                     v.get("rows_ok", 0) / max(1, v.get("rows", 1))))
            sh = v.get("share")
            t.setItem(r, 8, _NumItem("off" if sh is None else ("<1" if 0 < sh < 0.005 else f"{100 * sh:.0f}"), sh))
            if self._per_frame:
                size = v.get("size")
                t.setItem(r, 9, _NumItem(f"{size[0]:.1f} × {size[1]:.1f}" if size else "none",
                                          size[0] * size[1] if size else None))
                g = self._groups.get(f)
                t.setItem(r, 10, _NumItem(str(g) if g else "—", g if g else 1e9))   # 1, 2, ... then none
        t.setColumnHidden(REASON_COL, tab == 0)         # accepted frames have no reason
        t.setSortingEnabled(True)
        t.sortItems(1, Qt.SortOrder.AscendingOrder)          # by frame number
        t.blockSignals(False)
        self._update_count()

    def _on_tab(self) -> None:
        """List the tab's frames and preview the first (the row index may not change, so draw it directly)."""
        self._fill()
        if self._preview is None:
            return
        if self._table.rowCount():
            self._table.blockSignals(True)
            self._table.selectRow(0)
            self._table.blockSignals(False)
            self._draw_preview(int(self._table.item(0, 0).data(Qt.ItemDataRole.UserRole)))
        else:
            self._pfig.clear()
            self._pcanvas.draw_idle()
        self._update_nav()

    def _update_tabs(self) -> None:
        n_ok = sum(1 for v in self._status.values() if v.get("ok"))
        g = getattr(self, "_listed_group", None)
        if g is not None and getattr(self, "_mode_best", None) is not None and self._mode_best.isChecked():
            n_g = sum(1 for f, v in self._status.items() if v.get("ok") and self._groups.get(f) == g)
            accepted = f"Accepted: group {g} ({n_g} of {n_ok})"     # only that group is listed
        else:
            accepted = f"Accepted ({n_ok})"
        for i, text in enumerate((accepted, f"Not accepted ({len(self._status) - n_ok})")):
            self._tabs.setTabText(i, text)

    def _on_common_size(self) -> None:
        frames = sorted(f for f in self._selected if self._status.get(f, {}).get("size"))
        if len(frames) < 2:
            self._count.setText(f"<span style='color:{UNUSABLE}'>Select at least two frames with an ROI</span>")
            return
        from PyQt6.QtWidgets import QApplication
        # a short text instead of a spinning wait cursor
        self._count.setText(f"Applying a common size to {len(frames)} ROIs...")
        QApplication.processEvents()
        new = self._common_size(frames)
        if not new:
            return
        self._status = new
        self._groups = position_groups(new, self._min_overlap())   # the ROIs changed
        self._fill_group_pick(keep=self._picked_group())
        row = self._table.currentRow()
        self._update_tabs()
        size = new.get(frames[0], {}).get("size")
        note = (f"  <span style='color:{ACCEPTED}'>Common size applied: the {len(frames)} selected ROIs are now "
                f"{size[0]:.1f} × {size[1]:.1f} cm (the smallest depth and width among them), checked "
                "again</span>" if size else "")
        self._set_selected(self._selected, note)
        if row >= 0 and self._table.rowCount():
            self._table.selectRow(min(row, self._table.rowCount() - 1))

    def _group_desc(self, g) -> str:
        """'11 frames · 1.2–4.9 cm deep' for similar position group g."""
        fs = [f for f, gg in self._groups.items() if gg == g]
        depths = [self._status[f]["depth_cm"] for f in fs if self._status[f].get("depth_cm")]
        where = (f" · {min(d[0] for d in depths):.1f}–{max(d[1] for d in depths):.1f} cm deep"
                 if depths else "")
        return f"{len(fs)} frame{'' if len(fs) == 1 else 's'}{where}"

    def _fill_group_pick(self, keep=None) -> None:
        """Best group / each group (short names; the frames and depths are in the item tooltip, the open list
        and the label beside the menu)."""
        cb = self._group_pick
        if cb is None:
            return
        cb.blockSignals(True)
        cb.clear()
        cb.addItem("Best group", "best")
        width = 0
        for g in sorted(set(self._groups.values())):
            desc = self._group_desc(g)
            cb.addItem(f"Group {g}  —  {desc}", g)   # the open list: frames and depths in full
            cb.setItemData(cb.count() - 1, desc, Qt.ItemDataRole.ToolTipRole)
            width = max(width, cb.fontMetrics().horizontalAdvance(f"Group {g}    {desc}"))
        cb.view().setMinimumWidth(width + 40)
        i = cb.findData(keep) if keep is not None else 0
        cb.setCurrentIndex(i if i >= 0 else 0)
        cb.blockSignals(False)

    def _update_group_info(self) -> None:
        if self._group_info is None:
            return
        g = getattr(self, "_listed_group", None)
        on = self._match_pos.isChecked()
        best = self._group_pick.currentData() == "best"    # a picked group already shows it in the menu
        self._group_info.setText(f"→ Group {g}: {self._group_desc(g)}" if (on and best and g is not None)
                                 else "")

    def _on_match_pos(self, on: bool) -> None:
        self._group_pick.setEnabled(on)
        self._overlap.setEnabled(on)
        self._reselect()

    def _min_overlap(self) -> float:
        return self._overlap.value() / 100 if getattr(self, "_overlap", None) is not None else GROUP_MIN_OVERLAP

    def _regroup(self) -> None:
        """New overlap threshold: group again; a picked group number may mean another group now -> Best group."""
        keep = self._picked_group()
        self._groups = position_groups(self._status, self._min_overlap())
        self._fill_group_pick(keep=keep if not isinstance(keep, int) else "best")
        self._fill()
        self._reselect()

    def _picked_group(self):
        """'best', None (no position matching) or a group number."""
        if self._group_pick is None or not self._match_pos.isChecked():
            return None
        return self._group_pick.currentData()

    def _on_mode(self, _on=None) -> None:
        self._best_opts.setVisible(self._mode_best.isChecked())
        self._reselect()

    def _reselect(self) -> None:
        """Apply the choice (Best with its options, or Passing) to the selection, and preview the first selected
        frame (the arrows then cycle through the selection)."""
        if self._mode_best.isChecked():
            self._select_best()
        elif self._mode_pass.isChecked():
            self._listed_group = None
            self._set_selected({f for f, v in self._status.items() if v.get("ok")})
        else:
            return
        if self._preview is not None and self._selected:
            self._show_frame_in_preview(min(self._selected))

    def _set_selected(self, frames: set, note: str = "") -> None:
        self._selected = set(frames)
        self._best_note = note                         # e.g. which position group Select best used
        self._update_group_info()
        self._fill()

    def _select_best(self) -> None:
        n = self._n_best.value()
        ok = [f for f, v in self._status.items() if v.get("ok")]
        best = lambda fs: sorted(fs, key=lambda f: frame_score(self._status[f]), reverse=True)
        note = ""
        picked = self._picked_group()
        self._listed_group = None                      # the group the table lists (None: every frame)
        if picked is not None and self._groups:
            members = {}
            for f, g in self._groups.items():
                members.setdefault(g, []).append(f)
            big = [g for g in members if len(members[g]) >= n]
            if isinstance(picked, int):                # the group chosen in the list
                g = picked
                if len(members.get(g, [])) < n:
                    note = (f"  <span style='color:{MUTED}'>(group {g} has {len(members.get(g, []))} "
                            "frames)</span>")
            elif big:                                  # the group whose best n frames score best
                def group_score(g):
                    top = best(members[g])[:n]
                    return (np.mean([frame_score(self._status[f])[1] for f in top]),
                            np.mean([frame_score(self._status[f])[2] for f in top]))
                g = max(big, key=group_score)
            else:                                      # none has n frames: the largest
                g = min(members)
                note = (f"  <span style='color:{MUTED}'>(the largest group has "
                                   f"{len(members[g])} frames)</span>")
            ok = members.get(g, [])
            self._listed_group = g
            note = f"  <span style='color:{MUTED}'>Similar Position Group {g}</span>" + note
        self._set_selected(set(best(ok)[:n]), note)

    def _on_item_changed(self, item) -> None:
        if item.column() != 0:
            return
        self._best_note = ""                           # ticked by hand
        f = item.data(Qt.ItemDataRole.UserRole)
        if item.checkState() == Qt.CheckState.Checked:
            self._selected.add(f)
        else:
            self._selected.discard(f)
        self._update_count()

    def _on_row(self, row, _col, _prev_row, _prev_col) -> None:
        item = self._table.item(row, 0) if row >= 0 else None
        if item is None:
            return
        f = int(item.data(Qt.ItemDataRole.UserRole))
        if self._preview is not None:
            self._draw_preview(f)
            self._update_nav()
        elif self._show_frame is not None:
            self._show_frame(f)

    def _nav_cycles_ticked(self) -> bool:
        return hasattr(self, "_nav_ticked") and self._nav_ticked.isChecked() and bool(self._selected)

    def _show_frame_in_preview(self, f: int) -> None:
        """Select f's row if the table lists it (that previews it), else preview f directly."""
        for r in range(self._table.rowCount()):
            if int(self._table.item(r, 0).data(Qt.ItemDataRole.UserRole)) == f:
                if r == self._table.currentRow():
                    self._draw_preview(f)
                    self._update_nav()
                else:
                    self._table.selectRow(r)
                return
        self._table.clearSelection()
        self._draw_preview(f)
        self._update_nav()

    def _step_row(self, d: int) -> None:
        """Previous / next frame: the ticked frames in a cycle (wrapping), or the rows listed in the table."""
        if self._nav_cycles_ticked():
            ticked = sorted(self._selected)
            cur = getattr(self, "_preview_frame", None)
            if cur in ticked:
                i = (ticked.index(cur) + d) % len(ticked)
            else:                                      # from a frame that is not ticked: the next ticked one
                after = [k for k, f in enumerate(ticked) if (f > cur if d > 0 else f < cur)] if cur is not None else []
                i = (after[0] if d > 0 else after[-1]) if after else (0 if d > 0 else len(ticked) - 1)
            self._show_frame_in_preview(ticked[i])
            return
        n = self._table.rowCount()
        if n == 0:
            return
        row = self._table.currentRow()
        self._table.selectRow(int(np.clip((row if row >= 0 else -1) + d, 0, n - 1)))

    def _update_nav(self) -> None:
        if not hasattr(self, "_nav_label"):
            return
        if self._nav_cycles_ticked():
            ticked = sorted(self._selected)
            cur = getattr(self, "_preview_frame", None)
            k = f"{ticked.index(cur) + 1} of {len(ticked)} selected" if cur in ticked else f"{len(ticked)} selected"
            self._nav_label.setText(k)
            self._prev_btn.setEnabled(len(ticked) > 1 or cur not in ticked)
            self._next_btn.setEnabled(len(ticked) > 1 or cur not in ticked)
            return
        n, row = self._table.rowCount(), self._table.currentRow()
        self._nav_label.setText(f"{row + 1} of {n} listed" if n and row >= 0 else "")
        self._prev_btn.setEnabled(row > 0)
        self._next_btn.setEnabled(0 <= row < n - 1)

    def _draw_preview(self, f: int) -> None:
        """Frame f: B-mode around the ROI (outline, possible vessels) and the ROI-averaged spectra."""
        self._preview_frame = f
        fig = self._pfig
        fig.clear()
        try:
            d = self._preview(f)
        except Exception as e:
            d, err = None, str(e)
        else:
            err = "no ROI on this frame" if self._status.get(f, {}).get("no_roi") else "not prepared yet"
        info = self._status.get(f, {})
        if d is None:
            fig.text(0.5, 0.5, f"Frame {self._num(f)}: preview {err}", color=MUTED, ha="center", va="center")
            self._pcanvas.draw_idle()
            return
        ok = bool(info.get("ok"))
        reason = frame_reason(info, self._vessel_limit_pct)
        group = f" · Similar Position Group {self._groups[f]}" if f in self._groups else ""
        title = f"Frame {self._num(f)}: {'accepted' if ok else 'not accepted'}{group}"
        fig.suptitle(title + (f"\n{reason}" if reason else ""), color=TEXT if ok else UNUSABLE, fontsize=10)
        if d.get("no_roi"):                            # no spectra to show: the frame fills the pane
            gs = fig.add_gridspec(1, 1, left=0.12, right=0.95, top=0.88, bottom=0.08)
        else:
            gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.45, left=0.14, right=0.86, top=0.88,
                                  bottom=0.08)
        ax = fig.add_subplot(gs[0])
        ax.pcolormesh(d["lateral"], d["axial"], d["bmode"], cmap="gray", vmin=-60, vmax=0, shading="nearest",
                      rasterized=True)
        if d.get("vessel") is not None and d["vessel"].any():
            ax.contourf(d["lateral"], d["axial"], d["vessel"].astype(float), [0.5, 1.5], colors=[VESSEL], alpha=0.25)
            ax.contour(d["lateral"], d["axial"], d["vessel"].astype(float), [0.5], colors=[VESSEL], linewidths=1.2)
        if d.get("bright") is not None and d["bright"].any():
            ax.contour(d["lateral"], d["axial"], d["bright"].astype(float), [0.5], colors=[BRIGHT], linewidths=1.0)
        if d.get("roi_x") is not None:
            ax.plot(d["roi_x"], d["roi_z"], color=ROI_YELLOW if ok else UNUSABLE, linewidth=2)
        if d.get("point") is not None:
            ax.plot([d["point"][0]], [d["point"][1]], linestyle="none", marker="+", markersize=9,
                    markeredgewidth=1.2, color=POINT)
        ax.set_aspect("equal", adjustable="box")
        bottom = bool(d.get("probe_at_bottom"))
        ax.set_xlim(float(np.nanmin(d["lateral"])), float(np.nanmax(d["lateral"])))
        ax.set_ylim(*depth_lim(float(np.nanmin(d["axial"])), float(np.nanmax(d["axial"])), bottom))
        style_axes(ax, "Whole frame" + ("" if d.get("roi_x") is None else " (ROI in red)") if d.get("whole")
                   else "B-mode around the ROI", "Lateral (cm)", "Depth (cm)")
        ax.set_facecolor("black")
        if d.get("no_roi"):                            # no ROI: nothing to average (the reason is in the title)
            self._pcanvas.draw_idle()
            return
        axs = fig.add_subplot(gs[1])
        b = d.get("band")
        if d.get("p_db") is not None:
            top = d["top"] if d.get("top") is not None else float(np.nanmax(d["p_db"]))
            mesh = axs.pcolormesh(d["freq"], d["depths"], d["p_db"], cmap=SPEC_CMAP, vmin=top - 60, vmax=top,
                                  shading="nearest", rasterized=True)
            cb = fig.colorbar(mesh, ax=axs, fraction=0.05, pad=0.02)
            cb.set_label(f"{d['source']} power (dB)", color=TEXT, fontsize=8)
            cb.ax.tick_params(colors=TEXT, labelsize=7)
            if b is not None:
                axs.plot(b.f_low_row, b.depths * 0.1, color=USABLE, linewidth=2)
                axs.plot(b.f_high_row, b.depths * 0.1, color=USABLE, linewidth=2)
                if np.isfinite(b.bw_mhz):
                    zt, zb = b.depths.min() * 0.1, b.depths.max() * 0.1
                    axs.plot([b.f_low_roi, b.f_high_roi, b.f_high_roi, b.f_low_roi, b.f_low_roi],
                             [zt, zt, zb, zb, zt], color="white", linewidth=2)
            depths = d["depths"]
            step = float(np.median(np.diff(depths))) if depths.size > 1 else 0.1
            axs.set_ylim(*depth_lim(float(depths.min()) - step, float(depths.max()) + step,
                                   bool(d.get("probe_at_bottom"))))
            if d.get("xmax"):
                axs.set_xlim(0, d["xmax"])
        band_txt = (f"{b.f_low_roi:.2f} - {b.f_high_roi:.2f} MHz ({b.bw_mhz:.2f} MHz)"
                    if b is not None and np.isfinite(b.bw_mhz) else "no shared band")
        style_axes(axs, f"ROI average: {band_txt}", "Frequency (MHz)", "Depth (cm)")
        axs.grid(False)
        self._pcanvas.draw_idle()

    def _update_count(self) -> None:
        n = len(self._selected)
        bad = sum(1 for f in self._selected if not self._status.get(f, {}).get("ok"))
        warn = f"  <span style='color:{UNUSABLE}'>({bad} not accepted)</span>" if bad else ""
        self._count.setText(f"<b>{n}</b> frame{'' if n == 1 else 's'} selected{warn}{self._best_note}")
        if hasattr(self, "_nav_label"):                # ticking changes the frames the arrows cycle through
            self._update_nav()

    def _on_ok(self) -> None:
        if not self._selected:
            self._count.setText(f"<span style='color:{UNUSABLE}'>Select at least one frame</span>")
            return
        self.accept()

    def selected_frames(self) -> list:
        return sorted(self._selected)
