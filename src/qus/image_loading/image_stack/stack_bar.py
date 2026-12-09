"""Bar shown above the cine frame selection and ROI pages while going through an image stack: which image this is,
its reference, how many are done / skipped / left, and Previous / Skip / Images... / Leave stack.
ReferenceChoiceDialog / resolve_reference: an image with no matching reference gets one chosen by hand (or is
skipped) when it is reached."""

import os
import re
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPen
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
    QListWidget, QListWidgetItem, QPushButton, QStyle, QStyledItemDelegate, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .stack import BY_USER, DONE, PENDING, SKIPPED, ImageStack

ACCENT = "rgb(90, 37, 255)"
STATUS_COLOUR = {DONE: "#3ddc84", SKIPPED: "#ffb347", PENDING: "#bdbdbd"}
STATUS_TEXT = {DONE: "done", SKIPPED: "skipped", PENDING: "to do"}
NO_REF_COLOUR = "#ff6b6b"
BAR_STYLE = f"""
QWidget#stackBar {{ background: rgb(30, 30, 46); border: 1px solid {ACCENT}; border-radius: 8px; }}
QLabel {{ color: white; background: transparent; }}
QPushButton {{ color: white; font-size: 13px; background: rgb(70, 70, 70); border-radius: 8px; padding: 5px 12px; }}
QPushButton:hover {{ background: rgb(95, 95, 95); }}
QPushButton:disabled {{ color: rgb(140, 140, 140); background: rgb(55, 55, 55); }}
"""


class StackListDialog(QDialog):
    """Every image of the stack with its status; double-click (or Go to) opens one."""

    def __init__(self, stack: ImageStack, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Images in the stack")
        self.resize(760, 560)
        self.chosen: Optional[int] = None
        lay = QVBoxLayout(self)
        c = stack.counts()
        lay.addWidget(QLabel(f"{stack.folder}\n{len(stack)} images: {c[DONE]} done, {c[SKIPPED]} skipped, "
                             f"{c[PENDING]} to do ({c['no reference']} without a matching reference).  "
                             f"Log: {stack.log_path.name}"))
        self._list = QListWidget()
        for i, e in enumerate(stack.entries):
            status = STATUS_TEXT[e.status] if e.reference or e.status != PENDING else "no reference"
            text = f"{i + 1:>4}.  [{status}]  {stack._key(e.path)}"
            if e.note or e.reference_problem:
                text += f"   ({e.note or e.reference_problem})"
            item = QListWidgetItem(text)
            item.setForeground(QColor(STATUS_COLOUR[e.status] if status != "no reference" else NO_REF_COLOUR))
            item.setToolTip("\n".join(t for t in (f"ROI: {e.roi_file}" if e.roi_file else "",
                                                   f"Reference: {e.reference_label} ({e.reference_by})"
                                                   if e.reference else "") if t))
            self._list.addItem(item)
        self._list.setCurrentRow(stack.index)
        self._list.itemDoubleClicked.connect(lambda _i: self._go())
        lay.addWidget(self._list)
        buttons = QDialogButtonBox()
        buttons.addButton("Go to image", QDialogButtonBox.ButtonRole.AcceptRole).clicked.connect(self._go)
        buttons.addButton(QDialogButtonBox.StandardButton.Close).clicked.connect(self.reject)
        lay.addWidget(buttons)

    def _go(self) -> None:
        self.chosen = self._list.currentRow()
        self.accept()


class StackBar(QWidget):
    """Image stack navigation above the ROI pages. The application controller does the loading and logging."""

    previous_requested = pyqtSignal()
    skip_requested = pyqtSignal(str)      # note (may be empty)
    jump_requested = pyqtSignal(int)      # stack index
    leave_requested = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("stackBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(BAR_STYLE)
        self._stack: Optional[ImageStack] = None
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 6, 12, 6)
        self._title = QLabel()
        self._title.setStyleSheet("font-size: 14px; font-weight: bold;")
        self._title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._status = QLabel()
        self._status.setStyleSheet("font-size: 13px;")
        lay.addWidget(self._title, 1)
        lay.addWidget(self._status)
        self._prev = QPushButton("Previous")
        self._prev.setToolTip("Go back to the image before this one")
        self._skip = QPushButton("Skip")
        self._skip.setToolTip("Leave this image without an ROI (marked skipped in the log, with an optional note) "
                              "and go to the next one")
        self._list = QPushButton("Images...")
        self._list.setToolTip("Every image of the stack with its status; open any of them")
        self._leave = QPushButton("Leave stack")
        self._leave.setToolTip("Stop going through the stack (what is done is kept in the log; choose the same "
                               "folder again to carry on where you left off)")
        for b in (self._prev, self._skip, self._list, self._leave):
            lay.addWidget(b)
        self._prev.clicked.connect(self.previous_requested.emit)
        self._skip.clicked.connect(self._on_skip)
        self._list.clicked.connect(self._on_list)
        self._leave.clicked.connect(self.leave_requested.emit)
        self._message = ""

    def set_stack(self, stack: Optional[ImageStack]) -> None:
        self._stack = stack
        self._message = ""
        self.refresh()

    def set_message(self, text: str) -> None:
        """A line after the counts (e.g. loading / could not load); empty to clear it."""
        self._message = text
        self.refresh()

    def set_busy(self, busy: bool) -> None:
        for b in (self._prev, self._skip, self._list):
            b.setEnabled(not busy)
        if not busy:
            self.refresh()

    def refresh(self) -> None:
        s = self._stack
        if s is None or not len(s):
            return
        e = s.current
        self._title.setText(f"Image stack: {s.index + 1} of {len(s)}  ·  {s._key(e.path)}")
        self._title.setToolTip(str(e.path))
        c = s.counts()
        colour = STATUS_COLOUR[e.status]
        here = f"<span style='color:{colour}'>this image: {STATUS_TEXT[e.status]}</span>"
        text = f"{here}  ·  {c[DONE]} done, {c[SKIPPED]} skipped, {c[PENDING]} to do"
        # the reference is not shown on the bar (only the sample); hover for its captures
        self._status.setToolTip("Reference captures:\n" + "\n".join(e.reference) if e.reference else "")
        if self._message:
            text += f"  ·  <span style='color:#ffb347'>{self._message}</span>"
        self._status.setText(text)
        self._prev.setEnabled(s.index > 0)

    def _on_skip(self) -> None:
        note, ok = QInputDialog.getText(self, "Skip image", "Why is this image skipped? (optional; kept in the log)")
        if ok:
            self.skip_requested.emit(note.strip())

    def _on_list(self) -> None:
        if self._stack is None:
            return
        dlg = StackListDialog(self._stack, self)
        if dlg.exec() and dlg.chosen is not None:
            self.jump_requested.emit(dlg.chosen)


# columns of the reference table: (header, settings keys shown in it)
_REF_COLUMNS = (
    ("Probe", ("probe",)),
    ("Frequency", ("transmit frequency",)),
    ("Depth", ("imaging depth",)),
    ("Focus", ("focal depth",)),
    ("TGC", ("tgc",)),
    ("Delay samples", ("delay samples",)),
    ("Receive filter", ("receive filter",)),
    ("Other", ("transmit pulse", "auto gain", "mla", "sampling rate")),
)
_OTHER_NAMES = {"transmit pulse": "pulse", "auto gain": "auto gain", "mla": "MLA", "sampling rate": "sampling"}
TOP_REFERENCE_SETS = 5
DIFF_BG, DIFF_FG = QColor(120, 30, 40), QColor(255, 210, 210)
IMAGE_BG = QColor(45, 45, 80)
DIALOG_STYLE = f"""
QDialog {{ background: rgb(36, 36, 40); }}
QLabel, QCheckBox {{ color: white; font-size: 13px; }}
QTableWidget {{ background: rgb(28, 28, 30); color: white; gridline-color: rgb(70, 70, 70); font-size: 13px;
               selection-background-color: rgb(60, 60, 150); selection-color: white; }}
QHeaderView::section {{ background: rgb(55, 55, 60); color: white; font-weight: bold; padding: 4px;
                        border: 0px; border-right: 1px solid rgb(80, 80, 80); }}
QPushButton {{ color: white; font-size: 13px; background: rgb(70, 70, 70); border-radius: 8px; padding: 6px 14px; }}
QPushButton:hover {{ background: rgb(95, 95, 95); }}
QPushButton#primary {{ background: {ACCENT}; }}
QPushButton#primary:hover {{ background: rgb(115, 70, 255); }}
QPushButton:disabled {{ color: rgb(140, 140, 140); background: rgb(55, 55, 55); }}
"""


def _trim(text) -> str:
    """'100.00mm' -> '100 mm', '5.00dB' -> '5 dB', '3.50 MHz' -> '3.5 MHz'."""
    t = re.sub(r"(\d+\.\d*?)0+(?=\D|$)", r"\1", str(text))
    t = re.sub(r"(\d)\.(?=\D|$)", r"\1", t)
    return re.sub(r"(\d)(mm|dB|MHz)", r"\1 \2", t)


def _cell_text(key: str, value) -> str:
    """A compact text for one rf.yml setting in the reference table."""
    if value is None:
        return "-"
    if key == "probe" and isinstance(value, dict):
        return str(value.get("version", "?"))
    if key == "tgc" and isinstance(value, list):     # [{'0.00mm': None, '5.00dB': None}, ...]
        return ", ".join(" ".join(_trim(k) for k in p) if isinstance(p, dict) else _trim(p) for p in value)
    if key == "receive filter" and isinstance(value, list):
        return "; ".join(f"{_trim(f.get('shallowfreq'))} → {_trim(f.get('deepfreq'))} by "
                         f"{_trim(f.get('filterdepth'))}" if isinstance(f, dict) else str(f) for f in value)
    if isinstance(value, bool):
        return "on" if value else "off"
    return _trim(value)


class _OutlineSelectionDelegate(QStyledItemDelegate):
    """The selected row keeps its cell colours (the red differences) and gets an accent outline instead of a fill."""

    def paint(self, painter, option, index):
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        option.state &= ~QStyle.StateFlag.State_Selected
        super().paint(painter, option, index)
        if selected:
            painter.save()
            painter.setPen(QPen(QColor(150, 120, 255), 3))
            r = option.rect.adjusted(0, 1, 0, -2)
            painter.drawLine(r.topLeft(), r.topRight())
            painter.drawLine(r.bottomLeft(), r.bottomRight())
            if index.column() == 0:
                painter.drawLine(r.topLeft(), r.bottomLeft())
            if index.column() == index.model().columnCount() - 1:
                painter.drawLine(r.topRight(), r.bottomRight())
            painter.restore()


class ReferenceChoiceDialog(QDialog):
    """No reference matches an image: a table of the image's settings and the closest reference sets (settings
    that differ from the image in red), to use one of them, choose reference files, or skip the image."""

    def __init__(self, stack: ImageStack, index: int, parent: Optional[QWidget] = None):
        from .reference_match import capture_settings
        super().__init__(parent)
        self.setWindowTitle("No matching reference")
        self.setStyleSheet(DIALOG_STYLE)
        self.resize(1250, 470)
        self.result_kind = "cancel"          # "reference" (self.captures) / "skip" / "cancel"
        self.captures: list = []
        self.note = ""
        e = stack.entries[index]
        try:
            self._settings = capture_settings(e.path)
            problem = ""
        except Exception as ex:
            self._settings = None
            problem = f"<br><span style='color:{NO_REF_COLOUR}'>The image's settings could not be read: {ex}</span>"
        self._sets = stack.library.ranked(self._settings) if (stack.library is not None and self._settings) else []
        folders = [str(rs.folder) for rs in self._sets]
        try:
            self._root = os.path.commonpath(folders) if len(folders) > 1 else os.path.dirname(folders[0])
        except (ValueError, IndexError):
            self._root = ""

        lay = QVBoxLayout(self)
        n = len(stack)
        unmatched = [i for i, x in enumerate(stack.entries) if not x.reference or i == index]
        position = unmatched.index(index) + 1
        head = QLabel(f"<span style='font-size:15px'><b>{stack._key(e.path)}</b></span> &nbsp; (needs a reference: "
                      f"{position} of {len(unmatched)})<br>{n - len(unmatched)} of the {n} images matched a reference "
                      f"automatically.{problem}<br><br>"
                      "Pick the reference set to use for it. Closest first; settings that differ from the image are "
                      "in <span style='color:#ff9b9b'><b>red</b></span> (depth and focus may differ by 1 mm, "
                      "frequency by 0.05 MHz). Or choose reference files, or skip the image.")
        head.setWordWrap(True)
        head.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(head)
        if self._root:
            root = QLabel(f"Reference sets in: {self._root}")
            root.setStyleSheet("color: rgb(180, 180, 180); font-size: 12px;")
            lay.addWidget(root)

        self._table = QTableWidget()
        self._table.setColumnCount(3 + len(_REF_COLUMNS))
        self._table.setHorizontalHeaderLabels(["Reference set", "Captures", "Differences"]
                                              + [h for h, _ in _REF_COLUMNS])
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setWordWrap(False)
        self._table.setItemDelegate(_OutlineSelectionDelegate(self._table))
        self._table.itemDoubleClicked.connect(lambda _i: self._use())
        self._table.itemSelectionChanged.connect(self._update_buttons)
        lay.addWidget(self._table, 1)

        self._show_all = QCheckBox(f"Show all {len(self._sets)} reference sets")
        self._show_all.setVisible(len(self._sets) > TOP_REFERENCE_SETS)
        self._show_all.toggled.connect(self._fill)
        lay.addWidget(self._show_all)

        row = QHBoxLayout()
        row.addStretch(1)
        skip = QPushButton("Skip this image")
        skip.clicked.connect(self._skip)
        files = QPushButton("Choose reference files...")
        files.clicked.connect(self._choose_files)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self._use_btn = QPushButton("Use selected reference")
        self._use_btn.setObjectName("primary")
        self._use_btn.setDefault(True)
        self._use_btn.clicked.connect(self._use)
        for b in (skip, files, cancel, self._use_btn):
            row.addWidget(b)
        lay.addLayout(row)
        self._fill()

    # ------------------------------------------------------------------ table
    @staticmethod
    def _item(text: str, tip: str = "", differs: bool = False, image: bool = False) -> QTableWidgetItem:
        it = QTableWidgetItem(text)
        if tip:
            it.setToolTip(tip)
        if image:
            it.setFlags(Qt.ItemFlag.ItemIsEnabled)          # the image row cannot be selected
            it.setBackground(IMAGE_BG)
            f = it.font()
            f.setBold(True)
            it.setFont(f)
        elif differs:
            it.setBackground(DIFF_BG)
            it.setForeground(DIFF_FG)
        return it

    def _settings_cells(self, r: int, settings: dict, image: bool) -> None:
        from .reference_match import setting_matches
        from engines.qus.quantus.image_loading.utc_loaders.clarius_rf.parser import _setting_text
        for c, (_h, keys) in enumerate(_REF_COLUMNS, start=3):
            differing = [] if image else [k for k in keys if not setting_matches(k, self._settings, settings)]
            if len(keys) == 1:
                text = _cell_text(keys[0], settings.get(keys[0]))
            elif image:
                text = ", ".join(f"{_OTHER_NAMES[k]} {_cell_text(k, settings.get(k))}" for k in keys
                                 if settings.get(k) is not None)
            else:
                text = ", ".join(f"{_OTHER_NAMES[k]} {_cell_text(k, settings.get(k))}" for k in differing) or "same"
            tip = "\n".join(f"{k}: {_setting_text(settings.get(k))}" for k in keys)
            self._table.setItem(r, c, self._item(text, tip, bool(differing), image))

    def _shown_sets(self) -> list:
        return self._sets if self._show_all.isChecked() else self._sets[:TOP_REFERENCE_SETS]

    def _fill(self) -> None:
        sets = self._shown_sets()
        self._table.clearContents()
        self._table.setRowCount(1 + len(sets))
        for c in range(3):
            self._table.setItem(0, c, self._item("This image" if c == 0 else "", image=True))
        if self._settings:
            self._settings_cells(0, self._settings, image=True)
        for r, rs in enumerate(sets, start=1):
            try:
                name = os.path.relpath(rs.folder, self._root) if self._root else str(rs.folder)
            except ValueError:
                name = str(rs.folder)
            self._table.setItem(r, 0, self._item(name, "\n".join(str(c) for c in rs.captures)))
            self._table.setItem(r, 1, self._item(str(len(rs.captures))))
            nd = len(rs.differences)
            self._table.setItem(r, 2, self._item(str(nd), "\n".join(rs.differences), nd > 0))
            self._settings_cells(r, rs.settings, image=False)
        self._table.resizeColumnsToContents()
        self._table.horizontalHeader().setStretchLastSection(True)
        if sets:
            self._table.selectRow(1)
        self._update_buttons()

    def _selected_set(self):
        rows = {i.row() for i in self._table.selectedItems()}
        sets = self._shown_sets()
        r = min(rows) if rows else -1
        return sets[r - 1] if 1 <= r <= len(sets) else None

    def _update_buttons(self) -> None:
        self._use_btn.setEnabled(self._selected_set() is not None)

    # ------------------------------------------------------------------ choices
    def _use(self) -> None:
        rs = self._selected_set()
        if rs is not None:
            self.result_kind, self.captures = "reference", [str(c) for c in rs.captures]
            self.note = "reference chosen by hand; differs in: " + "; ".join(rs.differences)
            self.accept()

    def _choose_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Reference file(s) for this image", self._root,
                                                "Clarius RF (*_rf.raw *.tar)")
        if files:
            self.result_kind, self.captures = "reference", files
            self.note = "reference files chosen by hand"
            self.accept()

    def _skip(self) -> None:
        self.result_kind = "skip"
        self.accept()


def resolve_reference(parent: Optional[QWidget], stack: ImageStack, index: int) -> str:
    """Make sure image index has a reference before it is loaded: "ok" (it has / one was chosen), "skipped"
    (the user skipped it: logged) or "cancel" (nothing changed)."""
    if not stack.needs_reference(index):
        return "ok"
    dlg = ReferenceChoiceDialog(stack, index, parent)
    dlg.exec()
    if dlg.result_kind == "reference":
        stack.set_reference(dlg.captures, index=index, note=dlg.note)
        return "ok"
    if dlg.result_kind == "skip":
        stack.mark_skipped("no matching reference: " + stack.entries[index].reference_problem, index=index)
        return "skipped"
    return "cancel"
