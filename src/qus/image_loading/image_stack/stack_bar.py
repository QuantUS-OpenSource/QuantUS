"""Bar shown above the cine frame selection and ROI pages while going through an image stack: which image this is,
its reference, how many are done / skipped / left, back / forward arrows and Skip / Images... / Leave stack.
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
QPushButton#navArrow {{ font-size: 22px; font-weight: bold; padding: 0px 12px 3px 12px; }}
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
        lay.addWidget(QLabel(f"{stack.folder}\n{n_images(len(stack))}: {c[DONE]} done, {c[SKIPPED]} skipped, "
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


START_STYLE = f"""
QDialog {{ background: rgb(36, 36, 40); }}
QLabel {{ color: white; background: transparent; font-size: 15px; }}
QLabel#title {{ font-size: 21px; font-weight: 600; }}
QLabel#path, QLabel#hint {{ color: #bdbdbd; font-size: 13px; }}
QLabel#section {{ color: #bdbdbd; font-size: 13px; font-weight: 600; letter-spacing: 1px; }}
QFrame#tile {{ background: rgb(50, 50, 56); border-radius: 10px; }}
QLabel#tileNumber {{ font-size: 28px; font-weight: 600; }}
QLabel#tileLabel {{ color: #bdbdbd; font-size: 13px; }}
QPushButton {{ color: white; font-size: 15px; background: rgb(70, 70, 70); border-radius: 8px; padding: 9px 20px; }}
QPushButton:hover {{ background: rgb(95, 95, 95); }}
QPushButton#primary {{ background: {ACCENT}; font-weight: 600; }}
QPushButton#primary:hover {{ background: rgb(115, 70, 255); }}
"""
OK_COLOUR = "#3ddc84"
WARN_COLOUR = "#ffb347"


def n_images(n: int) -> str:
    """'1 image' / '3 images'."""
    return f"{n} image" if n == 1 else f"{n} images"


def _differing_settings(entries) -> list:
    """[(setting, number of images, 'image x, reference y' of the first such image)] that kept the closest
    reference from matching, most common first. Parsed from StackEntry.reference_problem ('... differs in:
    probe: image x, reference y; tgc: ...'); split at the known setting names, since values can hold '; '."""
    import re
    from .reference_match import CLARIUS_COMPARED_SETTINGS
    keys = sorted(CLARIUS_COMPARED_SETTINGS, key=len, reverse=True)
    pattern = re.compile(r"(?:^|; )(" + "|".join(re.escape(k) for k in keys) + r"): (?=image )")
    found = {}
    for e in entries:
        _, _, rest = (e.reference_problem or "").partition("differs in: ")
        hits = list(pattern.finditer(rest))
        for m, nxt in zip(hits, hits[1:] + [None]):
            value = rest[m.end():nxt.start() if nxt else len(rest)].strip()
            n, first = found.get(m.group(1), (0, value))
            found[m.group(1)] = (n + 1, first)
    return sorted(((k, n, v) for k, (n, v) in found.items()), key=lambda t: -t[1])


def _short_path(path, root) -> str:
    """path relative to root if inside it, else its last two folders."""
    from pathlib import Path
    p = Path(str(path))
    try:
        return str(p.resolve().relative_to(Path(str(root)).resolve())) or "."
    except ValueError:
        return str(Path(*p.parts[-2:])) if len(p.parts) >= 2 else str(p)


def _reference_folders(sets, root, shown: int = 8) -> str:
    """The reference set folders, one line per parent folder: 'parent: set, set, ... (N captures)'."""
    if not sets:
        return "none found"
    groups = {}
    for st in sets:
        groups.setdefault(os.path.dirname(str(st.folder)), []).append(st)
    lines = []
    for parent, members in groups.items():
        names = [os.path.basename(str(m.folder)) for m in members]
        listed = ", ".join(names[:shown]) + (f" and {len(names) - shown} more" if len(names) > shown else "")
        n = sum(len(m.captures) for m in members)
        lines.append(f"{_short_path(parent, root)}:  {listed}  ({n} capture{'s' if n != 1 else ''})")
    return "\n".join(lines)


class StackStartDialog(QDialog):
    """Shown when an image stack is opened: which images were matched to a reference (by the rf.yml settings),
    and the ROI progress from the stack's log. When every image is finished it offers the batch analysis.
    result_choice: 'start' (draw the remaining ROIs), 'analyse' (batch analysis of the done images), and once every
    image is finished 'redraw_skipped' (draw the skipped ones) or 'redraw_all' (every image again); None: cancelled."""

    def __init__(self, stack: ImageStack, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.result_choice: Optional[str] = None
        c = stack.counts()
        todo = [e for e in stack.entries if e.status == PENDING]
        lib = stack.library
        all_finished = not todo

        self.setWindowTitle("Image stack")
        self.setMinimumWidth(660)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 22)
        lay.setSpacing(14)

        title = QLabel(f"Image stack: {os.path.basename(str(stack.folder))}")
        title.setObjectName("title")
        lay.addWidget(title)
        path = QLabel(str(stack.folder))
        path.setObjectName("path")
        path.setWordWrap(True)
        lay.addWidget(path)

        if lib is not None and not all_finished:
            self._reference_summary(lay, stack, lib)
            if c[DONE] or c[SKIPPED]:     # a stack started before: its log says how far it got
                rois = self._wrapped(f"ROIs so far ({stack.log_path.name}): {c[DONE]} drawn, {c[SKIPPED]} skipped, "
                                     f"{len(todo)} left to draw."
                                     + (" You can analyse the drawn ones now and draw the rest later."
                                        if c[DONE] else ""))
                rois.setObjectName("hint")
                lay.addWidget(rois)
        elif all_finished:
            self._tiles(lay, ((len(stack), "images", "white"), (c[DONE], "with an ROI", STATUS_COLOUR[DONE]),
                              (c[SKIPPED], "skipped", STATUS_COLOUR[SKIPPED])))
            if c[DONE]:
                lay.addWidget(self._wrapped(
                    "Every image has an ROI or was skipped. Analyse them: choose the config and measurements on the "
                    "first image with an ROI, then they run on every image with an ROI."))
            else:
                lay.addWidget(self._wrapped("Every image was skipped: draw their ROIs to analyse them."))
            hint = self._wrapped(("Draw the skipped ones, or redraw every ROI: each image" if c[SKIPPED] else
                                  "Redraw every ROI: each image")
                                 + " opens with its earlier ROI (if it has one) to keep or change, and going on to "
                                 "the next image saves it. To redo just one ROI, open that image on its own.")
            hint.setObjectName("hint")
            lay.addWidget(hint)

        # images with an ROI file logged may get a new one (redrawn, or changed on going back): bin the old file?
        self.replace_box = None
        if any(e.roi_file for e in stack.entries):
            from PyQt6.QtWidgets import QCheckBox
            self.replace_box = QCheckBox("When an image gets a new ROI, move its earlier ROI file to the Recycle Bin")
            self.replace_box.setToolTip(
                "Only ROI files QuantUS named itself (GuidedROI_ / AutomaticROI_ / ManualROI_<date>-<time>.pkl, and "
                "the .mat saved with it) are moved,\nand only if no other image uses them. Files you loaded or "
                "named yourself are kept. Restore them from the Recycle Bin if needed.")
            lay.addWidget(self.replace_box)

        lay.addSpacing(6)
        row = QHBoxLayout()
        row.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        row.addWidget(cancel)
        if all_finished:
            if c[SKIPPED]:
                skipped = QPushButton(f"Draw the {c[SKIPPED]} skipped")
                skipped.clicked.connect(lambda: self._choose("redraw_skipped"))
                row.addWidget(skipped)
                if not c[DONE]:
                    skipped.setObjectName("primary")
                    skipped.setDefault(True)
            if c[DONE]:
                redraw = QPushButton(f"Redraw all {len(stack)}")
                redraw.clicked.connect(lambda: self._choose("redraw_all"))
                row.addWidget(redraw)
        if c[DONE]:
            analyse = QPushButton(f"Analyse the {c[DONE]} done" if not all_finished
                                  else ("Analyse the image" if c[DONE] == 1 else f"Analyse the {c[DONE]} images"))
            analyse.clicked.connect(lambda: self._choose("analyse"))
            row.addWidget(analyse)
            if all_finished:
                analyse.setObjectName("primary")
                analyse.setDefault(True)
        if not all_finished:
            # images to draw without a matching reference get one chosen (or are skipped) before any ROI is drawn
            need_ref = sum(not e.reference for e in todo) if lib is not None else 0
            start = QPushButton(("Select reference" if need_ref == 1 else f"Select references ({need_ref})")
                                if need_ref else f"Start drawing ROIs ({len(todo)})")
            start.setObjectName("primary")
            start.setDefault(True)
            start.clicked.connect(lambda: self._choose("start"))
            row.addWidget(start)
        lay.addLayout(row)
        self.setStyleSheet(START_STYLE)

    def _tiles(self, lay, tiles) -> None:
        """A row of big-number tiles: (number, label, colour)."""
        from PyQt6.QtWidgets import QFrame, QGridLayout
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        for col, (n, label, colour) in enumerate(tiles):
            tile = QFrame()
            tile.setObjectName("tile")
            t = QVBoxLayout(tile)
            t.setContentsMargins(14, 10, 14, 10)
            num = QLabel(str(n))
            num.setObjectName("tileNumber")
            num.setStyleSheet(f"color: {colour if n else '#8a8a8a'};")
            lab = QLabel(label)
            lab.setObjectName("tileLabel")
            lab.setWordWrap(True)
            t.addWidget(num)
            t.addWidget(lab)
            grid.addWidget(tile, 0, col)
        lay.addLayout(grid)

    def _reference_summary(self, lay, stack: ImageStack, lib) -> None:
        """Tiles (images, reference sets, matched, not matched), where the references are, and why images
        did not match."""
        from PyQt6.QtWidgets import QFrame
        entries = stack.entries
        unmatched = [e for e in entries if not e.reference]
        by_hand = sum(e.reference_by == BY_USER for e in entries if e.reference)
        matched = len(entries) - len(unmatched)
        self._tiles(lay, ((len(entries), "images", "white"),
                          (len(lib.sets), "reference sets", "white"),
                          (matched, "matched" + (f" ({by_hand} chosen by hand)" if by_hand else ""),
                           OK_COLOUR),
                          (len(unmatched), "no match", WARN_COLOUR)))

        refs = self._wrapped(_reference_folders(lib.sets, stack.folder))
        refs.setObjectName("hint")
        refs.setToolTip("\n".join(f"{s.folder}  ({len(s.captures)} captures)" for s in lib.sets))
        lay.addWidget(refs)

        if not unmatched:
            head = f"✓  Every image has a reference with matching settings."
            body = "Each image uses the matching reference set nearest to it in the folders."
            colour = OK_COLOUR
        else:
            if len(entries) == 1:
                head = "⚠  The image does not match a reference's settings."
            elif not matched:
                head = f"⚠  None of the {len(entries)} images match a reference's settings."
            else:
                head = (f"⚠  {len(unmatched)} of the {len(entries)} images "
                        f"{'has' if len(unmatched) == 1 else 'have'} no reference with matching settings.")
            diff = _differing_settings(unmatched)
            body = ""
            if diff:
                body = "Settings that differ from the closest reference:\n" + "\n".join(
                    f"  •  {k}: {v}" + (f"  ({n} of {len(unmatched)} images)" if n != len(unmatched) else "")
                    for k, n, v in diff[:5])
                if len(diff) > 5:
                    body += f"\n  •  and {len(diff) - 5} more"
                body += "\n\n"
            # (the images without a reference are asked about first, before any ROI: file_selection_widget)
            body += ("Next you'll choose a reference for it by hand, or skip it." if len(unmatched) == 1 else
                     "Next you'll choose a reference by hand for each of these images, or skip it.")
            colour = WARN_COLOUR
        note = QFrame()
        note.setObjectName("note")
        note.setStyleSheet(f"QFrame#note {{ background: rgb(50, 50, 56); border-radius: 10px; "
                           f"border-left: 4px solid {colour}; }}")
        n_lay = QVBoxLayout(note)
        n_lay.setContentsMargins(16, 12, 16, 12)
        h = self._wrapped(head)
        h.setStyleSheet(f"color: {colour}; font-weight: 600;")
        n_lay.addWidget(h)
        n_lay.addWidget(self._wrapped(body))
        lay.addWidget(note)
        if lib.unreadable:
            bad = self._wrapped(f"{len(lib.unreadable)} reference capture(s) could not be read and are not used: "
                                + "; ".join(f"{os.path.basename(k)} ({v})" for k, v in
                                            list(lib.unreadable.items())[:3])
                                + (" ..." if len(lib.unreadable) > 3 else ""))
            bad.setObjectName("hint")
            lay.addWidget(bad)

    @staticmethod
    def _wrapped(text: str) -> QLabel:
        lab = QLabel(text)
        lab.setWordWrap(True)
        return lab

    @property
    def delete_replaced_rois(self) -> bool:
        return self.replace_box is not None and self.replace_box.isChecked()

    def _choose(self, choice: str) -> None:
        self.result_choice = choice
        self.accept()


class StackBar(QWidget):
    """Image stack navigation above the ROI pages. The application controller does the loading and logging."""

    previous_requested = pyqtSignal()
    next_requested = pyqtSignal()         # the image after this one, without marking this one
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
        # back / forward through the stack, on the right before Skip (this image keeps its status)
        self._back = QPushButton("\u2039")
        self._back.setObjectName("navArrow")
        self._back.setToolTip("Previous image in the stack (this one keeps its status)")
        self._fwd = QPushButton("\u203a")
        self._fwd.setObjectName("navArrow")
        self._fwd.setToolTip("Next image in the stack (this one keeps its status; use Skip to mark it skipped)")
        self._status = QLabel()
        self._status.setStyleSheet("font-size: 13px;")
        lay.addWidget(self._title, 1)
        lay.addWidget(self._status)
        self._spectra = QLabel()          # background spectra of the other images (set_spectra_status)
        self._spectra.setStyleSheet("font-size: 12px; color: #bdbdbd;")
        self._spectra.hide()
        lay.addWidget(self._spectra)
        self._skip = QPushButton("Skip")
        self._skip.setToolTip("Leave this image without an ROI (marked skipped in the log, with an optional note) "
                              "and go to the next one")
        self._list = QPushButton("Images...")
        self._list.setToolTip("Every image of the stack with its status; open any of them")
        self._leave = QPushButton("Leave stack")
        self._leave.setToolTip("Stop going through the stack (what is done is kept in the log; choose the same "
                               "folder again to carry on where you left off)")
        for b in (self._back, self._fwd, self._skip, self._list, self._leave):
            lay.addWidget(b)
        self._back.clicked.connect(self.previous_requested.emit)
        self._fwd.clicked.connect(self.next_requested.emit)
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

    def set_spectra_status(self, text: str) -> None:
        """How far the background spectra of the other images are (empty: hidden)."""
        self._spectra.setText(text)
        self._spectra.setVisible(bool(text))

    def set_busy(self, busy: bool) -> None:
        for b in (self._back, self._fwd, self._skip, self._list):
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
        self._back.setEnabled(s.index > 0)
        self._fwd.setEnabled(s.index < len(s) - 1)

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


MESSAGE_STYLE = f"""
QMessageBox {{ background: rgb(36, 36, 40); }}
QMessageBox QLabel {{ color: white; background: transparent; font-size: 14px; }}
QMessageBox QTextEdit {{ background: rgb(28, 28, 30); color: white; border: 1px solid rgb(70, 70, 70); }}
QPushButton {{ color: white; font-size: 14px; background: rgb(70, 70, 70); border-radius: 8px; padding: 7px 16px;
               min-width: 90px; }}
QPushButton:hover {{ background: rgb(95, 95, 95); }}
QPushButton#primary {{ background: {ACCENT}; font-weight: 600; }}
QPushButton#primary:hover {{ background: rgb(115, 70, 255); }}
"""  # message boxes over the stack (white text, every button readable; the default one in the accent colour)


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
                      f"{position} of {len(unmatched)})<br>{n - len(unmatched)} of the {n_images(n)} matched a reference "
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
