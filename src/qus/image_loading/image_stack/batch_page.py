"""The batch analysis page: runs a BatchRecipe on every image of a stack with an ROI and shows how far it is.

The analysis runs in a BatchWorker (one image at a time); each finished image's maps are drawn here on the GUI
thread (matplotlib) into a folder next to the image, and the study CSV in the stack folder is rewritten after
every image, so a run that is stopped keeps what was done.
"""

import os
from typing import List, Optional

from PyQt6.QtCore import Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices
from PyQt6.QtWidgets import (
    QHBoxLayout, QHeaderView, QLabel, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from src.qus.seg_loading.guided_roi.views.common import BG, MUTED, TEXT
from .batch import (
    BatchItem, BatchRecipe, BatchWorker, ImageResult, failed_row, maps_folder, save_maps, study_csv_path, study_rows,
    write_study_csv,
)

DONE_GREEN = "#3ddc84"
FAILED_RED = "#ff6e6e"
BUTTON = ("QPushButton { color: white; background: rgb(60, 60, 60); border-radius: 8px; padding: 7px 16px; }"
          "QPushButton:disabled { color: #777; }")
PRIMARY = ("QPushButton { color: white; font-weight: bold; background: rgb(35, 135, 75); border-radius: 8px; "
           "padding: 7px 16px; } QPushButton:disabled { background: rgb(60, 60, 60); color: #999; }")
COLUMNS = ["Image", "Status", "Time", "Note"]


class BatchPage(QWidget):
    """finished() when the user leaves (Done)."""
    done_requested = pyqtSignal()

    def __init__(self, stack, recipe: BatchRecipe, items: List[BatchItem], n_workers: Optional[int] = None,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._stack, self._recipe, self._items = stack, recipe, list(items)
        self._rows: List[dict] = []
        self._csv = study_csv_path(stack)
        self._n_done = self._n_failed = 0
        self._csv_error = ""
        self.setStyleSheet(f"background: {BG}; color: {TEXT};")
        self._build()
        self._worker = BatchWorker(recipe, items, n_workers=n_workers)
        self._worker.item_started.connect(self._on_started)
        self._worker.progress.connect(self._on_progress)
        self._worker.item_done.connect(self._on_done)
        self._worker.item_failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_finished)

    def start(self) -> None:
        self._worker.start()

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(32, 24, 32, 24)
        lay.setSpacing(10)
        title = QLabel("Batch analysis")
        title.setStyleSheet("font-size: 24px; font-weight: bold;")
        lay.addWidget(title)
        funcs = ", ".join(self._recipe.analysis_funcs)
        sub = QLabel(f"{len(self._items)} images with an ROI in {self._stack.folder.name}   ·   "
                     f"config: {self._recipe.config_label}   ·   measurements: {funcs}")
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {MUTED}; font-size: 13px;")
        lay.addWidget(sub)
        out = QLabel(f"Results table: {self._csv}\nMaps: a folder named <image>_QUS_maps next to each image")
        out.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        out.setStyleSheet(f"color: {MUTED}; font-size: 12px;")
        lay.addWidget(out)

        self._bar = QProgressBar()
        self._bar.setRange(0, 1000 * max(1, len(self._items)))
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(10)
        lay.addWidget(self._bar)
        self._status = QLabel("Starting...")
        self._status.setStyleSheet("font-size: 13px;")
        lay.addWidget(self._status)

        self._table = QTableWidget(len(self._items), len(COLUMNS))
        self._table.setHorizontalHeaderLabels(COLUMNS)
        self._table.verticalHeader().hide()
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        h = self._table.horizontalHeader()
        h.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        h.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self._table.setStyleSheet("QTableWidget { background: rgb(35, 35, 35); gridline-color: rgb(60, 60, 60); }"
                                  "QHeaderView::section { background: rgb(50, 50, 50); color: white; padding: 4px; }")
        for r, item in enumerate(self._items):
            self._set(r, 0, self._stack._key(item.image_path))
            self._set(r, 1, "waiting", MUTED)
        self._table.cellDoubleClicked.connect(self._open_row_folder)
        lay.addWidget(self._table, 1)

        bottom = QHBoxLayout()
        self._open = QPushButton("Open results folder")
        self._open.setStyleSheet(BUTTON)
        self._open.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._stack.folder))))
        bottom.addWidget(self._open)
        hint = QLabel("Double-click an image to open its maps.")
        hint.setStyleSheet(f"color: {MUTED}; font-size: 12px;")
        bottom.addWidget(hint)
        bottom.addStretch(1)
        self._stop = QPushButton("Stop after this image")
        self._stop.setStyleSheet(BUTTON)
        self._stop.clicked.connect(self._on_stop)
        bottom.addWidget(self._stop)
        self._done = QPushButton("Done")
        self._done.setStyleSheet(PRIMARY)
        self._done.setEnabled(False)
        self._done.clicked.connect(self.done_requested.emit)
        bottom.addWidget(self._done)
        lay.addLayout(bottom)

    def _set(self, row: int, col: int, text: str, colour: Optional[str] = None) -> None:
        cell = QTableWidgetItem(text)
        if colour:
            cell.setForeground(QColor(colour))
        if col == 3:
            cell.setToolTip(text)
        self._table.setItem(row, col, cell)

    # ------------------------------------------------------------------ worker
    def _on_started(self, k: int) -> None:
        self._set(k, 1, "analysing...")
        self._table.scrollToItem(self._table.item(k, 0))
        self._status.setText(f"Image {k + 1} of {len(self._items)}: {os.path.basename(self._items[k].image_path)}")
        self._bar.setValue(1000 * k)

    def _on_progress(self, k: int, frac: float, text: str) -> None:
        self._bar.setValue(int(1000 * (k + min(1.0, max(0.0, frac)))))
        self._status.setText(f"Image {k + 1} of {len(self._items)}: {os.path.basename(self._items[k].image_path)}"
                             f"  —  {text}")

    def _on_done(self, k: int, result: ImageResult) -> None:
        notes = list(result.info.get("notes") or [])
        folder = maps_folder(result.item.image_path)
        try:
            n_maps = save_maps(result.analysis, folder)
        except Exception as e:                      # the values are still written
            n_maps = 0
            notes.append(f"maps not saved: {e}")
            result.info["notes"] = notes
        self._rows += study_rows(result, self._stack, self._recipe, maps=str(folder) if n_maps else "")
        self._n_done += 1
        frames = len(result.frame_analyses) if result.frame_analyses else 1
        self._set(k, 1, "done" + (f" ({frames} frames)" if frames > 1 else ""), DONE_GREEN)
        self._set(k, 2, f"{result.seconds:.0f} s")
        self._set(k, 3, "; ".join(notes) or f"{n_maps // 2} maps", MUTED if not notes else None)
        self._write_csv()

    def _on_failed(self, k: int, message: str) -> None:
        self._rows.append(failed_row(self._stack, self._items[k], message, self._recipe))
        self._n_failed += 1
        self._set(k, 1, "failed", FAILED_RED)
        self._set(k, 3, message)
        self._write_csv()

    def _write_csv(self) -> None:
        try:
            write_study_csv(self._csv, self._rows)
            self._csv_error = ""
        except OSError as e:     # e.g. open in Excel: tried again after the next image and at the end
            self._csv_error = f"Could not write the results table ({e}); close it if it is open elsewhere."

    def _on_stop(self) -> None:
        self._worker.cancel()
        self._stop.setEnabled(False)
        self._stop.setText("Stopping after this image...")

    def _on_finished(self) -> None:
        self._write_csv()
        self._bar.setValue(self._bar.maximum())
        left = len(self._items) - self._n_done - self._n_failed
        text = f"Finished: {self._n_done} analysed, {self._n_failed} failed"
        if self._worker.cancelled and left:
            text = f"Stopped: {self._n_done} analysed, {self._n_failed} failed, {left} not started"
            for r in range(len(self._items)):
                if self._table.item(r, 1).text() == "waiting":
                    self._set(r, 1, "not started", MUTED)
        self._status.setText(text + (f".  {self._csv_error}" if self._csv_error else
                                     f".  Results table: {self._csv.name}"))
        self._stop.hide()
        self._done.setEnabled(True)

    def _open_row_folder(self, row: int, _col: int) -> None:
        folder = maps_folder(self._items[row].image_path)
        if folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ------------------------------------------------------------------ leaving
    @property
    def running(self) -> bool:
        return self._worker.isRunning()

    def shutdown(self) -> None:
        """Stop after the image in progress and wait for it (the window is closing)."""
        self._worker.cancel()
        self._worker.wait()
