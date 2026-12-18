"""Unexpected errors: shown in a dialog instead of closing QuantUS.

PyQt6 aborts the whole program when an exception escapes a slot or a QThread.run and sys.excepthook is Python's
default. install() replaces the hook: the traceback goes to the terminal, a dialog says what failed (traceback under
"Show Details..."), and the program keeps running. Errors from other threads are passed to the GUI thread through a
signal (widgets may only be made there). recover(), if given, runs after each error (e.g. end a loading state that
the failed code left on, so the page can be used again).
"""

import sys
import threading
import traceback
from typing import Callable, Optional

from PyQt6.QtCore import QObject, Qt, pyqtSignal

MAX_SUMMARY = 400          # characters of the error shown in the dialog (the rest is in the details)


class _ErrorRelay(QObject):
    raised = pyqtSignal(str, str)          # summary, traceback


class _ErrorGuard:
    def __init__(self, app, recover: Optional[Callable[[], None]]):
        self._app = app
        self._recover = recover
        self._showing = False
        self._relay = _ErrorRelay()
        self._relay.moveToThread(app.thread())
        self._relay.raised.connect(self._show, Qt.ConnectionType.QueuedConnection)

    def hook(self, exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        sys.stderr.write(text)
        summary = f"{exc_type.__name__}: {exc}".strip()
        if len(summary) > MAX_SUMMARY:
            summary = summary[:MAX_SUMMARY] + "..."
        try:
            self._relay.raised.emit(summary, text)
        except RuntimeError:               # the relay is gone (the program is closing)
            pass

    def _show(self, summary: str, text: str) -> None:
        if self._recover is not None:
            try:
                self._recover()
            except Exception:
                traceback.print_exc()
        if self._showing:                  # one dialog at a time (an error repeating on every paint, ...)
            return
        from PyQt6.QtWidgets import QMessageBox
        self._showing = True
        try:
            box = QMessageBox(QMessageBox.Icon.Critical, "Something went wrong",
                              "QuantUS hit an unexpected error and stopped what it was doing. The program is still "
                              "running: you can go back and try again, or choose different files.",
                              QMessageBox.StandardButton.Ok, self._app.activeWindow())
            box.setInformativeText(summary)
            box.setDetailedText(text)
            box.exec()
        finally:
            self._showing = False


def install(app, recover: Optional[Callable[[], None]] = None) -> None:
    """Replace sys.excepthook (and threading.excepthook) for the QApplication app; once per app."""
    if getattr(app, "_error_guard", None) is not None:
        return
    guard = _ErrorGuard(app, recover)
    app._error_guard = guard
    sys.excepthook = guard.hook
    threading.excepthook = lambda args: guard.hook(args.exc_type, args.exc_value, args.exc_traceback)
