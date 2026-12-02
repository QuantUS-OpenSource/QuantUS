"""
Reference check: shown before the analysis runs when the reference phantom data differ from the sample
(image_data.reference_mismatches, filled by the backend's scan_loading_step), unless the config came from
Measured from the Data (its Sample vs Reference table already covered it). The user continues with the reference
(the analysis skips windows outside it) or cancels the run.
"""

import re
from typing import List, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                             QVBoxLayout, QWidget)

from src.qus.seg_loading.views.option_cards import CARD_BG, CARD_BORDER

# "imaging depth: sample 150.00 mm, reference 120.00 mm [all reference captures]" (Clarius rf.yml settings)
_SETTING = re.compile(r"^(?P<key>[^:]+): sample (?P<sample>.*), reference (?P<ref>.*) \[(?P<which>.*)\]$")

DIALOG_STYLE = f"""
QDialog {{ background: rgb(42, 42, 42); }}
QLabel {{ color: white; background: transparent; border: 0px; }}
QLabel#title {{ font-size: 20px; font-weight: bold; }}
QLabel#intro {{ color: rgb(200, 200, 200); font-size: 14px; }}
QFrame#card {{ background: {CARD_BG}; border: 2px solid {CARD_BORDER}; border-radius: 12px; }}
QLabel#head {{ color: rgb(170, 170, 170); font-size: 12px; font-weight: bold; }}
QLabel#key {{ font-size: 14px; font-weight: bold; }}
QLabel#value {{ font-size: 14px; }}
QLabel#which {{ color: rgb(170, 170, 170); font-size: 12px; }}
QLabel#note {{ color: rgb(255, 216, 77); font-size: 13px; }}
QScrollArea {{ background: transparent; border: 0px; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
"""
CONTINUE_STYLE = """
QPushButton { color: white; font-size: 15px; background: rgb(90, 37, 255); border-radius: 12px; padding: 8px 18px; }
"""
BACK_STYLE = """
QPushButton { color: white; font-size: 15px; background: rgb(70, 70, 70); border: 1px solid rgb(110, 110, 110);
              border-radius: 12px; padding: 8px 18px; }
"""


def _setting_name(key: str) -> str:
    """rf.yml key -> label: 'imaging depth' -> 'Imaging depth', 'tgc' -> 'TGC'."""
    return {"tgc": "TGC", "mla": "MLA"}.get(key, key[:1].upper() + key[1:])


def _label(text: str, name: str, wrap: bool = True) -> QLabel:
    label = QLabel(text)
    label.setObjectName(name)
    label.setWordWrap(wrap)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


class ReferenceCheckDialog(QDialog):
    """Lists how the reference differs from the sample; exec() == Accepted means continue with it."""

    def __init__(self, mismatches: List[str], scan_name: str = "", phantom_name: str = "",
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Reference check")
        self.setStyleSheet(DIALOG_STYLE)
        self.setMinimumWidth(760)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)
        layout.addWidget(_label("The reference does not match the sample", "title"))
        names = f" ({scan_name} vs {phantom_name})" if scan_name and phantom_name else ""
        layout.addWidget(_label(
            f"These acquisition settings differ between the sample and the reference phantom{names}. Spectra "
            "normalised by a reference taken with different settings may be biased. This check runs before "
            "every analysis while they differ (not after Measured from the Data, which shows its own comparison).",
            "intro"))

        settings = [m for m in (_SETTING.match(x) for x in mismatches) if m]
        notes = [x for x in mismatches if not _SETTING.match(x)]

        if settings:
            card = QFrame()
            card.setObjectName("card")
            grid = QGridLayout(card)
            grid.setContentsMargins(16, 12, 16, 14)
            grid.setHorizontalSpacing(20)
            grid.setVerticalSpacing(10)
            for col, head in enumerate(("SETTING", "SAMPLE", "REFERENCE")):
                grid.addWidget(_label(head, "head", wrap=False), 0, col)
            top = Qt.AlignmentFlag.AlignTop
            for row, m in enumerate(settings, start=1):
                grid.addWidget(_label(_setting_name(m["key"]), "key", wrap=False), row, 0, top)
                grid.addWidget(_label(m["sample"], "value"), row, 1, top)
                ref = QVBoxLayout()
                ref.setSpacing(2)
                ref.addWidget(_label(m["ref"], "value"))
                if m["which"] != "all reference captures":   # only some captures differ: say which
                    ref.addWidget(_label(m["which"], "which"))
                grid.addLayout(ref, row, 2, top)
            grid.setColumnStretch(1, 1)
            grid.setColumnStretch(2, 1)
            if len(settings) > 8:                             # long lists scroll
                scroll = QScrollArea()
                scroll.setWidgetResizable(True)
                scroll.setWidget(card)
                scroll.setMinimumHeight(360)
                layout.addWidget(scroll)
            else:
                layout.addWidget(card)

        for note in notes:
            layout.addWidget(_label(note, "note"))

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        back = QPushButton("Cancel analysis")
        back.setStyleSheet(BACK_STYLE)
        back.clicked.connect(self.reject)
        go = QPushButton("Run with this reference")
        go.setStyleSheet(CONTINUE_STYLE)
        go.clicked.connect(self.accept)
        back.setDefault(True)   # Enter does not continue by accident
        buttons.addWidget(back)
        buttons.addWidget(go)
        layout.addLayout(buttons)
