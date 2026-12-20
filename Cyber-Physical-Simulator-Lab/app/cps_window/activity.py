"""Setups pane: the optional preset setups (A and B; C and D in Lab 2.3) of one experiment. Qt widgets only; no course logic.

A setup is just a way to fill in the controls (parameters and seed); nothing has to be committed or submitted. The window
decides whether loading is allowed (``app.py``); this pane only shows the buttons and reports presses. All pack text is
shown as plain text (never interpreted as HTML).
"""
from __future__ import annotations

from typing import Any, Callable, Dict

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QScrollArea, QVBoxLayout, QWidget

from cps_window.wrapbutton import WrapPush


def _label(text: str = "", bold: bool = False, name: str = "") -> QLabel:
    lab = QLabel()
    lab.setTextFormat(Qt.PlainText)
    lab.setText(text)
    lab.setWordWrap(True)
    lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
    if bold:
        _embolden(lab)
    if name:
        lab.setAccessibleName(name)
    return lab


def _embolden(lab: QLabel) -> None:
    f = QFont(QApplication.font()); f.setBold(True); lab.setFont(f)      # absolute: the current base size, bold


class ActivityPanel(QWidget):
    def __init__(self, on_load: Callable[[str], None]):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        self.lay = QVBoxLayout(body)
        scroll.setWidget(body)
        outer.addWidget(scroll)
        self.header = _label("Setups", bold=True, name="Setups")
        self.lay.addWidget(self.header)
        self.message = _label(name="Setups message")
        self.lay.addWidget(self.message)
        self.buttons: Dict[str, WrapPush] = {}
        for sid in ("A", "B", "C", "D"):
            b = WrapPush(f"Load setup {sid}")
            b.setAccessibleName(f"Load setup {sid} into the controls")
            b.clicked.connect(lambda _=False, s=sid: on_load(s))
            self.buttons[sid] = b
            self.lay.addWidget(b, 0, Qt.AlignLeft)
        self.hint = _label(name="Setup hint")
        self.lay.addWidget(self.hint)
        self.exercise = _label(name="Open exercise")                 # an optional open exercise (Lab 2.3), nothing is graded
        self.lay.addWidget(self.exercise)
        self.lay.addStretch(1)
        self.show_none("Choose an experiment in the Labs tree.")

    def retype(self) -> None:
        """The text size changed: the bold heading takes the new base size (the other text follows the application font)."""
        _embolden(self.header)
        self.lay.invalidate()

    # ---- states
    def show_none(self, message: str) -> None:
        self.header.setText("Setups")
        self.message.setText(message)
        self.hint.setText("")
        self.hint.hide()
        self.exercise.setText("")
        self.exercise.hide()
        for b in self.buttons.values():
            b.hide()

    def show_activity(self, ex: Dict[str, Any], *, can_run: bool, running: bool) -> None:
        self.header.setText(f"Setups: experiment {ex['id']}")
        self.message.setText("Optional presets. Load one, then press Run.")
        hints = []
        for b in self.buttons.values():                       # an experiment with two setups must not keep C and D
            b.hide()
        for t in ex["activity"]["setups"]:
            b = self.buttons[t["id"]]
            b.setText(f"Load setup {t['id']}: {t['label']}")
            b.setEnabled(can_run and not running)
            b.show()
            if t.get("inspect"):
                ins = t["inspect"]
                hints.append(f"Setup {t['id']}: look at the {ins['role']} frame's {ins['field']} field in the Network tab."
                             + (f" {ins['look_for']}" if ins.get("look_for") else ""))
        self.hint.setText("\n".join(hints) if any(t.get("inspect", {}).get("look_for") for t in ex["activity"]["setups"])
                          else " ".join(hints))
        self.hint.setVisible(bool(hints))
        ox = ex["activity"].get("exercise")
        self.exercise.setText(f"Open exercise: {ox}" if ox else "")
        self.exercise.setVisible(bool(ox))
