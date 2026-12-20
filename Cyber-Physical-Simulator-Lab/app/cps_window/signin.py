"""The sign-in window shown before the lab opens: a student types a name and a student ID."""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from cps_window import students


def _ask(parent: QWidget, title: str, text: str, yes: str, no: str) -> bool:
    box = QMessageBox(QMessageBox.Question, title, text, parent=parent)
    y = box.addButton(yes, QMessageBox.YesRole)
    box.addButton(no, QMessageBox.NoRole)
    box.setDefaultButton(y)
    box.exec()
    return box.clickedButton() is y


class SignInDialog(QDialog):
    def __init__(self, root: str, parent: Optional[QWidget] = None, *,
                 ask: Optional[Callable[[str, str, str, str], bool]] = None):
        super().__init__(parent)
        self.root = root
        self._ask_given = ask                              # None: the real question box (see ask); no closure over self,
                                                           # so the dialog is freed by reference counting on the main thread
        self.session: Optional[students.Session] = None
        self.setWindowTitle("Sign in: Cyber-Physical Simulator Lab")
        self.setModal(True)
        lay = QVBoxLayout(self)
        intro = QLabel("Sign in so your runs and progress are kept in your own record on this computer.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        sf = QFormLayout(); lay.addLayout(sf)
        self.name = QLineEdit(); self.name.setMaxLength(students.MAX_NAME); self.name.setAccessibleName("Your name")
        self.sid = QLineEdit(); self.sid.setMaxLength(students.MAX_ID); self.sid.setAccessibleName("Your student ID")
        sf.addRow("Your name", self.name)
        sf.addRow("Student ID", self.sid)
        self.not_me = QPushButton("Not me")
        self.not_me.setToolTip("Clear the name and ID remembered from the last sign-in on this computer")
        self.not_me.clicked.connect(self._not_me)
        # The button sits in a widget of its own: QFormLayout.addRow(layout) leaves a button that Python still owns
        # although Qt has a parent for it, which crashes when the cyclic GC frees it on another thread.
        row_box = QWidget(); row = QHBoxLayout(row_box); row.setContentsMargins(0, 0, 0, 0)
        row.addStretch(1); row.addWidget(self.not_me); sf.addRow(row_box)

        self.message = QLabel(""); self.message.setWordWrap(True); self.message.setAccessibleName("Sign-in message")
        lay.addWidget(self.message)
        buttons = QHBoxLayout(); buttons.addStretch(1)
        self.quit_btn = QPushButton("Quit"); self.quit_btn.clicked.connect(self.reject)
        self.ok_btn = QPushButton("Sign in"); self.ok_btn.setDefault(True); self.ok_btn.clicked.connect(self.sign_in)
        buttons.addWidget(self.quit_btn); buttons.addWidget(self.ok_btn)
        lay.addLayout(buttons)

        sid, name = students.last_student(root)
        self.sid.setText(sid); self.name.setText(name)
        (self.name if not name else self.sid if not sid else self.name).setFocus()
        self.resize(520, self.sizeHint().height())

    def ask(self, title: str, text: str, yes: str, no: str) -> bool:
        return self._ask_given(title, text, yes, no) if self._ask_given is not None else _ask(self, title, text, yes, no)

    def _not_me(self) -> None:
        students.forget(self.root)
        self.name.clear(); self.sid.clear(); self.name.setFocus()
        self.message.setText("")

    def sign_in(self) -> None:
        self._sign_in_student()

    def _sign_in_student(self) -> None:
        try:
            sid, name, _folder, status = students.lookup(self.root, self.sid.text(), self.name.text())
        except ValueError as e:
            self.message.setText(str(e))
            return
        claim = False
        if status not in ("new", "same"):
            if not self.ask("Is this you?", f"Student ID {sid} already has a record on this computer under the name "
                            f"{status}. Is that you?", f"Yes, I am {status}", "No, let me fix my ID"):
                self.message.setText("Check your student ID and try again.")
                self.sid.setFocus(); self.sid.selectAll()
                return
        legacy = students.legacy_record(self.root)
        if status == "new" and legacy is not None:
            last = f", last saved {legacy['last']}" if legacy["last"] else ""
            claim = self.ask("An earlier record", f"This computer has a course record from before sign-in existed "
                             f"({legacy['runs']} saved run(s){last}). Is it yours? If so, it is kept as your record "
                             f"under student ID {sid}.", "Yes, it is mine", "No, start a new record")
        try:
            self.session = students.sign_in_student(self.root, sid, name, claim_legacy=claim)
        except (OSError, ValueError) as e:
            self.message.setText(f"Could not open your record: {e}")
            return
        self.accept()
