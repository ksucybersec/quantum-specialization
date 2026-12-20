"""The lab assistant: a "Chat bot" bar at the bottom right of the window that opens a small conversation panel. Qt widgets only.

Today the assistant is not switched on for the course: the panel shows an empty conversation, a plain note saying so, and a
text box and Send button that are disabled. It makes no network call, keeps nothing and sends nothing.

Where it sits: the collapsed bar is a button in the status bar's right corner, so it never covers anything. The opened panel
floats over the bottom right corner of the window's central area (the tabs or the quiz page), above the bottom docks, and
is never larger than that area. It therefore cannot cover a dock, a dock title, the Parameters panel with its Run button,
the Progress panel or the Notes box. It does cover part of the tab beneath it until it is collapsed again. Its body scrolls
up and down when the central area is too short for it, so nothing is cut off at any text size.

Keyboard: the bar is reached with Tab; Enter or Space opens and closes it; Esc closes it (from the bar or from inside the
panel; while a run is going Esc stops the run first, as everywhere in the window). Closing returns focus to the bar.

THE HOOK FOR THE FUTURE ASSISTANT: ``Assistant.set_backend(handler)``. ``handler(question: str) -> str`` is called on the
interface thread with the text the student sent (stripped, never empty) and returns the answer, which is shown in the
conversation. While a handler is set, the text box and Send are enabled and the "not switched on" note is hidden; with
``set_backend(None)`` (the start-up state) the panel is as described above. A backend that must wait (a network call, say)
should do that work elsewhere and show its answer later with ``Assistant.add_message("Assistant", text)``. What a backend may
send and keep is a course decision that is still open; nothing in this module does either.
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from cps_window.theme import HEADING_SECTION, Theme, theme_for

NOT_ON = "The lab assistant is not switched on for this course yet. Your instructor can turn it on in a later update."
MARGIN = 8                    # gap between the panel and the edges of the central area, in pixels
PANEL_EMS = 24                # preferred panel width, in letter widths of the current text size


def chevron(color: str, up: bool, size: int, dpr: float = 1.0, gap_left: bool = False) -> QIcon:
    """A drawn arrow head (^ when ``up``, v otherwise) in ``color``: no font is involved, so it looks the same everywhere.
    The picture has a blank strip (a third of its size) on the side that faces the button's words."""
    pad = round(size / 3)
    pm = QPixmap(int((size + pad) * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor(color), max(2.0, size / 7), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    a, b = (0.68, 0.32) if up else (0.32, 0.68)
    x0 = pad if gap_left else 0
    p.drawPolyline([QPoint(x0 + round(size * 0.15), round(size * a)), QPoint(x0 + round(size * 0.5), round(size * b)),
                    QPoint(x0 + round(size * 0.85), round(size * a))])
    p.end()
    return QIcon(pm)


class _Log(QPlainTextEdit):
    """The conversation area: read only, two lines at least, four lines when there is room."""

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(60, self._lines(2))

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(200, self._lines(4))

    def _lines(self, n: int) -> int:
        return n * self.fontMetrics().lineSpacing() + 2 * int(self.document().documentMargin()) + 2 * self.frameWidth()


class AssistantPanel(QFrame):
    """The opened panel: header with a collapse control, the conversation, the note, and the text box with Send."""

    collapse_requested = Signal()
    send_requested = Signal(str)

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("assistantPanel")
        self.setAccessibleName("Lab assistant")
        self.theme: Theme = theme_for("light", "standard")
        self.title = QLabel("Lab assistant")
        self.title.setAccessibleName("Lab assistant")
        self.collapse_btn = QPushButton("Collapse")
        self.collapse_btn.setAccessibleName("Collapse the lab assistant")
        self.collapse_btn.setToolTip("Collapse the lab assistant (Esc)")
        self.collapse_btn.clicked.connect(self.collapse_requested)
        self.log = _Log()
        self.log.setReadOnly(True)
        self.log.setAccessibleName("Conversation")
        self.note = QLabel(NOT_ON)
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.PlainText)
        self.note.setAccessibleName("Assistant status")
        self.entry = QLineEdit()
        self.entry.setAccessibleName("Your question")
        self.entry.setPlaceholderText("Type your question here")
        self.send_btn = QPushButton("Send")
        self.send_btn.setAccessibleName("Send your question")
        for w in (self.entry, self.send_btn):
            w.setEnabled(False)
        self.entry.returnPressed.connect(self._send)
        self.send_btn.clicked.connect(self._send)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 10)
        outer.setSpacing(8)
        self.head = QHBoxLayout()
        self.head.addWidget(self.title, 1)
        self.head.addWidget(self.collapse_btn)
        outer.addLayout(self.head)
        self.scroll = QScrollArea()                          # only tall enough to need scrolling in a very short window
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.body_lay = QVBoxLayout(self.body)
        self.body_lay.setContentsMargins(0, 0, 0, 0)
        self.body_lay.setSpacing(8)
        self.body_lay.addWidget(self.log, 1)
        self.body_lay.addWidget(self.note)
        self.scroll.setWidget(self.body)
        outer.addWidget(self.scroll, 1)
        self.row = QHBoxLayout()
        self.row.addWidget(self.entry, 1)
        self.row.addWidget(self.send_btn)
        outer.addLayout(self.row)
        self.retype()

    def retype(self) -> None:
        f = QFont(QApplication.font())
        f.setBold(True)
        f.setPointSizeF(QApplication.font().pointSizeF() * HEADING_SECTION)
        self.title.setFont(f)
        self._icons()

    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        for b in (self.collapse_btn, self.send_btn):
            b.setStyleSheet(theme.button_css())
        self._icons()
        self.update()

    def _icons(self) -> None:
        s = round(self.fontMetrics().height() * 0.7)
        self.collapse_btn.setIcon(chevron(self.theme.text, False, s, self.devicePixelRatioF()))
        self.collapse_btn.setIconSize(QSize(s + round(s / 3), s))

    def set_enabled_for_backend(self, on: bool) -> None:
        self.entry.setEnabled(on)
        self.send_btn.setEnabled(on)
        self.note.setVisible(not on)

    def preferred_height(self, width: int) -> int:
        """The height that shows everything at this width without scrolling."""
        m = self.layout().contentsMargins()
        inner = width - m.left() - m.right() - self.scroll.verticalScrollBar().sizeHint().width()
        body = self.body_lay.totalHeightForWidth(max(1, inner))
        return (m.top() + m.bottom() + self.head.sizeHint().height() + body + self.row.sizeHint().height()
                + 2 * self.layout().spacing())

    def _send(self) -> None:
        text = self.entry.text().strip()
        if text and self.entry.isEnabled():
            self.entry.clear()
            self.send_requested.emit(text)

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        if ev.key() == Qt.Key_Escape:
            self.collapse_requested.emit()
            ev.accept()
        else:
            super().keyPressEvent(ev)

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(self.theme.window))
        p.setPen(QPen(QColor(self.theme.border), 1))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))


class Assistant(QPushButton):
    """The "Chat bot ^" bar. Put it in the status bar; it owns the panel, which it opens over the bottom right of
    ``anchor`` (the window's central widget) inside ``window``. See the module docstring for the backend hook."""

    def __init__(self, window: QWidget, anchor: QWidget):
        super().__init__("Chat bot")
        self.anchor = anchor
        self.backend: Optional[Callable[[str], str]] = None
        self.theme: Theme = theme_for("light", "standard")
        self.panel = AssistantPanel(window)
        self.panel.hide()
        self.setCheckable(True)
        self.setLayoutDirection(Qt.RightToLeft)              # puts the arrow after the words, as drawn in the design
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Chat bot")
        self.setAccessibleDescription("Opens or closes the lab assistant panel")
        self.panel.collapse_requested.connect(self._collapse_from_panel)
        self.panel.send_requested.connect(self._ask)
        self.toggled.connect(self._toggled)
        anchor.installEventFilter(self)                      # the central area moves and resizes with the docks
        self._ordered = False
        self._look()

    # ---- the hook
    def set_backend(self, handler: Optional[Callable[[str], str]]) -> None:
        """Plug in the future assistant (see the module docstring); ``None`` returns to "not switched on"."""
        self.backend = handler
        self.panel.set_enabled_for_backend(handler is not None)
        self.reposition()

    def add_message(self, who: str, text: str) -> None:
        self.panel.log.appendPlainText(f"{who}: {text}")

    def _ask(self, question: str) -> None:
        if self.backend is None:
            return
        self.add_message("You", question)
        try:
            answer = self.backend(question)
        except Exception:                                    # a failing backend must never take the window with it
            answer = "The assistant could not answer just now."
        self.add_message("Assistant", answer)

    # ---- open and close
    @property
    def expanded(self) -> bool:
        return self.isChecked()

    def _toggled(self, on: bool) -> None:
        self.panel.setVisible(on)
        self._look()
        if on:
            self.reposition()
            self.panel.raise_()

    def _collapse_from_panel(self) -> None:
        self.setChecked(False)
        self.setFocus()

    def _look(self) -> None:
        on = self.isChecked()
        self.setToolTip("Collapse the lab assistant (Esc)" if on else "Open the lab assistant")
        s = round(self.fontMetrics().height() * 0.7)
        self.setIconSize(QSize(s + round(s / 3), s))
        self.setIcon(chevron(self.theme.text, not on, s, self.devicePixelRatioF(), gap_left=True))

    def keyPressEvent(self, ev) -> None:  # noqa: N802
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.click()                                     # a button toggles on Space; the bar toggles on Enter too
        elif ev.key() == Qt.Key_Escape and self.isChecked():
            self.setChecked(False)
        else:
            super().keyPressEvent(ev)

    def showEvent(self, ev) -> None:  # noqa: N802
        super().showEvent(ev)
        if not self._ordered and self.window() is self.panel.window():
            self._ordered = True                             # Tab goes from the bar into the opened panel
            p = self.panel
            QWidget.setTabOrder(self, p.collapse_btn)
            QWidget.setTabOrder(p.collapse_btn, p.log)
            QWidget.setTabOrder(p.log, p.entry)
            QWidget.setTabOrder(p.entry, p.send_btn)

    def eventFilter(self, obj, ev) -> bool:  # noqa: N802
        if obj is self.anchor and ev.type() in (QEvent.Resize, QEvent.Move, QEvent.Show):
            self.reposition()
        return super().eventFilter(obj, ev)

    # ---- appearance and place
    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.setStyleSheet(theme.button_css())
        self.panel.set_theme(theme)
        self._look()

    def retype(self) -> None:
        """The text size changed: the icons and the heading follow it, and the panel is sized again."""
        self.panel.retype()
        self._look()
        self.reposition()

    def reposition(self) -> None:
        """Bottom right of the central area, never larger than it. Called whenever that area or the text size changes."""
        if not self.isChecked():
            return
        a = self.anchor.geometry()                           # the central widget sits directly in the window
        room_w, room_h = max(1, a.width() - 2 * MARGIN), max(1, a.height() - 2 * MARGIN)
        w = min(room_w, PANEL_EMS * self.panel.fontMetrics().horizontalAdvance("M"))
        h = min(room_h, self.panel.preferred_height(w))
        self.panel.setGeometry(QRect(a.right() - MARGIN - w + 1, a.bottom() - MARGIN - h + 1, w, h))
        self.panel.raise_()
