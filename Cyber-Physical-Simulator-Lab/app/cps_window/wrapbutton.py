"""Buttons whose text wraps at spaces when they are narrower than their text (Qt's own buttons never wrap).

At its natural width each one looks and measures like the ordinary button; only a narrower slot makes it wrap, so a
side panel at a large text size stacks the words instead of needing a sideways scroll. Qt widgets only.
"""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QCheckBox, QPushButton, QRadioButton, QSizePolicy, QStyle, QStyleOptionButton, QStylePainter,
)

_WRAP = int(Qt.TextWordWrap)


class _Wrap:
    _ce = QStyle.CE_PushButton
    _se = QStyle.SE_PushButtonContents
    _align = int(Qt.AlignCenter)

    def __init__(self, *args) -> None:
        super().__init__(*args)
        sp = self.sizePolicy()
        sp.setHorizontalPolicy(QSizePolicy.Preferred)           # may shrink below its text (Qt buttons may only grow)
        sp.setVerticalPolicy(QSizePolicy.Minimum)               # Qt's Fixed height would cap a wrapped button at one line
        sp.setHeightForWidth(True)
        self.setSizePolicy(sp)

    def _text(self) -> str:
        return self.text().replace("&&", "&")

    def _extra(self) -> int:
        """Width of everything that is not text (indicator, padding), as the ordinary button measures it."""
        return max(0, super().sizeHint().width() - self.fontMetrics().horizontalAdvance(self.text()))

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        words = self._text().split() or [""]
        widest = max(self.fontMetrics().horizontalAdvance(w) for w in words)
        return QSize(min(super().sizeHint().width(), self._extra() + widest), super().sizeHint().height())

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, w: int) -> int:  # noqa: N802
        one = super().sizeHint()
        if w >= one.width():
            return one.height()
        fm = self.fontMetrics()
        box = fm.boundingRect(0, 0, max(1, w - self._extra()), 1 << 16, _WRAP | int(Qt.AlignLeft), self._text())
        return max(one.height(), one.height() - fm.height() + box.height())

    def paintEvent(self, ev) -> None:  # noqa: N802
        if self.width() >= super().sizeHint().width():
            return super().paintEvent(ev)                       # room for one line: the ordinary look
        p = QStylePainter(self)
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        opt.text = ""                                           # the style draws the bevel or indicator, we draw the text
        p.drawControl(self._ce, opt)
        group = QPalette.Normal if self.isEnabled() else QPalette.Disabled
        p.setPen(self.palette().color(group, self.foregroundRole()))
        p.drawText(self.style().subElementRect(self._se, opt, self), self._align | _WRAP, self._text())


class WrapPush(_Wrap, QPushButton):
    pass


class WrapRadio(_Wrap, QRadioButton):
    _ce = QStyle.CE_RadioButton
    _se = QStyle.SE_RadioButtonContents
    _align = int(Qt.AlignLeft | Qt.AlignVCenter)

    def hitButton(self, pos) -> bool:  # noqa: N802
        return self.rect().contains(pos)                        # the whole row selects it, not only the dot and the words


class WrapCheck(_Wrap, QCheckBox):
    _ce = QStyle.CE_CheckBox
    _se = QStyle.SE_CheckBoxContents
    _align = int(Qt.AlignLeft | Qt.AlignVCenter)
