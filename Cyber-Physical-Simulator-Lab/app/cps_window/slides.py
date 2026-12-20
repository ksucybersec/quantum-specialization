"""The lecture slides in the Background tab: one deck per lab, shown as pictures the student pages through. Qt widgets only.

A deck is a folder ``assets/lectures/labN/`` with ``slide-NN.png`` and ``slides.json`` (written by ``_build_slides.py``: the
text of every slide, its page count and the PDF it came from). Only the slide on screen is ever loaded, and only when it is
first painted; going to another slide drops the old picture. The picture is scaled to the room it has (never past its own
pixels, so it is never blurry) and keeps its proportions. The slide's text is its text equivalent: it is the accessible
description of the picture, so a screen reader reads the slide, and nothing is read from the picture itself.

``SlideSection`` is the Background tab's lower half (a heading and a viewer) and owns the place the student has reached in
each lab for as long as the window is open (never written to disk). ``SlideViewer`` is the picture with its controls and is
also what the large window (``SlideDialog``, the Expand button) shows. Keys, with focus anywhere in a viewer: Left or Page
Up for the previous slide, Right or Page Down for the next. The picture itself takes focus too, so a keyboard user can land
on it, and it shows a focus ring then. Every control has an accessible name. Colors come from the theme's roles: the frame
and the focus ring here, the buttons from the application palette; the slides themselves are never recolored.
"""
from __future__ import annotations

import json
import os
import re
from typing import Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QDialog, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from cps_window.theme import HEADING_SECTION, Theme, theme_for

DECK_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "lectures")
INSET = 4                                   # room round the picture for its outline and the focus ring, in pixels
MIN_IMAGE = QSize(120, 68)                  # the smallest the picture may be squeezed to; the controls always stay whole
_DECKS: Dict[Tuple[str, str], Optional["Deck"]] = {}


class Deck:
    """One lab's slides: the text of each slide and where its picture is. Reads ``slides.json`` only, never a picture."""

    def __init__(self, lab: str, folder: str, texts: List[str]):
        self.lab, self.folder, self.texts = lab, folder, texts

    @property
    def pages(self) -> int:
        return len(self.texts)

    def path(self, index: int) -> str:
        return os.path.join(self.folder, f"slide-{index + 1:02d}.png")

    def text(self, index: int) -> str:
        """The slide's text as lines without the layout spacing, for a screen reader."""
        lines = (re.sub(r"[ \t]+", " ", ln).strip() for ln in self.texts[index].splitlines())
        return "\n".join(ln for ln in lines if ln)


def load_deck(lab: str, root: str = DECK_ROOT) -> Optional[Deck]:
    """The lab's deck, or None when it has none (a lab without lectures) or the files are not usable."""
    key = (root, lab)
    if key not in _DECKS:
        _DECKS[key] = _read_deck(lab, root)
    return _DECKS[key]


def _read_deck(lab: str, root: str) -> Optional[Deck]:
    folder = os.path.join(root, lab)
    try:
        with open(os.path.join(folder, "slides.json"), encoding="utf-8") as fh:
            doc = json.load(fh)
        slides = doc["slides"]
        texts = [str(s["text"]) for s in slides]
        if not texts or doc["pages"] != len(texts) or [s["page"] for s in slides] != list(range(1, len(texts) + 1)):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    deck = Deck(lab, folder, texts)
    return deck if all(os.path.exists(deck.path(i)) for i in range(deck.pages)) else None


class SlideImage(QWidget):
    """The picture of the current slide, drawn to fit the room (centred, proportions kept, never larger than its pixels)."""

    def __init__(self, loaded: List[Tuple[str, int]]):
        super().__init__()
        self.loaded = loaded                                 # (lab, page) of every picture read from disk, in order
        self.deck: Optional[Deck] = None
        self.index = 0
        self._src: Optional[QPixmap] = None                  # the current slide's picture; read when first painted
        self._src_for: Optional[Tuple[str, int]] = None
        self._scaled: Optional[QPixmap] = None
        self._scaled_key: Optional[Tuple[Tuple[str, int], int, int]] = None
        self.border, self.focus_color = QColor("#B8CCDF"), QColor("#0873E3")
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_colors(self, theme: Theme) -> None:
        self.border, self.focus_color = QColor(theme.border), QColor(theme.focus)
        self.update()

    def show_slide(self, deck: Deck, index: int) -> None:
        """Make this slide current. Nothing is read from disk here; the picture is read when it is first painted."""
        self.deck, self.index = deck, index
        self.setAccessibleName(f"Lecture slide {index + 1} of {deck.pages}")
        self.setAccessibleDescription(deck.text(index))
        self.update()

    def pixmap(self) -> Optional[QPixmap]:
        """The current slide's picture, read now if it is not already (and the one before it dropped)."""
        if self.deck is None:
            return None
        key = (self.deck.lab, self.index)
        if self._src_for != key:
            self._src_for, self._scaled, self._scaled_key = key, None, None
            pm = QPixmap(self.deck.path(self.index))
            self._src = None if pm.isNull() else pm
            self.loaded.append((self.deck.lab, self.index + 1))
        return self._src

    def target(self) -> QRect:
        """Where the picture is drawn: as wide as the room allows, in proportion, centred, at most its own pixels wide."""
        pm = self.pixmap()
        room = self.rect().adjusted(INSET, INSET, -INSET, -INSET)
        if pm is None or room.width() < 1 or room.height() < 1:
            return room
        w = min(room.width(), room.height() * pm.width() / pm.height(), pm.width() / self.devicePixelRatioF())
        h = w * pm.height() / pm.width()
        return QRect(room.left() + int((room.width() - w) / 2), room.top() + int((room.height() - h) / 2), max(1, round(w)),
                     max(1, round(h)))

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(640, 360)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return MIN_IMAGE

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QPainter(self)
        pm = self.pixmap()
        if pm is None:
            p.setPen(self.palette().color(self.foregroundRole()))
            p.drawText(self.rect().adjusted(INSET, INSET, -INSET, -INSET), Qt.AlignCenter | Qt.TextWordWrap,
                       "This slide could not be loaded." if self.deck is not None else "")
            return
        box = self.target()
        dpr = self.devicePixelRatioF()
        size = (round(box.width() * dpr), round(box.height() * dpr))
        if self._scaled is None or self._scaled_key != (self._src_for, *size):
            self._scaled = pm.scaled(QSize(*size), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            self._scaled.setDevicePixelRatio(dpr)
            self._scaled_key = (self._src_for, *size)
        p.drawPixmap(box.topLeft(), self._scaled)
        p.setBrush(Qt.NoBrush)
        if self.hasFocus():
            p.setPen(QPen(self.focus_color, 2))
            p.drawRect(box.adjusted(-1, -1, 0, 0))
        else:
            p.setPen(QPen(self.border, 1))
            p.drawRect(box.adjusted(0, 0, -1, -1))


class SlideViewer(QWidget):
    """The picture with « and » buttons, a "Slide n of N" label and, at the right, Expand (in the tab) or Close (in the
    large window). The place reached in each lab is kept in ``positions`` (lab -> index), which every viewer of the
    window shares."""

    expand_requested = Signal()
    close_requested = Signal()

    def __init__(self, positions: Dict[str, int], loaded: List[Tuple[str, int]], *, large: bool = False):
        super().__init__()
        self.positions, self.large = positions, large
        self.deck: Optional[Deck] = None
        self.theme: Theme = theme_for("light", "standard")
        self.image = SlideImage(loaded)
        self.prev_btn = QPushButton("«")
        self.next_btn = QPushButton("»")
        self.position = QLabel("")
        self.action_btn = QPushButton("Close" if large else "Expand")
        self.prev_btn.setAccessibleName("Previous slide")
        self.next_btn.setAccessibleName("Next slide")
        self.prev_btn.setToolTip("Previous slide (Left arrow or Page Up)")
        self.next_btn.setToolTip("Next slide (Right arrow or Page Down)")
        self.position.setAccessibleName("Slide position")
        self.position.setTextFormat(Qt.PlainText)
        if large:
            self.action_btn.setAccessibleName("Close the large slide window")
            self.action_btn.setToolTip("Close this window (Esc)")
            self.action_btn.clicked.connect(self.close_requested)
        else:
            self.action_btn.setAccessibleName("Open the lecture slides in a large window")
            self.action_btn.setToolTip("Open the slides in a large window you can resize")
            self.action_btn.clicked.connect(self.expand_requested)
        self.prev_btn.clicked.connect(self.prev)
        self.next_btn.clicked.connect(self.next)
        for key, step in ((Qt.Key_Left, -1), (Qt.Key_Right, 1), (Qt.Key_PageUp, -1), (Qt.Key_PageDown, 1)):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)     # works with focus on the picture or on any button here
            sc.activated.connect(lambda s=step: self.go(self.index() + s))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)
        lay.addWidget(self.image, 1)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.prev_btn)
        row.addWidget(self.next_btn)
        row.addWidget(self.position, 1)
        row.addWidget(self.action_btn)
        lay.addLayout(row)
        self.setTabOrder(self.image, self.prev_btn)
        self.setTabOrder(self.prev_btn, self.next_btn)
        self.setTabOrder(self.next_btn, self.action_btn)
        self.setFocusProxy(self.image)                       # focusing the viewer lands on the picture

    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.image.set_colors(theme)
        for b in (self.prev_btn, self.next_btn, self.action_btn):
            b.setStyleSheet(theme.button_css())              # set again on a text size change, so the buttons take the new font
        for b in (self.prev_btn, self.next_btn):
            b.setMinimumWidth(3 * self.fontMetrics().horizontalAdvance("M"))    # an easy target at every text size
        self.update()

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(self.theme.window))
        p.setPen(QPen(QColor(self.theme.border), 1))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))

    # ---- showing
    def index(self) -> int:
        return self.positions.get(self.deck.lab, 0) if self.deck is not None else 0

    def show_deck(self, deck: Optional[Deck]) -> None:
        self.deck = deck
        self.refresh()

    def go(self, index: int) -> None:
        """Show slide ``index`` (0-based) of the current deck; one past either end changes nothing."""
        if self.deck is None or not 0 <= index < self.deck.pages or index == self.index():
            return
        self.positions[self.deck.lab] = index
        self.refresh()

    def next(self) -> None:
        self.go(self.index() + 1)

    def prev(self) -> None:
        self.go(self.index() - 1)

    def refresh(self) -> None:
        """Draw the slide the window remembers for this lab, and enable the buttons that have somewhere to go."""
        if self.deck is None:
            return
        i = max(0, min(self.index(), self.deck.pages - 1))
        self.positions[self.deck.lab] = i
        self.image.show_slide(self.deck, i)
        self.position.setText(f"Slide {i + 1} of {self.deck.pages}")
        self.prev_btn.setEnabled(i > 0)
        self.next_btn.setEnabled(i < self.deck.pages - 1)


class SlideDialog(QDialog):
    """The large, resizable window for a deck (a normal window the student can move beside the lab); Esc closes it."""

    def __init__(self, parent: QWidget, deck: Deck, title: str, positions: Dict[str, int], loaded: List[Tuple[str, int]],
                 theme: Theme):
        super().__init__(parent)
        self.setWindowTitle(f"Lecture slides: {title}")
        self.setSizeGripEnabled(True)
        self.viewer = SlideViewer(positions, loaded, large=True)
        self.viewer.set_theme(theme)
        self.viewer.show_deck(deck)
        self.viewer.close_requested.connect(self.close)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(self.viewer)
        scr = (parent.screen() if parent is not None else None) or QApplication.primaryScreen()
        avail = scr.availableGeometry() if scr is not None else QRect(0, 0, 1280, 800)
        self.resize(int(avail.width() * 0.8), int(avail.height() * 0.8))
        self.setMinimumSize(300, 220)


class SlideSection(QWidget):
    """The Background tab's lower half: the heading "Lecture slides" over a viewer. Hidden for a lab without a deck and
    for a locked lab (whose content stays hidden). Remembers each lab's slide for as long as the window is open."""

    appeared = Signal()                                      # the section was hidden and now shows slides

    def __init__(self, root: str = DECK_ROOT):
        super().__init__()
        self.root = root
        self.positions: Dict[str, int] = {}                  # lab -> slide index; kept in memory only
        self.loaded: List[Tuple[str, int]] = []              # every picture read from disk (one per slide actually shown)
        self.lab: Optional[str] = None                       # the lab whose deck is showing, None when hidden
        self.title = ""
        self.dialog: Optional[SlideDialog] = None
        self.theme: Theme = theme_for("light", "standard")
        self.heading = QLabel("Lecture slides")
        self.heading.setAccessibleName("Lecture slides")
        self.viewer = SlideViewer(self.positions, self.loaded)
        self.viewer.expand_requested.connect(self.expand)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self.heading)
        lay.addWidget(self.viewer, 1)
        self.retype()
        self.setVisible(False)

    def retype(self) -> None:
        """The heading is bold at 1.2 times the text size, like the other panel headings."""
        f = QFont(QApplication.font())
        f.setBold(True)
        f.setPointSizeF(QApplication.font().pointSizeF() * HEADING_SECTION)
        self.heading.setFont(f)

    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.viewer.set_theme(theme)
        if self.dialog is not None:
            self.dialog.viewer.set_theme(theme)

    def show_lab(self, lab: Optional[str], locked: bool = False, title: str = "") -> bool:
        """Show the lab's deck (at the slide the student reached), or hide the section when the lab is locked or has no
        deck. The same lab again changes nothing. Returns whether slides are showing."""
        deck = None if locked or lab is None else load_deck(lab, self.root)
        new_lab = deck.lab if deck is not None else None
        if new_lab != self.lab:
            self.close_dialog()                              # a large window belongs to the lab it was opened for
        self.lab, self.title = new_lab, title
        was = not self.isHidden()
        self.viewer.show_deck(deck)
        self.setVisible(deck is not None)
        if deck is not None and not was:
            self.appeared.emit()
        return deck is not None

    def expand(self) -> None:
        """Open the deck in the large window (or bring the open one forward)."""
        if self.lab is None:
            return
        if self.dialog is not None:
            self.dialog.raise_()
            self.dialog.activateWindow()
            return
        deck = load_deck(self.lab, self.root)
        if deck is None:
            return
        self.dialog = SlideDialog(self.window(), deck, self.title or self.lab, self.positions, self.loaded, self.theme)
        self.dialog.finished.connect(self._dialog_closed)
        self.dialog.show()

    def _dialog_closed(self) -> None:
        dlg, self.dialog = self.dialog, None
        self.viewer.refresh()                                # the tab shows the slide the large window ended on
        if dlg is not None:
            dlg.deleteLater()

    def close_dialog(self) -> None:
        if self.dialog is not None:
            self.dialog.close()
