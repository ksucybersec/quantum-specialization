"""Small drawn glyphs shared by the Lab 4 and Lab 5 pictures: a hooded attacker and an observer eye.

Both are QPainter shapes that stay readable from about 22 to 28 px. They use theme colours for the outline and ring, so
they work in Light, Dark and the colour-friendly palettes. The glyph never carries the state alone: the caller draws the
words next to it, and an active glyph also gets a red ring (a shape, not just a colour).
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen

from cps_window.theme import Theme

EYE_RED = "#FF4A3D"                                      # the two eyes under the hood: on near-black, so bright in every theme
HOOD_DARK, HOOD_DARK_ON_DARK = "#1B1F27", "#2B313D"      # hood and shoulders; the dark theme uses a lighter charcoal plus a light outline


def _ring(p: QPainter, r: QRectF, th: Theme) -> None:
    pen = QPen(QColor(th.drop), max(2.0, r.width() / 10))
    p.setPen(pen); p.setBrush(Qt.NoBrush)
    p.drawEllipse(r.adjusted(0.5, 0.5, -0.5, -0.5))


def draw_attacker(p: QPainter, rect: QRectF, th: Theme, active: bool = False) -> None:
    """A hooded figure: dark hood and shoulders, a black face opening and two small red eyes. Active adds a red ring."""
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    s = min(rect.width(), rect.height())
    r = QRectF(rect.center().x() - s / 2, rect.center().y() - s / 2, s, s)
    if active:
        _ring(p, r, th)
    inner = r.adjusted(s * 0.12, s * 0.10, -s * 0.12, -s * 0.08)
    x0, y0, w, h = inner.left(), inner.top(), inner.width(), inner.height()
    fill = QColor(HOOD_DARK_ON_DARK if th.dark else HOOD_DARK)
    pen = QPen(QColor(th.text), max(1.0, s / 18)); pen.setJoinStyle(Qt.RoundJoin)
    # shoulders: a wide rounded base
    sh = QPainterPath()
    sh.moveTo(x0, y0 + h)
    sh.quadTo(x0 + w * 0.02, y0 + h * 0.62, x0 + w * 0.30, y0 + h * 0.58)
    sh.lineTo(x0 + w * 0.70, y0 + h * 0.58)
    sh.quadTo(x0 + w * 0.98, y0 + h * 0.62, x0 + w, y0 + h)
    sh.closeSubpath()
    # hood: a pointed dome over the head
    hd = QPainterPath()
    hd.moveTo(x0 + w * 0.22, y0 + h * 0.66)
    hd.quadTo(x0 + w * 0.12, y0 + h * 0.18, x0 + w * 0.50, y0)
    hd.quadTo(x0 + w * 0.88, y0 + h * 0.18, x0 + w * 0.78, y0 + h * 0.66)
    hd.closeSubpath()
    p.setPen(pen); p.setBrush(fill)
    p.drawPath(sh.united(hd))
    # face opening
    face = QRectF(x0 + w * 0.30, y0 + h * 0.28, w * 0.40, h * 0.34)
    p.setPen(Qt.NoPen); p.setBrush(QColor("#05070A"))
    p.drawEllipse(face)
    # two small red eyes
    er = max(1.0, s * 0.055)
    p.setBrush(QColor(EYE_RED))
    for fx in (0.40, 0.60):
        p.drawEllipse(QPointF(x0 + w * fx, y0 + h * 0.44), er, er * 0.9)
    p.restore()


def draw_observer(p: QPainter, rect: QRectF, th: Theme, active: bool = False) -> None:
    """A plain eye: almond outline, iris and pupil. Active adds a red ring."""
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    s = min(rect.width(), rect.height())
    r = QRectF(rect.center().x() - s / 2, rect.center().y() - s / 2, s, s)
    if active:
        _ring(p, r, th)
    c = r.center()
    hw, hh = s * 0.36, s * 0.22
    eye = QPainterPath()
    eye.moveTo(c.x() - hw, c.y())
    eye.quadTo(c.x(), c.y() - hh * 2, c.x() + hw, c.y())
    eye.quadTo(c.x(), c.y() + hh * 2, c.x() - hw, c.y())
    pen = QPen(QColor(th.text), max(1.2, s / 14)); pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen); p.setBrush(QColor(th.base))
    p.drawPath(eye)
    p.setPen(Qt.NoPen); p.setBrush(QColor(th.text))
    p.drawEllipse(c, s * 0.15, s * 0.15)
    p.setBrush(QColor(th.base))
    p.drawEllipse(QPointF(c.x() - s * 0.04, c.y() - s * 0.04), s * 0.04, s * 0.04)
    p.restore()


__all__ = ["draw_attacker", "draw_observer", "EYE_RED"]
