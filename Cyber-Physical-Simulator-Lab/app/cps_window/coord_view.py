"""Lab 5 picture (Qt side): draws the frames of ``coord_model.build_model`` as simple bold pictograms, with the same replay
buttons (First, Back, Play, Next, Last, Speed, scrub) and theme handling as the Lab 4 ``SecurityPanel``, whose code it reuses.
Nothing is simulated here: stepping only moves between frames the model already holds. Words and shapes carry every outcome
as well as colour. Archive-only: this panel is not wired into app.py (see the Lab 5 notes in council/lab).
"""
from __future__ import annotations

import html
import math
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPolygonF

from cps_window.coord_model import NOTE, PACKETS, STATE_WORDS
from cps_window.glyphs import draw_attacker
from cps_window.security_view import SecurityCanvas, SecurityPanel, tone_colors
from cps_window.theme import Theme

STATE_TONE = {"fresh": "ok", "holding": "warn", "fallback": "bad"}


# ---------------------------------------------------------------- pictograms (no state, theme colours only)
def _pen(th: Theme, w: float = 2.6, color: Optional[str] = None, style=Qt.SolidLine) -> QPen:
    pen = QPen(QColor(color or th.text), w, style)
    pen.setCapStyle(Qt.RoundCap); pen.setJoinStyle(Qt.RoundJoin)
    return pen


def draw_control_centre(p: QPainter, r: QRectF, th: Theme) -> None:
    p.save(); p.setRenderHint(QPainter.Antialiasing)
    scr = QRectF(r.left(), r.top(), r.width(), r.height() * 0.72)
    p.setPen(_pen(th, 3)); p.setBrush(QColor(th.alt_base)); p.drawRoundedRect(scr, 5, 5)
    p.setPen(_pen(th, 2.4, th.muted))
    for i in range(3):
        y = scr.top() + scr.height() * (0.25 + 0.25 * i)
        p.drawLine(QPointF(scr.left() + scr.width() * 0.2, y), QPointF(scr.left() + scr.width() * (0.8 - 0.15 * i), y))
    p.setPen(_pen(th, 3))
    c = scr.center().x()
    p.drawLine(QPointF(c, scr.bottom()), QPointF(c, r.bottom() - 2))
    p.drawLine(QPointF(c - r.width() * 0.22, r.bottom() - 2), QPointF(c + r.width() * 0.22, r.bottom() - 2))
    p.restore()


def draw_generator(p: QPainter, r: QRectF, th: Theme, fill: str, fg: str) -> None:
    p.save(); p.setRenderHint(QPainter.Antialiasing)
    s = min(r.width(), r.height())
    box = QRectF(r.center().x() - s / 2, r.center().y() - s / 2, s, s)
    p.setPen(_pen(th, 3)); p.setBrush(QColor(fill)); p.drawEllipse(box)
    path = QPainterPath(QPointF(box.left() + s * 0.2, box.center().y()))
    path.cubicTo(QPointF(box.left() + s * 0.35, box.top() + s * 0.2), QPointF(box.left() + s * 0.45, box.top() + s * 0.2),
                 QPointF(box.center().x(), box.center().y()))
    path.cubicTo(QPointF(box.left() + s * 0.55, box.bottom() - s * 0.2), QPointF(box.left() + s * 0.65, box.bottom() - s * 0.2),
                 QPointF(box.right() - s * 0.2, box.center().y()))
    p.setPen(_pen(th, 3, fg)); p.setBrush(Qt.NoBrush); p.drawPath(path)
    p.restore()


def draw_breaker(p: QPainter, r: QRectF, th: Theme, is_open: bool) -> None:
    p.save(); p.setRenderHint(QPainter.Antialiasing)
    p.setPen(_pen(th, 2)); p.setBrush(QColor(th.alt_base)); p.drawRoundedRect(r, 6, 6)
    y = r.center().y() + (r.height() * 0.12 if is_open else 0)
    a, b = QPointF(r.left() + r.width() * 0.2, y), QPointF(r.right() - r.width() * 0.2, y)
    p.setPen(_pen(th, 4.5, th.drop if is_open else th.text))
    p.drawLine(QPointF(r.left(), y), a); p.drawLine(b, QPointF(r.right(), y))
    tip = QPointF(b.x() - r.width() * 0.12, y - r.height() * 0.38) if is_open else b
    p.drawLine(a, tip)
    p.setBrush(QColor(th.text)); p.setPen(Qt.NoPen)
    p.drawEllipse(a, 4, 4); p.drawEllipse(b, 4, 4)
    p.restore()


def draw_battery(p: QPainter, r: QRectF, th: Theme, frac: float, fill: str) -> None:
    p.save(); p.setRenderHint(QPainter.Antialiasing)
    body = QRectF(r.left(), r.top() + r.height() * 0.08, r.width(), r.height() * 0.92)
    p.setPen(_pen(th, 3)); p.setBrush(QColor(th.base)); p.drawRoundedRect(body, 6, 6)
    p.setBrush(QColor(th.text)); p.drawRect(QRectF(r.center().x() - r.width() * 0.18, r.top(), r.width() * 0.36, r.height() * 0.08))
    f = max(0.0, min(1.0, frac))
    if f > 0:
        inner = body.adjusted(5, 5, -5, -5)
        h = inner.height() * f
        p.setPen(Qt.NoPen); p.setBrush(QColor(fill)); p.drawRect(QRectF(inner.left(), inner.bottom() - h, inner.width(), h))
    p.setPen(_pen(th, 1.5, th.muted))
    for q in (0.25, 0.5, 0.75):
        y = body.bottom() - body.height() * q
        p.drawLine(QPointF(body.left() + 3, y), QPointF(body.left() + 11, y))
    p.restore()


def draw_load(p: QPainter, r: QRectF, th: Theme) -> None:
    """A house with an upward arrow: a load that is being pushed up."""
    p.save(); p.setRenderHint(QPainter.Antialiasing)
    hw = r.width() * 0.72
    roof = QPolygonF([QPointF(r.left(), r.top() + r.height() * 0.45), QPointF(r.left() + hw / 2, r.top() + r.height() * 0.08),
                      QPointF(r.left() + hw, r.top() + r.height() * 0.45)])
    p.setPen(_pen(th, 3)); p.setBrush(QColor(th.alt_base))
    p.drawPolygon(roof)
    p.drawRect(QRectF(r.left() + hw * 0.12, r.top() + r.height() * 0.45, hw * 0.76, r.height() * 0.5))
    ax = r.right() - r.width() * 0.1
    p.setPen(_pen(th, 4, th.drop))
    p.drawLine(QPointF(ax, r.bottom() - r.height() * 0.1), QPointF(ax, r.top() + r.height() * 0.15))
    p.drawLine(QPointF(ax, r.top() + r.height() * 0.15), QPointF(ax - 6, r.top() + r.height() * 0.3))
    p.drawLine(QPointF(ax, r.top() + r.height() * 0.15), QPointF(ax + 6, r.top() + r.height() * 0.3))
    p.restore()


def draw_shield(p: QPainter, r: QRectF, th: Theme, mark: str, tone: str) -> None:
    """A shield with a mark: tick, cross or dash (the mark is a shape, so the state never rests on colour alone)."""
    p.save(); p.setRenderHint(QPainter.Antialiasing)
    fill, fg = tone_colors(th, tone)
    x0, y0, w, h = r.left(), r.top(), r.width(), r.height()
    sh = QPainterPath(QPointF(x0, y0 + h * 0.12))
    sh.lineTo(QPointF(x0 + w / 2, y0)); sh.lineTo(QPointF(x0 + w, y0 + h * 0.12))
    sh.cubicTo(QPointF(x0 + w, y0 + h * 0.65), QPointF(x0 + w * 0.7, y0 + h * 0.88), QPointF(x0 + w / 2, y0 + h))
    sh.cubicTo(QPointF(x0 + w * 0.3, y0 + h * 0.88), QPointF(x0, y0 + h * 0.65), QPointF(x0, y0 + h * 0.12))
    p.setPen(_pen(th, 3, th.text, Qt.DashLine if tone == "none" else Qt.SolidLine)); p.setBrush(QColor(fill)); p.drawPath(sh)
    c = QPointF(x0 + w / 2, y0 + h * 0.46); q = w * 0.2
    p.setPen(_pen(th, 4, fg)); p.setBrush(Qt.NoBrush)
    if mark == "tick":
        p.drawPolyline(QPolygonF([QPointF(c.x() - q, c.y()), QPointF(c.x() - q / 3, c.y() + q * 0.8), QPointF(c.x() + q, c.y() - q * 0.8)]))
    elif mark == "cross":
        p.drawLine(QPointF(c.x() - q, c.y() - q), QPointF(c.x() + q, c.y() + q))
        p.drawLine(QPointF(c.x() - q, c.y() + q), QPointF(c.x() + q, c.y() - q))
    else:
        p.drawLine(QPointF(c.x() - q, c.y()), QPointF(c.x() + q, c.y()))
    p.restore()


def draw_microgrid(p: QPainter, r: QRectF, th: Theme, collapsed: bool) -> None:
    """An island ring around three small buildings; a collapsed island has a dashed ring and a big cross over it."""
    p.save(); p.setRenderHint(QPainter.Antialiasing)
    s = min(r.width(), r.height())
    box = QRectF(r.center().x() - s / 2, r.center().y() - s / 2, s, s)
    p.setPen(_pen(th, 3, th.drop if collapsed else th.text, Qt.DashLine if collapsed else Qt.SolidLine))
    p.setBrush(QColor(th.alt_base)); p.drawEllipse(box)
    p.setPen(_pen(th, 2.4)); p.setBrush(QColor(th.base))
    for fx, fh in ((0.27, 0.22), (0.45, 0.32), (0.63, 0.2)):
        bw = s * 0.15
        p.drawRect(QRectF(box.left() + s * fx, box.center().y() + s * 0.12 - s * fh, bw, s * fh))
    if collapsed:
        q = s * 0.3
        p.setPen(_pen(th, 6, th.drop)); c = box.center()
        p.drawLine(QPointF(c.x() - q, c.y() - q), QPointF(c.x() + q, c.y() + q))
        p.drawLine(QPointF(c.x() - q, c.y() + q), QPointF(c.x() + q, c.y() - q))
    p.restore()


def draw_packet(p: QPainter, r: QRectF, th: Theme, dropped: bool) -> None:
    p.save(); p.setRenderHint(QPainter.Antialiasing)
    p.setPen(_pen(th, 1.8, th.drop if dropped else th.text, Qt.DashLine if dropped else Qt.SolidLine))
    p.setBrush(QColor(th.base if dropped else th.alt_base)); p.drawRect(r)
    p.drawLine(r.topLeft(), r.center()); p.drawLine(r.topRight(), r.center())
    if dropped:
        p.setPen(_pen(th, 3, th.drop))
        p.drawLine(r.topLeft() + QPointF(-2, -2), r.bottomRight() + QPointF(2, 2))
        p.drawLine(r.bottomLeft() + QPointF(-2, 2), r.topRight() + QPointF(2, -2))
    p.restore()


# ---------------------------------------------------------------- the canvas
class CoordCanvas(SecurityCanvas):
    """Draws one Lab 5 frame. ``boxes`` lists every text drawn (box, words) so the self-test can check for overlap and clipping."""

    def __init__(self):
        super().__init__()
        self.boxes: List[Tuple[QRectF, str]] = []
        self.overflow: List[Tuple[QRectF, str]] = []
        self.setAccessibleName("Lab 5 picture")

    def _fit_height(self) -> None:
        self.setMinimumSize(640, 400)

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802
        pass

    # -- small helpers
    def _text(self, p: QPainter, r: QRectF, text: str, bold: bool = False, align=Qt.AlignCenter, color: Optional[str] = None,
              wrap: bool = True, italic: bool = False) -> QRectF:
        f = QFont(self.font()); f.setBold(bold); f.setItalic(italic)
        p.setFont(f); p.setPen(QColor(color or self.theme.text))
        fm = QFontMetrics(f)
        if wrap:
            flags = int(align | Qt.TextWordWrap)
            used = fm.boundingRect(r.toRect(), flags, text)
            p.drawText(r, flags, text)
        else:
            text = fm.elidedText(text, Qt.ElideRight, int(r.width()))
            flags = int(align | Qt.AlignVCenter)
            used = fm.boundingRect(r.toRect(), flags, text)
            p.drawText(r, flags, text)
        p.setFont(self.font())
        box = QRectF(used)
        if wrap and (used.height() > r.height() + 2 or used.width() > r.width() + 2):
            self.overflow.append((box, text))                     # the words do not fit the room given to them
        self.boxes.append((box, text))
        return box

    def _line(self, p: QPainter, a: QPointF, b: QPointF, attack: bool = False, arrow: bool = True, width: float = 3.0) -> None:
        th = self.theme
        col = th.drop if attack else th.text
        p.setPen(QPen(QColor(col), width, Qt.DashLine if attack else Qt.SolidLine)); p.setBrush(Qt.NoBrush)
        p.drawLine(a, b)
        if arrow:
            ang = math.atan2(b.y() - a.y(), b.x() - a.x())
            head = QPolygonF([b, QPointF(b.x() - 12 * math.cos(ang - 0.45), b.y() - 12 * math.sin(ang - 0.45)),
                              QPointF(b.x() - 12 * math.cos(ang + 0.45), b.y() - 12 * math.sin(ang + 0.45))])
            p.setBrush(QColor(col)); p.setPen(Qt.NoPen); p.drawPolygon(head)

    def _attacker(self, p: QPainter, c: QPointF, size: float, label: str, active: bool = True) -> QRectF:
        """The hooded-attacker glyph centred on c, with its word underneath."""
        box = QRectF(c.x() - size / 2, c.y() - size / 2, size, size)
        draw_attacker(p, box, self.theme, active)
        lh = QFontMetrics(self.font()).height()
        self._text(p, QRectF(c.x() - 70, box.bottom() + 2, 140, lh * 1.2), label, bold=True, wrap=False)
        return box

    # -- the frame
    def paintEvent(self, _ev) -> None:  # noqa: N802
        th = self.theme
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(th.base))
        p.setPen(QPen(QColor(th.border), 1)); p.setBrush(Qt.NoBrush)
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        self.rects, self.pills, self.boxes, self.overflow, self.marker = {}, [], [], [], None
        p.setFont(self.font())
        fm = QFontMetrics(self.font())
        lh = fm.height()
        m, fr = self.model, self.frame
        if m is None:
            p.setPen(QColor(th.muted)); p.drawText(self.rect(), Qt.AlignCenter, "No simulation yet.")
            return
        W, H = self.width(), self.height()
        cap_h = lh * 2.4
        area = QRectF(10, 8, W - 20, H - cap_h - 16)
        sc = fr.get("scene") if fr else None
        if sc is None:
            self._text(p, area, "Press Next or Play to step through the recorded results.", color=th.muted)
        else:
            {"setpoints": self._setpoints, "battery": self._battery, "freq": self._freq, "demand_command": self._demand_command,
             "breaker_sis": self._breaker_sis}[sc["kind"]](p, fm, area, sc)
        extra = " The three generators share one run-wide state: this run does not record them one by one." if sc and sc["kind"] == "setpoints" else ""
        self._text(p, QRectF(8, H - cap_h, W - 16, cap_h), f"{NOTE}.{extra}", align=Qt.AlignLeft | Qt.AlignVCenter, italic=True)

    # -- 5.1
    def _setpoints(self, p: QPainter, fm: QFontMetrics, a: QRectF, sc: Dict[str, Any]) -> None:
        th, lh = self.theme, fm.height()
        s = min(a.width() * 0.13, a.height() * 0.26, 90.0)
        py = a.top() + a.height() * 0.30
        cc = QRectF(a.left() + 8, py - s / 2, s, s)
        draw_control_centre(p, cc, th)
        self._text(p, QRectF(cc.left() - 10, cc.bottom() + 3, s + 20, lh * 2.4), "Control centre", bold=True)
        x1, x2 = cc.right() + 16, a.left() + a.width() * 0.56
        ph = 28.0
        pipe = QRectF(x1, py - ph / 2, x2 - x1, ph)
        p.setPen(_pen(th, 2.6)); p.setBrush(QColor(th.base)); p.drawRoundedRect(pipe, 8, 8)
        load = sc["link_load"]
        over = load > 1.0
        fill = th.drop if over else th.cable
        fw = (pipe.width() - 6) * min(load, 1.0)
        if fw > 0:
            p.setPen(Qt.NoPen); p.setBrush(QColor(fill)); p.drawRoundedRect(QRectF(pipe.left() + 3, pipe.top() + 3, fw, ph - 6), 5, 5)
        p.setPen(_pen(th, 2.6)); p.setBrush(Qt.NoBrush); p.drawRoundedRect(pipe, 8, 8)
        word = f"Link load {load:.2f}" + (": FULL, setpoints are dropped" if over else ": room left")
        self._text(p, QRectF(pipe.left(), pipe.bottom() + 4, pipe.width(), lh * 1.3), word, bold=True, wrap=False)
        # setpoint packets above the pipe: ten marks stand for all the issued setpoints, crossed ones for the dropped share
        pw, pkh = 18.0, 13.0
        gap = (pipe.width() - PACKETS * pw) / (PACKETS + 1)
        for i in range(PACKETS):
            x = pipe.left() + gap * (i + 1) + pw * i
            draw_packet(p, QRectF(x, pipe.top() - pkh - 8, pw, pkh), th, i >= PACKETS - sc["crossed"])
        self._text(p, QRectF(pipe.left() - 40, pipe.top() - pkh - 12 - lh * 1.3, pipe.width() + 80, lh * 1.3),
                   "Setpoint packets (crossed = dropped share)", wrap=False)
        # flood: the attacker pushes traffic into the link
        fy = pipe.bottom() + lh * 1.3 + 14
        if sc["flood"]:
            g = min(40.0, a.height() * 0.13)
            cx = pipe.center().x()
            box = self._attacker(p, QPointF(cx, fy + g / 2 + 6), g, "Flood", True)
            self._line(p, QPointF(cx, box.top() - 2), QPointF(cx, pipe.bottom() + lh * 1.3 + 4), attack=True)
            self._text(p, QRectF(cx + g / 2 + 14, box.top(), pipe.width() * 0.5, lh * 2.6),
                       f"{sc['intensity']} messages per tick of {sc['cls']} traffic", align=Qt.AlignLeft | Qt.AlignVCenter)
        else:
            self._text(p, QRectF(pipe.left(), fy + 4, pipe.width(), lh * 1.3), "No flood in this step", color=th.muted, wrap=False)
        # fan out to three generators
        gx = a.left() + a.width() * 0.78
        gs = min(44.0, a.height() * 0.13)
        fill_g, fg = tone_colors(th, STATE_TONE[sc["state"]])
        ys = [py - a.height() * 0.22, py, py + a.height() * 0.22]
        p.setPen(QPen(QColor(th.text), 3, Qt.DashLine if sc["state"] == "fallback" else Qt.SolidLine))
        for y in ys:
            p.drawLine(QPointF(x2, py), QPointF(gx - gs / 2 - 2, y))
        p.setBrush(QColor(th.text)); p.setPen(Qt.NoPen); p.drawEllipse(QPointF(x2, py), 5, 5)
        for i, y in enumerate(ys):
            draw_generator(p, QRectF(gx - gs / 2, y - gs / 2, gs, gs), th, fill_g, fg)
            self._text(p, QRectF(gx + gs / 2 + 6, y - lh * 0.7, a.right() - gx - gs / 2 - 8, lh * 1.4), f"Generator {i + 1}",
                       bold=True, align=Qt.AlignLeft | Qt.AlignVCenter, wrap=False)
        # the numbers
        self._text(p, QRectF(a.left() + 8, a.bottom() - lh * 4.6, a.width() * 0.62, lh * 2.4),
                   f"{sc['issued']:,} setpoints: {sc['on_time']:,} on time, {sc['late']:,} late, {sc['dropped']:,} dropped ({sc['missed_pct']}%). "
                   f"Critical load energy not served: {sc['eens_crit']:.6g} kWh.", align=Qt.AlignLeft | Qt.AlignVCenter)
        # the three states; the one now in force is outlined and ticked
        gwid = (a.width() - 16 - 16) / 3
        for i, key in enumerate(("fresh", "holding", "fallback")):
            r = QRectF(a.left() + 8 + i * (gwid + 8), a.bottom() - lh * 2.0, gwid, lh * 2.0)
            on = key == sc["state"]
            fl, fgc = tone_colors(th, STATE_TONE[key]) if on else (th.alt_base, th.muted)
            p.setPen(QPen(QColor(th.text if on else th.border), 3 if on else 1.2, Qt.SolidLine if on else Qt.DashLine))
            p.setBrush(QColor(fl)); p.drawRoundedRect(r, 6, 6)
            self._text(p, r.adjusted(6, 0, -6, 0), ("NOW: " if on else "") + STATE_WORDS[key], bold=on, color=fgc, wrap=False)
            self.pills.append((r, STATE_WORDS[key]))

    # -- 5.2 shared strip
    def _strip(self, p: QPainter, fm: QFontMetrics, r: QRectF, title: str, axis: Tuple[float, float],
               marks: List[Tuple[str, float, bool, bool]], stages: Optional[int]) -> None:
        """A panel with a Hz strip. marks: (label, Hz, above the line, collapsed)."""
        th, lh = self.theme, fm.height()
        p.setPen(QPen(QColor(th.border), 1.5, Qt.DashLine)); p.setBrush(Qt.NoBrush); p.drawRoundedRect(r, 8, 8)
        self._text(p, QRectF(r.left() + 8, r.top() + 4, r.width() - 16, lh * 2.4), title, bold=True)
        lo, hi = axis
        x0, x1 = r.left() + 24, r.right() - 24
        y = r.top() + r.height() * 0.52

        def xs(hz: float) -> float:
            return x0 + (x1 - x0) * (hz - lo) / (hi - lo)
        p.setPen(_pen(th, 3)); p.drawLine(QPointF(x0, y), QPointF(x1, y))
        for hz in range(int(math.ceil(lo)), int(hi) + 1):
            x = xs(float(hz))
            p.setPen(_pen(th, 2.2, th.text if hz == 60 else th.muted)); p.drawLine(QPointF(x, y - 7), QPointF(x, y + 7))
            self._text(p, QRectF(x - 24, y + 21, 48, lh * 1.2), f"{hz} Hz", wrap=False, color=th.text if hz == 60 else th.muted)
        used: List[QRectF] = []
        for label, hz, above, collapsed in marks:
            x = xs(max(lo, min(hi, hz)))
            fill, fg = tone_colors(th, "bad" if collapsed else "info")
            if above:
                tri = QPolygonF([QPointF(x, y - 3), QPointF(x - 9, y - 3 - 16), QPointF(x + 9, y - 3 - 16)])
            else:
                tri = QPolygonF([QPointF(x, y + 3), QPointF(x - 9, y + 19), QPointF(x + 9, y + 19)])
            p.setPen(_pen(th, 2)); p.setBrush(QColor(fill)); p.drawPolygon(tri)
            text = f"{label}: {hz:.3f} Hz" + (", island collapsed" if collapsed else "")
            w = QFontMetrics(self.font()).horizontalAdvance(text) + 14
            bx = max(r.left() + 6, min(r.right() - 6 - w, x - w / 2))
            by = y - 3 - 16 - lh * 1.5 - 4 if above else y + 21 + lh * 1.2 + 4
            rr = QRectF(bx, by, w, lh * 1.4)
            p.setPen(QPen(QColor(th.text), 1)); p.setBrush(QColor(fill)); p.drawRoundedRect(rr, 6, 6)
            self._text(p, rr, text, bold=True, color=fg, wrap=False)
            self.pills.append((rr, text)); used.append(rr)
        if stages is not None:
            ty = r.bottom() - lh * 1.8 - 6
            lw = fm.horizontalAdvance("Shedding stages used:") + 12
            self._text(p, QRectF(r.left() + 10, ty, lw, lh * 1.4), "Shedding stages used:", align=Qt.AlignLeft | Qt.AlignVCenter, wrap=False)
            x = r.left() + 10 + lw
            if stages == 0:
                self._text(p, QRectF(x, ty, 60, lh * 1.4), "none", bold=True, align=Qt.AlignLeft | Qt.AlignVCenter, wrap=False)
            for i in range(stages):
                rr = QRectF(x + i * (lh * 1.6 + 4), ty, lh * 1.6, lh * 1.4)
                fill, fg = tone_colors(th, "warn")
                p.setPen(QPen(QColor(th.text), 1.5)); p.setBrush(QColor(fill)); p.drawRect(rr)
                self._text(p, rr, str(i + 1), bold=True, color=fg, wrap=False)

    def _gutter(self, p: QPainter, fm: QFontMetrics, r: QRectF) -> None:
        """The break between the two models: two dashed ends that do not meet, and the words."""
        th, lh = self.theme, fm.height()
        cy = r.center().y()
        p.setPen(_pen(th, 3, th.muted, Qt.DashLine))
        p.drawLine(QPointF(r.left() + 2, cy), QPointF(r.center().x() - 8, cy))
        p.drawLine(QPointF(r.center().x() + 8, cy), QPointF(r.right() - 2, cy))
        p.setPen(_pen(th, 4, th.drop))
        p.drawLine(QPointF(r.center().x() - 6, cy - 9), QPointF(r.center().x() + 6, cy + 9))
        self._text(p, QRectF(r.left() + 4, cy + 14, r.width() - 8, lh * 4.2), "NOT JOINED: two different models", bold=True, color=th.muted,
                   align=Qt.AlignHCenter | Qt.AlignTop)

    def _two_panels(self, a: QRectF, gw: float = 124.0) -> Tuple[QRectF, QRectF, QRectF]:
        pw = (a.width() - gw) / 2
        return (QRectF(a.left(), a.top(), pw, a.height()), QRectF(a.left() + pw, a.top(), gw, a.height()),
                QRectF(a.left() + pw + gw, a.top(), pw, a.height()))

    def _battery(self, p: QPainter, fm: QFontMetrics, a: QRectF, sc: Dict[str, Any]) -> None:
        th, lh = self.theme, fm.height()
        left, gut, right = self._two_panels(a)
        p.setPen(QPen(QColor(th.border), 1.5)); p.setBrush(Qt.NoBrush); p.drawRoundedRect(left, 8, 8)
        self._text(p, QRectF(left.left() + 8, left.top() + 4, left.width() - 16, lh * 2.4), "Battery (energy balance model)", bold=True)
        cap = sc["cap"]
        bw = min(left.width() * 0.2, 70.0)
        bh = min(left.height() * 0.5, 170.0)
        bx, by = left.left() + 22, left.top() + lh * 2.8 + 6
        frac = sc["left"] / cap if cap > 0 else 0.0
        draw_battery(p, QRectF(bx, by, bw, bh), th, frac, tone_colors(th, "ok" if sc["left"] > 0 else "bad")[0])
        tx = bx + bw + 14
        tw = left.right() - tx - 8
        words = [f"Generation falls {sc['drop_pct']:g}% at minute 5 ({sc['shortfall_kw']:g} kW short).",
                 "No battery" if cap <= 0 else f"{cap:g} kWh battery", f"limited to {sc['max_kw']:g} kW"]
        if cap > 0:
            words.append("never emptied" if sc["empty_min"] is None else f"EMPTY at minute {sc['empty_min']:g}")
            words.append(f"{sc['left']:g} kWh left at the end of the hour")
        self._text(p, QRectF(tx, by, tw, bh), "\n".join(words), align=Qt.AlignLeft | Qt.AlignTop)
        # peak power as a bar against the power limit
        py = by + bh + 12
        self._text(p, QRectF(left.left() + 10, py, left.width() - 20, lh * 1.3),
                   f"Peak discharge {sc['peak_kw']:g} kW of {sc['max_kw']:g} kW", align=Qt.AlignLeft | Qt.AlignVCenter, wrap=False)
        bar = QRectF(left.left() + 10, py + lh * 1.4 + 2, left.width() - 20, 12)
        p.setPen(_pen(th, 1.6)); p.setBrush(QColor(th.base)); p.drawRect(bar)
        if sc["max_kw"] > 0:
            p.setPen(Qt.NoPen); p.setBrush(QColor(th.cable))
            p.drawRect(QRectF(bar.left() + 1, bar.top() + 1, (bar.width() - 2) * min(1.0, sc["peak_kw"] / sc["max_kw"]), 10))
        # the shortfall and what it cost, as a marker
        my = bar.bottom() + 10
        fill, fg = tone_colors(th, "bad" if sc["eens"] > 0 else "ok")
        rr = QRectF(left.left() + 10, my, left.width() - 20, lh * 2.4)
        p.setPen(QPen(QColor(th.text), 1.2)); p.setBrush(QColor(fill)); p.drawRoundedRect(rr, 6, 6)
        mark = "MARKER: load not served " if sc["eens"] > 0 else "MARKER: all load served "
        self._text(p, rr.adjusted(8, 0, -8, 0), f"{mark}{sc['eens']:.4g} kWh (critical {sc['eens_crit']:.4g} kWh)", bold=True, color=fg)
        self.pills.append((rr, mark))
        self._gutter(p, fm, gut)
        sm = sc["seam"]
        self._strip(p, fm, right, "Frequency strip (a separate island run, 60 s)", sc["axis"],
                    [("Shedding on", sm["nadir_on"], True, False), ("Shedding off", sm["nadir_off"], False, False)], sm["stage"])

    def _freq(self, p: QPainter, fm: QFontMetrics, a: QRectF, sc: Dict[str, Any]) -> None:
        th, lh = self.theme, fm.height()
        left, gut, right = self._two_panels(a)
        p.setPen(QPen(QColor(th.border), 1.5, Qt.DashLine)); p.setBrush(Qt.NoBrush); p.drawRoundedRect(left, 8, 8)
        self._text(p, QRectF(left.left() + 8, left.top() + 4, left.width() - 16, lh * 2.4), "Battery (energy balance model)", bold=True,
                   color=th.muted)
        bw, bh = min(left.width() * 0.22, 70.0), min(left.height() * 0.4, 150.0)
        draw_battery(p, QRectF(left.center().x() - bw / 2, left.top() + lh * 3 + 8, bw, bh), th, 0.0, th.base)
        self._text(p, QRectF(left.left() + 12, left.top() + lh * 3 + 8 + bh + 10, left.width() - 24, lh * 4),
                   "Not part of this panel. See the battery energy panel.", color=th.muted)
        self._gutter(p, fm, gut)
        on, off = sc["on"], sc["off"]
        self._strip(p, fm, right, f"Frequency strip: {sc['loss_pct']}% of generation lost", sc["axis"],
                    [("Shedding on", on["nadir"], True, on["collapsed"]), ("Shedding off", off["nadir"], False, off["collapsed"])], on["stage"])

    # -- 5.3
    def _demand_command(self, p: QPainter, fm: QFontMetrics, a: QRectF, sc: Dict[str, Any]) -> None:
        th, lh = self.theme, fm.height()
        sides = sc["sides"]
        n = len(sides)
        cw = (a.width() - 12 * (n - 1)) / n
        for i, sd in enumerate(sides):
            col = QRectF(a.left() + i * (cw + 12), a.top(), cw, a.height())
            p.setPen(QPen(QColor(th.border), 1.5)); p.setBrush(Qt.NoBrush); p.drawRoundedRect(col, 8, 8)
            self._text(p, QRectF(col.left() + 8, col.top() + 4, col.width() - 16, lh * 1.5), sd["title"], bold=True, wrap=False)
            rows = max(1, len(sd["who"]))
            rh = min(78.0, (col.height() * 0.46) / rows)
            g = min(44.0, rh - lh * 1.4)
            y = col.top() + lh * 1.8 + 8
            if not sd["who"]:
                self._text(p, QRectF(col.left() + 10, y, col.width() - 20, rh * 1.2), "No attacker in this arm", color=th.muted)
            for k, who in enumerate(sd["who"]):
                cy = y + k * rh + rh / 2 - lh * 0.5
                gx = col.left() + 16 + g / 2 + 10
                box = self._attacker(p, QPointF(gx, cy), g, "Attacker", True)
                tx = box.right() + 70
                self._line(p, QPointF(box.right() + 8, cy), QPointF(tx - 6, cy), attack=True)
                tgt = QRectF(tx, cy - g / 2, g * 1.2, g)
                if who == "demand":
                    draw_load(p, tgt, th)
                    note = "Surge of load" + (" (hardened + QDS armed)" if sd["defended"] else "")
                else:
                    draw_breaker(p, tgt, th, not sd["auth"])
                    note = "Forged command" + (f": {sd['rejected']} REJECTED" if sd["auth"] and sd["rejected"] is not None else "")
                if (who == "command" and sd["auth"]) or (who == "demand" and sd["defended"]):
                    draw_shield(p, QRectF((box.right() + tx) / 2 - 11 + 2, cy - 14, 22, 26), th, "tick", "ok")
                self._text(p, QRectF(tgt.right() + 10, cy - lh * 1.6, col.right() - tgt.right() - 18, lh * 3.2), note,
                           align=Qt.AlignLeft | Qt.AlignVCenter)
            # the dip bar, with the baseline as a reference line
            dip = 60.0 - sd["nadir"]
            by = col.top() + lh * 1.8 + 8 + rows * rh + 16
            bx0, bx1 = col.left() + 14, col.right() - 14
            scale = max(sc["dip_max"], 0.1)
            word = ("X " if sd["collapsed"] else "OK ") + ("Island collapsed" if sd["collapsed"] else "Island held")
            pw_ = QFontMetrics(QFont(self.font())).horizontalAdvance(word) + 30
            self._text(p, QRectF(bx0, by, bx1 - bx0 - pw_ - 8, lh * 1.4), "Dip below 60 Hz", bold=True,
                       align=Qt.AlignLeft | Qt.AlignVCenter, wrap=False)
            r = self._pill(p, fm, bx1 - pw_ + 7, by - 1, word, "bad" if sd["collapsed"] else "ok", anchor="l", bold=True)
            self.boxes.append((r, word))
            bar = QRectF(bx0, by + lh * 1.5 + 4, bx1 - bx0, 18)
            p.setPen(_pen(th, 1.6)); p.setBrush(QColor(th.base)); p.drawRect(bar)
            fill = tone_colors(th, "bad" if sd["collapsed"] else "warn")[0]
            p.setPen(Qt.NoPen); p.setBrush(QColor(fill))
            p.drawRect(QRectF(bar.left() + 1, bar.top() + 1, (bar.width() - 2) * min(1.0, dip / scale), 16))
            bx = bar.left() + 1 + (bar.width() - 2) * min(1.0, (60.0 - sc["base_nadir"]) / scale)
            p.setPen(QPen(QColor(th.marker), 3, Qt.DashLine)); p.drawLine(QPointF(bx, bar.top() - 4), QPointF(bx, bar.bottom() + 4))
            self._text(p, QRectF(bx0, bar.bottom() + 8, bx1 - bx0, col.bottom() - bar.bottom() - 14),
                       f"Dip {dip:.3f} Hz (lowest {sd['nadir']:.3f}, final {sd['final']:.3f}). "
                       f"Dashed: baseline {60.0 - sc['base_nadir']:.3f} Hz.", align=Qt.AlignLeft | Qt.AlignTop)

    # -- 5.4
    def _breaker_sis(self, p: QPainter, fm: QFontMetrics, a: QRectF, sc: Dict[str, Any]) -> None:
        th, lh = self.theme, fm.height()
        g = min(54.0, a.height() * 0.17)
        cy = a.top() + a.height() * 0.26
        ax, bx, mx = a.left() + a.width() * 0.10, a.left() + a.width() * 0.38, a.left() + a.width() * 0.86
        brk = QRectF(bx - g * 0.7, cy - g * 0.45, g * 1.4, g * 0.9)
        mg = QRectF(mx - g * 0.8, cy - g * 0.8, g * 1.6, g * 1.6)
        if sc["attack"]:
            box = self._attacker(p, QPointF(ax, cy), g, "Attacker", True)
            self._line(p, QPointF(box.right() + 10, cy), QPointF(brk.left() - 8, cy), attack=True)
            self._text(p, QRectF(box.right() + 8, cy - lh * 2.6, brk.left() - box.right() - 16, lh * 2.4), "Forged command", bold=True,
                       color=th.drop if not th.dark else th.text)
        else:
            self._text(p, QRectF(ax - g, cy - lh, g * 2, lh * 2.4), "No attacker in this arm", color=th.muted)
        is_open = sc["breaker_ticks"] is not None and sc["breaker_ticks"] > 0
        draw_breaker(p, brk, th, is_open)
        word = f"Breaker OPEN ({sc['breaker_ticks']} ticks)" if is_open else "Breaker closed"
        self._text(p, QRectF(brk.center().x() - 120, brk.bottom() + 6, 240, lh * 1.4), word, bold=True, wrap=False)
        # power line from the breaker to the microgrid
        self._line(p, QPointF(brk.right() + 8, cy), QPointF(mg.left() - 8, cy), arrow=False, width=3.5)
        draw_microgrid(p, mg, th, sc["collapsed"])
        self._text(p, QRectF(mg.center().x() - 80, mg.bottom() + 6, 160, lh * 1.3),
                   "Island collapsed" if sc["collapsed"] else "Island held", bold=True, wrap=False)
        self._text(p, QRectF(mg.center().x() - 80, mg.bottom() + 6 + lh * 1.3, 160, lh * 1.4), f"lowest {sc['nadir']:.3f} Hz", wrap=False)
        if is_open and sc["gen_loss_kw"]:
            self._text(p, QRectF(brk.right() + 10, cy - lh * 1.8, mg.left() - brk.right() - 20, lh * 1.4),
                       f"{sc['gen_loss_kw']:g} kW of generation tripped", wrap=False, bold=True)
        # the safety system sits on the line between them, below it
        sx, sy = a.left() + a.width() * 0.62, a.top() + a.height() * 0.62
        sh = QRectF(sx - g * 0.45, sy - g * 0.5, g * 0.9, g)
        tone = {"none": "none", "tripped": "ok", "armed": "info", "off": "bad"}[sc["sis"]]
        mark = {"none": "dash", "tripped": "tick", "armed": "dash", "off": "cross"}[sc["sis"]]
        p.setPen(_pen(th, 2.4, th.text, Qt.DashLine if sc["sis"] == "none" else Qt.SolidLine))
        p.drawLine(QPointF(sx, cy), QPointF(sx, sh.top() - 2))
        draw_shield(p, sh, th, mark, tone)
        said = {"none": "No safety system (SIS)", "tripped": f"SIS TRIPPED, shed {sc['shed_ticks']} ticks",
                "armed": "SIS present, did not trip", "off": "SIS reprogrammed OFF by TRITON"}[sc["sis"]]
        self._text(p, QRectF(sx - 130, sh.bottom() + 6, 260, lh * 2.4), said, bold=True)
        if sc["triton"]:
            tx = a.left() + a.width() * 0.22
            box = self._attacker(p, QPointF(tx, sy), g * 0.9, "TRITON", True)
            self._line(p, QPointF(box.right() + 8, sy), QPointF(sh.left() - 10, sy), attack=True)
            res = (f"{sc['accepted']} reprograms accepted" if sc["accepted"] else f"{sc['rejected']} reprograms REJECTED")
            self._text(p, QRectF(box.right() + 8, sy - lh * 2.5 - 2, sh.left() - box.right() - 20, lh * 2.4), res, bold=True)


# ---------------------------------------------------------------- the panel
class CoordPanel(SecurityPanel):
    """The Lab 5 picture page: the Lab 4 panel (header, arm selector, replay buttons, details, steps) with the Lab 5 canvas."""

    def __init__(self):
        super().__init__()
        self.header.setText("No Lab 5 simulation yet.")
        self.canvas.setAccessibleName("Lab 5 picture")

    def _make_canvas(self) -> SecurityCanvas:
        return CoordCanvas()

    def clear(self) -> None:
        super().clear()
        self.header.setText("No Lab 5 simulation yet.")

    def set_model(self, model: Dict[str, Any]) -> None:
        super().set_model(model)
        self.arm_label.setText("Which run to replay")

    def _start_frame(self) -> Dict[str, Any]:
        arm = self._arm()
        lines = [f"{self._count()} step(s) recorded for this run. Press Next or Play to replay them.",
                 "Each step is a recorded total for one setting or one arm of the experiment, not one second of a run."]
        return {"title": f"Start: {arm['label']}", "lines": lines, "arrows": [], "badges": {}, "gates": [], "focus": [],
                "attack": False, "detail": [], "scene": None}

    def _details_html(self, fr: Dict[str, Any]) -> str:
        arm, m = self._arm(), self.model
        e = html.escape
        out = [f"<style>{self.theme.html_css(self.font().pointSize())}</style>", f"<h3>{e(fr['title'])}</h3>"]
        out += [f"<p>{e(t)}</p>" for t in fr["lines"]]
        if fr["detail"]:
            out.append("<ul>" + "".join(f"<li>{e(t)}</li>" for t in fr["detail"]) + "</ul>")
        if arm["numbers"]:
            out.append("<ul>" + "".join(f"<li>{e(t)}</li>" for t in arm["numbers"]) + "</ul>")
        out.append(f"<p class='muted'>{e(m['note'])}.</p>")
        return "".join(out)


__all__ = ["CoordPanel", "CoordCanvas"]
