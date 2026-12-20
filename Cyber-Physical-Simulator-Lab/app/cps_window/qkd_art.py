"""QPainter art for the 3.3 Stepper: original busts of Alice, Bob and Eve, a pair source, a travelling photon with its
recorded polarisation arrow, drawn filters, sifting cards and trays, and a key bar.

Every pixel comes from a ``qkd_scene.Scene`` (recorded facts) and the window's ``Theme`` roles; nothing here draws a
number of its own and no color is written in this file. Motion only interpolates between two recorded poses: a photon
between the places of the previous and the current beat (its arrow keeps a recorded angle), a card toward its
tray, the key bar from empty to the recorded estimate. With Reduce motion everything is drawn in its final pose and the
move is written as a labelled arrow instead.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPolygonF, QRadialGradient)

from cps_window.qkd_scene import (BEAT_NAMES, ROLE_NAMES, S_ALICE, S_BOB, S_EVE, S_EVE_E91, Scene, TRAY_TITLES, scene_for)
from cps_window.theme import BAND_ALPHA, Theme

TEXT_FLAGS = int(Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap)
CENTRE_FLAGS = int(Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap)


def tint(hexcolor: str, alpha: int) -> QColor:
    c = QColor(hexcolor)
    c.setAlpha(alpha)
    return c


def ease(a: float) -> float:
    a = max(0.0, min(1.0, a))
    return a * a * (3 - 2 * a)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


# ---------------------------------------------------------------- measuring (shared by layout and tests)

def wrapped_height(font: QFont, text: str, width: float) -> int:
    if not text:
        return 0
    return QFontMetrics(font).boundingRect(0, 0, max(1, int(width)), 100000, TEXT_FLAGS, text).height()


def label_parts(name: str, word: str, font: QFont, bold: QFont, width: float, icon_w: float = 0) -> Tuple[bool, int]:
    """(icon, name and word fit on one line, height). A label is a bold name followed by its word."""
    one = icon_w + QFontMetrics(bold).horizontalAdvance(name + " ") + QFontMetrics(font).horizontalAdvance(word) <= width
    if one:
        return True, QFontMetrics(font).height()
    return False, QFontMetrics(bold).height() + wrapped_height(font, word, width)


def compact_chips_total(font: QFont, titles: List[str], area_w: float, pad: float, isz: float) -> float:
    """Focused layout: the trays take what one line each needs (at most 62 percent); the card gets the rest."""
    fm = QFontMetrics(font)
    need = sum(fm.horizontalAdvance(f"{t}: 60") + 3 * pad + isz + 2 for t in titles) + pad * (len(titles) - 1)
    over = 3 * pad + isz + 2
    least = sum(fm.horizontalAdvance(f"{t}:") + over for t in titles) + pad * (len(titles) - 1)     # one word per line
    return min(need, max(area_w * 0.62, least))


def chip_widths(font: QFont, titles: List[str], total: float, pad: float, isz: float) -> Tuple[List[float], bool]:
    """Tray chip widths, wider for longer titles. The bool says every title fits on one line at its width."""
    fm = QFontMetrics(font)
    need = [fm.horizontalAdvance(f"{t}: 60") + 3 * pad + isz + 2 for t in titles]
    room = total - pad * (len(titles) - 1)
    if sum(need) <= room:
        k = room / sum(need)
        return [x * k for x in need], True
    over = 3 * pad + isz + 2
    words = [fm.horizontalAdvance(f"{t}:") + over for t in titles]      # the narrowest a chip can be: its longest word
    if sum(words) <= room:                                               # two lines each: share the spare by what each lacks
        lack = [n - w for n, w in zip(need, words)]
        spare = room - sum(words)
        return [w + spare * l / sum(lack) for w, l in zip(words, lack)], False
    return [room / len(titles)] * len(titles), False


# ---------------------------------------------------------------- geometry

@dataclass
class Geo:
    w: int = 0
    h: int = 0
    compact: bool = False
    A: int = 0                   # bust size
    pad: int = 0
    fr: int = 0                  # filter radius
    pr: int = 0                  # photon radius
    isz: int = 0                 # icon size
    fibre_y: float = 0.0
    x_af: float = 0.0            # Alice's filter centre (fibre position 0)
    x_bf: float = 0.0            # Bob's filter centre (fibre position 1)
    alice_cx: float = 0.0
    bob_cx: float = 0.0
    lw: float = 0.0              # label width under Alice and Bob
    label_y: float = 0.0
    label_h: float = 0.0
    centre_rect: QRectF = field(default_factory=QRectF)
    eve_h: float = 0.0
    band_y: float = 0.0
    band_h: float = 0.0
    lane_h: float = 0.0
    chip_h: float = 0.0
    e_size: int = 0              # Eve's bust
    bar_h: int = 0               # the key bar

    def x_of(self, s: float) -> float:
        return self.x_af + (self.x_bf - self.x_af) * s

    def photon_x(self, s: float, half: float) -> float:
        """A photon of half-width ``half`` stops just short of each filter, so it never hides one."""
        off = self.fr + half + 2
        return self.x_af + off + (self.x_bf - self.x_af - 2 * off) * s


def bust_size(fh: int, compact: bool) -> int:
    return max(34, min(48, int(fh * 2.0))) if compact else max(44, min(120, int(fh * 2.3)))


def compute_geo(w: int, font: QFont, compact: bool, eve: bool, protocol: str, needs: Optional[Dict[str, float]]) -> Geo:
    fm = QFontMetrics(font)
    fh = fm.height()
    g = Geo(w=w, compact=compact)
    g.pad = max(4, fh // 5)
    g.A = A = bust_size(fh, compact)
    g.fr = max(8, int(A * 0.27))
    g.pr = max(6, int(A * 0.2))
    g.isz = max(10, int(fh * 0.85))
    n = needs or {}
    g.eve_h = n.get("eve", 2 * fh)
    g.e_size = int(A * (0.7 if compact else 0.8))
    g.bar_h = max(6, int(fh * 0.4)) if compact else max(8, int(fh * 0.7))
    above = max(A // 2 + 2, (max(g.e_size + 5, int(g.eve_h) + 2)) if eve else 0)
    g.fibre_y = g.pad + above
    if compact and "lw_one" in n:                         # focused: labels one line each, so the picture stays short
        g.lw = max(A + 2 * g.pad, min(int(w * 0.33), int(n["lw_one"]) + 2 * g.pad))
    else:
        g.lw = max(A + 2 * g.pad, int(w * 0.31))
    g.alice_cx = g.pad + g.lw / 2
    g.bob_cx = w - g.pad - g.lw / 2
    g.x_af = g.alice_cx + A / 2 + g.fr + 3
    g.x_bf = g.bob_cx - A / 2 - g.fr - 3
    g.label_y = g.fibre_y + A / 2 + 2
    g.label_h = max(n.get("alice", 2 * fh), n.get("bob", 2 * fh), n.get("centre", 2 * fh), fh)
    cx0 = g.alice_cx + g.lw / 2 + g.pad
    cx1 = g.bob_cx - g.lw / 2 - g.pad
    g.centre_rect = QRectF(cx0, g.label_y, max(40.0, cx1 - cx0), g.label_h)
    scene_bottom = max(g.label_y + g.label_h, g.pad + g.eve_h if eve else 0)
    g.chip_h = max(n.get("chip", fh), fh) + 8
    card_h = max(n.get("card", fh), fh) + 8
    g.lane_h = card_h
    text_h = n.get("band", 2 * fh)
    key_h = n.get("key", 2 * fh) + g.bar_h + 4
    if compact:
        band_h = max(text_h, max(card_h, g.chip_h), key_h)
    else:
        band_h = max(text_h, card_h + g.pad + g.chip_h, key_h)
    g.band_y = scene_bottom + g.pad
    g.band_h = band_h
    g.h = int(math.ceil(g.band_y + band_h + g.pad))
    return g


# ---------------------------------------------------------------- recording what was painted

@dataclass
class Record:
    parts: List[str] = field(default_factory=list)
    texts: List[Tuple[str, QRectF, str, QRectF]] = field(default_factory=list)   # (slot, allotted, text, needed)
    rects: Dict[str, QRectF] = field(default_factory=dict)
    angles: Dict[str, float] = field(default_factory=dict)                       # drawn arrow angles by photon id
    bins: Dict[str, str] = field(default_factory=dict)                           # COW: "photon id:E" or ":L" -> bin state drawn
    expressions: Dict[str, str] = field(default_factory=dict)

    def part(self, name: str, rect: Optional[QRectF] = None) -> None:
        if name not in self.parts:
            self.parts.append(name)
        if rect is not None:
            self.rects[name] = QRectF(rect)


class Pen:
    """Small helpers so painting code reads as drawing."""

    def __init__(self, p: QPainter, theme: Theme, font: QFont, rec: Record):
        self.p, self.t, self.font, self.rec = p, theme, font, rec
        self.bold = QFont(font)
        self.bold.setBold(True)
        self.fh = QFontMetrics(font).height()

    def stroke(self, hexcolor: str, width: float, dash: bool = False) -> None:
        pen = QPen(QColor(hexcolor), width, Qt.DashLine if dash else Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        self.p.setPen(pen)

    def fill(self, c: Any) -> None:
        self.p.setBrush(c if isinstance(c, QColor) else QColor(c))

    def text(self, slot: str, rect: QRectF, text: str, flags: int = TEXT_FLAGS, bold: bool = False,
             colour: Optional[str] = None) -> None:
        if not text:
            return
        f = self.bold if bold else self.font
        self.p.setFont(f)
        self.p.setPen(QColor(colour or self.t.text))
        self.p.drawText(rect, flags, text)
        need = QFontMetrics(f).boundingRect(0, 0, max(1, int(rect.width())), 100000, flags, text)
        top = rect.top()
        if flags & Qt.AlignHCenter:
            need.moveLeft(int(rect.left() + (rect.width() - need.width()) / 2))
        else:
            need.moveLeft(int(rect.left()))
        need.moveTop(int(top))
        self.rec.texts.append((slot, QRectF(rect), text, QRectF(need)))


# ---------------------------------------------------------------- icons and filters

def draw_icon(pen: Pen, name: str, c: QPointF, size: float, colour: Optional[str] = None) -> None:
    """Outcome icons: they carry the meaning with the word, so color is never the only cue."""
    p, t = pen.p, pen.t
    col = colour or t.text
    r = size / 2
    pen.stroke(col, max(1.6, size * 0.13))
    p.setBrush(Qt.NoBrush)
    if name == "kept":
        path = QPainterPath(QPointF(c.x() - r * 0.7, c.y()))
        path.lineTo(c.x() - r * 0.15, c.y() + r * 0.55)
        path.lineTo(c.x() + r * 0.8, c.y() - r * 0.6)
        p.drawPath(path)
    elif name == "discarded":
        p.drawLine(QPointF(c.x() - r * 0.6, c.y() - r * 0.6), QPointF(c.x() + r * 0.6, c.y() + r * 0.6))
        p.drawLine(QPointF(c.x() - r * 0.6, c.y() + r * 0.6), QPointF(c.x() + r * 0.6, c.y() - r * 0.6))
    elif name == "lost":
        pen.stroke(col, max(1.6, size * 0.13), True)
        p.drawEllipse(c, r * 0.8, r * 0.8)
        pen.stroke(col, max(1.6, size * 0.13))
        p.drawLine(QPointF(c.x() - r * 0.6, c.y() + r * 0.6), QPointF(c.x() + r * 0.6, c.y() - r * 0.6))
    elif name == "check":
        p.drawEllipse(c, r * 0.8, r * 0.8)
        p.setBrush(QColor(col))
        p.drawEllipse(c, r * 0.28, r * 0.28)
    elif name == "sampled":
        bubble = QRectF(c.x() - r * 0.85, c.y() - r * 0.7, r * 1.7, r * 1.1)
        p.drawRoundedRect(bubble, r * 0.3, r * 0.3)
        tail = QPolygonF([QPointF(c.x() - r * 0.3, c.y() + r * 0.4), QPointF(c.x() - r * 0.5, c.y() + r * 0.85),
                          QPointF(c.x() + r * 0.1, c.y() + r * 0.4)])
        p.drawPolyline(tail)
    p.setBrush(Qt.NoBrush)


def arrow_head(p: QPainter, tip: QPointF, angle_deg: float, size: float) -> None:
    a = math.radians(angle_deg)
    left = QPointF(tip.x() - size * math.cos(a - 0.45), tip.y() + size * math.sin(a - 0.45))
    right = QPointF(tip.x() - size * math.cos(a + 0.45), tip.y() + size * math.sin(a + 0.45))
    p.drawPolyline(QPolygonF([left, tip, right]))


def polar_arrow(pen: Pen, c: QPointF, half: float, angle: float, colour: str, width: float) -> None:
    """A double-headed arrow: a polarisation is an axis, so it points both ways. ``angle`` is counter-clockwise."""
    p = pen.p
    a = math.radians(angle)
    dx, dy = half * math.cos(a), -half * math.sin(a)
    pen.stroke(colour, width)
    p.drawLine(QPointF(c.x() - dx, c.y() - dy), QPointF(c.x() + dx, c.y() + dy))
    arrow_head(p, QPointF(c.x() + dx, c.y() + dy), angle, half * 0.5)
    arrow_head(p, QPointF(c.x() - dx, c.y() - dy), angle + 180.0, half * 0.5)


def circular_arrow(pen: Pen, c: QPointF, r: float, turn: int, colour: str, width: float) -> None:
    p = pen.p
    pen.stroke(colour, width)
    rect = QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)
    start, sweep = 90.0, (-280.0 if turn > 0 else 280.0)
    path = QPainterPath()
    path.arcMoveTo(rect, start)
    path.arcTo(rect, start, sweep)
    p.drawPath(path)
    end = path.currentPosition()
    heading = (start + sweep) + (-90.0 if turn > 0 else 90.0)
    arrow_head(p, end, heading, r * 0.7)


def draw_filter(pen: Pen, c: QPointF, r: float, f: Any, key: str) -> None:
    """A filter the scene owns: two orthogonal axes, one axis, a circular analyser, a hidden slot or COW's two lines."""
    p, t = pen.p, pen.t
    if f.kind == "lines":
        h = r * 0.95
        for i, (letter, route, kind) in enumerate((("D", "data", "key"), ("M", "monitor", "monitor"))):
            box = QRectF(c.x() - r, c.y() - h * 1.05 + i * h * 1.1, r * 2.0, h)
            lit = f.lit == route
            pen.stroke(t.text, 1.4 if lit else 1.0, not lit)
            pen.fill(tint(t.pulse_colors(kind)[0], 200 if lit else 40))
            p.drawRoundedRect(box, 3, 3)
            p.setFont(pen.bold if lit else pen.font)
            p.setPen(QColor(t.pulse_colors(kind)[1] if lit else t.text))
            p.drawText(box, int(Qt.AlignCenter), letter)
        pen.rec.part(key, QRectF(c.x() - r, c.y() - h * 1.05, r * 2.0, h * 2.15))
        return
    if f.kind == "hidden":
        pen.stroke(t.muted, 1.4, True)
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(c, r, r)
        p.setFont(pen.bold)
        p.setPen(QColor(t.muted))
        p.drawText(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), int(Qt.AlignCenter), "?")
        pen.rec.part(key, QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r))
        return
    pen.stroke(t.text, 1.6)
    pen.fill(t.alt_base)
    p.drawEllipse(c, r, r)
    pen.stroke(t.cable, max(1.4, r * 0.12))
    if f.kind == "circular":
        circular_arrow(pen, c, r * 0.55, 1, t.cable, max(1.4, r * 0.12))
    else:
        axes = [f.angle] if f.kind == "single" else [f.angle, f.angle + 90.0]
        for ang in axes:
            a = math.radians(ang)
            dx, dy = r * 0.78 * math.cos(a), -r * 0.78 * math.sin(a)
            p.drawLine(QPointF(c.x() - dx, c.y() - dy), QPointF(c.x() + dx, c.y() + dy))
            if f.kind == "single":                       # slits: two more parallel lines, so one axis reads as a grating
                for off in (-r * 0.3, r * 0.3):
                    ox, oy = off * -math.sin(a), off * -math.cos(a)
                    q = 0.6
                    p.drawLine(QPointF(c.x() - dx * q + ox, c.y() - dy * q + oy), QPointF(c.x() + dx * q + ox, c.y() + dy * q + oy))
    pen.rec.part(key, QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r))


# ---------------------------------------------------------------- the busts

FACES = {   # expression -> eyes, brow tilt (positive: inner ends up), mouth, gaze (-1 left, 1 right)
    "preparing": ("dot", -0.5, "flat", 1), "neutral": ("dot", 0.0, "flat", 0), "pleased": ("arc", 0.0, "smile", 0),
    "waiting": ("dot", 0.1, "slight", -1), "detected": ("wide", 0.5, "open", 0), "puzzled": ("dot", 0.8, "wavy", 0),
    "idle": ("half", 0.0, "smirk", 0), "intercepting": ("slit", -0.9, "grin", 0), "watching": ("dot", 0.4, "flat", 0),
    "emitting": ("dot", 0.0, "flat", 0),
}


def draw_face(pen: Pen, cx: float, cy: float, R: float, expression: str) -> None:
    p, t = pen.p, pen.t
    eyes, tilt, mouth, gaze = FACES[expression]
    lw = max(1.3, R * 0.11)
    ink = t.text
    ex, ey = R * 0.42, cy - R * 0.08
    for side in (-1, 1):
        x = cx + side * ex
        if eyes == "dot":
            pen.stroke(ink, lw); pen.fill(ink)
            p.drawEllipse(QPointF(x + gaze * R * 0.1, ey), R * 0.12, R * 0.12)
        elif eyes == "arc":
            pen.stroke(ink, lw); p.setBrush(Qt.NoBrush)
            path = QPainterPath()
            rect = QRectF(x - R * 0.2, ey - R * 0.12, R * 0.4, R * 0.36)
            path.arcMoveTo(rect, 25); path.arcTo(rect, 25, 130)
            p.drawPath(path)
        elif eyes == "wide":
            pen.stroke(ink, lw * 0.8); pen.fill(t.base)
            p.drawEllipse(QPointF(x, ey), R * 0.22, R * 0.22)
            pen.fill(ink)
            p.drawEllipse(QPointF(x, ey), R * 0.1, R * 0.1)
        elif eyes == "half":
            pen.stroke(ink, lw); pen.fill(ink)
            p.drawChord(QRectF(x - R * 0.2, ey - R * 0.2, R * 0.4, R * 0.4), 180 * 16, 180 * 16)
            p.drawLine(QPointF(x - R * 0.24, ey), QPointF(x + R * 0.24, ey))
        else:  # slit
            pen.stroke(ink, lw * 1.2)
            p.drawLine(QPointF(x - R * 0.2, ey - side * R * 0.05), QPointF(x + R * 0.2, ey + side * R * 0.05))
        # brows: tilt > 0 raises the inner end (worried, curious), tilt < 0 lowers it (focused, scheming)
        pen.stroke(ink, lw)
        by = cy - R * 0.42
        inner = QPointF(cx + side * R * 0.18, by - tilt * R * 0.16)
        outer = QPointF(cx + side * R * 0.62, by + tilt * R * 0.08)
        if expression == "puzzled" and side == 1:
            inner = QPointF(cx + side * R * 0.18, by + R * 0.04)
            outer = QPointF(cx + side * R * 0.62, by - R * 0.08)
        p.drawLine(inner, outer)
    my = cy + R * 0.5
    pen.stroke(ink, lw); p.setBrush(Qt.NoBrush)
    path = QPainterPath()
    half = R * 0.34
    if mouth == "flat":
        path.moveTo(cx - half * 0.8, my); path.lineTo(cx + half * 0.8, my)
    elif mouth == "slight":
        path.moveTo(cx - half * 0.8, my); path.quadTo(cx, my + R * 0.16, cx + half * 0.8, my)
    elif mouth == "smile":
        path.moveTo(cx - half, my - R * 0.04); path.quadTo(cx, my + R * 0.42, cx + half, my - R * 0.04)
    elif mouth == "open":
        pen.fill(ink)
        path.moveTo(cx - half * 0.7, my - R * 0.02); path.quadTo(cx, my + R * 0.55, cx + half * 0.7, my - R * 0.02); path.closeSubpath()
    elif mouth == "wavy":
        path.moveTo(cx - half, my)
        path.quadTo(cx - half * 0.5, my - R * 0.14, cx, my); path.quadTo(cx + half * 0.5, my + R * 0.14, cx + half, my)
    elif mouth == "smirk":
        path.moveTo(cx - half * 0.7, my + R * 0.02); path.quadTo(cx + half * 0.2, my + R * 0.1, cx + half, my - R * 0.1)
    else:  # grin
        path.moveTo(cx - half, my - R * 0.06); path.quadTo(cx, my + R * 0.4, cx + half, my - R * 0.18)
    p.drawPath(path)
    p.setBrush(Qt.NoBrush)


def draw_bust(pen: Pen, r: QRectF, role: str, expression: str) -> None:
    """Original geometric busts. Alice has a bob haircut, Bob short hair and glasses, Eve a hood, so no one is told apart
    by color alone (their accents are series and Eve colors of the theme)."""
    p, t = pen.p, pen.t
    A = r.width()
    cx = r.left() + A / 2
    accent = {"alice": t.series[0], "bob": t.series[2], "eve": t.eve}[role]
    lw = max(1.3, A * 0.03)
    cy = r.top() + A * 0.4
    R = A * (0.25 if role == "eve" else 0.28)
    # shoulders
    pen.stroke(t.text, lw); pen.fill(accent)
    body = QPainterPath()
    body.moveTo(r.left() + A * 0.08, r.bottom())
    body.cubicTo(r.left() + A * 0.08, r.top() + A * 0.66, r.left() + A * 0.3, r.top() + A * 0.64, cx, r.top() + A * 0.64)
    body.cubicTo(r.right() - A * 0.3, r.top() + A * 0.64, r.right() - A * 0.08, r.top() + A * 0.66, r.right() - A * 0.08, r.bottom())
    body.closeSubpath()
    if role == "eve":                                      # the hood hangs behind the head and around the shoulders
        hood = QPainterPath()
        hood.addEllipse(QPointF(cx, cy + R * 0.05), R * 1.35, R * 1.38)
        pen.fill(t.eve)
        p.drawPath(hood)
    elif role == "alice":                                  # hair behind the head
        pen.fill(t.text)
        p.drawRoundedRect(QRectF(cx - R * 1.12, cy - R * 1.02, R * 2.24, R * 2.3), R * 0.9, R * 0.9)
    pen.stroke(t.text, lw); pen.fill(accent)
    p.drawPath(body)
    # neck and head
    pen.fill(t.alt_base)
    p.drawRect(QRectF(cx - R * 0.28, cy + R * 0.8, R * 0.56, R * 0.36))
    p.drawEllipse(QPointF(cx, cy), R, R)
    if role in ("alice", "bob"):                           # fringe or short hair over the top of the head
        pen.fill(t.text)
        p.drawChord(QRectF(cx - R, cy - R, 2 * R, 2 * R), 35 * 16, 110 * 16)
    if role == "bob":                                      # glasses
        pen.stroke(t.text, lw * 1.1); p.setBrush(Qt.NoBrush)
        gx, gy, gr = R * 0.42, cy - R * 0.08, R * 0.3
        p.drawEllipse(QPointF(cx - gx, gy), gr, gr)
        p.drawEllipse(QPointF(cx + gx, gy), gr, gr)
        p.drawLine(QPointF(cx - gx + gr, gy), QPointF(cx + gx - gr, gy))
    draw_face(pen, cx, cy, R, expression)
    pen.rec.expressions[role] = expression
    pen.rec.part(role, r)


def draw_source(pen: Pen, c: QPointF, size: float, emitting: bool) -> None:
    """The E91 pair source: a small box with a crystal and one arrow towards each arm."""
    p, t = pen.p, pen.t
    box = QRectF(c.x() - size * 0.55, c.y() - size * 0.32, size * 1.1, size * 0.64)
    if emitting:
        g = QRadialGradient(c, size * 0.95)
        g.setColorAt(0.0, tint(t.focus, 120)); g.setColorAt(1.0, tint(t.focus, 0))
        p.setPen(Qt.NoPen); p.setBrush(g)
        p.drawEllipse(c, size * 0.95, size * 0.95)
    pen.stroke(t.text, 1.6); pen.fill(t.button)
    p.drawRoundedRect(box, 5, 5)
    pen.fill(t.series[3])
    crystal = QPolygonF([QPointF(c.x(), c.y() - size * 0.24), QPointF(c.x() + size * 0.17, c.y()),
                         QPointF(c.x(), c.y() + size * 0.24), QPointF(c.x() - size * 0.17, c.y())])
    p.drawPolygon(crystal)
    pen.stroke(t.text, 1.4)
    for side in (-1, 1):
        tip = QPointF(c.x() + side * size * 0.46, c.y())
        p.drawLine(QPointF(c.x() + side * size * 0.24, c.y()), tip)
        arrow_head(p, tip, 0.0 if side > 0 else 180.0, size * 0.14)
    pen.rec.part("source", box)


# ---------------------------------------------------------------- the photon

def draw_photon(pen: Pen, geo: Geo, ph: Any, s_draw: float, angle_draw: Optional[float], phase: Optional[float]) -> None:
    p, t = pen.p, pen.t
    pr = geo.pr
    if ph.ident == "pair":
        c = QPointF(geo.x_of(s_draw), geo.fibre_y)
    elif ph.kind == "bins":
        c = QPointF(geo.photon_x(s_draw, pr * 2.2 + pr * 0.275), geo.fibre_y)
    else:
        c = QPointF(geo.photon_x(s_draw, pr * 1.4), geo.fibre_y)
    if ph.ident == "pair":
        for side in (-1, 1):
            cc = QPointF(c.x() + side * pr * 1.5, c.y())
            g = QRadialGradient(cc, pr * 1.8)
            g.setColorAt(0.0, tint(t.focus, 170)); g.setColorAt(1.0, tint(t.focus, 0))
            p.setPen(Qt.NoPen); p.setBrush(g); p.drawEllipse(cc, pr * 1.8, pr * 1.8)
            pen.stroke(t.focus, 2); pen.fill(t.base); p.drawEllipse(cc, pr * 0.7, pr * 0.7)
        pen.stroke(t.focus, 1.6); p.setBrush(Qt.NoBrush)
        path = QPainterPath(QPointF(c.x() - pr * 1.0, c.y()))
        path.quadTo(QPointF(c.x() - pr * 0.5, c.y() - pr * 0.9), QPointF(c.x(), c.y()))
        path.quadTo(QPointF(c.x() + pr * 0.5, c.y() + pr * 0.9), QPointF(c.x() + pr * 1.0, c.y()))
        p.drawPath(path)
        pen.rec.part("photon", QRectF(c.x() - pr * 3, c.y() - pr * 1.8, pr * 6, pr * 3.6))
        return
    if ph.lost:
        col = t.pulse_colors("lost")[0]
        pen.stroke(col, 2, True); p.setBrush(Qt.NoBrush)
        p.drawEllipse(c, pr * 1.1, pr * 1.1)
        pen.stroke(col, 2.2)
        p.drawLine(QPointF(c.x() - pr * 0.7, c.y() - pr * 0.7), QPointF(c.x() + pr * 0.7, c.y() + pr * 0.7))
        p.drawLine(QPointF(c.x() - pr * 0.7, c.y() + pr * 0.7), QPointF(c.x() + pr * 0.7, c.y() - pr * 0.7))
        pen.rec.part("photon", QRectF(c.x() - pr * 1.2, c.y() - pr * 1.2, pr * 2.4, pr * 2.4))
        return
    if ph.kind == "bins":
        side = pr * 2.2
        gap = side * 0.25
        for i in (0, 1):                                    # the early bin is ahead, so it sits on the right
            x0 = c.x() + (gap / 2 if i == 0 else -gap / 2 - side)
            box = QRectF(x0, c.y() - side / 2, side, side)
            state = ph.bins[i] if len(ph.bins) == 2 else ph.bins[0]      # index 0 is the early bin, labelled "E"
            pen.rec.bins[f"{ph.ident}:{'E' if i == 0 else 'L'}"] = state
            pen.stroke(t.text, 1.2, state != "full")
            pen.fill(tint(t.focus, 150 if state == "full" else 60 if state == "weak" else 0))
            if ph.ghost:
                pen.stroke(t.muted, 1.0, True)
            p.drawRoundedRect(box, 3, 3)
            p.setFont(pen.font); p.setPen(QColor(t.text))
            small = QFont(pen.font); small.setPointSizeF(max(5.0, pen.font.pointSizeF() * 0.72)); p.setFont(small)
            p.drawText(box, int(Qt.AlignCenter), "L" if i == 1 else "E")
        pen.rec.part("photon", QRectF(c.x() - side - gap, c.y() - side / 2, 2 * side + gap, side))
        return
    ghost = ph.ghost
    g = QRadialGradient(c, pr * 2.2)
    g.setColorAt(0.0, tint(t.focus, 60 if ghost else 150)); g.setColorAt(1.0, tint(t.focus, 0))
    p.setPen(Qt.NoPen); p.setBrush(g)
    p.drawEllipse(c, pr * 2.2, pr * 2.2)
    # a bounded orbit: one ring and one satellite, which only turns while the photon is moving between two recorded poses
    pen.stroke(t.focus, 1.0, True); p.setBrush(Qt.NoBrush)
    p.save(); p.translate(c); p.rotate(-25)
    p.drawEllipse(QPointF(0, 0), pr * 1.7, pr * 0.8)
    if not ghost:
        a = (phase if phase is not None else math.pi / 3)
        pen.fill(t.focus); p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(pr * 1.7 * math.cos(a), pr * 0.8 * math.sin(a)), pr * 0.28, pr * 0.28)
    p.restore()
    pen.stroke(t.muted if ghost else t.focus, 2, ghost); pen.fill(t.base)
    p.drawEllipse(c, pr * 1.3, pr * 1.3)
    if ph.kind == "circular":
        circular_arrow(pen, c, pr * 0.7, ph.turn, t.muted if ghost else t.current_outline, 2.0)
    elif ph.kind == "linear" and angle_draw is not None:
        polar_arrow(pen, c, pr * 1.05, angle_draw, t.muted if ghost else t.current_outline, 2.4)
        pen.rec.angles[ph.ident] = angle_draw
    pen.rec.part("photon", QRectF(c.x() - pr * 1.2, c.y() - pr * 1.2, pr * 2.4, pr * 2.4))


# ---------------------------------------------------------------- the scene

def draw_fibre(pen: Pen, geo: Geo, scene: Scene) -> None:
    p, t = pen.p, pen.t
    y = geo.fibre_y
    parked = scene.stage != "quantum"
    pen.stroke(t.cable, max(4.0, geo.pr * 0.9))
    if parked:
        pen.stroke(t.muted, max(3.0, geo.pr * 0.6), True)
    p.drawLine(QPointF(geo.x_af, y), QPointF(geo.x_bf, y))
    if not parked:
        pen.stroke(t.base, max(1.2, geo.pr * 0.3))
        p.drawLine(QPointF(geo.x_af, y), QPointF(geo.x_bf, y))
    pen.stroke(t.text, 1.4)
    mid = geo.x_of(0.5)
    for s in (0.25, 0.75):                                  # direction chevrons: always there, so direction needs no motion
        x = geo.x_of(s)
        right = not (scene.protocol == "e91" and s < 0.5)
        k = geo.pr * 0.5
        d = 1 if right else -1
        p.drawPolyline(QPolygonF([QPointF(x - d * k, y - k), QPointF(x, y), QPointF(x - d * k, y + k)]))
    pen.rec.part("fibre", QRectF(geo.x_af, y - geo.pr, geo.x_bf - geo.x_af, 2 * geo.pr))


def draw_eve_tap(pen: Pen, geo: Geo, scene: Scene, x: float, filt: Any) -> None:
    p, t = pen.p, pen.t
    ey = geo.fibre_y
    if filt is not None:
        draw_filter(pen, QPointF(x, ey), geo.A * 0.2, filt, "filter:eve")
    else:
        tri = QPolygonF([QPointF(x - geo.pr * 0.8, ey - geo.pr * 1.2), QPointF(x + geo.pr * 0.8, ey - geo.pr * 1.2),
                         QPointF(x, ey)])
        pen.stroke(t.eve, 1.6); pen.fill(tint(t.eve, 90))
        p.drawPolygon(tri)
        pen.rec.part("tap", QRectF(x - geo.pr * 0.8, ey - geo.pr * 1.2, geo.pr * 1.6, geo.pr * 1.2))


def paint_scene(p: QPainter, geo: Geo, scene: Scene, theme: Theme, font: QFont, progress: float, reduce: bool,
                phase: Optional[float]) -> Record:
    """Draw ``scene`` into the top-left ``geo.w`` by ``geo.h`` of the paint device. ``progress`` is 0..1 along the
    motion between the previous and the current recorded pose (1 settles every pose); with ``reduce`` it is ignored."""
    rec = Record()
    pen = Pen(p, theme, font, rec)
    p.setRenderHint(QPainter.Antialiasing, True)
    a = 1.0 if reduce else ease(progress)
    fh = pen.fh
    A, pad = geo.A, geo.pad
    eve_x = geo.x_of(S_EVE_E91 if scene.protocol == "e91" else S_EVE)
    draw_fibre(pen, geo, scene)
    # --- Alice, Bob and the filters or detectors they own
    ar = QRectF(geo.alice_cx - A / 2, geo.fibre_y - A / 2, A, A)
    br = QRectF(geo.bob_cx - A / 2, geo.fibre_y - A / 2, A, A)
    filters = {f.owner: f for f in scene.filters}
    if "alice" in filters:
        draw_filter(pen, QPointF(geo.x_af, geo.fibre_y), geo.fr, filters["alice"], "filter:alice")
    if "bob" in filters:
        f = filters["bob"]
        key = "filter_slot:bob" if f.kind == "hidden" else ("detectors:bob" if f.kind == "lines" else "filter:bob")
        draw_filter(pen, QPointF(geo.x_bf, geo.fibre_y), geo.fr, f, key)
    actors = {x.role: x for x in scene.actors}
    draw_bust(pen, ar, "alice", actors["alice"].expression)
    draw_bust(pen, br, "bob", actors["bob"].expression)
    # --- Eve above the fibre, or the pair source on it
    if scene.eve_present and "eve" in actors:
        e_size = geo.e_size
        er = QRectF(eve_x - e_size / 2, geo.pad, e_size, e_size)
        draw_eve_tap(pen, geo, scene, eve_x, filters.get("eve"))
        draw_bust(pen, er, "eve", actors["eve"].expression)
        if scene.protocol == "e91":
            lab = QRectF(geo.alice_cx + A / 2 + pad, geo.pad, er.left() - pad - (geo.alice_cx + A / 2 + pad), geo.eve_h)
            align = int(Qt.AlignRight | Qt.AlignTop | Qt.TextWordWrap)
        else:
            lab = QRectF(er.right() + pad, geo.pad, geo.w - pad - (er.right() + pad), geo.eve_h)
            align = TEXT_FLAGS
        _label(pen, "eve", lab, ROLE_NAMES["eve"], actors["eve"].word, "", align)
    if scene.protocol == "e91":
        draw_source(pen, QPointF(geo.x_of(S_EVE), geo.fibre_y), geo.A * 0.62, actors["source"].expression == "emitting")
    # --- photons
    for ph in scene.photons:
        s_draw = ph.s if (ph.from_s is None or reduce) else lerp(ph.from_s, ph.s, a)
        ang = ph.angle                                      # always a recorded angle: only the place is interpolated
        moving = (not reduce) and ph.from_s is not None and 0.0 < progress < 1.0
        draw_photon(pen, geo, ph, s_draw, ang, (progress * 2 * math.pi) if moving else None)
    if reduce and scene.photons:                            # instant poses: a labelled arrow says which way it moved
        _move_arrow(pen, geo, scene)
    # --- names and words under the busts
    for slot, role, cx in (("alice", "alice", geo.alice_cx), ("bob", "bob", geo.bob_cx)):
        rect = QRectF(cx - geo.lw / 2, geo.label_y, geo.lw, geo.label_h)
        _label(pen, slot, rect, ROLE_NAMES[role], actors[role].word, actors[role].icon, int(Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap))
    centre = scene.centre
    if reduce and scene.photons:
        moves = "; ".join(ph.move for ph in scene.photons if ph.move and not ph.ghost)
        if moves:
            centre = f"Moves: {moves}. {centre}"
    pen.text("centre", geo.centre_rect, centre, CENTRE_FLAGS, colour=None)
    rec.part("centre", geo.centre_rect)
    # --- the band: text, or card and trays, or the key bar
    _band(pen, geo, scene, a, reduce)
    return rec


def _label(pen: Pen, slot: str, rect: QRectF, name: str, word: str, icon: str, flags: int) -> None:
    """A bold name and its recorded word. One line when it fits (icon, name, word), else the name (with its icon) on the
    first line and the word wrapped beneath at the full label width."""
    t = pen.t
    isz = pen.fh * 0.85
    iw = isz + 3 if icon else 0
    one, _ = label_parts(name, word, pen.font, pen.bold, rect.width(), iw)
    centre = bool(flags & Qt.AlignHCenter)
    right = bool(flags & Qt.AlignRight)
    fm_b, fm = QFontMetrics(pen.bold), QFontMetrics(pen.font)
    name_w = fm_b.horizontalAdvance(name)
    first = (name_w + fm_b.horizontalAdvance(" ") + fm.horizontalAdvance(word)) if one else name_w
    total = iw + first
    left = rect.left() + ((rect.width() - total) / 2 if centre else rect.width() - total if right else 0)
    if icon:
        draw_icon(pen, icon, QPointF(left + isz / 2, rect.top() + pen.fh / 2), isz)
    pen.p.setFont(pen.bold); pen.p.setPen(QColor(t.text))
    pen.p.drawText(QRectF(left + iw, rect.top(), name_w + 4, pen.fh), int(Qt.AlignLeft | Qt.AlignTop), name)
    if one:
        pen.p.setFont(pen.font)
        pen.p.drawText(QRectF(left + iw + name_w + fm_b.horizontalAdvance(" "), rect.top(), fm.horizontalAdvance(word) + 4, pen.fh),
                       int(Qt.AlignLeft | Qt.AlignTop), word)
        pen.rec.texts.append((slot, QRectF(rect), f"{name} {word}", QRectF(left, rect.top(), total, pen.fh)))
    else:
        pen.rec.texts.append((slot + ":name", QRectF(rect.left(), rect.top(), rect.width(), pen.fh), name,
                              QRectF(left, rect.top(), total, pen.fh)))
        pen.text(slot, QRectF(rect.left(), rect.top() + pen.fh, rect.width(), rect.height() - pen.fh), word, flags)


def _move_arrow(pen: Pen, geo: Geo, scene: Scene) -> None:
    """Reduce motion: a labelled arrow from where the photon was at the previous recorded beat to where it is now."""
    p, t = pen.p, pen.t
    y = geo.fibre_y + geo.pr * 1.9
    for ph in scene.photons:
        if ph.from_s is None or ph.from_s == ph.s or ph.ghost:
            continue
        x0, x1 = geo.x_of(ph.from_s), geo.x_of(ph.s)
        pen.stroke(t.text, 1.6)
        p.drawLine(QPointF(x0, y), QPointF(x1, y))
        arrow_head(p, QPointF(x1, y), 0.0 if x1 > x0 else 180.0, geo.pr * 0.9)
        pen.rec.part("move_arrow", QRectF(min(x0, x1), y - 3, abs(x1 - x0), 6))


def _chip(pen: Pen, rect: QRectF, tray: Any, hot: bool, geo: Geo) -> None:
    p, t = pen.p, pen.t
    kind = {"kept": "key", "sampled": "sampled", "discarded": "discarded", "checks": "bell"}[tray.key]
    fill, ink = t.pulse_colors(kind)
    pen.stroke(t.current_outline if hot else fill, 3.0 if hot else 1.4)
    pen.fill(tint(fill, BAND_ALPHA + 40))
    p.drawRoundedRect(rect, 6, 6)
    isz = pen.fh * 0.85
    draw_icon(pen, tray.icon, QPointF(rect.left() + geo.pad + isz / 2, rect.top() + rect.height() / 2), isz)
    label = tray.title + (f": {tray.count}" if tray.count is not None else "")
    inner = QRectF(rect.left() + geo.pad * 2 + isz, rect.top() + 4, rect.width() - geo.pad * 3 - isz, rect.height() - 8)
    pen.text("chip", inner, label, int(Qt.AlignLeft | Qt.AlignVCenter | Qt.TextWordWrap))
    pen.rec.part("tray:" + tray.key, rect)


def _band(pen: Pen, geo: Geo, scene: Scene, a: float, reduce: bool) -> None:
    p, t = pen.p, pen.t
    top, w, pad = geo.band_y, geo.w, geo.pad
    area = QRectF(pad, top, w - 2 * pad, geo.band_h)
    if scene.stage == "quantum" or scene.stage == "summary" and scene.key_bar is None:
        pen.text("band", area, scene.band)
        pen.rec.part("band", area)
        return
    if scene.stage == "summary":
        kb = scene.key_bar
        label = f"{kb.label} {kb.note}"
        lab_h = wrapped_height(pen.font, label, area.width())
        pen.text("key", QRectF(area.left(), area.top(), area.width(), lab_h), label)
        bar_h = geo.bar_h
        bar = QRectF(area.left(), area.top() + lab_h + 4, area.width(), bar_h)
        pen.stroke(t.text, 1.2); pen.fill(t.alt_base)
        p.drawRoundedRect(bar, bar_h / 2, bar_h / 2)
        done = kb.fraction * (1.0 if reduce else a)
        if done > 0:
            pen.fill(t.pulse_colors("key")[0]); p.setPen(Qt.NoPen)
            p.drawRoundedRect(QRectF(bar.left(), bar.top(), max(bar_h, bar.width() * done), bar_h), bar_h / 2, bar_h / 2)
        pen.rec.part("key_bar", bar)
        pen.rec.part("band", area)
        return
    trays = scene.trays
    n = max(1, len(trays))
    card = scene.card
    if geo.compact:
        chips_total = compact_chips_total(pen.font, [tr.title for tr in trays], area.width(), pad, pen.fh * 0.85)
        widths, _ = chip_widths(pen.font, [tr.title for tr in trays], chips_total, pad, pen.fh * 0.85)
        row_h = max(geo.chip_h, geo.lane_h)
        chips, x = [], area.left()
        for cw in widths:
            chips.append(QRectF(x, area.top(), cw, row_h))
            x += cw + pad
        card_w = area.width() - chips_total - pad
        card_rect = QRectF(area.right() - card_w, area.top(), card_w, row_h)
        start = QRectF(area.right() + pad, area.top(), card_w, row_h)
    else:
        widths, _ = chip_widths(pen.font, [tr.title for tr in trays], area.width(), pad, pen.fh * 0.85)
        chips, x = [], area.left()
        for cw in widths:
            chips.append(QRectF(x, area.bottom() - geo.chip_h, cw, geo.chip_h))
            x += cw + pad
        card_w = area.width() * 0.8
        card_rect = QRectF(area.center().x() - card_w / 2, area.top(), card_w, geo.lane_h)
        start = card_rect
    dest = next((i for i, tr in enumerate(trays) if card and tr.key == card.tray), 0)
    for i, tr in enumerate(trays):
        _chip(pen, chips[i], tr, bool(card) and i == dest, geo)
    if card:
        if geo.compact:
            rect = QRectF(lerp(start.left(), card_rect.left(), a), card_rect.top(), card_rect.width(), card_rect.height())
        else:
            tx = chips[dest].center().x() - card_rect.width() / 2
            tx = max(area.left(), min(area.right() - card_rect.width(), tx))
            rect = QRectF(lerp(card_rect.left(), tx, a), card_rect.top(), card_rect.width(), card_rect.height())
        fill, ink = t.pulse_colors(card.kind)
        pen.stroke(t.text, 1.4); pen.fill(fill)
        p.drawRoundedRect(rect, 6, 6)
        isz = pen.fh * 0.85
        title = TRAY_TITLES[card.tray]
        inner = QRectF(rect.left() + pad, rect.top() + 4, rect.width() - 2 * pad, rect.height() - 8)
        pen.p.setFont(pen.font); pen.p.setPen(QColor(ink))
        pen.p.drawText(inner, int(Qt.AlignHCenter | Qt.AlignVCenter | Qt.TextWordWrap), f"{card.text} -> {title}")
        need = QFontMetrics(pen.font).boundingRect(0, 0, int(inner.width()), 100000, int(Qt.AlignHCenter | Qt.TextWordWrap), f"{card.text} -> {title}")
        pen.rec.texts.append(("card", inner, f"{card.text} -> {title}", QRectF(inner.left(), inner.top() + (inner.height() - need.height()) / 2, inner.width(), need.height())))
        pen.rec.part("card", rect)
        if not geo.compact:                                  # the arrow from the card down to its tray, always drawn
            pen.stroke(t.text, 1.6)
            x = chips[dest].center().x()
            y0, y1 = rect.bottom() + 1, chips[dest].top() - 1
            if y1 - y0 > 4:
                p.drawLine(QPointF(x, y0), QPointF(x, y1))
                arrow_head(p, QPointF(x, y1), -90.0, 6)
    pen.rec.part("trays", area)


# ---------------------------------------------------------------- measuring a whole run

def run_needs(trace: Dict[str, Any], visual: Dict[str, Any], metrics: Dict[str, Any], font: QFont, width: int,
              compact: bool, reduce: bool) -> Dict[str, float]:
    """The tallest each text slot ever gets across every recorded state of this run, at this width and font, so the
    canvas keeps one height while stepping (nothing moves, nothing is cut off)."""
    from types import SimpleNamespace
    fm = QFontMetrics(font)
    bold = QFont(font); bold.setBold(True)
    fh = fm.height()
    eve = bool(scene_for(trace, visual, SimpleNamespace(stage="summary", pulse=0, beat=0), metrics).eve_present)
    isz = fh * 0.85
    n = len(visual["entries"])
    states = ([("quantum", i, b) for i in range(n) for b in range(3)] + [("sifting", i, 0) for i in range(n)]
              + [("disclosure", i, 0) for i in range(n)] + [("summary", n - 1, 0)])
    scenes = [scene_for(trace, visual, SimpleNamespace(stage=st, pulse=i, beat=b), metrics) for st, i, b in states]
    lw_one = 0.0                                          # the widest Alice or Bob label that fits on one line
    for sc in scenes:
        for role in ("alice", "bob"):
            a = sc.actor(role)
            if a is not None:
                lw_one = max(lw_one, (isz + 3 if a.icon else 0) + QFontMetrics(bold).horizontalAdvance(ROLE_NAMES[role] + " ")
                             + fm.horizontalAdvance(a.word))
    g0 = compute_geo(width, font, compact, eve, trace["protocol"], {"lw_one": lw_one})
    e91 = trace["protocol"] == "e91"
    A = g0.A
    eve_x = g0.x_of(S_EVE_E91 if e91 else S_EVE)
    e_size = g0.e_size
    eve_w = (eve_x - e_size / 2 - g0.pad - (g0.alice_cx + A / 2 + g0.pad)) if e91 else (width - g0.pad - (eve_x + e_size / 2 + g0.pad))
    needs: Dict[str, float] = {"alice": fh, "bob": fh, "centre": fh, "eve": fh, "band": fh, "key": fh, "chip": fh, "card": fh}
    seen: set = set()
    area_w = width - 2 * g0.pad
    needs["lw_one"] = lw_one
    first = max((sc for sc in scenes if sc.trays), key=lambda sc: len(sc.trays), default=None)   # disclosure has the most
    titles = [tr.title for tr in first.trays] if first else list(TRAY_TITLES.values())
    ctotal = compact_chips_total(font, titles, area_w, g0.pad, isz)
    for sc in scenes:
        for role, slot in (("alice", "alice"), ("bob", "bob"), ("eve", "eve")):
            a = sc.actor(role)
            if a is None:
                continue
            key = (slot, a.word, bool(a.icon))
            if key in seen:
                continue
            seen.add(key)
            wid = eve_w if role == "eve" else g0.lw
            needs[slot] = max(needs[slot], label_parts(ROLE_NAMES[role], a.word, font, bold, max(20, wid), isz + 3 if a.icon else 0)[1])
        cw = max(40, g0.centre_rect.width())
        for text in {sc.centre, "Moves: " + "; ".join(ph.move for ph in sc.photons if ph.move) + ". " + sc.centre if reduce else sc.centre}:
            if ("centre", text) not in seen:
                seen.add(("centre", text))
                needs["centre"] = max(needs["centre"], wrapped_height(font, text, cw))
        if (sc.stage == "quantum" or sc.stage == "summary" and sc.key_bar is None) and ("band", sc.band) not in seen:
            seen.add(("band", sc.band))
            needs["band"] = max(needs["band"], wrapped_height(font, sc.band, area_w))
        if sc.trays and not titles:
            titles = [tr.title for tr in sc.trays]
        if sc.key_bar is not None:
            text = f"{sc.key_bar.label} {sc.key_bar.note}"
            needs["key"] = max(needs["key"], wrapped_height(font, text, area_w))
        if sc.card is not None and ("card", sc.card.text) not in seen:
            seen.add(("card", sc.card.text))
            cwid = ((area_w - ctotal - g0.pad) if compact else area_w * 0.8) - 2 * g0.pad
            needs["card"] = max(needs["card"], wrapped_height(font, f"{sc.card.text} -> {TRAY_TITLES[sc.card.tray]}", cwid))
    widths, single = chip_widths(font, titles or list(TRAY_TITLES.values()), ctotal if compact else area_w, g0.pad, isz)
    if not single:
        for title, cw in zip(titles, widths):
            needs["chip"] = max(needs["chip"], wrapped_height(font, f"{title}: 60", cw - g0.pad * 3 - isz))

    return needs
