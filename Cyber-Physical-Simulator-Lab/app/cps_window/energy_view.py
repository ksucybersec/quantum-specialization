"""Qt Energy replay panel. Painting reads only energy_model frames."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSlider,
                               QVBoxLayout, QWidget)

try:
    from cps_window.energy_model import EnergyModelError, build_model, graphics_params, scale_kw
except ModuleNotFoundError as exc:
    if exc.name != "cps_window.energy_model":
        raise
    from energy_model import EnergyModelError, build_model, graphics_params, scale_kw
from cps_window.theme import DEFAULT, Theme


# The Stepper speed labels and intervals, kept here so this panel is self-contained.
SPEEDS = {"0.5x": 1600, "1x": 800, "2x": 400, "4x": 200}
W, H = 900, 420
DESIGN_PT = 14.0   # the diagram is laid out for 14 pt labels in a W x H space and painted scaled
FLOOR_PT = 10.0    # no label is painted smaller than this on screen at the smallest canvas
TEXT_FRACTION = 0.75   # on-screen label size at the canvas minimum, as a share of the app text size
ROOMY_MAX_SCALE = 3.0  # in Focus view or a pop-out window the diagram grows to fill the room, up to this paint scale


def _clock(hour: float) -> str:
    seconds = round(hour * 3600)
    h, rem = divmod(seconds, 3600)
    minute, second = divmod(rem, 60)
    return f"{h:02d}:{minute:02d}:{second:02d}"


def _power(value: float) -> str:
    return f"{value:.3f} kW"


class EnergyCanvas(QWidget):
    """A diagram with exact values taken from the selected recorded frame."""

    def __init__(self) -> None:
        super().__init__()
        self.theme: Theme = DEFAULT
        self.model: Optional[Dict[str, Any]] = None
        self.arm = 0
        self.index = 0
        self.scale = 1.0
        self.last_label_pt = 0.0   # on-screen size of the last label painted
        self.message = "Run a Lab 1 power experiment to see its Energy replay."
        self.label_pt = DESIGN_PT
        self.roomy = False
        self.reduce_motion = False   # frozen pictures: the turbine and generator stay at their rest angle
        self.overflows: List[str] = []   # labels wider or taller than their box in the last paint (self-test reads this)
        self.relayout()
        self.setAccessibleName("Recorded energy replay diagram")

    def set_roomy(self, roomy: bool) -> None:
        """In Focus view or a pop-out window the diagram fills the room it is given instead of staying at its minimum."""
        self.roomy = bool(roomy)
        self.update()

    def relayout(self) -> None:
        """Keep recorded labels readable at the app's selectable text sizes."""
        # Labels follow the app text size at any canvas size: the on-screen label size is always
        # max(FLOOR_PT, TEXT_FRACTION * app pt), the paint scale follows from it, extra room centres the diagram, and a
        # panel narrower than the diagram scrolls this canvas (see EnergyPanel), never clips it.
        pt = self.font().pointSizeF()
        pt = pt if pt > 0 else DESIGN_PT
        self.label_pt = max(FLOOR_PT, TEXT_FRACTION * pt)
        k = self.label_pt / DESIGN_PT
        self.setMinimumSize(round(W * k), round(H * k))
        self.update()

    def show_frame(self, model: Optional[Dict[str, Any]], arm: int = 0, index: int = 0,
                   message: str = "") -> None:
        self.model, self.arm, self.index = model, arm, index
        self.message = message
        if model is None:
            description = message or "No Energy replay is available."
        else:
            selected = model["arms"][arm]
            frame = selected["frames"][index]
            if model["mode"] == "day":
                description = f"Time of day {_clock(frame['x'])}. " + ", ".join(
                    f"{s['name']} {_power(s['kw'])}" for s in frame["sources"])
                if frame["total_kw"] is not None:
                    description += f". Total supply {_power(frame['total_kw'])}"
                if frame["load_kw"] is not None:
                    description += f". Load {_power(frame['load_kw'])}"
            else:
                description = f"Time {frame['x']:g} s. Frequency {frame['frequency_hz']:.4f} Hz. "
                description += "Final outcome shown." if index == len(selected["frames"]) - 1 else "Final outcome pending."
        self.setAccessibleDescription(description)
        self.update()

    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.update()

    def set_reduce_motion(self, on: bool) -> None:
        self.reduce_motion = bool(on)
        self.update()

    def _text(self, p: QPainter, box: QRectF, value: str, *, bold: bool = False,
              color: Optional[str] = None, align: Qt.AlignmentFlag = Qt.AlignLeft | Qt.AlignVCenter) -> None:
        font = QFont(self.font())
        font.setPointSizeF(DESIGN_PT)
        self.last_label_pt = DESIGN_PT * self.scale
        font.setBold(bold)
        metrics = QFontMetricsF(font)
        if metrics.horizontalAdvance(value) > box.width() + 0.5 or metrics.height() > box.height() + 4.0:   # line gap is not ink
            self.overflows.append(f"{value} {metrics.horizontalAdvance(value):.0f}x{metrics.height():.1f} in {box.width():.0f}x{box.height():.0f}")
        p.setFont(font)
        p.setPen(QColor(color or self.theme.text))
        p.drawText(box, align, value)

    def _box(self, p: QPainter, rect: QRectF) -> None:
        p.setPen(QPen(QColor(self.theme.border), 1.5))
        p.setBrush(QColor(self.theme.alt_base))
        p.drawRoundedRect(rect, 9, 9)

    def _bar(self, p: QPainter, rect: QRectF, fraction: float, color: str) -> None:
        p.setPen(QPen(QColor(self.theme.border), 1))
        p.setBrush(QColor(self.theme.base))
        p.drawRoundedRect(rect, 4, 4)
        inner = QRectF(rect.x() + 2, rect.y() + 2, max(0, (rect.width() - 4) * max(0, min(1, fraction))),
                       max(0, rect.height() - 4))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(color))
        p.drawRoundedRect(inner, 2, 2)

    def _level(self, p: QPainter, rect: QRectF, fraction: float, color: str) -> None:
        """A vertical power bar whose filled height is the recorded kW fraction."""
        p.setPen(QPen(QColor(self.theme.border), 1))
        p.setBrush(QColor(self.theme.base))
        p.drawRoundedRect(rect, 3, 3)
        height = max(0.0, (rect.height() - 4) * max(0.0, min(1.0, fraction)))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(color))
        p.drawRect(QRectF(rect.x() + 2, rect.bottom() - 2 - height, rect.width() - 4, height))

    def _arrow(self, p: QPainter, start: QPointF, end: QPointF, fraction: float, color: str) -> None:
        width = 2.0 + 9.0 * max(0.0, min(1.0, fraction))
        p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(start, QPointF(end.x() - 13, end.y()))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(color))
        p.drawPolygon(QPolygonF([end, QPointF(end.x() - 18, end.y() - 8),
                                 QPointF(end.x() - 18, end.y() + 8)]))

    # ---- drawn pictures (all sizes in the 900 x 420 design space; every encoded value comes from graphics_params) ----

    def _stroke(self, p: QPainter, color: str, width: float = 1.6) -> None:
        p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))

    def _solar(self, p: QPainter, cx: float, cy: float, fraction: float, color: str) -> None:
        """A 3 by 2 solar array; the number of lit panels is round(6 * kW / scale kW)."""
        lit = round(6 * fraction)
        ox, oy = cx - 35, cy - 27
        for n in range(6):
            r, c = divmod(n, 3)
            x, y = ox + c * 22, oy + r * 18
            shape = QPolygonF([QPointF(x + 8, y), QPointF(x + 28, y), QPointF(x + 20, y + 16), QPointF(x, y + 16)])
            self._stroke(p, self.theme.text, 1.3)
            p.setBrush(QColor(color) if n < lit else QColor(self.theme.base))
            p.drawPolygon(shape)
        self._stroke(p, self.theme.text, 2.0)
        p.drawLine(QPointF(cx - 2, cy + 11), QPointF(cx - 2, cy + 31))
        p.drawLine(QPointF(cx - 16, cy + 31), QPointF(cx + 12, cy + 31))

    def _wind(self, p: QPainter, cx: float, cy: float, degrees: float, color: str) -> None:
        """A three-blade turbine; the blade angle is driven by the playhead (graphics_params wind_deg)."""
        hub = QPointF(cx, cy - 8)
        self._stroke(p, self.theme.text, 1.3)
        p.setBrush(QColor(self.theme.text))
        p.drawPolygon(QPolygonF([QPointF(cx - 3.5, cy + 32), QPointF(cx + 3.5, cy + 32),
                                 QPointF(cx + 1.5, hub.y()), QPointF(cx - 1.5, hub.y())]))
        p.drawLine(QPointF(cx - 16, cy + 32), QPointF(cx + 16, cy + 32))
        p.setBrush(QColor(color))
        for k in range(3):
            a = math.radians(degrees + 120.0 * k)
            d = QPointF(math.sin(a), -math.cos(a))
            n = QPointF(-d.y(), d.x())
            base = QPointF(hub.x() + d.x() * 4, hub.y() + d.y() * 4)
            p.drawPolygon(QPolygonF([QPointF(base.x() + n.x() * 3.5, base.y() + n.y() * 3.5),
                                     QPointF(hub.x() + d.x() * 27, hub.y() + d.y() * 27),
                                     QPointF(base.x() - n.x() * 3.5, base.y() - n.y() * 3.5)]))
        p.setBrush(QColor(self.theme.text))
        p.drawEllipse(hub, 4.0, 4.0)

    def _smr(self, p: QPainter, cx: float, cy: float, fraction: float, color: str) -> None:
        """A small reactor dome and cooling tower; the dome fills from the bottom in proportion to kW / scale kW."""
        left, right, base, rim = cx - 34, cx + 4, cy + 30, cy - 5
        dome = QPainterPath()
        dome.moveTo(left, base)
        dome.lineTo(left, rim)
        dome.arcTo(QRectF(left, rim - 19, right - left, 38), 180, -180)
        dome.lineTo(right, base)
        dome.closeSubpath()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(self.theme.base))
        p.drawPath(dome)
        p.save()
        p.setClipPath(dome)
        p.setBrush(QColor(color))
        p.drawRect(QRectF(left, base - 54 * fraction, right - left, 54 * fraction))
        p.restore()
        self._stroke(p, self.theme.text, 1.8)
        p.setBrush(Qt.NoBrush)
        p.drawPath(dome)
        p.drawLine(QPointF(left - 6, base), QPointF(cx + 38, base))
        tower = QPolygonF([QPointF(cx + 10, base), QPointF(cx + 32, base), QPointF(cx + 25, cy + 6),
                           QPointF(cx + 29, cy - 10), QPointF(cx + 13, cy - 10), QPointF(cx + 17, cy + 6)])
        p.setBrush(QColor(self.theme.alt_base))
        p.drawPolygon(tower)
        self._stroke(p, self.theme.muted, 1.4)
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(cx + 19, cy - 17), 4.0, 4.0)
        p.drawEllipse(QPointF(cx + 25, cy - 27), 5.0, 5.0)

    def _pylon(self, p: QPainter, cx: float, top: float, ground: float, half: float, wires: float = 2.0
               ) -> list:
        """A lattice transmission pylon with two cross-arms; returns the arm tips as (left, right) point pairs."""
        height = ground - top
        waist = top + 0.12 * height
        arms = [(top + 0.20 * height, half), (top + 0.45 * height, 1.4 * half)]

        def edge(y: float) -> float:
            return half * (0.2 + 0.8 * (y - waist) / (ground - waist))

        self._stroke(p, self.theme.text, wires)
        p.drawLine(QPointF(cx, top), QPointF(cx, waist))
        p.drawLine(QPointF(cx - edge(waist), waist), QPointF(cx - half, ground))
        p.drawLine(QPointF(cx + edge(waist), waist), QPointF(cx + half, ground))
        levels = [waist + (ground - waist) * i / 3 for i in range(4)]
        for y0, y1 in zip(levels, levels[1:]):
            p.drawLine(QPointF(cx - edge(y0), y0), QPointF(cx + edge(y1), y1))
            p.drawLine(QPointF(cx + edge(y0), y0), QPointF(cx - edge(y1), y1))
            p.drawLine(QPointF(cx - edge(y1), y1), QPointF(cx + edge(y1), y1))
        p.drawLine(QPointF(cx - half - 4, ground), QPointF(cx + half + 4, ground))
        tips = []
        for y, reach in arms:
            p.drawLine(QPointF(cx - reach, y), QPointF(cx + reach, y))
            tips.append((QPointF(cx - reach, y), QPointF(cx + reach, y)))
        return tips

    def _wire(self, p: QPainter, start: QPointF, end: QPointF, color: str, width: float) -> None:
        path = QPainterPath(start)
        path.quadTo(QPointF((start.x() + end.x()) / 2, max(start.y(), end.y()) + 5), end)
        p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

    def _grid_scene(self, p: QPainter, x: float, y: float, fraction: float) -> None:
        """Pylon, power lines and a meter block. Line thickness, the flow chevron and the dial follow supply / day peak."""
        ground = y + 126
        tips = self._pylon(p, x + 44, y + 40, ground, 20.0)
        meter = QRectF(x + 112, y + 50, 102, 72)
        flow = self.theme.focus
        width = 1.5 + 4.5 * fraction
        ends = [QPointF(meter.left(), meter.top() + 12), QPointF(meter.left(), meter.top() + 32)]
        for (left, right), end in zip(tips, ends):
            self._wire(p, right, end, flow, width)
            self._stroke(p, self.theme.muted, 1.5)
            p.drawLine(left, QPointF(x + 12, left.y() + 3))
            for tip in (left, right):
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(self.theme.text))
                p.drawEllipse(tip, 2.5, 2.5)
        mid = QPointF((tips[0][1].x() + ends[0].x()) / 2 + 2, (tips[0][1].y() + ends[0].y()) / 2 + 3)
        size = 4.0 + 6.0 * fraction
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(flow))
        p.drawPolygon(QPolygonF([QPointF(mid.x() + size, mid.y()), QPointF(mid.x() - size * 0.7, mid.y() - size * 0.8),
                                 QPointF(mid.x() - size * 0.7, mid.y() + size * 0.8)]))
        self._stroke(p, self.theme.text, 1.5)
        for bx in (meter.left() + 18, meter.center().x(), meter.right() - 18):   # substation bushings
            p.drawLine(QPointF(bx, meter.top()), QPointF(bx, meter.top() - 9))
        p.setBrush(QColor(self.theme.base))
        p.drawRoundedRect(meter, 6, 6)
        centre = QPointF(meter.center().x(), meter.bottom() - 14)
        dial = QRectF(centre.x() - 32, centre.y() - 32, 64, 64)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(self.theme.border), 7, Qt.SolidLine, Qt.FlatCap))
        p.drawArc(dial, 180 * 16, -180 * 16)
        if fraction > 0:
            p.setPen(QPen(QColor(flow), 7, Qt.SolidLine, Qt.FlatCap))
            p.drawArc(dial, 180 * 16, -round(fraction * 180 * 16))
        a = math.pi * (1.0 - fraction)
        self._stroke(p, self.theme.text, 2.4)
        p.drawLine(centre, QPointF(centre.x() + 26 * math.cos(a), centre.y() - 26 * math.sin(a)))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(self.theme.text))
        p.drawEllipse(centre, 3.5, 3.5)

    def _generator(self, p: QPainter, cx: float, cy: float, degrees: float) -> None:
        """A generator with a two-pole rotor; the rotor angle is driven by the playhead (graphics_params rotor_deg)."""
        self._stroke(p, self.theme.text, 2.0)
        p.setBrush(QColor(self.theme.alt_base))
        p.drawEllipse(QPointF(cx, cy), 27.0, 27.0)
        p.drawLine(QPointF(cx - 20, cy + 33), QPointF(cx + 20, cy + 33))
        p.save()
        p.translate(cx, cy)
        p.rotate(degrees)
        p.setPen(QPen(QColor(self.theme.text), 1.2))
        p.setBrush(QColor(self.theme.focus))
        p.drawRect(QRectF(-21, -6, 21, 12))
        p.setBrush(QColor(self.theme.muted))
        p.drawRect(QRectF(0, -6, 21, 12))
        p.setBrush(QColor(self.theme.text))
        p.drawEllipse(QPointF(0, 0), 3.5, 3.5)
        p.restore()

    def _day(self, p: QPainter, arm: Dict[str, Any], frame: Dict[str, Any]) -> None:
        sources = frame["sources"]
        max_kw = scale_kw(arm)
        g = graphics_params(arm, self.index)
        self._text(p, QRectF(32, 15, 836, 38), f"Clock (hh:mm:ss): {_clock(frame['x'])}", bold=True)
        self._text(p, QRectF(32, 52, 836, 27), f"Plotted hour: {frame['x']:g} h   |   {arm['label']}",
                   color=self.theme.muted)
        colors = {"Solar": self.theme.series[2], "Wind": self.theme.series[0], "SMR": self.theme.series[3]}
        ys = [215.0] if len(sources) == 1 else [132.0 + 96.0 * i for i in range(len(sources))]
        sink_y = 215.0
        for source, y in zip(sources, ys):
            color = colors[source["name"]]
            part = g["sources"][source["name"]]
            self._box(p, QRectF(35, y - 43, 303, 86))
            if source["name"] == "Solar":
                self._solar(p, 78, y, part, color)
            elif source["name"] == "Wind":
                self._wind(p, 78, y, 0.0 if self.reduce_motion else g["wind_deg"], color)
            else:
                self._smr(p, 80, y, part, color)
            self._text(p, QRectF(124, y - 38, 206, 26), source["name"] + "   " + _power(source["kw"]), bold=True)
            self._level(p, QRectF(124, y - 5, 17, 39), part, color)
            self._bar(p, QRectF(149, y - 2, 181, 17), part, color)
            self._text(p, QRectF(149, y + 17, 181, 18), source["label"], color=self.theme.muted)
            self._arrow(p, QPointF(346, y), QPointF(570 if len(sources) > 1 else 645, y), part, color)
        if len(sources) > 1:
            p.setPen(QPen(QColor(self.theme.cable), 2))
            p.drawLine(QPointF(574, ys[0]), QPointF(574, ys[-1]))
            self._arrow(p, QPointF(575, sink_y), QPointF(645, sink_y), g["supply_scale"], self.theme.focus)
        gx, gy = 652.0, 84.0
        self._box(p, QRectF(gx, gy, 226, 262))
        self._text(p, QRectF(gx + 12, gy + 6, 202, 26), "Grid tie / output", bold=True)
        self._grid_scene(p, gx, gy, g["supply"])
        self._text(p, QRectF(gx + 12, gy + 132, 202, 26), "Supply " + _power(frame["supply_kw"]), bold=True)
        self._bar(p, QRectF(gx + 12, gy + 160, 202, 17), g["supply"], self.theme.focus)
        self._text(p, QRectF(gx + 12, gy + 178, 202, 22), "Day peak " + _power(arm["peak_supply_kw"]),
                   color=self.theme.muted)
        if frame["load_kw"] is None:
            self._text(p, QRectF(gx + 12, gy + 204, 202, 22), "No load series", color=self.theme.muted)
        else:
            self._text(p, QRectF(gx + 12, gy + 204, 202, 26), "Load " + _power(frame["load_kw"]), bold=True)
            self._bar(p, QRectF(gx + 12, gy + 232, 202, 17), g["load"], self.theme.series[1])
        self._text(p, QRectF(32, 382, 836, 28), "Arrows and bars show plotted kW, not delivered power.",
                   color=self.theme.muted)

    def _frequency(self, p: QPainter, arm: Dict[str, Any], frame: Dict[str, Any]) -> None:
        frames = arm["frames"]
        values = [f["frequency_hz"] for f in frames] + [arm["nadir_hz"], arm["initial_hz"]]
        lo, hi = min(values), max(values)
        span = hi - lo or 1.0
        gx0, gx1 = 130.0, 770.0

        def x_for(value: float) -> float:
            return gx0 + (value - lo) / span * (gx1 - gx0)

        self._text(p, QRectF(32, 15, 836, 36), f"Time: {frame['x']:g} s   |   {arm['label']}", bold=True)
        self._text(p, QRectF(32, 51, 836, 32), f"Frequency: {frame['frequency_hz']:.4f} Hz", bold=True)
        self._box(p, QRectF(31, 96, 838, 207))
        self._text(p, QRectF(50, 105, 350, 27), f"Initial: {arm['initial_hz']:.4f} Hz")
        self._text(p, QRectF(470, 105, 360, 27), f"Run nadir: {arm['nadir_hz']:.4f} Hz")
        p.setPen(QPen(QColor(self.theme.border), 13, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(gx0, 177), QPointF(gx1, 177))
        p.setPen(QPen(QColor(self.theme.marker), 3))
        p.drawLine(QPointF(x_for(arm["nadir_hz"]), 153), QPointF(x_for(arm["nadir_hz"]), 201))
        p.setPen(QPen(QColor(self.theme.cable), 3))
        p.drawLine(QPointF(x_for(arm["initial_hz"]), 153), QPointF(x_for(arm["initial_hz"]), 201))
        needle = x_for(frame["frequency_hz"])
        p.setPen(QPen(QColor(self.theme.focus), 4))
        p.drawLine(QPointF(needle, 145), QPointF(needle, 209))
        self._generator(p, 82.0, 177.0, 0.0 if self.reduce_motion else graphics_params(arm, self.index, "frequency")["rotor_deg"])
        self._pylon(p, 822.0, 146.0, 205.0, 11.0, 1.6)
        self._text(p, QRectF(50, 213, 780, 22), "Needle: recorded frequency   |   Marks: run nadir and initial", 
                   color=self.theme.muted)
        if arm["event_s"] is not None:
            self._text(p, QRectF(550, 232, 270, 18), f"Dashed: event at {arm['event_s']:g} s",
                       color=self.theme.marker_text, align=Qt.AlignRight | Qt.AlignVCenter)
        tx0, tx1, ty0, ty1 = 75.0, 820.0, 250.0, 285.0
        p.setPen(QPen(QColor(self.theme.border), 1))
        p.drawLine(QPointF(tx0, ty1), QPointF(tx1, ty1))
        if len(frames) > 1:
            t0, t1 = frames[0]["x"], frames[-1]["x"]
            dt = t1 - t0 or 1.0
            path = QPainterPath()
            for i, item in enumerate(frames):
                tx = tx0 + (item["x"] - t0) / dt * (tx1 - tx0)
                ty = ty1 - (item["frequency_hz"] - lo) / span * (ty1 - ty0)
                path.moveTo(tx, ty) if i == 0 else path.lineTo(tx, ty)
            p.setPen(QPen(QColor(self.theme.series[0]), 2))
            p.drawPath(path)
            if arm["event_s"] is not None and t0 <= arm["event_s"] <= t1:
                event_x = tx0 + (arm["event_s"] - t0) / dt * (tx1 - tx0)
                p.setPen(QPen(QColor(self.theme.marker), 1, Qt.DashLine))
                p.drawLine(QPointF(event_x, ty0), QPointF(event_x, ty1))
            now_x = tx0 + (frame["x"] - t0) / dt * (tx1 - tx0)
            p.setPen(QPen(QColor(self.theme.focus), 2))
            p.drawLine(QPointF(now_x, ty0), QPointF(now_x, ty1))
        final = frame is frames[-1]
        self._text(p, QRectF(32, 312, 420, 26), f"ROCOF (run): {arm['rocof_hz_s']:.4f} Hz/s")
        self._text(p, QRectF(470, 312, 400, 26),
                   f"UFLS stage (final): {arm['ufls_stage']}" if final else "UFLS stage (final): pending")
        self._light(p, 35, 355, "DER tripped (final)", arm["der_tripped"] if final else None)
        self._light(p, 455, 355, "Island collapsed (final)", arm["island_collapsed"] if final else None)

    def _light(self, p: QPainter, x: float, y: float, label: str, status: Optional[bool]) -> None:
        word = "ON" if status else "OFF" if status is False else "Pending"
        color = self.theme.drop if status else self.theme.good if status is False else self.theme.muted
        p.setPen(QPen(QColor(color), 2))
        p.setBrush(QColor(color) if status else QColor(self.theme.base))
        p.drawEllipse(QRectF(x, y + 4, 15, 15))
        self._text(p, QRectF(x + 24, y, 370, 27), f"{label}: {word}")

    def paintEvent(self, _event: Any) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(self.theme.base))
        scale = self.label_pt / DESIGN_PT   # fixed by the text size; extra room only centres the diagram ...
        if self.roomy:                       # ... except in Focus view / a pop-out window, where it fills the room
            scale = max(scale, min(self.width() / W, self.height() / H, ROOMY_MAX_SCALE))
        self.scale = scale
        self.overflows = []
        p.translate((self.width() - W * scale) / 2, (self.height() - H * scale) / 2)
        p.scale(scale, scale)
        if self.model is None:
            self._text(p, QRectF(55, 120, 790, 140), self.message, align=Qt.AlignCenter)
        else:
            arm = self.model["arms"][self.arm]
            frame = arm["frames"][self.index]
            if self.model["mode"] == "day":
                self._day(p, arm, frame)
            else:
                self._frequency(p, arm, frame)
        p.end()


class EnergyPanel(QWidget):
    """Play, pause, step, scrub, speed, and reset over recorded series samples."""

    def __init__(self) -> None:
        super().__init__()
        self.model: Optional[Dict[str, Any]] = None
        self.arm = 0
        self.index = 0
        self.reduce_motion = False
        self.theme: Theme = DEFAULT
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.title = QLabel("Energy replay")
        self.title.setAccessibleName("Energy replay position")
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        top = QHBoxLayout()          # the series choice has its own row so a large text size never squeezes the title
        self.arm_label = QLabel("Series")
        top.addWidget(self.arm_label)
        self.arm_pick = QComboBox()
        self.arm_pick.setAccessibleName("Recorded series to replay")
        self.arm_pick.currentIndexChanged.connect(self._arm_changed)
        top.addWidget(self.arm_pick, 1)
        layout.addLayout(top)
        self.canvas = EnergyCanvas()
        self.canvas_scroll = QScrollArea()   # a panel narrower than the readable diagram scrolls instead of clipping
        self.canvas_scroll.setFrameShape(QFrame.NoFrame)
        self.canvas_scroll.setWidgetResizable(True)
        self.canvas_scroll.setWidget(self.canvas)
        layout.addWidget(self.canvas_scroll, 1)
        row = QHBoxLayout()
        self.reset_btn = QPushButton("Reset")
        self.back_btn = QPushButton("Back")
        self.play_btn = QPushButton("Play")
        self.next_btn = QPushButton("Next")
        for button, callback in ((self.reset_btn, self.reset), (self.back_btn, lambda: self.step(-1)),
                                 (self.play_btn, self.toggle_play), (self.next_btn, lambda: self.step(1))):
            button.clicked.connect(callback)
            row.addWidget(button)
        self.scrub = QSlider(Qt.Horizontal)
        self.scrub.setAccessibleName("Scrub recorded samples")
        self.scrub.valueChanged.connect(self.go)
        self.speed = QComboBox()
        self.speed.addItems(list(SPEEDS))
        self.speed.setCurrentText("1x")
        self.speed.setAccessibleName("Playback speed")
        self.speed.currentTextChanged.connect(self._speed_changed)
        row.addStretch(1)
        layout.addLayout(row)
        row2 = QHBoxLayout()           # the scrubber and speed share a second row so the controls fit a narrow tab
        row2.addWidget(self.scrub, 1)
        row2.addWidget(self.speed)
        layout.addLayout(row2)
        self.clear()

    def _set_enabled(self, active: bool) -> None:
        for widget in (self.reset_btn, self.back_btn, self.next_btn, self.scrub, self.speed, self.arm_pick):
            widget.setEnabled(active)
        self.play_btn.setEnabled(active and not self.reduce_motion)

    def set_result(self, experiment_id: str, result: Dict[str, Any]) -> None:
        try:
            model = build_model(experiment_id, result)
        except EnergyModelError as exc:
            self.clear(f"Energy replay unavailable: {exc}.")
            return
        self.set_model(model)

    def set_model(self, model: Dict[str, Any]) -> None:
        self.pause()
        self.model, self.arm, self.index = model, 0, 0
        self.arm_pick.blockSignals(True)
        self.arm_pick.clear()
        for arm in model["arms"]:
            self.arm_pick.addItem(arm["label"])
        self.arm_pick.setCurrentIndex(0)
        self.arm_pick.blockSignals(False)
        multi = len(model["arms"]) > 1
        self.arm_label.setVisible(multi)
        self.arm_pick.setVisible(multi)
        self._set_enabled(True)
        self._load_arm()

    def clear(self, message: str = "Run a Lab 1 power experiment to see its Energy replay.") -> None:
        self.pause()
        self.model, self.arm, self.index = None, 0, 0
        self.arm_pick.clear()
        self.arm_label.hide()
        self.arm_pick.hide()
        self.scrub.blockSignals(True)
        self.scrub.setRange(0, 0)
        self.scrub.blockSignals(False)
        self.title.setText("Energy replay")
        self.canvas.show_frame(None, message=message)
        self._set_enabled(False)

    def _load_arm(self) -> None:
        if self.model is None:
            return
        self.scrub.blockSignals(True)
        self.scrub.setRange(0, len(self.model["arms"][self.arm]["frames"]) - 1)
        self.scrub.setValue(0)
        self.scrub.blockSignals(False)
        self.go(0)

    def _arm_changed(self, arm: int) -> None:
        if self.model is None or arm < 0:
            return
        self.pause()
        self.arm, self.index = arm, 0
        self._load_arm()

    def go(self, index: int) -> None:
        if self.model is None:
            return
        frames = self.model["arms"][self.arm]["frames"]
        self.index = max(0, min(int(index), len(frames) - 1))
        if self.scrub.value() != self.index:
            self.scrub.blockSignals(True)
            self.scrub.setValue(self.index)
            self.scrub.blockSignals(False)
        frame = frames[self.index]
        unit = "h" if self.model["mode"] == "day" else "s"
        self.title.setText(f"Recorded sample {self.index + 1} of {len(frames)}   |   {frame['x']:g} {unit}")
        self.canvas.show_frame(self.model, self.arm, self.index)
        if self.index == len(frames) - 1 and self.timer.isActive():
            self.pause()

    def reset(self) -> None:
        self.pause()
        self.go(0)

    def step(self, delta: int) -> None:
        self.pause()
        self.go(self.index + delta)

    def toggle_play(self) -> None:
        if self.timer.isActive():
            self.pause()
            return
        if self.model is None or self.reduce_motion:
            return
        if self.index == len(self.model["arms"][self.arm]["frames"]) - 1:
            self.go(0)
        self.timer.start(SPEEDS[self.speed.currentText()])
        self.play_btn.setText("Pause")

    def pause(self) -> None:
        self.timer.stop()
        self.play_btn.setText("Play")

    def _tick(self) -> None:
        self.go(self.index + 1)

    def _speed_changed(self, label: str) -> None:
        if self.timer.isActive() and label in SPEEDS:
            self.timer.setInterval(SPEEDS[label])

    def set_reduce_motion(self, on: bool) -> None:
        self.reduce_motion = bool(on)
        self.canvas.set_reduce_motion(on)
        if self.reduce_motion:
            self.pause()
        self.play_btn.setToolTip("Playback is off while Reduce motion is on. Use Next or the slider." if self.reduce_motion else
                                 "Play the recorded samples")
        self.play_btn.setEnabled(self.model is not None and not self.reduce_motion)

    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.canvas.set_theme(theme)
        self.play_btn.setStyleSheet(theme.primary_css(py=3))

    def retype(self) -> None:
        self.canvas.relayout()

    def set_roomy(self, roomy: bool) -> None:
        self.canvas.set_roomy(roomy)


__all__ = ["EnergyPanel", "EnergyCanvas", "SPEEDS"]
