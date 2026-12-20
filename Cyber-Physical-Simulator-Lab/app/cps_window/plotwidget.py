"""Line and bar plots drawn with Qt's own painter (no plotting dependency).

Draws any engine ``figure`` block: several series, vertical and horizontal dashed markers, a legend. Every text box is
sized from the current font's metrics, so a larger font never clips titles, ticks, legends or labels; long labels are
elided and the full text stays available (hover, the Table tab, the accessible description). Colour never carries
meaning alone: series differ in dash style and the legend names them. All colors come from the window's theme.

Comparison: ``hold`` keeps one earlier finished figure (same experiment) and draws it beside the current one, in the
same series colors and patterns but thinner, with hollow sample markers (held bars are hatched). Line
series are overlaid only when both figures have the same axis labels; bar charts are grouped only when their categories
match in order. Otherwise nothing is overlaid and ``compare_note`` says why. Hovering shows the nearest stored sample
(series, x, y, and which run it came from); nothing is interpolated.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from cps_window.theme import DEFAULT, Theme

_SERIES_STYLES = [Qt.SolidLine, Qt.DashLine, Qt.DotLine, Qt.DashDotLine, Qt.DashDotDotLine]   # five different patterns


def nice_ticks(lo: float, hi: float, target: int = 6) -> List[float]:
    """Round tick positions (1, 2 or 5 times a power of ten) covering [lo, hi]."""
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / max(1, target)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first = math.ceil(lo / step - 1e-9) * step
    out, v = [], first
    while v <= hi + step * 1e-9:
        out.append(round(v, 10))
        v += step
    return out


def _fmt(v: float) -> str:
    return f"{v:.6g}"


def _without_repeated_curves(fig: Dict[str, Any]) -> Dict[str, Any]:
    """Draw a curve once. When a run reports the same curve twice (same label, same values: the Capstone's 02:00 run draws its
    own 02:00 night curve again), the repeat only overlaps the first and doubles its legend entry. The engine's result is
    not changed; only the copy the plot keeps."""
    series = fig.get("series")
    if not isinstance(series, list) or len(series) < 2:
        return fig
    seen, keep = set(), []
    for s_ in series:
        try:
            key = (s_.get("label"), tuple(s_.get("x") or ()), tuple(s_.get("y") or ()))
        except AttributeError:
            return fig
        if key in seen:
            continue
        seen.add(key)
        keep.append(s_)
    if len(keep) == len(series):
        return fig
    out = dict(fig)
    out["series"] = keep
    return out


class LinePlot(QWidget):
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.fig: Dict[str, Any] = {}
        self.held: Optional[Dict[str, Any]] = None
        self.run_label, self.held_label = "this run", "held run"
        self.compare_note = ""
        self.hover_text = ""
        self.empty_text = "No figure yet. Choose an experiment and press Run."
        self._pts: List[Tuple[float, float, str]] = []            # (screen x, screen y, readout) for hovering
        self._bars: List[Tuple[QRectF, str]] = []
        self.last_area = QRectF()                                  # data area of the last paint (layout tests read it)
        self.last_title_bottom = 0.0
        self.last_bar_labels: List[tuple] = []                     # (row, rect, category, text drawn, glyph left/right)
        self.last_marker_labels: List[QRectF] = []
        self.theme: Theme = DEFAULT
        self.setMinimumSize(360, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName("Figure")
        self.setMouseTracking(True)

    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.update()

    def retype(self) -> None:
        """The text size changed: what the last paint measured (data area, hover points, bars, label boxes) belongs to
        the old font, so it is dropped before the next hover or hit test. The figure itself is untouched."""
        self.last_area = QRectF()
        self.last_title_bottom = 0.0
        self._pts, self._bars = [], []
        self.last_bar_labels, self.last_marker_labels = [], []
        self.hover_text = ""
        QToolTip.hideText()
        self.update()

    def _series_color(self, k: int) -> QColor:
        return QColor(self.theme.series[k % len(self.theme.series)])

    def _backed_text(self, p: QPainter, rect: QRectF, flags, text: str, color: QColor) -> None:
        """Text on an opaque Base patch, so a curve or bar underneath can never lower its contrast."""
        p.save()
        p.setPen(Qt.NoPen); p.setBrush(self.palette().base().color())
        fm = QFontMetrics(p.font())
        w = min(rect.width(), fm.horizontalAdvance(text) + 6)
        if flags & Qt.AlignRight:
            x = rect.right() - w
        elif flags & Qt.AlignHCenter:
            x = rect.center().x() - w / 2
        else:
            x = rect.left()
        p.drawRect(QRectF(x, rect.top(), w, rect.height()))
        p.setPen(color)
        p.drawText(rect, flags, text)
        p.restore()

    def _held_brush(self) -> QBrush:
        return QBrush(QColor(self.theme.held), Qt.BDiagPattern)

    # convenient views for tests and callers
    @property
    def xs(self) -> List[float]:
        s = self.fig.get("series") or []
        return list(s[0]["x"]) if s else []

    @property
    def bars(self) -> List[float]:
        return list(self.fig.get("values") or [])

    @property
    def marker_x(self) -> Optional[float]:
        m = [m for m in (self.fig.get("markers") or []) if "x" in m]
        return m[0]["x"] if m else None

    @property
    def marker_label(self) -> str:
        m = self.fig.get("markers") or []
        return m[0]["label"] if m else ""

    def set_figure(self, fig: Optional[Dict[str, Any]], summary: str = "", run_label: str = "this run") -> None:
        self.fig = _without_repeated_curves(fig or {})
        self.run_label = run_label
        self.setAccessibleDescription(summary)
        self._check_compare()
        self.update()

    def hold(self, fig: Optional[Dict[str, Any]], label: str = "held run") -> None:
        self.held = _without_repeated_curves(fig) if fig else fig     # the same display rule as the current figure
        self.held_label = label
        self._check_compare()
        self.update()

    def clear(self) -> None:
        self.fig, self.held = {}, None
        self.compare_note = ""
        self.update()

    def comparable(self) -> bool:
        return bool(self.held) and not self.compare_note

    def _check_compare(self) -> None:
        h, f = self.held, self.fig
        self.compare_note = ""
        if not h or not f:
            return
        if (h.get("kind") == "bars") != (f.get("kind") == "bars"):
            self.compare_note = "The held run is a different kind of figure, so it is not overlaid."
        elif f.get("kind") == "bars":
            if h.get("categories") != f.get("categories") or h.get("y_label") != f.get("y_label"):
                self.compare_note = "The held run has different bars, so they are not grouped."
        elif (h.get("x_label"), h.get("y_label")) != (f.get("x_label"), f.get("y_label")):
            self.compare_note = "The held run has different axes, so it is not overlaid."
        elif [s_.get("label") for s_ in h.get("series") or []] != [s_.get("label") for s_ in f.get("series") or []]:
            self.compare_note = ("The held run's curves mean something different, so they are not overlaid. "
                                 "Compare the two runs by the numbers in the Table tab and the summary line.")

    # ------------------------------------------------------------------ hover
    def mouseMoveEvent(self, ev):  # noqa: N802
        pos = ev.position()
        text = ""
        for r, t in self._bars:
            if r.contains(pos):
                text = t
                break
        if not text and self._pts:
            best = min(self._pts, key=lambda p: (p[0] - pos.x()) ** 2 + (p[1] - pos.y()) ** 2)
            if (best[0] - pos.x()) ** 2 + (best[1] - pos.y()) ** 2 <= 30 ** 2:
                text = best[2]
        self.hover_text = text
        if text:
            QToolTip.showText(ev.globalPosition().toPoint(), text, self)
        else:
            QToolTip.hideText()

    def readout_at(self, x: float, y: float) -> str:
        """Test helper: the hover text the nearest sample (or bar) under a widget point would give."""
        for r, t in self._bars:
            if r.contains(QPointF(x, y)):
                return t
        if not self._pts:
            return ""
        best = min(self._pts, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
        return best[2]

    # ------------------------------------------------------------------ painting helpers
    def _title(self, p: QPainter, fm: QFontMetrics, text: QColor) -> float:
        title = self.fig.get("title", "")
        if not title:
            return 8.0
        f = p.font(); f.setBold(True); p.setFont(f)
        bfm = QFontMetrics(f)
        rect = QRectF(8, 6, self.width() - 16, bfm.height() * 2 + 4)
        br = bfm.boundingRect(rect.toRect(), Qt.AlignHCenter | Qt.TextWordWrap, title)
        p.setPen(text)
        p.drawText(rect, Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, title)
        f.setBold(False); p.setFont(f)
        return 6 + min(br.height(), bfm.height() * 2) + 6

    def _legend(self, p: QPainter, fm: QFontMetrics, entries: List[Tuple[str, QColor, Any, bool]], top: float,
                left: float, right: float, draw: bool = True) -> float:
        """Legend wrapped onto as many rows as needed. Returns its height."""
        if not entries:
            return 0.0
        x, y, row_h = left, top, fm.height() + 6
        maxw = right - left
        for label, color, style, held in entries:
            label = fm.elidedText(label, Qt.ElideRight, int(max(60, maxw - 40)))
            w = 30 + fm.horizontalAdvance(label) + 16
            if x > left and x + w > right:
                x, y = left, y + row_h
            if draw:
                c = QColor(color)
                cy = y + row_h / 2
                if style is None:                                # a bar swatch: solid now, hatched for the held run
                    r = QRectF(x + 2, cy - 7, 20, 14)
                    p.setPen(QPen(self.palette().windowText().color(), 1))
                    p.setBrush(self._held_brush() if held else c)
                    p.drawRect(r)
                else:
                    p.setPen(QPen(c, 1.8 if held else 2.4, style))
                    p.drawLine(QPointF(x, cy), QPointF(x + 24, cy))
                    p.setBrush(Qt.NoBrush if held else c)
                    p.setPen(QPen(c, 1.4))
                    p.drawEllipse(QPointF(x + 12, cy), 3.2, 3.2)
                p.setPen(self.palette().windowText().color())
                p.drawText(QRectF(x + 30, y, w - 30, row_h), Qt.AlignLeft | Qt.AlignVCenter, label)
            x += w
        p.setBrush(Qt.NoBrush)                                   # never leave a swatch's fill on the painter
        return (y - top) + row_h

    # ------------------------------------------------------------------ bars
    def _paint_bars(self, p, text, grid, pal) -> None:
        fm = QFontMetrics(p.font())
        cats, vals = self.fig["categories"], [float(v) for v in self.fig["values"]]
        held = self.held if (self.comparable() and self.held.get("kind") == "bars") else None
        hvals = [float(v) for v in held["values"]] if held else []
        top = self._title(p, fm, text)
        if held:
            top += self._legend(p, fm, [(self.run_label, QColor(self.theme.bars), None, False),
                                        (self.held_label, QColor(self.theme.held), None, True)], top, 70, self.width() - 12)
        ytw = max(fm.horizontalAdvance(_fmt(v)) for v in nice_ticks(0.0, max(vals + hvals + [1e-12]) * 1.08, 5)) + 14
        left = fm.height() + 8 + ytw
        right = 14
        n = len(vals)
        slot_w = max(10.0, (self.width() - left - right) / max(1, n))
        # a category word too wide to wrap into its slot would be cut at both ends; then the labels alternate between
        # two rows, so each may use two slots' width (its neighbours sit on the other row)
        widest = max((fm.horizontalAdvance(word) for c in cats for word in c.split()), default=0)
        rows = 2 if (n > 1 and widest > slot_w - 6) else 1
        # each label is centred under its bar in a whole-pixel width that also stays inside the widget, so it never
        # needs moving towards a neighbour, and is laid out exactly as it was measured
        boxes = []
        for i, c in enumerate(cats):
            cx = left + (i + 0.5) * slot_w
            lw = max(10, int(min(rows * slot_w - 6, 2 * (cx - 2), 2 * (self.width() - 2 - cx))))
            shown = c if all(fm.horizontalAdvance(word) <= lw for word in c.split()) else fm.elidedText(c, Qt.ElideRight, lw)
            boxes.append((cx, lw, shown))
        lines, need = 1, 0
        for _, lw, shown in boxes:                            # how many wrapped lines the category labels need
            r = fm.boundingRect(0, 0, lw, 1000, Qt.TextWordWrap, shown)
            k = round(r.height() / fm.height())
            lines = max(lines, min(3, k))
            if k <= 3:                                        # the measured height includes any leading between lines
                need = max(need, r.height())
        row_h = max(lines * fm.height() + 4, need)
        bottom = rows * row_h + 10
        area = QRectF(left, top + fm.height() + 4, max(10, self.width() - left - right),
                      max(10, self.height() - top - fm.height() - 4 - bottom))
        self.last_area = QRectF(area)
        vmax = max(vals + hvals) if max(vals + hvals) > 0 else 1.0
        yticks = nice_ticks(0.0, vmax * 1.08, 5)
        y1 = max(yticks[-1], vmax)
        for gy in yticks:
            yy = area.bottom() - gy / y1 * area.height()
            p.setPen(QPen(grid, 1)); p.drawLine(QPointF(area.left(), yy), QPointF(area.right(), yy))
            p.setPen(text)
            p.drawText(QRectF(0, yy - fm.height() / 2, left - 6, fm.height()), Qt.AlignRight | Qt.AlignVCenter, _fmt(gy))
        p.setPen(QPen(text, 1.5)); p.setBrush(Qt.NoBrush); p.drawRect(area)
        slot = area.width() / n
        self._bars, self._pts = [], []
        self.last_bar_labels = []
        y_label = self.fig.get("y_label", "")
        for i, (c, v) in enumerate(zip(cats, vals)):
            groups = [(v, False)] + ([(hvals[i], True)] if held else [])
            bw = slot * (0.62 if not held else 0.36)
            x0 = area.left() + i * slot + (slot - bw * len(groups) - (4 if held else 0)) / 2
            for k, (val, is_held) in enumerate(groups):
                x = x0 + k * (bw + 4)
                h = val / y1 * area.height()
                color = self._series_color(i) if self.fig.get("multicolor") else QColor(self.theme.bars)
                r = QRectF(x, area.bottom() - h, bw, h)
                if is_held:                                      # hatched in the held color, with an outline
                    p.setPen(QPen(text, 1)); p.setBrush(self._held_brush())
                else:
                    p.setPen(Qt.NoPen); p.setBrush(color)
                p.drawRect(r)
                lbl = _fmt(val)
                self._backed_text(p, QRectF(x - 20, area.bottom() - h - fm.height() - 2, bw + 40, fm.height()),
                                  Qt.AlignHCenter | Qt.AlignVCenter, lbl, text)
                who = self.held_label if is_held else self.run_label
                self._bars.append((r.adjusted(0, -fm.height(), 0, 0) if h < 4 else r,
                                   f"{c}: {lbl} {y_label} ({who})".strip()))
            p.setPen(text)                                       # bars leave the pen off; labels need it
            cx, lw, shown = boxes[i]
            row = i % rows
            lrect = QRectF(round(cx - lw / 2), area.bottom() + 6 + row * row_h, lw, row_h)
            drawn = p.drawText(lrect, Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, shown)
            self.last_bar_labels.append((row, QRectF(lrect), c, shown, drawn.left(), drawn.right()))
        p.setPen(text)
        p.save(); p.translate(fm.height() / 2 + 4, area.center().y()); p.rotate(-90)
        p.drawText(QRectF(-area.height() / 2, -fm.height() / 2, area.height(), fm.height()), Qt.AlignCenter,
                   fm.elidedText(y_label, Qt.ElideRight, int(area.height())))
        p.restore()

    # ------------------------------------------------------------------ lines
    def paintEvent(self, _event):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        pal = self.palette()
        text = pal.windowText().color()
        grid = QColor(text); grid.setAlphaF(0.15)
        p.fillRect(self.rect(), pal.base().color())
        p.setPen(QPen(QColor(self.theme.border), 1)); p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5))          # the panel's thin border
        fm = QFontMetrics(p.font())
        self._pts, self._bars = [], []
        series = self.fig.get("series") or []
        if self.fig.get("kind") == "bars" and self.fig.get("values"):
            self._paint_bars(p, text, grid, pal)
            return
        if not series or not series[0]["x"]:
            p.setPen(text)
            p.drawText(self.rect().adjusted(12, 12, -12, -12), Qt.AlignCenter | Qt.TextWordWrap, self.empty_text)
            return
        held = self.held if (self.comparable() and self.held.get("kind") != "bars") else None
        hseries = (held.get("series") or []) if held else []
        markers = [m for m in (self.fig.get("markers") or []) if "x" in m]
        hmarkers = [m for m in (self.fig.get("markers") or []) if "y" in m]
        top = self._title(p, fm, text)
        self.last_title_bottom = top
        self.last_marker_labels = []                       # where reference-line labels went (read by the self-test)
        entries = []
        if len(series) > 1 or hseries:
            entries = [(s_["label"] + (f" ({self.run_label})" if hseries else ""), self._series_color(k),
                        _SERIES_STYLES[k % len(_SERIES_STYLES)], False) for k, s_ in enumerate(series)]
            entries += [(s_["label"] + f" ({self.held_label})", self._series_color(k),
                         _SERIES_STYLES[k % len(_SERIES_STYLES)], True) for k, s_ in enumerate(hseries)]
        allx = [x for s_ in series + hseries for x in s_["x"]]
        ally = [y for s_ in series + hseries for y in s_["y"]]
        x0, x1 = min(allx), max(allx)
        x1 = x1 if x1 > x0 else x0 + 1
        ymin, ymax = min(ally), max(ally)
        if self.fig.get("y_min") is not None:
            ymin = float(self.fig["y_min"])
        if self.fig.get("y_max") is not None:
            ymax = float(self.fig["y_max"])
        for m in hmarkers:
            ymax = max(ymax, float(m["y"]))
        if 0 <= ymin <= 0.35 * max(ymax, 1e-12):
            ymin = 0.0                                            # a quantity that starts at zero is drawn from zero
        else:
            pad = 0.06 * (ymax - ymin or 1.0)
            ymin, ymax = ymin - pad, ymax + pad
        if ymax <= ymin:
            ymax = ymin + 1.0
        yticks = nice_ticks(ymin, ymax, 5)
        y0, y1 = min(ymin, yticks[0]), max(ymax, yticks[-1])
        ytw = max(fm.horizontalAdvance(_fmt(t)) for t in yticks) + 14
        left = fm.height() + 8 + ytw
        right = 16
        leg_h = self._legend(p, fm, entries, top, left, self.width() - right, draw=False)
        top_area = top + leg_h + (fm.height() + 6 if markers else 4)
        bottom = fm.height() * 2 + 16
        area = QRectF(left, top_area, max(10, self.width() - left - right), max(10, self.height() - top_area - bottom))
        self._legend(p, fm, entries, top, left, self.width() - right)
        self.last_area = QRectF(area)
        xticks = nice_ticks(x0, x1, max(3, int(area.width() / max(60, fm.horizontalAdvance("00000") * 1.6))))

        def sx(x): return area.left() + (x - x0) / (x1 - x0) * area.width()
        def sy(y): return area.bottom() - (y - y0) / (y1 - y0) * area.height()

        for gy in yticks:
            if not y0 <= gy <= y1:
                continue
            p.setPen(QPen(grid, 1)); p.drawLine(QPointF(area.left(), sy(gy)), QPointF(area.right(), sy(gy)))
            p.setPen(text)
            p.drawText(QRectF(0, sy(gy) - fm.height() / 2, left - 6, fm.height()), Qt.AlignRight | Qt.AlignVCenter, _fmt(gy))
        for gx in xticks:
            if not x0 <= gx <= x1:
                continue
            p.setPen(QPen(grid, 1)); p.drawLine(QPointF(sx(gx), area.top()), QPointF(sx(gx), area.bottom()))
            p.setPen(text)
            tw = fm.horizontalAdvance(_fmt(gx)) + 8
            p.drawText(QRectF(sx(gx) - tw / 2, area.bottom() + 4, tw, fm.height()), Qt.AlignCenter, _fmt(gx))
        p.setPen(QPen(text, 1.5)); p.setBrush(Qt.NoBrush); p.drawRect(area)
        x_label, y_label = self.fig.get("x_label", ""), self.fig.get("y_label", "")
        p.drawText(QRectF(area.left(), area.bottom() + fm.height() + 8, area.width(), fm.height() + 2), Qt.AlignCenter,
                   fm.elidedText(x_label, Qt.ElideRight, int(area.width())))
        p.save(); p.translate(fm.height() / 2 + 4, area.center().y()); p.rotate(-90)
        p.drawText(QRectF(-area.height() / 2, -fm.height() / 2, area.height(), fm.height()), Qt.AlignCenter,
                   fm.elidedText(y_label, Qt.ElideRight, int(area.height())))
        p.restore()

        labels = []                                        # drawn after the data, so no curve can cover them
        for m in hmarkers:
            if not y0 <= m["y"] <= y1:
                continue
            p.setPen(QPen(QColor(self.theme.marker), 2, Qt.DashLine))
            p.drawLine(QPointF(area.left(), sy(m["y"])), QPointF(area.right(), sy(m["y"])))
            lbl = fm.elidedText(m["label"], Qt.ElideRight, int(area.width() - 8))
            w = fm.horizontalAdvance(lbl) + 8
            ly = sy(m["y"]) - fm.height() - 2                 # above the line, or below it when the line is at the top
            if ly < area.top() + 2:
                ly = sy(m["y"]) + 2
            self.last_marker_labels.append(QRectF(area.right() - w - 4, ly, w, fm.height()))
            labels.append((self.last_marker_labels[-1], Qt.AlignRight | Qt.AlignVCenter, lbl))
        for m in markers:
            if not x0 <= m["x"] <= x1:
                continue
            p.setPen(QPen(QColor(self.theme.marker), 2, Qt.DashLine))
            p.drawLine(QPointF(sx(m["x"]), area.top()), QPointF(sx(m["x"]), area.bottom()))
            lbl = fm.elidedText(m["label"], Qt.ElideRight, int(area.width()))
            w = fm.horizontalAdvance(lbl) + 8
            lx = min(max(area.left(), sx(m["x"]) - w / 2), area.right() - w)
            labels.append((QRectF(lx, area.top() - fm.height() - 4, w, fm.height() + 2), Qt.AlignHCenter | Qt.AlignVCenter,
                           lbl))

        unit = f" {y_label}" if y_label else ""
        for group, held, who in ((hseries, True, self.held_label), (series, False, self.run_label)):
            for k, s in enumerate(group):
                color = self._series_color(k)                   # full strength: held runs differ by width and markers
                path = QPainterPath(QPointF(sx(s["x"][0]), sy(s["y"][0])))
                for x, y in zip(s["x"][1:], s["y"][1:]):
                    path.lineTo(QPointF(sx(x), sy(y)))
                p.setPen(QPen(color, 1.8 if held else 2.4, _SERIES_STYLES[k % len(_SERIES_STYLES)]))
                p.setBrush(Qt.NoBrush)
                p.drawPath(path)
                n_pts = len(s["x"])
                every = max(1, math.ceil(n_pts / 24)) if held else 1   # held: hollow markers, at most about 24
                p.setBrush(Qt.NoBrush if held else color); p.setPen(QPen(color, 1.4))
                for j, (x, y) in enumerate(zip(s["x"], s["y"])):
                    if (held and j % every == 0) or (not held and n_pts <= 60):
                        p.drawEllipse(QPointF(sx(x), sy(y)), 3.2 if held else 2.8, 3.2 if held else 2.8)
                    self._pts.append((sx(x), sy(y), f"{s['label']}: {x_label or 'x'} = {_fmt(x)}, "
                                                    f"{_fmt(y)}{unit} ({who})"))
        p.setBrush(Qt.NoBrush)
        for rect, flags, lbl in labels:                    # reference labels last, on their opaque patches
            self._backed_text(p, rect, flags, lbl, QColor(self.theme.marker_text))
