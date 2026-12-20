"""Lab 4 Simulation view (Qt side). It draws the frames of ``security_model.build_model`` on the same network pictures and
device art as Lab 2, with the same replay buttons (First, Back, Play, Next, Last, Speed, scrub). Nothing is simulated
here: stepping only moves between frames that the model already holds, and the arm selector only switches which
real result arm those frames come from. Words, icons and shapes carry every outcome as well as colour.
"""
from __future__ import annotations

import html
import math
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QKeySequence, QPainter, QPainterPath, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QListWidget, QPushButton, QSizePolicy, QSlider, QSplitter, QTabWidget, QTextBrowser,
    QToolTip, QVBoxLayout, QWidget,
)

from cps_window import security_model as sm
from cps_window.glyphs import draw_attacker, draw_observer
from cps_window.network import DeviceArt, V2_EDGES, BarSplitter, inspector_min_height, v2_asset
from cps_window.theme import DEFAULT, Theme

SPEEDS = {"0.25x": 0.25, "0.5x": 0.5, "1x": 1.0, "2x": 2.0, "4x": 4.0}
STEP_MS = 1400                                          # one recorded step at 1x
KIND_OF = {"control": "master", "rtu": "outstation", "rtu2": "outstation", "relay": "ied", "relay2": "ied",
           "gw1": "gateway", "gw2": "gateway"}
ARROW_WORD = {"attack": "dashed arrow", "real": "arrow"}


def tone_colors(th: Theme, tone: str) -> Tuple[str, str]:
    """(fill, text) for a tone. Every pair is an existing theme pair, so the contrast is the one the appearance self-test
    already checks (text 4.5:1 on its fill)."""
    if tone == "ok":
        return th.pulse_colors("key")
    if tone == "bad":
        return th.drop, "#000000" if th.dark else "#FFFFFF"
    if tone == "warn":
        return th.pulse_colors("sampled")
    if tone == "info":
        return th.pulse_colors("monitor")
    return th.alt_base, th.text


def layout_nodes(preset: str) -> Dict[str, Tuple[int, int, int, int]]:
    """{device: (column, row, rows in its column, columns)}: columns are hop distance from the Control centre and rows are
    ordered by the average row of their neighbours in the column before, so cables cross as little as a tidy tree allows."""
    adj: Dict[str, List[str]] = {}
    for a, b in V2_EDGES[preset]:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    depth, order = {"control": 0}, ["control"]
    for n in order:
        for m in sorted(adj[n]):
            if m not in depth:
                depth[m] = depth[n] + 1
                order.append(m)
    cols: Dict[int, List[str]] = {}
    for n in order:
        cols.setdefault(depth[n], []).append(n)
    row: Dict[str, float] = {"control": 0.5}
    for d in sorted(cols):
        if d:
            def key(n: str, d: int = d) -> Tuple[float, int]:
                ups = [row[m] for m in adj[n] if m in row and depth[m] < d]
                return (sum(ups) / len(ups) if ups else 0.5), list(sm.DEVICE_NAMES).index(n)
            cols[d].sort(key=key)
        for i, n in enumerate(cols[d]):
            row[n] = (i + 0.5) / len(cols[d])
    ncol = max(cols) + 1
    return {n: (depth[n], cols[depth[n]].index(n), len(cols[depth[n]]), ncol) for n in order}


class SecurityCanvas(QWidget):
    def __init__(self, art: Optional[DeviceArt] = None):
        super().__init__()
        self.art = art or DeviceArt()
        self.art.preload()
        self.theme: Theme = DEFAULT
        self.model: Optional[Dict[str, Any]] = None
        self.frame: Optional[Dict[str, Any]] = None
        self.arm = 0
        self.rects: Dict[str, QRectF] = {}               # device -> its picture, last painted (read by the self-test)
        self.pills: List[Tuple[QRectF, str]] = []        # every badge and gate painted last time: (box, words)
        self.marker: Optional[QRectF] = None
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Lab 4 network picture")
        self._fit_height()

    def _fit_height(self) -> None:
        """Tall enough for the busiest column of the network on show (device picture, name and one badge each), the gates
        and the caption; never less than 17 text lines."""
        lh = QFontMetrics(self.font()).height()
        need = 14 * lh
        if self.model:
            rows = max(r[2] for r in layout_nodes(self.model["preset"]).values())
            need = max(need, rows * (26 + lh * 2.3 + 6) + (lh * 2.5 + 18 if self.model["exp"] == "4.2" else 8) + lh * 2.2 + 4)
        self.setMinimumSize(320, int(max(300, need)))

    def relayout(self) -> None:
        self._fit_height()
        self.update()

    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.update()

    def show_frame(self, model: Optional[Dict[str, Any]], frame: Optional[Dict[str, Any]]) -> None:
        if model is not self.model:
            self.model = model
            self._fit_height()
        self.model, self.frame = model, frame
        if frame is not None:
            self.setAccessibleDescription(frame["title"] + ". " + " ".join(frame["lines"]))
        self.update()

    # -- geometry
    def _site_pos(self, nodes: Dict[str, Tuple[float, float]], site: str) -> QPointF:
        if ":" in site:
            a, b = site.split(":")
            return QPointF((nodes[a][0] + nodes[b][0]) / 2, (nodes[a][1] + nodes[b][1]) / 2)
        return QPointF(*nodes[site])

    def _pill(self, p: QPainter, fm: QFontMetrics, x: float, y: float, text: str, tone: str, anchor: str = "c",
              bold: bool = False) -> QRectF:
        th = self.theme
        fb = QFont(self.font()); fb.setBold(bold)
        w, h = QFontMetrics(fb).horizontalAdvance(text) + 14, fm.height() + 4
        r = QRectF(x - w / 2 if anchor == "c" else x, y, w, h)
        if tone == "plain":
            p.setPen(QPen(QColor(th.border), 1)); p.setBrush(QColor(th.base)); fg = th.text
        else:
            fill, fg = tone_colors(th, tone)
            p.setPen(QPen(QColor(th.text), 1)); p.setBrush(QColor(fill))
        p.drawRoundedRect(r, h / 2.5, h / 2.5)
        p.setPen(QColor(fg))
        f = QFont(p.font()); f.setBold(bold); p.setFont(f)
        p.drawText(r, Qt.AlignCenter, text)
        f.setBold(False); p.setFont(f)
        self.pills.append((r, text))
        return r

    def _icon(self, p: QPainter, c: QPointF, r: float, word: str, color: str) -> None:
        pen = QPen(QColor(color), max(2.0, r / 4)); pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen); p.setBrush(Qt.NoBrush)
        if word.startswith("ACCEPTED") or word.startswith("SHED ACCEPTED"):          # a tick
            p.drawPolyline(QPolygonF([QPointF(c.x() - r, c.y()), QPointF(c.x() - r / 3, c.y() + r * 0.7),
                                      QPointF(c.x() + r, c.y() - r * 0.7)]))
        elif word.startswith("BLOCKED"):                                               # a cross
            p.drawLine(QPointF(c.x() - r * 0.8, c.y() - r * 0.8), QPointF(c.x() + r * 0.8, c.y() + r * 0.8))
            p.drawLine(QPointF(c.x() - r * 0.8, c.y() + r * 0.8), QPointF(c.x() + r * 0.8, c.y() - r * 0.8))
        else:                                                                          # a dash: nothing happened here
            p.drawLine(QPointF(c.x() - r, c.y()), QPointF(c.x() + r, c.y()))

    def _arrow(self, p: QPainter, fm: QFontMetrics, a: QPointF, b: QPointF, kind: str, label: str, side: float, min_y: float = 0.0) -> None:
        th = self.theme
        mid = QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)
        dx, dy = b.x() - a.x(), b.y() - a.y()
        dist = math.hypot(dx, dy) or 1.0
        k = 0.28
        while True:                                       # a lower arc when the full one would run into the gates above
            ctrl = QPointF(mid.x() - dy / dist * dist * k * side, mid.y() + dx / dist * dist * k * side)
            path = QPainterPath(a); path.quadTo(ctrl, b)
            if k <= 0.04 or path.pointAtPercent(0.5).y() - fm.height() * 1.3 >= min_y:
                break
            k -= 0.02
        attack = kind == "attack"
        pen = QPen(QColor(th.drop if attack else th.text), 3.0, Qt.DashLine if attack else Qt.SolidLine)
        p.setPen(pen); p.setBrush(Qt.NoBrush); p.drawPath(path)
        end = path.pointAtPercent(1.0); before = path.pointAtPercent(0.93)
        ang = math.atan2(end.y() - before.y(), end.x() - before.x())
        head = QPolygonF([end, QPointF(end.x() - 12 * math.cos(ang - 0.45), end.y() - 12 * math.sin(ang - 0.45)),
                          QPointF(end.x() - 12 * math.cos(ang + 0.45), end.y() - 12 * math.sin(ang + 0.45))])
        p.setBrush(QColor(th.drop if attack else th.text)); p.setPen(Qt.NoPen); p.drawPolygon(head)
        m = path.pointAtPercent(0.5)
        self._pill(p, fm, m.x(), m.y() - fm.height() / 2, label, "plain")

    def paintEvent(self, _ev) -> None:  # noqa: N802
        th = self.theme
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(th.base))
        p.setPen(QPen(QColor(th.border), 1)); p.setBrush(Qt.NoBrush)
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        self.rects, self.pills, self.marker = {}, [], None
        m = self.model
        fm = QFontMetrics(self.font())
        p.setFont(self.font())
        lh = fm.height()
        if m is None:
            p.setPen(QColor(th.muted)); p.drawText(self.rect(), Qt.AlignCenter, "No simulation yet.")
            return
        fr = self.frame or {"title": "", "lines": [], "arrows": [], "badges": {}, "gates": [], "focus": [], "attack": False}
        W, H = self.width(), self.height()
        gates_h = 0.0
        if fr["gates"]:                                   # the gates, side by side, across the top
            n = len(fr["gates"]); gw = (W - 16 - 8 * (n - 1)) / n; gates_h = lh * 2.5 + 10
            for i, (name, word, tone) in enumerate(fr["gates"]):
                r = QRectF(8 + i * (gw + 8), 8, gw, lh * 2.5 + 2)
                fill, fg = tone_colors(th, tone)
                p.setPen(QPen(QColor(th.text), 2 if tone != "none" else 1, Qt.SolidLine if tone != "none" else Qt.DashLine))
                p.setBrush(QColor(fill)); p.drawRoundedRect(r, 6, 6)
                p.setPen(QColor(fg))
                f = QFont(p.font()); f.setBold(True)
                p.drawText(QRectF(r.left() + 8, r.top() + 2, r.width() - 16, lh), Qt.AlignVCenter, f"Gate {i + 1}: {name}")
                p.setFont(f)
                ic = QPointF(r.left() + 8 + lh * 0.4, r.top() + lh * 1.8)
                self._icon(p, ic, lh * 0.35, word, fg)
                p.setPen(QColor(fg))
                said = word + {"ok": ", right call", "bad": ", wrong call"}.get(tone, "")
                p.drawText(QRectF(r.left() + 8 + lh, r.top() + lh + 2, r.width() - lh - 12, lh), Qt.AlignVCenter, said)
                p.setFont(self.font())
                self.pills.append((r, f"Gate {i + 1}: {name}: {said}"))
        cap_h = lh * 2.2
        top, bottom = gates_h + 8, H - cap_h - 4
        lay = layout_nodes(m["preset"])
        ph_max = min(3.4 * lh, 90.0)
        left, right = 16, W - 16
        nodes: Dict[str, Tuple[float, float]] = {}
        sizes: Dict[str, Tuple[float, float]] = {}
        stat: Dict[str, List[str]] = {}
        for mg, site in m["sites"].items():
            stat.setdefault(site, []).append(sm.mg_name(mg))
        for nid, (col, row, nrow, ncol) in lay.items():
            cell_h = (bottom - top) / nrow
            nbadge = len(fr["badges"].get(nid, []))
            ph = max(24.0, min(ph_max, cell_h - lh * (1.4 + 1.25 * nbadge) - 8))
            x = left + (col + 0.5) * (right - left) / ncol
            y = top + (row + 0.5) * cell_h - (lh * (1.4 + 1.25 * nbadge)) / 2 + 2
            nodes[nid] = (x, y)
            sizes[nid] = (ph, cell_h)
        # cables first, so the pictures sit on top of them
        marker_site = m["placement"]["id"]
        for a, b in V2_EDGES[m["preset"]]:
            hot = ":".join((a, b)) == marker_site
            p.setPen(QPen(QColor(th.drop if hot else th.cable), 4 if hot else 2.4, Qt.SolidLine))
            p.drawLine(QPointF(*nodes[a]), QPointF(*nodes[b]))
        focus = set(fr["focus"])
        for nid, (x, y) in nodes.items():
            ph, _ = sizes[nid]
            asset = v2_asset({"id": nid, "kind": KIND_OF.get(nid, "switch")})
            asp = self.art.aspect(asset) or 1.2
            pw = ph * asp
            pic = QRectF(x - pw / 2, y - ph / 2, pw, ph)
            self.rects[nid] = pic
            if nid in focus:
                p.setPen(QPen(QColor(th.focus), 4)); p.setBrush(QColor(th.highlight))
                p.drawRoundedRect(pic.adjusted(-6, -6, 6, 6), 8, 8)
            px = self.art.scaled(asset, int(pw), int(ph), self.devicePixelRatioF())
            if px is not None:
                p.drawPixmap(pic.toRect(), px)
            else:
                p.setPen(QPen(QColor(th.text), 1.5)); p.setBrush(QColor(th.alt_base)); p.drawRoundedRect(pic, 4, 4)
            name = sm.DEVICE_NAMES[nid] + (f": {', '.join(stat[nid])}" if stat.get(nid) else "")
            col_w = (right - left) / lay[nid][3]
            f = QFont(self.font()); f.setBold(True); p.setFont(f)
            shown = QFontMetrics(f).elidedText(name, Qt.ElideRight, int(col_w - 6))
            p.setPen(QColor(th.text))
            ty = pic.bottom() + 4
            p.drawText(QRectF(x - col_w / 2, ty, col_w, lh), Qt.AlignHCenter | Qt.AlignVCenter, shown)
            p.setFont(self.font())
            by = ty + lh * 1.2
            for text, tone in fr["badges"].get(nid, []):
                r = self._pill(p, fm, x, by, text, tone, bold=True)
                by = r.bottom() + 2
        # arrows between sites (logical links, drawn as arcs, not along the cables)
        for i, (a, b, kind, label) in enumerate(fr["arrows"]):
            if a in nodes and b in nodes and a != b:
                self._arrow(p, fm, QPointF(nodes[a][0], nodes[a][1] - sizes[a][0] / 2 - 4),
                            QPointF(nodes[b][0], nodes[b][1] - sizes[b][0] / 2 - 4), kind, label, -1.0, gates_h + 2)
        # the marker: a chosen switch or cable of this network, drawn but not wired into the model
        pos = self._site_pos(nodes, marker_site)
        label = {"4.6": "Observer marker", "4.7": "Attacker marker"}.get(m["exp"], "Attacker")
        active = fr["attack"]
        if ":" not in marker_site:
            pos = QPointF(pos.x() - self.rects[marker_site].width() / 2 - 8, pos.y() - self.rects[marker_site].height() / 2 - lh * 0.5)
        tone = "bad" if active else "plain"
        text = f"{label}: {'active' if active else 'placed here'}"
        self.marker = self._pill(p, fm, pos.x(), pos.y() - lh * 0.6, text, tone, bold=True)
        g = max(22.0, min(28.0, self.marker.height() + 4))       # the drawn glyph sits left of the pill; the pill is the hit area
        box = QRectF(self.marker.left() - g - 3, self.marker.center().y() - g / 2, g, g)
        (draw_observer if m["exp"] == "4.6" else draw_attacker)(p, box, th, bool(active))
        # the caption every picture carries
        p.setPen(QColor(th.text))
        f = QFont(self.font()); f.setItalic(True); p.setFont(f)
        p.drawText(QRectF(8, H - cap_h, W - 16, cap_h), Qt.AlignLeft | Qt.AlignVCenter | Qt.TextWordWrap,
                   f"{m['note']}. The {label.split()[0].lower()} marker shows a chosen switch or cable of this drawing; it does not "
                   f"change the result.")

    def mouseMoveEvent(self, ev) -> None:  # noqa: N802
        pos = ev.position()
        for nid, r in self.rects.items():
            if r.adjusted(-6, -6, 6, 6).contains(pos):
                at = [sm.mg_name(mg) for mg, s in (self.model or {}).get("sites", {}).items() if s == nid]
                QToolTip.showText(ev.globalPosition().toPoint(), sm.DEVICE_NAMES[nid] +
                                  (": " + ", ".join(at) if at else ""), self)
                return
        QToolTip.hideText()


class _OneLine(QLabel):
    """A single line that is cut with an ellipsis rather than widening the page; the whole text is the tooltip."""

    def __init__(self, text: str = ""):
        super().__init__(text)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(40, super().sizeHint().height())

    def setText(self, text: str) -> None:  # noqa: N802
        super().setText(text)
        self.setToolTip(text)
        self.setAccessibleDescription(text)

    def paintEvent(self, _ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        p.drawText(self.rect(), Qt.AlignLeft | Qt.AlignVCenter,
                   QFontMetrics(self.font()).elidedText(self.text(), Qt.ElideRight, self.width()))


class _Btn(QPushButton):
    """A button as wide as its word (the style's 80 px minimum would not fit five of them and the scrub bar in a narrow tab)."""

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.fontMetrics().horizontalAdvance(self.text()) + 30, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()


class _TightTabs(QTabWidget):
    """The words of the step may be squeezed to a few lines on a short screen; they scroll."""

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(120, self.tabBar().sizeHint().height() + 2 * self.fontMetrics().height())


class SecurityPanel(QWidget):
    """The Lab 4 Simulation page: a header sentence, an arm selector, the network picture, the replay buttons and, below,
    the words of the step (Details) and every step as a list (Steps)."""

    def __init__(self):
        super().__init__()
        self.model: Optional[Dict[str, Any]] = None
        self.arm = 0
        self.index = -1
        self.theme: Theme = DEFAULT
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.header = _OneLine("No Lab 4 simulation yet.")
        self.header.setAccessibleName("Current step, in words")
        arow = QHBoxLayout()
        self.arm_label = QLabel("Arm of the experiment")
        self.arm_pick = QComboBox()
        self.arm_pick.setAccessibleName("Arm of the experiment to replay")
        self.arm_pick.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.arm_pick.setMinimumContentsLength(14)
        self.arm_pick.currentIndexChanged.connect(self._arm_changed)
        arow.addWidget(self.header, 1)
        arow.addWidget(self.arm_label)
        arow.addWidget(self.arm_pick)
        lay.addLayout(arow)
        split = BarSplitter(Qt.Vertical, "simSplit")
        top = QWidget(); tl = QVBoxLayout(top); tl.setContentsMargins(0, 0, 0, 0)
        self.canvas = self._make_canvas()
        tl.addWidget(self.canvas, 1)
        row = QHBoxLayout()
        self.first_btn, self.back_btn = _Btn("First"), _Btn("Back")
        self.play_btn, self.next_btn, self.last_btn = _Btn("Play"), _Btn("Next"), _Btn("Last")
        for b, fn in ((self.first_btn, lambda: self.go(-1)), (self.back_btn, lambda: self.step(-1)),
                      (self.play_btn, self.toggle_play), (self.next_btn, lambda: self.step(1)),
                      (self.last_btn, lambda: self.go(self._count() - 1))):
            b.clicked.connect(fn)
            row.addWidget(b)
        self.scrub = QSlider(Qt.Horizontal)
        self.scrub.setAccessibleName("Scrub through the steps")
        self.scrub.setMinimumWidth(40)
        self.scrub.valueChanged.connect(lambda v: self.go(v - 1))
        row.addWidget(self.scrub, 1)
        self.speed = QComboBox(); self.speed.addItems(list(SPEEDS)); self.speed.setCurrentText("1x")
        self.speed.setAccessibleName("Playback speed")
        self.speed.setToolTip("Playback speed")
        row.addWidget(self.speed)
        tl.addLayout(row)
        split.addWidget(top)
        self.tabs = _TightTabs()
        self.details = QTextBrowser()
        self.details.setOpenLinks(False)
        self.details.setAccessibleName("Details of the current step")
        self.steps = QListWidget()
        self.steps.setAccessibleName("All steps of this arm")
        self.steps.currentRowChanged.connect(lambda r: self.go(r) if r >= 0 and not self._syncing else None)
        self._syncing = False
        self.tabs.addTab(self.details, "Details")
        self.tabs.addTab(self.steps, "Steps")
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 3); split.setStretchFactor(1, 2)
        split.setSizes([420, 420])                       # the words of the step get about half (see _default_split)
        split.setChildrenCollapsible(False)                # neither the picture nor the details can be dragged shut
        self._roomy = False                                # True in the pop-out window: a firmer minimum for the details
        self.split, self._split_user = split, False       # until the user drags the handle, the details keep their share
        split.splitterMoved.connect(lambda *_: setattr(self, "_split_user", True))
        lay.addWidget(split, 1)
        for key, fn in ((Qt.Key_Right, lambda: self.step(1)), (Qt.Key_Left, lambda: self.step(-1)),
                        (Qt.Key_Space, self.toggle_play)):
            sc = QShortcut(QKeySequence(key), self, activated=fn)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
        self._set_enabled(False)

    DETAILS_SHARE = 0.50                                 # the Details / Steps area gets this share of the split by default

    def set_roomy(self, roomy: bool) -> None:
        """The pop-out window has the height to keep the Details area at three lines or more; the docked tab does not
        (its page would scroll), so there only the tabs' own small minimum applies."""
        self._roomy = roomy
        self.tabs.setMinimumHeight(inspector_min_height(self.tabs) if roomy else 0)
        self._split_user = False
        QTimer.singleShot(0, self._default_split)

    def _default_split(self) -> None:
        """Give the Details / Steps area DETAILS_SHARE of the splitter's height, never less than its minimum and never
        squeezing the picture below its own; stops once the user has moved the handle."""
        self.tabs.setMinimumHeight(inspector_min_height(self.tabs) if self._roomy else 0)   # docked, the page's own minimum rules
        if self._split_user or self.height() < 100:
            return
        total = self.split.height()
        low = int(self.DETAILS_SHARE * total)
        low = max(max(self.tabs.minimumHeight(), self.tabs.minimumSizeHint().height()), min(low, total - self.split.widget(0).minimumSizeHint().height()))
        if self.split.sizes()[1] != low:
            self.split.setSizes([max(0, total - low), low])

    def resizeEvent(self, ev) -> None:  # noqa: N802
        super().resizeEvent(ev)
        QTimer.singleShot(0, self._default_split)          # after the layout has given the splitter its new height

    def showEvent(self, ev) -> None:  # noqa: N802
        super().showEvent(ev)
        QTimer.singleShot(0, self._default_split)

    def _make_canvas(self) -> "SecurityCanvas":
        """The picture widget; Lab 5's CoordPanel swaps in its own."""
        return SecurityCanvas()

    # -- model
    def set_model(self, model: Dict[str, Any]) -> None:
        """Show a new run: paused at its start, on its first arm."""
        self.pause()
        self.model, self.arm, self.index = model, 0, -1
        self.arm_pick.blockSignals(True)
        self.arm_pick.clear()
        for a in model["arms"]:
            self.arm_pick.addItem(a["label"])
        self.arm_pick.blockSignals(False)
        multi = len(model["arms"]) > 1
        self.arm_pick.setVisible(multi); self.arm_label.setVisible(multi)
        self.arm_label.setText("Scope of the observer" if model["exp"] == "4.7" else
                               "Flood traffic" if model["exp"] == "4.3" else "Arm of the experiment")
        self._set_enabled(True)
        self._load_arm()

    def clear(self) -> None:
        self.pause()
        self.model, self.index = None, -1
        self.canvas.show_frame(None, None)
        self.header.setText("No Lab 4 simulation yet.")
        self.details.clear(); self.steps.clear()
        self.arm_pick.clear()
        self._set_enabled(False)

    def _set_enabled(self, on: bool) -> None:
        for w in (self.first_btn, self.back_btn, self.play_btn, self.next_btn, self.last_btn, self.scrub, self.speed,
                  self.arm_pick, self.steps):
            w.setEnabled(on)

    def _arm(self) -> Dict[str, Any]:
        return self.model["arms"][self.arm]

    def _count(self) -> int:
        return len(self._arm()["frames"]) if self.model else 0

    def _start_frame(self) -> Dict[str, Any]:
        arm, m = self._arm(), self.model
        lines = [f"{self._count()} steps recorded for this arm. Press Next or Play to replay them."]
        if arm["sample_note"]:
            lines.append(arm["sample_note"])
        if m["exp"] == "4.6":
            lines.insert(0, "Teaching view of the quantum anonymous notification protocol, stage by stage.")
        fr = {"title": f"Start: {arm['label']}", "lines": lines, "arrows": [], "badges": {}, "gates": [], "focus": [],
              "attack": False, "detail": []}
        if m["exp"] == "4.6":
            first = arm["frames"][0]
            fr["badges"] = first["badges"]
        return fr

    def _arm_changed(self, i: int) -> None:
        if self.model is None or i < 0 or i == self.arm:
            return
        self.pause()
        self.arm, self.index = i, -1
        self._load_arm()

    def _load_arm(self) -> None:
        self._syncing = True
        self.steps.clear()
        for i, fr in enumerate(self._arm()["frames"]):
            self.steps.addItem(f"{i + 1}. {fr['title']}")
        self._syncing = False
        self.scrub.blockSignals(True)
        self.scrub.setRange(0, self._count())
        self.scrub.setValue(0)
        self.scrub.blockSignals(False)
        self.go(-1)

    # -- navigation (pure reads)
    def current_frame(self) -> Dict[str, Any]:
        return self._start_frame() if self.index < 0 else self._arm()["frames"][self.index]

    def go(self, i: int) -> None:
        if not self.model:
            return
        i = max(-1, min(self._count() - 1, int(i)))
        self.index = i
        fr = self.current_frame()
        self.canvas.show_frame(self.model, fr)
        if self.scrub.value() != i + 1:
            self.scrub.blockSignals(True); self.scrub.setValue(i + 1); self.scrub.blockSignals(False)
        pos = f"Step {i + 1} of {self._count()}: " if i >= 0 else ""
        self.header.setText(pos + fr["title"] + (". Press Next or Play." if i < 0 else ""))
        self._syncing = True
        self.steps.setCurrentRow(i) if i >= 0 else self.steps.clearSelection()
        self._syncing = False
        self.details.setHtml(self._details_html(fr))

    def _details_html(self, fr: Dict[str, Any]) -> str:
        arm, m = self._arm(), self.model
        e = html.escape
        out = [f"<style>{self.theme.html_css(self.font().pointSize())}</style>", f"<h3>{e(fr['title'])}</h3>"]
        out += [f"<p>{e(t)}</p>" for t in fr["lines"]]
        if fr["detail"]:
            out.append("<ul>" + "".join(f"<li>{e(t)}</li>" for t in fr["detail"]) + "</ul>")
        if arm["numbers"]:
            out.append(f"<p><b>Numbers for this arm ({e(arm['label'])}):</b></p><ul>" +
                       "".join(f"<li>{e(t)}</li>" for t in arm["numbers"]) + "</ul>")
        if arm["sample_note"]:
            out.append(f"<p>{e(arm['sample_note'])}</p>")
        out.append(f"<p class='muted'>{e(m['note'])}. Sites: " + e("; ".join(
            f"{sm.mg_name(mg)} at the {sm.DEVICE_NAMES[s]}" for mg, s in sorted(m['sites'].items()))) +
            f". The marker sits on: {e(sm.site_label(m['placement']['id']))}.</p>")
        if m["exp"] in ("4.1", "4.2", "4.3"):
            out.append("<p class='muted'>The pictures show recorded checks and counts only. They do not show queues, delays, "
                       "votes or breaker positions, because this model does not record them.</p>")
        return "".join(out)

    def step(self, d: int) -> None:
        self.pause()
        self.go(self.index + d)

    def toggle_play(self) -> None:
        if self.timer.isActive():
            self.pause()
            return
        if not self.model or not self._count():
            return
        if self.index >= self._count() - 1:
            self.go(-1)
        self.timer.start(int(STEP_MS / SPEEDS[self.speed.currentText()]))
        self.play_btn.setText("Pause")

    def pause(self) -> None:
        self.timer.stop()
        self.play_btn.setText("Play")

    def _tick(self) -> None:
        if self.index >= self._count() - 1:
            self.pause()
            return
        self.go(self.index + 1)
        self.timer.setInterval(int(STEP_MS / SPEEDS[self.speed.currentText()]))
        if self.index >= self._count() - 1:
            self.pause()

    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.canvas.set_theme(theme)
        self.play_btn.setStyleSheet(theme.primary_css(py=3))
        if self.model:
            self.details.setHtml(self._details_html(self.current_frame()))

    def retype(self) -> None:
        self.canvas.relayout()
        if self.model:
            self.details.setHtml(self._details_html(self.current_frame()))


__all__ = ["SecurityPanel", "SecurityCanvas", "tone_colors", "layout_nodes"]
