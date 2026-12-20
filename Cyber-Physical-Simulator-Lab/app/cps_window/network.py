"""Lab 2 network view: replays the engine's ``network`` result block (schema 1). No simulation happens here.

``validate_block`` checks the block before anything is drawn (schema, references, ordering, sizes); a block that fails
disables only this view and the static figure and table still show. ``Replay`` is a pure reducer over the event log
(written independently of the engine's own) with snapshots every ``SNAP`` events, so scrubbing backwards never reruns
anything. ``NetworkPanel`` is the Qt view: a painted network, step/play/scrub controls, an event table that carries
the same facts in text, and a frame inspector that decodes nothing itself: it shows the engine's field records and
highlights their bytes in the stored hex.
"""
from __future__ import annotations

import bisect
import copy
import html
import itertools
import math
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QAbstractTableModel, QEvent, QModelIndex, QPoint, QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor, QFont, QFontDatabase, QFontMetrics, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QShortcut, QTextCharFormat,
    QTextCursor,
)
from cps_window.theme import DEFAULT, Theme
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QComboBox, QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit, QPushButton,
    QSizePolicy, QScrollArea, QSlider, QSplitter, QSplitterHandle, QStyle, QStyleOptionSlider, QTableView, QTabWidget, QTextEdit, QToolTip,
    QVBoxLayout, QWidget,
)

WINDOW_FEATURES = ("network_canvas_v1", "network_topology_v2", "network_topology_v3")
SCHEMA = 1
KINDS = ("emit", "enqueue", "tx_start", "tx_end", "arrive", "deliver", "drop")
# The link rates the engine can produce on a topology: the 2.2 bottleneck is 10 to 1000 kbit/s (validate_burst) and the 2.1
# cables 100 to 100000 kbit/s (validate_paths), so a schema-2/3 cable may run anywhere from 10 kbit/s to 100 Mbit/s.
MIN_LINK_BPS, MAX_LINK_BPS = 10_000, 100_000_000
CAPS = {"frames": 512, "bytes": 512, "events": 8192, "fields": 64, "hex_chars": 2 * 1514}
SNAP = 256
_HEX = re.compile(r"^(?:[0-9a-f]{2})+$")
PROTO_LETTER = {"modbus": "M", "dnp3": "D", "iec104": "I", "goose": "G"}       # colors come from the window's theme
PROTO_NAME = {"modbus": "Modbus", "dnp3": "DNP3", "iec104": "IEC-104", "goose": "GOOSE"}
HEX_PER_LINE = 8                                         # bytes per hex line: narrow enough to sit beside the fields
QUEUE_GAUGE = 8                                          # height of a queue's fill gauge, under its count
NODE_POS = {"control": (0.13, 0.50), "switch": (0.50, 0.50), "rtu": (0.86, 0.22), "relay": (0.86, 0.78)}
LINK_PAIRS = [("control", "switch"), ("switch", "control"), ("switch", "rtu"), ("rtu", "switch"), ("switch", "relay"),
              ("relay", "switch")]                       # the canvas draws exactly these six directions
ASSET_FILES = {"control": "control-centre.png", "switch": "switch.png", "rtu": "rtu.png", "relay": "protection-relay.png"}
# Visible-content bounds (left, top, right, bottom), in pixels of each 1254 x 1254 file, from the design pack's
# ASSET_MANIFEST.json; a file not listed here is drawn whole.
ASSET_BOUNDS = {"control-centre.png": (0, 23, 1236, 1254), "switch.png": (15, 196, 1240, 1198),
                "rtu.png": (0, 0, 1242, 1254), "protection-relay.png": (0, 23, 1234, 1254)}
# Schema-2 devices: the picture follows the kind recorded in the topology, else the id (every switch-like device, and
# the substation gateways, use the switch picture).
V2_ASSET_BY_KIND = {"master": "control-centre.png", "outstation": "rtu.png", "ied": "protection-relay.png",
                    "switch": "switch.png", "gateway": "switch.png"}
V2_ASSET_BY_ID = {"control": "control-centre.png", "rtu": "rtu.png", "rtu2": "rtu.png", "relay": "protection-relay.png",
                  "relay2": "protection-relay.png"}
DEFAULT_ASPECT = 1.2                                 # width / height of a device with no picture and no known shape
PIC_TARGET, PIC_MIN = 3.4, 48                         # a picture is 3.4 text lines tall (about 72 px at 14 pt), never under 48 px
GAP = 16                                             # clear space around a cable label (brand rule 5: breathing room)
FALLBACK_RADIUS, FALLBACK_BORDER = 4, 1.2             # the drawn stand-in for a missing picture: the same for every kind
ROLE_TEXT = {"master": "Master station: it sends the requests and receives the replies.",
             "switch": "Layer 2 switch: it forwards frames by their MAC addresses and has no IP address of its own.",
             "outstation": "Outstation (remote terminal unit): it answers the master's requests.",
             "ied": "Protection relay (an intelligent electronic device): it answers requests and publishes its status.",
             "gateway": "Substation gateway: in this model a Layer 2 switch. It forwards frames by their MAC addresses and "
                        "has no IP address of its own."}

PRESET_LABELS = {"star": "Star", "ring": "Ring", "partial_mesh": "Partial mesh", "hierarchy": "Hierarchical",
                 "meshed_backbone": "Meshed backbone"}   # what students read; ids stay in the data
V2_EDGES = {
    "star": (("control", "switch"), ("switch", "rtu"), ("switch", "relay")),
    "ring": (("control", "s1"), ("rtu", "s3"), ("relay", "s4"),
             ("s1", "s2"), ("s2", "s3"), ("s3", "s4"), ("s4", "s1")),
    "partial_mesh": (("control", "s1"), ("rtu", "s4"), ("relay", "s3"),
                     ("s1", "s2"), ("s1", "s3"), ("s2", "s3"), ("s2", "s4"), ("s3", "s4")),
    "hierarchy": (("control", "core"), ("core", "gw1"), ("core", "gw2"),
                  ("gw1", "rtu"), ("gw1", "rtu2"), ("gw2", "relay"), ("gw2", "relay2")),
    "meshed_backbone": (("control", "s1"), ("control", "s2"),
                        ("s1", "s3"), ("s2", "s3"), ("s2", "s4"),
                        ("s3", "s5"), ("s4", "s5"), ("s4", "s6"), ("s5", "s6"),
                        ("s5", "rtu"), ("s5", "rtu2"), ("s6", "relay"), ("s6", "relay2")),
}
V2_HOSTS = {"control": ("02:00:00:00:00:01", "192.0.2.1"),
            "rtu": ("02:00:00:00:00:0a", "192.0.2.10"),
            "relay": ("02:00:00:00:00:14", "192.0.2.20"),
            "rtu2": ("02:00:00:00:00:0b", "192.0.2.11"),
            "relay2": ("02:00:00:00:00:15", "192.0.2.21")}
HONESTY_LINE = "This is a simulated topology: the addresses are teaching values, not real devices."
KIND_TEXT = {"emit": "created at", "enqueue": "joined the queue on", "tx_start": "started transmitting on",
             "tx_end": "finished transmitting on", "arrive": "arrived at", "deliver": "was delivered to",
             "drop": "was DROPPED (queue full) on"}


class NetworkBlockError(ValueError):
    pass


def asset_dir() -> str:
    """Where the device pictures live: inside the package, whatever the working directory."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "devices")


class DeviceArt:
    """The device pictures: each file is decoded once (when the canvas is built, on the GUI thread, never while
    painting), a missing or unreadable file is remembered as absent, and scaled copies are cached per
    (file, size, device pixel ratio)."""

    def __init__(self, directory: Optional[str] = None):
        self.directory = directory or asset_dir()
        self.loads = 0                                       # files decoded so far (read by the self-test)
        self._src: Dict[str, Optional[QPixmap]] = {}
        self._scaled: Dict[Tuple[str, int, int, float], QPixmap] = {}

    def preload(self) -> None:
        for name in ASSET_FILES.values():
            self.source(name)

    def source(self, name: str) -> Optional[QPixmap]:
        if name not in self._src:
            pm = QPixmap(os.path.join(self.directory, name))
            self.loads += 1
            if pm.isNull():
                self._src[name] = None
            else:
                x0, y0, x1, y1 = ASSET_BOUNDS.get(name, (0, 0, pm.width(), pm.height()))
                bounds = QRect(x0, y0, x1 - x0, y1 - y0).intersected(pm.rect())
                self._src[name] = pm.copy(bounds) if not bounds.isEmpty() else pm      # the visible content only
        return self._src[name]

    def aspect(self, name: Optional[str]) -> Optional[float]:
        """Width over height of the picture's visible content, or None when there is no usable picture."""
        pm = self.source(name) if name else None
        return pm.width() / pm.height() if pm is not None and pm.height() else None

    def scaled(self, name: Optional[str], w: int, h: int, dpr: float = 1.0) -> Optional[QPixmap]:
        pm = self.source(name) if name else None
        if pm is None or w < 1 or h < 1:
            return None
        key = (name, w, h, round(dpr, 2))
        out = self._scaled.get(key)
        if out is None:
            if len(self._scaled) > 64:
                self._scaled.clear()
            out = pm.scaled(int(round(w * dpr)), int(round(h * dpr)), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            out.setDevicePixelRatio(dpr)
            self._scaled[key] = out
        return out


def v2_asset(node: Dict[str, Any]) -> str:
    """The picture file of a schema-2 device."""
    return V2_ASSET_BY_KIND.get(node.get("kind")) or V2_ASSET_BY_ID.get(node.get("id")) or "switch.png"


def device_tooltip(node: Dict[str, Any]) -> str:
    """The plain text of a device's tooltip, from the topology's own record of it: name, IP, MAC."""
    name = node.get("label") if isinstance(node.get("label"), str) and node.get("label") else node.get("id", "")
    ip, mac = node.get("ip"), node.get("mac")
    lines = [str(name)]
    if isinstance(ip, str) and ip.strip():
        lines.append(f"IP: {ip}")
    elif node.get("id") == "switch" or node.get("kind") in ("switch", "gateway"):     # a gateway is a Layer 2 switch here
        lines.append("Layer 2 switch \u00b7 no IP assigned")
    else:
        lines.append("No IP assigned")
    if isinstance(mac, str) and mac.strip():
        lines.append(f"MAC: {mac}")
    if "active" in node:
        lines.append("Status: active" if node["active"] else "Status: DOWN")
    return "\n".join(lines)


OUTCOME_TEXT = {"no_route": "no route", "device_down": "device down"}


def attempts_text(blk: Dict[str, Any]) -> str:
    """Plain words for the application attempts a schema-2 run could not transmit (empty when there were none)."""
    att = blk.get("attempts") or []
    if not att:
        return ""
    shown = "; ".join(f"{a['role']} from {a['src']} to {a['dst']} ({OUTCOME_TEXT.get(a['outcome'], a['outcome'])})"
                      for a in att[:4])
    more = f" and {len(att) - 4} more" if len(att) > 4 else ""
    return (f"{len(att)} application attempt(s) were not transmitted and were not counted as queue drops: "
            f"{shown}{more}.")


class _NodeTarget(QWidget):
    """A transparent, focusable stand-in for one drawn device, so the keyboard can reach it. The mouse passes through
    it to the canvas (which hit-tests frames first); Enter or Space opens the details, Escape hides the tooltip."""

    def __init__(self, canvas: "NetworkCanvas", nid: str):
        super().__init__(canvas)
        self.canvas, self.nid = canvas, nid
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.NoFocus)                      # until a topology is shown
        self.hide()

    def focusInEvent(self, ev):  # noqa: N802
        super().focusInEvent(ev)
        self.canvas._focus_in(self.nid)

    def focusOutEvent(self, ev):  # noqa: N802
        super().focusOutEvent(ev)
        self.canvas._focus_out(self.nid)

    def event(self, ev):
        if ev.type() == QEvent.ShortcutOverride and ev.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter) \
                or ev.type() == QEvent.ShortcutOverride and ev.key() == Qt.Key_Escape and self.canvas._tip_node:
            ev.accept()                                      # the keys are this device's, not the panel's or the window's
            return True
        return super().event(ev)

    def keyPressEvent(self, ev):  # noqa: N802
        if ev.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self.canvas.show_details(self.nid)
            ev.accept()
        elif ev.key() == Qt.Key_Escape and self.canvas._tip_node:
            self.canvas.hide_tip()
            ev.accept()
        else:
            super().keyPressEvent(ev)


MONO_FAMILIES = ("Menlo", "Consolas", "DejaVu Sans Mono", "Liberation Mono", "Courier New", "Courier")


def mono_font(point_size: float = 13) -> QFont:
    """A fixed-width font for aligned bytes and logs: the first installed of MONO_FAMILIES, else the system's.
    The size is fractional (13 pt at the 14 pt text size, scaled with it)."""
    fams = set(QFontDatabase.families())
    f = next((QFont(n) for n in MONO_FAMILIES if n in fams), QFontDatabase.systemFont(QFontDatabase.FixedFont))
    f.setStyleHint(QFont.Monospace)
    f.setFixedPitch(True)
    f.setPointSizeF(point_size)
    return f


def _int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_block(blk: Any) -> Dict[str, Any]:
    """Raise NetworkBlockError unless every reference and bound in the block is valid. Returns the block."""
    def fail(msg: str) -> None:
        raise NetworkBlockError(msg)
    if not isinstance(blk, dict):
        fail("network block is not an object")
    if blk.get("schema_version") != SCHEMA:
        fail(f"network schema {blk.get('schema_version')!r} is not supported (this window reads {SCHEMA})")
    if blk.get("complete") is not True:
        fail("network block is not marked complete")
    topo = blk.get("topology")
    if not isinstance(topo, dict) or not isinstance(topo.get("nodes"), list) or not isinstance(topo.get("links"), list):
        fail("topology is missing")
    node_ids = []
    for n in topo["nodes"]:
        if not isinstance(n, dict) or not isinstance(n.get("id"), str) or n["id"] not in NODE_POS:
            fail("unknown or malformed node")
        if any(k in n and not (isinstance(n[k], str) and len(n[k]) <= 64) and not (k in ("ip", "mac") and n[k] is None)
               for k in ("label", "ip", "mac", "kind")):
            fail("a device has a malformed label or address")
        node_ids.append(n["id"])
    if sorted(node_ids) != sorted(NODE_POS):
        fail("the topology does not have the four expected devices")
    links = topo["links"]
    if [(lk.get("src"), lk.get("dst")) if isinstance(lk, dict) else None for lk in links] != LINK_PAIRS:
        fail("the links are not the course network's six fixed link directions")
    if not _int(blk.get("duration_ns")) or blk["duration_ns"] < 0:
        fail("duration is missing")
    for i, lk in enumerate(links):
        if (not isinstance(lk, dict) or lk.get("id") != i or not isinstance(lk.get("src"), str) or lk["src"] not in NODE_POS
                or not isinstance(lk.get("dst"), str) or lk["dst"] not in NODE_POS):
            fail(f"link {i} is malformed")
        if not (_int(lk.get("rate_bps")) and lk["rate_bps"] > 0 and _int(lk.get("prop_ns")) and lk["prop_ns"] >= 0
                and _int(lk.get("waiting_cap")) and lk["waiting_cap"] > 0):
            fail(f"link {i} has a bad rate, delay or queue limit")
    frames, store, events = blk.get("frames"), blk.get("byte_store"), blk.get("events")
    if not isinstance(frames, list) or not isinstance(store, list) or not isinstance(events, list):
        fail("frames, byte store or events missing")
    if len(frames) > CAPS["frames"] or len(store) > CAPS["bytes"] or len(events) > CAPS["events"]:
        fail("network block exceeds this window's limits")
    for i, b in enumerate(store):
        if not isinstance(b, dict) or b.get("id") != i:
            fail(f"byte entry {i} is malformed")
        h = b.get("hex")
        if not isinstance(h, str) or len(h) > CAPS["hex_chars"] or not _HEX.match(h) or b.get("length") != len(h) // 2:
            fail(f"byte entry {i} has bad hex")
        flds = b.get("fields")
        if not isinstance(flds, list) or len(flds) > CAPS["fields"]:
            fail(f"byte entry {i} has bad fields")
        lay = b.get("layers", [])
        if not isinstance(lay, list) or not all(isinstance(x, str) for x in lay):
            fail(f"byte entry {i} has bad layer names")
        if any(k in b and b[k] is not None and not isinstance(b[k], str)
               for k in ("summary", "error", "parse", "protocol", "direction")):
            fail(f"byte entry {i} has a malformed description")
        for f in flds:
            if not (isinstance(f, list) and len(f) == 5 and isinstance(f[0], str) and isinstance(f[1], str)
                    and _int(f[3]) and _int(f[4]) and f[3] >= 0 and f[4] >= 0 and f[3] + f[4] <= b["length"]):
                fail(f"byte entry {i} has a field outside its bytes")
    for i, fr in enumerate(frames):
        if not isinstance(fr, dict) or fr.get("id") != i or not _int(fr.get("byte_id")) or not 0 <= fr["byte_id"] < len(store):
            fail(f"frame {i} is malformed or points at missing bytes")
        route = fr.get("route")
        if (not isinstance(route, list) or not route or not all(_int(r) and 0 <= r < len(links) for r in route)
                or not isinstance(fr.get("src"), str) or fr["src"] not in NODE_POS or not isinstance(fr.get("dst"), str)
                or fr["dst"] not in NODE_POS or not isinstance(fr.get("role"), str)
                or not isinstance(fr.get("protocol"), str)):
            fail(f"frame {i} has a bad route, endpoints, role or protocol")
        hops = [links[r] for r in route]
        if hops[0]["src"] != fr["src"] or hops[-1]["dst"] != fr["dst"] or any(
                hops[k]["dst"] != hops[k + 1]["src"] for k in range(len(hops) - 1)):
            fail(f"frame {i} has a route that does not join its endpoints")
        if fr.get("parent") is not None and not (_int(fr["parent"]) and 0 <= fr["parent"] < i):
            fail(f"frame {i} has a bad parent")
    last = -1
    for i, ev in enumerate(events):
        if not isinstance(ev, dict) or ev.get("id") != i or ev.get("kind") not in KINDS:
            fail(f"event {i} is malformed")
        t = ev.get("t_ns")
        if not _int(t) or t < last:
            fail(f"event {i} goes back in time")
        last = t
        if not (_int(ev.get("frame")) and 0 <= ev["frame"] < len(frames)):
            fail(f"event {i} refers to a missing frame")
        if "link" in ev and not (_int(ev["link"]) and 0 <= ev["link"] < len(links)):
            fail(f"event {i} refers to a missing link")
        if ev["kind"] in ("enqueue", "tx_start", "tx_end", "arrive", "drop") and "link" not in ev:
            fail(f"event {i} has no link")
        if ev["kind"] in ("emit", "arrive", "deliver") and "node" not in ev:
            fail(f"event {i} has no device")
        if "node" in ev and not (isinstance(ev["node"], str) and ev["node"] in NODE_POS):
            fail(f"event {i} refers to an unknown device")
        if "hop" in ev and not (_int(ev["hop"]) and 0 <= ev["hop"] < len(blk["frames"][ev["frame"]]["route"])):
            fail(f"event {i} has a bad hop")
        if "queue_after" in ev and "link" not in ev:
            fail(f"event {i} has a queue length but no link")
        if "queue_after" in ev and not (_int(ev["queue_after"]) and 0 <= ev["queue_after"] <= links[ev["link"]]["waiting_cap"]):
            fail(f"event {i} has a bad queue length")
        if "reason" in ev and not (isinstance(ev["reason"], str) and len(ev["reason"]) <= 64):
            fail(f"event {i} has a bad reason")
    if last > blk["duration_ns"]:
        fail("an event lies after the end of the run")
    return blk


_validate_block_v1 = validate_block


def _pair_ok(proto: str, src: str, dst: str) -> bool:
    """Which devices a protocol's frames may join. Modbus may run between any two devices (From and To are chosen in 2.1
    and 2.2); the others keep their roles: DNP3 between the control centre and an RTU, IEC-104 between the control centre
    and a protection relay, GOOSE from an RTU to a protection relay (either one)."""
    if proto == "modbus":
        return src != dst
    if proto == "dnp3":
        return {src, dst} in ({"control", "rtu"}, {"control", "rtu2"})
    if proto == "iec104":
        return {src, dst} in ({"control", "relay"}, {"control", "relay2"})
    return proto == "goose" and src in ("rtu", "rtu2") and dst in ("relay", "relay2")


def _v2_route(links: List[Dict[str, Any]], src: str, dst: str) -> Optional[List[int]]:
    queue = [(src, [])]
    seen = {src}
    while queue:
        node, route = queue.pop(0)
        for nxt, lid in sorted((lk["dst"], lk["id"]) for lk in links if lk["active"] and lk["src"] == node):
            if nxt in seen:
                continue
            path = route + [lid]
            if nxt == dst:
                return path
            seen.add(nxt)
            queue.append((nxt, path))
    return None


def _validate_block_v2(blk: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the bounded preset graph and each replay transition before painting."""
    def fail(message: str) -> None:
        raise NetworkBlockError(message)

    if blk.get("schema_version") != 2 or blk.get("complete") is not True:
        fail("schema-2 block is incomplete")
    topo = blk.get("topology")
    if not isinstance(topo, dict) or not isinstance(topo.get("preset"), str) or topo["preset"] not in V2_EDGES:
        fail("unknown schema-2 preset")
    edges = V2_EDGES[topo["preset"]]
    ids = {x for pair in edges for x in pair}
    failures = topo.get("failures")
    cables = [":".join(edge) for edge in edges]
    if not isinstance(failures, dict) or not isinstance(failures.get("cables"), list) or not isinstance(failures.get("devices"), list):
        fail("bad failure records")
    fc, fd = failures["cables"], failures["devices"]
    if len(fc) + len(fd) > 1 or any(x not in cables for x in fc) or any(x not in ids for x in fd):
        fail("failure is outside this preset")
    nodes, links = topo.get("nodes"), topo.get("links")
    if not isinstance(nodes, list) or not isinstance(links, list) or len(nodes) != len(ids) or len(links) != 2 * len(edges):
        fail("schema-2 graph size is wrong")
    if any(not isinstance(n, dict) or not isinstance(n.get("id"), str) for n in nodes) or {n["id"] for n in nodes} != ids:
        fail("schema-2 graph has missing or duplicate devices")
    for n in nodes:
        nid = n["id"]
        if (not isinstance(n.get("label"), str) or not 0 < len(n["label"]) <= 64 or
                n.get("kind") not in ("master", "switch", "gateway", "outstation", "ied") or
                n.get("active") is not (nid not in fd) or
                (n.get("mac"), n.get("ip")) != V2_HOSTS.get(nid, (None, None))):
            fail("schema-2 device identity or status is wrong")
        expected_kind = ("master" if nid == "control" else "outstation" if nid.startswith("rtu") else
                         "ied" if nid.startswith("relay") else "gateway" if nid.startswith("gw") else "switch")
        if n["kind"] != expected_kind:
            fail("schema-2 device role is wrong")
    for i, lk in enumerate(links):
        edge = edges[i // 2]
        pair = edge if i % 2 == 0 else edge[::-1]
        expected_active = ":".join(edge) not in fc and not any(n in fd for n in edge)
        if (not isinstance(lk, dict) or lk.get("id") != i or (lk.get("src"), lk.get("dst")) != pair or
                lk.get("cable") != ":".join(edge) or lk.get("active") is not expected_active or
                not _int(lk.get("rate_bps")) or not MIN_LINK_BPS <= lk["rate_bps"] <= MAX_LINK_BPS or
                not _int(lk.get("prop_ns")) or not 0 <= lk["prop_ns"] <= 50_000_000 or
                lk.get("waiting_cap") != 100):
            fail(f"schema-2 link {i} is malformed")
    if (not _int(blk.get("duration_ns")) or blk["duration_ns"] < 0 or
            blk["duration_ns"] > 3_600_000_000_000):
        fail("schema-2 duration is invalid")
    frames, store, events, attempts = (blk.get(k) for k in ("frames", "byte_store", "events", "attempts"))
    if not all(isinstance(x, list) for x in (frames, store, events, attempts)) or len(frames) > 512 or len(store) > 512 or len(events) > 8192 or len(attempts) > 512:
        fail("schema-2 records exceed limits")
    for i, b in enumerate(store):
        if not isinstance(b, dict) or b.get("id") != i:
            fail("bad byte entry ID")
        hx = b.get("hex")
        if not isinstance(hx, str) or len(hx) > CAPS["hex_chars"] or not _HEX.fullmatch(hx) or b.get("length") != len(hx) // 2:
            fail("bad byte entry hex")
        fields = b.get("fields")
        if not isinstance(fields, list) or len(fields) > CAPS["fields"]:
            fail("bad byte entry fields")
        for field in fields:
            if not (isinstance(field, list) and len(field) == 5 and isinstance(field[0], str) and
                    isinstance(field[1], str) and _int(field[3]) and _int(field[4]) and
                    0 <= field[3] <= field[3] + field[4] <= b["length"]):
                fail("field lies outside its bytes")
        if (b.get("parse") != "ok" or not isinstance(b.get("protocol"), str) or
                b["protocol"] not in PROTO_LETTER or not isinstance(b.get("layers"), list)):
            fail("schema-2 byte entry is not decoded")
    for i, fr in enumerate(frames):
        if not isinstance(fr, dict) or fr.get("id") != i or not _int(fr.get("byte_id")) or not 0 <= fr["byte_id"] < len(store):
            fail("bad frame reference")
        src, dst = fr.get("src"), fr.get("dst")
        if (not isinstance(src, str) or not isinstance(dst, str) or src not in V2_HOSTS or dst not in V2_HOSTS or
                src not in ids or dst not in ids or src == dst or src in fd or dst in fd or
                not isinstance(fr.get("protocol"), str) or fr["protocol"] not in PROTO_LETTER):
            fail("bad frame endpoints")
        if not isinstance(fr.get("role"), str) or not 0 < len(fr["role"]) <= 64:
            fail("bad frame role")
        if fr.get("route") != _v2_route(links, src, dst) or not isinstance(fr.get("route"), list):
            fail("frame route is not the stable active shortest path")
        if fr.get("parent") is not None and not (_int(fr["parent"]) and 0 <= fr["parent"] < i):
            fail("bad parent frame")
        if not _int(fr.get("created_ns")) or fr["created_ns"] < 0 or fr["created_ns"] > blk["duration_ns"]:
            fail("bad frame creation time")
        b = store[fr["byte_id"]]
        if b["protocol"] != fr["protocol"]:
            fail("frame protocol and bytes disagree")
        proto = fr["protocol"]
        if not _pair_ok(proto, src, dst):
            fail("protocol has the wrong endpoint pair")
        raw = bytes.fromhex(b["hex"])
        if fr["protocol"] == "goose":
            expected_dst = "01:0c:cd:01:00:02" if src == "rtu2" else "01:0c:cd:01:00:01"
            expected_appid = 2 if src == "rtu2" else 1
            if (":".join(f"{v:02x}" for v in raw[:6]) != expected_dst or
                    ":".join(f"{v:02x}" for v in raw[6:12]) != V2_HOSTS[src][0] or
                    int.from_bytes(raw[14:16], "big") != expected_appid):
                fail("GOOSE publisher or stream address is wrong")
        else:
            if (":".join(f"{v:02x}" for v in raw[:6]) != V2_HOSTS[dst][0] or
                    ":".join(f"{v:02x}" for v in raw[6:12]) != V2_HOSTS[src][0] or
                    ".".join(str(v) for v in raw[26:30]) != V2_HOSTS[src][1] or
                    ".".join(str(v) for v in raw[30:34]) != V2_HOSTS[dst][1]):
                fail("frame MAC or IP does not match its endpoints")
            if proto == "dnp3":
                station = 11 if "rtu2" in (src, dst) else 10
                expected = (station, 1) if src == "control" else (1, station)
                actual = (int.from_bytes(raw[58:60], "little"), int.from_bytes(raw[60:62], "little"))
                if actual != expected:
                    fail("DNP3 outstation address is wrong")
            if proto == "iec104" and int.from_bytes(raw[64:66], "little") != (2 if "relay2" in (src, dst) else 1):
                fail("IEC-104 common address is wrong")
    for i, a in enumerate(attempts):
        if (not isinstance(a, dict) or a.get("id") != i or not isinstance(a.get("src"), str) or
                not isinstance(a.get("dst"), str) or a["src"] not in ids or a["dst"] not in ids or a["src"] == a["dst"]):
            fail("bad suppressed attempt")
        expected = "device_down" if a["src"] in fd or a["dst"] in fd else "no_route"
        if (a.get("outcome") != expected or _v2_route(links, a["src"], a["dst"]) is not None or
                not isinstance(a.get("protocol"), str) or a["protocol"] not in PROTO_LETTER or
                not isinstance(a.get("role"), str) or not 0 < len(a["role"]) <= 64 or
                (a.get("parent") is not None and not (_int(a["parent"]) and 0 <= a["parent"] < len(frames))) or
                not _int(a.get("created_ns")) or a["created_ns"] < 0 or
                a["created_ns"] > max(blk["duration_ns"], 5_000_000_000)):    # a 2.2 burst can run up to 250 x 20 ms
            fail("suppressed attempt is inconsistent with the failure")
    waiting: List[List[int]] = [[] for _ in links]
    service: List[Optional[int]] = [None] * len(links)
    state: Dict[int, str] = {}
    hop_at: Dict[int, int] = {}
    last = -1
    for i, ev in enumerate(events):
        if not isinstance(ev, dict) or ev.get("id") != i or ev.get("kind") not in KINDS or not _int(ev.get("frame")) or not 0 <= ev["frame"] < len(frames):
            fail("bad schema-2 event reference")
        f, kind = ev["frame"], ev["kind"]
        fr = frames[f]
        t = ev.get("t_ns")
        if not _int(t) or not last <= t <= blk["duration_ns"]:
            fail("schema-2 event time is invalid")
        last = t
        lid, hop = ev.get("link"), ev.get("hop")
        if kind == "emit":
            if f in state or ev.get("node") != fr["src"] or t != fr["created_ns"] or "link" in ev:
                fail("bad emit event")
            state[f] = "emitted"
            hop_at[f] = 0
            continue
        if kind == "deliver":
            if state.get(f) != "arrived" or hop_at[f] != len(fr["route"]) - 1 or ev.get("node") != fr["dst"] or "link" in ev:
                fail("bad delivery event")
            state[f] = "delivered"
            continue
        if not _int(lid) or not _int(hop) or not 0 <= hop < len(fr["route"]) or lid != fr["route"][hop] or not links[lid]["active"]:
            fail("event uses an invalid route hop")
        if kind == "enqueue":
            if state.get(f) not in ("emitted", "arrived") or hop != hop_at[f] or f in waiting[lid]:
                fail("bad enqueue event")
            waiting[lid].append(f)
            state[f] = "waiting"
        elif kind == "tx_start":
            if service[lid] is not None or state.get(f) not in ("emitted", "arrived", "waiting") or hop != hop_at[f]:
                fail("bad transmission start")
            if f in waiting[lid]:
                waiting[lid].remove(f)
            service[lid] = f
            state[f] = "service"
        elif kind == "tx_end":
            if service[lid] != f or state.get(f) != "service":
                fail("bad transmission end")
            service[lid] = None
            state[f] = "flight"
        elif kind == "arrive":
            if state.get(f) != "flight" or ev.get("node") != links[lid]["dst"]:
                fail("bad arrival event")
            state[f] = "arrived"
            if hop + 1 < len(fr["route"]):
                hop_at[f] += 1
        elif kind == "drop":
            if state.get(f) not in ("emitted", "arrived") or ev.get("reason") != "queue_full":
                fail("bad queue drop")
            state[f] = "dropped"
        if "queue_after" in ev and ev["queue_after"] != len(waiting[lid]):
            fail("queue count disagrees with events")
    if any(state.get(i) not in ("delivered", "dropped") for i in range(len(frames))):
        fail("schema-2 frame has no terminal outcome")
    return blk


def validate_block(blk: Any) -> Dict[str, Any]:
    if isinstance(blk, dict) and blk.get("schema_version") == 3:
        return _validate_block_v3(blk)
    if isinstance(blk, dict) and blk.get("schema_version") == 2:
        return _validate_block_v2(blk)
    return _validate_block_v1(blk)


def _validate_block_v3(blk: Dict[str, Any]) -> Dict[str, Any]:
    """Check the live graph, failure instant, routes and terminal frame events before painting."""
    topology = blk.get("topology")
    if not isinstance(topology, dict):
        raise NetworkBlockError("live topology is missing")
    scheduled = topology.get("scheduled_failure")
    if not isinstance(scheduled, dict):
        raise NetworkBlockError("live failure is missing")
    at, cable, device = scheduled.get("at_ns"), scheduled.get("cable"), scheduled.get("device")
    preset = topology.get("preset")
    if (not isinstance(preset, str) or preset not in V2_EDGES or not _int(at) or not 0 <= at <= 5_000_000_000 or
            (cable is None) == (device is None) or
            type(scheduled.get("reconvergence_ms")) is not int or scheduled["reconvergence_ms"] != 0):
        raise NetworkBlockError("invalid live failure")
    edges = V2_EDGES[preset]
    cables = [":".join(e) for e in edges]
    ids = {n for edge in edges for n in edge}
    if (cable is not None and (not isinstance(cable, str) or cable not in cables) or
            device is not None and (not isinstance(device, str) or device not in ids)):
        raise NetworkBlockError("failure is outside the topology")
    shadow = dict(blk, schema_version=2, frames=[], attempts=[], events=[])
    shadow["topology"] = {k: v for k, v in topology.items() if k != "scheduled_failure"}
    _validate_block_v2(shadow)                 # exact graph, host addresses, link bounds and stored bytes
    links, frames, events, attempts = topology["links"], blk.get("frames"), blk.get("events"), blk.get("attempts")
    if not all(isinstance(x, list) for x in (frames, events, attempts)) or len(frames) > 512 or len(events) > 8192 or len(attempts) > 512:
        raise NetworkBlockError("live records exceed limits")
    after = [dict(lk, active=(lk["cable"] != cable and device not in (lk["src"], lk["dst"]))) for lk in links]
    failure_kind = "cable_failed" if cable is not None else "device_failed"
    seen_failure = 0
    seen_changes: set[tuple[str, str]] = set()
    states: Dict[int, str] = {}
    waiting: List[List[int]] = [[] for _ in links]
    service: List[Optional[int]] = [None] * len(links)
    hop_at: Dict[int, int] = {}
    last = -1
    for i, fr in enumerate(frames):
        if (not isinstance(fr, dict) or fr.get("id") != i or not _int(fr.get("byte_id")) or
                not 0 <= fr["byte_id"] < len(blk["byte_store"]) or not isinstance(fr.get("src"), str) or
                fr["src"] not in ids or not isinstance(fr.get("dst"), str) or fr["dst"] not in ids or
                fr["src"] == fr["dst"] or not isinstance(fr.get("protocol"), str) or
                fr["protocol"] not in PROTO_LETTER or not isinstance(fr.get("role"), str) or
                not 0 < len(fr["role"]) <= 64 or not _int(fr.get("created_ns")) or
                not 0 <= fr["created_ns"] <= blk["duration_ns"] or not isinstance(fr.get("route"), list) or
                not fr["route"] or not isinstance(fr.get("rerouted"), bool)):
            raise NetworkBlockError("bad live frame")
        node = fr["src"]
        for lid in fr["route"]:
            if not _int(lid) or not 0 <= lid < len(links) or links[lid]["src"] != node:
                raise NetworkBlockError("live frame route does not join")
            node = links[lid]["dst"]
        if node != fr["dst"]:
            raise NetworkBlockError("live frame route ends at another device")
        if fr.get("parent") is not None and not (_int(fr["parent"]) and 0 <= fr["parent"] < i):
            raise NetworkBlockError("bad live parent frame")
        src, dst, proto = fr["src"], fr["dst"], fr["protocol"]
        b = blk["byte_store"][fr["byte_id"]]
        if (b["protocol"] != proto or
                not _pair_ok(proto, src, dst)):
            raise NetworkBlockError("live frame identity is wrong")
        raw = bytes.fromhex(b["hex"])
        if proto == "goose":
            expected_dst = "01:0c:cd:01:00:02" if src == "rtu2" else "01:0c:cd:01:00:01"
            if (":".join(f"{v:02x}" for v in raw[:6]) != expected_dst or
                    ":".join(f"{v:02x}" for v in raw[6:12]) != V2_HOSTS[src][0] or
                    int.from_bytes(raw[14:16], "big") != (2 if src == "rtu2" else 1)):
                raise NetworkBlockError("live GOOSE address is wrong")
        elif (":".join(f"{v:02x}" for v in raw[:6]) != V2_HOSTS[dst][0] or
              ":".join(f"{v:02x}" for v in raw[6:12]) != V2_HOSTS[src][0] or
              ".".join(str(v) for v in raw[26:30]) != V2_HOSTS[src][1] or
              ".".join(str(v) for v in raw[30:34]) != V2_HOSTS[dst][1]):
            raise NetworkBlockError("live frame MAC or IP is wrong")
        if proto == "dnp3":
            station = 11 if "rtu2" in (src, dst) else 10
            expected = (station, 1) if src == "control" else (1, station)
            if (int.from_bytes(raw[58:60], "little"), int.from_bytes(raw[60:62], "little")) != expected:
                raise NetworkBlockError("live DNP3 outstation address is wrong")
        if proto == "iec104" and int.from_bytes(raw[64:66], "little") != (2 if "relay2" in (src, dst) else 1):
            raise NetworkBlockError("live IEC-104 common address is wrong")
        if fr["created_ns"] >= at and fr["route"] != _v2_route(after, fr["src"], fr["dst"]):
            raise NetworkBlockError("post-failure route is not shortest")
    for i, ev in enumerate(events):
        if not isinstance(ev, dict) or ev.get("id") != i or not _int(ev.get("t_ns")) or not last <= ev["t_ns"] <= blk["duration_ns"]:
            raise NetworkBlockError("bad live event ordering")
        last = ev["t_ns"]
        kind = ev.get("kind")
        if kind == failure_kind:
            if ev["t_ns"] != at or seen_failure or ev.get("cable") != cable or ev.get("device") != device or "frame" in ev:
                raise NetworkBlockError("bad failure event")
            seen_failure += 1
            continue
        if kind == "route_changed":
            src, dst = ev.get("src"), ev.get("dst")
            if (not seen_failure or ev["t_ns"] != at or not isinstance(src, str) or not isinstance(dst, str) or
                    src not in ids or dst not in ids or "old_route" not in ev or "new_route" not in ev or
                    ev.get("old_route") != _v2_route(links, src, dst) or
                    ev.get("new_route") != _v2_route(after, src, dst) or
                    ev["old_route"] == ev["new_route"] or "frame" in ev or (src, dst) in seen_changes):
                raise NetworkBlockError("bad route change")
            seen_changes.add((src, dst))
            continue
        fid = ev.get("frame")
        if kind not in KINDS + ("frame_lost_to_failure",) or not _int(fid) or not 0 <= fid < len(frames):
            raise NetworkBlockError("bad live frame event")
        previous = states.get(fid)
        fr = frames[fid]
        lid, hop = ev.get("link"), ev.get("hop")
        if lid is not None and (not _int(lid) or not 0 <= lid < len(links)):
            raise NetworkBlockError("bad live link reference")
        if kind == "emit":
            if previous is not None or ev["t_ns"] != fr["created_ns"] or ev.get("node") != fr["src"] or lid is not None:
                raise NetworkBlockError("bad live emission")
            states[fid], hop_at[fid] = "emitted", 0
            continue
        if kind == "deliver":
            if previous != "arrived" or hop_at[fid] != len(fr["route"]) - 1 or ev.get("node") != fr["dst"] or lid is not None:
                raise NetworkBlockError("bad live delivery")
            states[fid] = "deliver"
            continue
        if kind == "frame_lost_to_failure":
            if not seen_failure or ev["t_ns"] < at or previous not in ("waiting", "service", "flight", "arrived", "emitted") or lid is None:
                raise NetworkBlockError("bad failure loss")
            if fid in waiting[lid]:
                waiting[lid].remove(fid)
            if service[lid] == fid:
                service[lid] = None
            states[fid] = "frame_lost_to_failure"
        else:
            if (not _int(hop) or not 0 <= hop < len(fr["route"]) or lid != fr["route"][hop] or
                    hop != hop_at.get(fid) or (seen_failure and not after[lid]["active"])):
                raise NetworkBlockError("live event uses a bad hop")
            if kind == "enqueue":
                if previous not in ("emitted", "arrived"):
                    raise NetworkBlockError("bad live enqueue")
                waiting[lid].append(fid); states[fid] = "waiting"
            elif kind == "tx_start":
                if previous not in ("emitted", "arrived", "waiting") or service[lid] is not None:
                    raise NetworkBlockError("bad live transmission start")
                if fid in waiting[lid]:
                    waiting[lid].remove(fid)
                service[lid] = fid; states[fid] = "service"
            elif kind == "tx_end":
                if previous != "service" or service[lid] != fid:
                    raise NetworkBlockError("bad live transmission end")
                service[lid] = None; states[fid] = "flight"
            elif kind == "arrive":
                if previous != "flight" or ev.get("node") != links[lid]["dst"]:
                    raise NetworkBlockError("bad live arrival")
                states[fid] = "arrived"
                if hop + 1 < len(fr["route"]):
                    hop_at[fid] += 1
            elif kind == "drop":
                if previous not in ("emitted", "arrived") or ev.get("reason") != "queue_full":
                    raise NetworkBlockError("bad live queue drop")
                states[fid] = "drop"
        if "queue_after" in ev and ev["queue_after"] != len(waiting[lid]):
            raise NetworkBlockError("live queue count disagrees with events")
    if seen_failure != 1 or any(states.get(i) not in ("deliver", "drop", "frame_lost_to_failure") for i in range(len(frames))):
        raise NetworkBlockError("live run has no failure or unfinished frames")
    for a in attempts:
        if (not isinstance(a, dict) or not isinstance(a.get("src"), str) or a["src"] not in ids or
                not isinstance(a.get("dst"), str) or a["dst"] not in ids or
                a.get("outcome") not in ("no_route", "device_down") or not _int(a.get("created_ns")) or
                a["created_ns"] < at or _v2_route(after, a["src"], a["dst"]) is not None):
            raise NetworkBlockError("bad live attempt")
    pairs = {(f["src"], f["dst"]) for f in frames} | {(a["src"], a["dst"]) for a in attempts}
    pairs |= {(f["dst"], f["src"]) for f in frames if f["protocol"] != "goose"}
    expected_changes = {(src, dst) for src, dst in pairs if _v2_route(links, src, dst) != _v2_route(after, src, dst)}
    if seen_changes != expected_changes:
        raise NetworkBlockError("route change events are missing or extra")
    return blk


class State:
    __slots__ = ("upto", "waiting", "service", "flight", "delivered", "dropped", "sent", "drops", "seen", "at_node",
                 "failed", "lost")

    def __init__(self, n_links: int):
        self.upto = -1                                   # index of the last applied event
        self.waiting: List[List[int]] = [[] for _ in range(n_links)]
        self.service: List[Optional[int]] = [None] * n_links
        self.flight: Dict[int, int] = {}                 # frame -> link it is propagating on
        self.delivered: List[int] = []
        self.dropped: Dict[int, int] = {}                # frame -> link where it was dropped
        self.sent = [0] * n_links
        self.drops = [0] * n_links
        self.seen: set = set()                           # frames emitted so far
        self.at_node: Dict[str, int] = {}                # deliveries per destination
        self.failed = False
        self.lost: Dict[int, int] = {}


class Replay:
    """Folds the event log from an empty state. ``state(i)`` = after events 0..i (i = -1: before any)."""

    def __init__(self, blk: Dict[str, Any]):
        self.blk = blk
        self.events = blk["events"]
        self.n_links = len(blk["topology"]["links"])
        self.times = [e["t_ns"] for e in self.events]
        self.windows: Dict[Tuple[int, int], Tuple[int, int]] = {}      # (frame, link) -> (tx_end, arrive) times
        ends: Dict[Tuple[int, int], int] = {}
        for e in self.events:
            if e["kind"] == "tx_end":
                ends[(e["frame"], e["link"])] = e["t_ns"]
            elif e["kind"] == "arrive" and (e["frame"], e["link"]) in ends:
                self.windows[(e["frame"], e["link"])] = (ends[(e["frame"], e["link"])], e["t_ns"])
            elif e["kind"] == "frame_lost_to_failure" and (e["frame"], e["link"]) in ends:
                self.windows[(e["frame"], e["link"])] = (ends[(e["frame"], e["link"])], e["t_ns"])
        self._snaps: List[State] = []
        s = State(self.n_links)
        for i in range(len(self.events)):
            if i % SNAP == 0:
                self._snaps.append(copy.deepcopy(s))
            self._apply(s, i)

    def _apply(self, s: State, i: int) -> None:
        e = self.events[i]
        k, f = e["kind"], e.get("frame")
        lid = e.get("link")
        if k in ("cable_failed", "device_failed"):
            s.failed = True
        elif k == "route_changed":
            pass
        elif k == "frame_lost_to_failure":
            s.lost[f] = lid
            s.flight.pop(f, None)
            if f in s.waiting[lid]:
                s.waiting[lid].remove(f)
            if s.service[lid] == f:
                s.service[lid] = None
        elif k == "emit":
            s.seen.add(f)
        elif k == "enqueue":
            s.waiting[lid].append(f)
        elif k == "tx_start":
            if f in s.waiting[lid]:
                s.waiting[lid].remove(f)
            s.service[lid] = f
        elif k == "tx_end":
            if s.service[lid] == f:
                s.service[lid] = None
            s.flight[f] = lid
            s.sent[lid] += 1
        elif k == "arrive":
            s.flight.pop(f, None)
        elif k == "deliver":
            s.delivered.append(f)
            node = e.get("node", "")
            s.at_node[node] = s.at_node.get(node, 0) + 1
        elif k == "drop":
            s.dropped[f] = lid
            s.drops[lid] += 1
        s.upto = i

    def state(self, upto: int) -> State:
        upto = max(-1, min(len(self.events) - 1, int(upto)))
        if upto < 0 or not self._snaps:
            return State(self.n_links)
        snap = copy.deepcopy(self._snaps[upto // SNAP])
        for i in range((upto // SNAP) * SNAP, upto + 1):
            self._apply(snap, i)
        return snap

    def index_at_time(self, t_ns: float) -> int:
        """Last event at or before ``t_ns`` (every tie included), or -1."""
        return bisect.bisect_right(self.times, t_ns) - 1

    def flight_fraction(self, frame: int, link: int, t_ns: float) -> float:
        a, b = self.windows.get((frame, link), (t_ns, t_ns))
        if b <= a:
            return 1.0
        return max(0.0, min(1.0, (t_ns - a) / (b - a)))


def device_name(blk: Dict[str, Any], nid: Any) -> str:
    """What a student reads for a device: the label the canvas draws ("Switch 5", "RTU"), never the internal id. The one
    helper for every event, failure and route sentence; an id the topology does not know is shown as it is."""
    for n in blk["topology"]["nodes"]:
        if n.get("id") == nid:
            label = n.get("label")
            return label if isinstance(label, str) and label.strip() else str(nid)
    return str(nid)


def cable_name(blk: Dict[str, Any], cable: Any) -> str:
    """"Switch 1 to Switch 3 cable" for the cable id "s1:s3"."""
    ends = str(cable).split(":")
    return " to ".join(device_name(blk, x) for x in ends) + " cable"


def event_place(blk: Dict[str, Any], e: Dict[str, Any]) -> Tuple[str, str]:
    """The "Link / node" cell of the Events table as (what a student reads, the internal id for the tooltip)."""
    if e["kind"] in ("cable_failed", "device_failed"):
        if e.get("cable"):
            return cable_name(blk, e["cable"]), str(e["cable"])
        return device_name(blk, e.get("device")), str(e.get("device"))
    if e["kind"] == "route_changed":
        return f"{device_name(blk, e['src'])} > {device_name(blk, e['dst'])}", f"{e['src']} > {e['dst']}"
    if "link" in e:
        lk = blk["topology"]["links"][e["link"]]
        return f"{device_name(blk, lk['src'])} > {device_name(blk, lk['dst'])}", f"{lk['src']} > {lk['dst']}"
    if e.get("node") is not None and e.get("node") != "":
        return device_name(blk, e["node"]), str(e["node"])
    return "", ""


def describe_event(blk: Dict[str, Any], i: int) -> str:
    e = blk["events"][i]
    name = lambda nid: device_name(blk, nid)
    if e["kind"] in ("cable_failed", "device_failed"):
        what = f"the {cable_name(blk, e['cable'])}" if e["kind"] == "cable_failed" and e.get("cable") else \
            f"the {name(e.get('device'))} device"
        return f"Event {i + 1} of {len(blk['events'])} at {e['t_ns'] / 1e6:.3f} ms: {what} failed."
    if e["kind"] == "route_changed":
        return (f"Event {i + 1} of {len(blk['events'])} at {e['t_ns'] / 1e6:.3f} ms: route changed "
                f"for {name(e['src'])} to {name(e['dst'])} ({_route_words(blk, e['src'], e['old_route'])} -> "
                f"{_route_words(blk, e['src'], e['new_route'])}).")
    fr = blk["frames"][e["frame"]]
    where = ""
    if "link" in e:
        lk = blk["topology"]["links"][e["link"]]
        where = f" the {name(lk['src'])} to {name(lk['dst'])} link"
    elif "node" in e:
        where = f" the {name(e['node'])}"
    if e["kind"] == "emit":
        where = f" the {name(fr['src'])}"
    if e["kind"] == "arrive":
        where = f" the {name(e.get('node', ''))}"
    if e["kind"] == "frame_lost_to_failure":
        return (f"Event {i + 1} of {len(blk['events'])} at {e['t_ns'] / 1e6:.3f} ms: frame {e['frame'] + 1} "
                f"({fr['role']}) lost to the failure on{where}.")
    extra = f" ({e['queue_after']} waiting after)" if "queue_after" in e else ""
    return (f"Event {i + 1} of {len(blk['events'])} at {e['t_ns'] / 1e6:.3f} ms: frame {e['frame'] + 1} "
            f"({fr['role']}) {KIND_TEXT[e['kind']]}{where}{extra}.")


def busiest_queue_text(blk: Dict[str, Any], st: Any) -> str:
    """The busiest queue at this point of the replay in words, e.g. "Busiest queue (Switch to RTU): 100/100 waiting, 21
    dropped."; empty while every queue is empty and nothing has been dropped. The queue with most frames waiting wins,
    then the one with most drops."""
    links = blk["topology"]["links"]
    best = None
    for lid, lk in enumerate(links):
        q, d = len(st.waiting[lid]), st.drops[lid]
        if (q or d) and (best is None or (q, d) > best[0]):
            best = ((q, d), lid)
    if best is None:
        return ""
    (q, d), lid = best
    lk = links[lid]
    return (f"Busiest queue ({device_name(blk, lk['src'])} to {device_name(blk, lk['dst'])}): "
            f"{q}/{lk['waiting_cap']} waiting, {d} dropped.")


def _route_words(blk: Dict[str, Any], src: str, route: List[int]) -> str:
    links = blk["topology"]["links"]
    return " > ".join([device_name(blk, src)] + [device_name(blk, links[lid]["dst"]) for lid in route]) if route else "no route"


def failure_text(blk: Dict[str, Any], index: int) -> str:
    """One plain sentence for the failure of a live run (schema 3), and whether it has happened at event ``index``;
    empty for a run without one."""
    sf = blk["topology"].get("scheduled_failure") if blk.get("schema_version") == 3 else None
    at = next((i for i, e in enumerate(blk["events"]) if e["kind"] in ("cable_failed", "device_failed")), None)
    if not sf or at is None:
        return ""
    what = cable_name(blk, sf["cable"]) if sf.get("cable") else f"{device_name(blk, sf['device'])} device"
    state = "It has failed now." if index >= at else "Not reached yet."
    return f"Failure: the {what} fails at {sf['at_ns'] / 1e6:g} ms (event {at + 1}). {state}"


def route_text(blk: Dict[str, Any], index: int) -> str:
    """The route before and after the latest route change at or before event ``index``; empty for a run with none."""
    changes = [(i, e) for i, e in enumerate(blk["events"]) if e["kind"] == "route_changed"]
    if not changes:
        return ""
    done = [(i, e) for i, e in changes if i <= index]
    if not done:
        return f"Route before and after the failure: shown from event {changes[0][0] + 1}."
    e = done[-1][1]
    return (f"Route for {device_name(blk, e['src'])} to {device_name(blk, e['dst'])} (change {len(done)} of {len(changes)}). "
            f"Before: {_route_words(blk, e['src'], e['old_route'])}. After: {_route_words(blk, e['src'], e['new_route'])}.")


# ------------------------------------------------------------------------------------------------ Qt models
class _EventModel(QAbstractTableModel):
    COLS = ["#", "Time (ms)", "Event", "Frame", "Role", "Link / node", "Waiting"]
    HEADER_TIPS = {6: "Frames waiting in the link's queue after this event."}

    def __init__(self, blk: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.blk = blk

    def set_block(self, blk: Optional[Dict[str, Any]]) -> None:
        self.beginResetModel(); self.blk = blk; self.endResetModel()

    def rowCount(self, parent=QModelIndex()):  # noqa: N802
        return 0 if parent.isValid() or not self.blk else len(self.blk["events"])

    def columnCount(self, parent=QModelIndex()):  # noqa: N802
        return len(self.COLS)

    def headerData(self, s, o, role=Qt.DisplayRole):  # noqa: N802
        if role == Qt.DisplayRole and o == Qt.Horizontal:
            return self.COLS[s]
        if role == Qt.ToolTipRole and o == Qt.Horizontal:
            return self.HEADER_TIPS.get(s)
        return None

    def data(self, idx, role=Qt.DisplayRole):
        if role == Qt.ToolTipRole and self.blk and idx.column() == 5:      # the internal ids stay available here only
            raw = event_place(self.blk, self.blk["events"][idx.row()])[1]
            return f"Internal id: {raw}" if raw else None
        if role != Qt.DisplayRole or not self.blk:
            return None
        e = self.blk["events"][idx.row()]
        fr = self.blk["frames"][e["frame"]] if "frame" in e else None
        c = idx.column()
        if c == 0:
            return str(e["id"] + 1)
        if c == 1:
            return f"{e['t_ns'] / 1e6:.3f}"
        if c == 2:
            return e["kind"].replace("_", " ") + (" (queue full)" if e["kind"] == "drop" else "")
        if c == 3:
            return str(e["frame"] + 1) if fr else ""
        if c == 4:
            return fr["role"] if fr else ""
        if c == 5:
            return event_place(self.blk, e)[0]
        if c == 6:
            return str(e["queue_after"]) if "queue_after" in e else ""
        return None


class _FieldModel(QAbstractTableModel):
    COLS = ["Layer", "Field", "Bytes", "Value"]          # Value last: it stretches, and long values elide

    def __init__(self):
        super().__init__()
        self.rows: List[List[Any]] = []

    def set_rows(self, rows: List[List[Any]]) -> None:
        self.beginResetModel(); self.rows = rows; self.endResetModel()

    def rowCount(self, parent=QModelIndex()):  # noqa: N802
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):  # noqa: N802
        return 4

    def headerData(self, s, o, role=Qt.DisplayRole):  # noqa: N802
        if role == Qt.DisplayRole and o == Qt.Horizontal:
            return self.COLS[s]
        return None

    def data(self, idx, role=Qt.DisplayRole):
        if role not in (Qt.DisplayRole, Qt.ToolTipRole):
            return None
        r = self.rows[idx.row()]
        return [r[0], r[1], f"{r[3]}..{r[3] + r[4] - 1}" if r[4] else str(r[3]), str(r[2])][idx.column()]


# ------------------------------------------------------------------------------------------------ canvas
class NetworkCanvas(QWidget):
    """Paints one reducer state at one time. Clicking a frame box selects it; clicking a device opens its details, and
    hovering or focusing one shows its address (read from the topology of the run on show, never made up)."""

    def __init__(self, on_pick: Callable[[int], None], art: Optional[DeviceArt] = None):
        super().__init__()
        self.blk: Optional[Dict[str, Any]] = None
        self.replay: Optional[Replay] = None
        self.st: Optional[State] = None
        self.t_ns = 0.0
        self.selected: Optional[int] = None
        self.on_pick = on_pick
        self._boxes: List[Tuple[QRectF, int]] = []
        self._rects: Dict[str, QRectF] = {}
        self._rects_size: Tuple[int, int] = (-1, -1)    # the canvas size the boxes above were placed for
        self._labels: List[QRectF] = []                 # cable labels painted last time (read by the self-test)
        self._label_texts: List[str] = []              # the schema-2 cable rows' words, last painted (read by the self-test)
        self._v2_memo: Any = None                       # (run, text size) -> schema-2 layout
        self._qdrawn: List[QRectF] = []                 # queue bars and drop counts painted last time
        self._qtexts: List[str] = []                    # the words in them ("51/100", "3 dropped"), schema 2 and 3
        self._busy: Tuple[set, set] = (set(), set())    # directions that ever queue / ever drop in this run
        self._layout_key: Any = None                     # what the fixed layout below was computed for
        self.theme: Theme = DEFAULT
        self._blk_gen = 0                                # bumped for every new run shown and on clear()
        self._most_dropped: Dict[int, int] = {}          # drops per direction by the end of the run
        self.fallback_drawn: Dict[str, Tuple[float, float, float]] = {}   # kind -> (radius, border, glyph stroke) last drawn
        self._stuck = 0                                  # labels and bars of the last layout that found no clear spot
        self._cable_for: Any = None                      # the set of device positions the memo of cable ends below was made for
        self._cable_memo: Dict[int, Tuple[QPointF, QPointF]] = {}
        self._gap_now = GAP                              # clear space kept around cable labels (GAP unless the canvas is too small)
        self._pic_scale = 1.0                            # share of the full picture height in use (pictures give way before text)
        self._zones: Dict[int, Tuple[QRectF, Optional[QRectF]]] = {}
        self._slots: List[Tuple[QRectF, str]] = []      # cable labels: where, and the text (one or two lines)
        self.art = art or DeviceArt()
        self.art.preload()                               # decode the pictures now, on the GUI thread, not while painting
        # per device: image_rect, label_rect, counter_rect (null for the switch) and hit_rect, placed together
        self._geo: Dict[str, Dict[str, QRectF]] = {}
        self._solids: List[QRectF] = []                  # what is actually painted for the devices (image, label, counter)
        self._v2_drawn: Dict[str, str] = {}              # schema 2: the picture file each device was drawn with ("" = stand-in)
        self._highlighted_cables: set[int] = set()
        self.endpoints: Tuple[frozenset, frozenset] = (frozenset(), frozenset())   # (From devices, To devices) of this run
        self._role_drawn: Dict[str, Tuple[str, QRectF]] = {}                       # device -> (word, box) painted last time
        self._fit = True                                 # schema 2: scaled to the view (Fit) or at the chosen text size (Actual size)
        self._xf: Tuple[float, float] = (1.0, 0.0)       # (scale, left offset) the last paint used; hit tests undo it
        self._oy = 0.0                                   # top offset (picture pixels) of the last paint; 0 outside the full-screen view
        self.presentation = False                        # the full-screen view: Fit may enlarge the picture and centres it down too
        self.max_scale = 1.0                             # the largest Fit scale (more than 1 only in the full-screen view)
        self._hover: Optional[str] = None
        self._focus_node: Optional[str] = None
        self._tip_node: Optional[str] = None             # the device whose tooltip is showing
        self._details: Optional[QDialog] = None
        self._targets = {nid: _NodeTarget(self, nid) for nid in NODE_POS}
        self.setMouseTracking(True)
        self.setMinimumSize(500, 210)
        self._fit_height()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName("Network animation")
        self.setAccessibleDescription("Frame boxes: " + ", ".join(f"{v} {PROTO_NAME[k]}" for k, v in PROTO_LETTER.items())
                                      + ". A bar beside a link counts the frames waiting there, out of the limit, and any dropped.")

    def show_state(self, blk, replay, st, t_ns) -> None:
        if blk is not self.blk:
            self._blk_gen += 1                           # a new run: never reuse the previous run's layout
            self._layout_key = None
            self._rects = {}
            self._geo = {}
            self._forget_devices()
            if blk.get("schema_version") in (2, 3):
                for node in blk["topology"]["nodes"]:
                    nid = node["id"]
                    if nid not in self._targets:
                        self._targets[nid] = _NodeTarget(self, nid)
            self._name_targets(blk)
            self._busy = (set(), set())                  # which directions ever queue or drop in this run (fixed
            self._most_dropped = {}                      # for the run, so the layout can make room for their bars)
            n_links = len(blk["topology"]["links"])
            for e in blk["events"]:
                lid = e.get("link")
                if not (_int(lid) and 0 <= lid < n_links):
                    continue
                if _int(e.get("queue_after")) and e["queue_after"] > 0:
                    self._busy[0].add(lid)
                if e.get("kind") == "drop":
                    self._busy[0].add(lid); self._busy[1].add(lid)
                    self._most_dropped[lid] = self._most_dropped.get(lid, 0) + 1
        self.blk, self.replay, self.st, self.t_ns = blk, replay, st, t_ns
        if blk.get("schema_version") in (2, 3):
            self._fit_v2_size()
        self.update()

    def set_endpoints(self, froms=(), tos=()) -> None:
        """The devices the student chose as From and To for this run (device ids). Each is marked with its word on the
        picture, in the tooltip and in the details window, never by colour alone."""
        self.endpoints = (frozenset(froms), frozenset(tos))
        self.update()

    def endpoint_role(self, nid: str) -> str:
        """"FROM", "TO" or "" for a device of the run shown (From wins if a device is both)."""
        return "FROM" if nid in self.endpoints[0] else "TO" if nid in self.endpoints[1] else ""

    def _role_line(self, nid: str) -> str:
        role = self.endpoint_role(nid)
        return {"FROM": "In this run: the From device (it starts the exchange).",
                "TO": "In this run: the To device (it answers or receives)."}.get(role, "")

    def clear(self) -> None:
        self.blk = self.replay = self.st = None
        self.endpoints = (frozenset(), frozenset())
        self.selected = None
        self._blk_gen += 1
        self._layout_key = None
        self._rects = {}
        self._geo = {}
        self._forget_devices()
        for t in self._targets.values():
            t.setFocusPolicy(Qt.NoFocus); t.hide()
        self.update()

    def _forget_devices(self) -> None:
        """Nothing said about a device may outlive the topology it came from: hide the tooltip, close the details."""
        self.hide_tip()
        self._hover = None
        self._focus_node = None
        if self._details is not None:
            self._details.close()
            self._details = None

    def _fit_height(self) -> None:
        """Twelve lines of text tall at least (252 px at 14 pt), so the pictures keep a useful size and the cable labels
        and legend keep apart at large sizes."""
        if self.blk and self.blk.get("schema_version") in (2, 3):
            self._fit_v2_size()
        else:
            self.setMinimumSize(500, max(210, 12 * QFontMetrics(self.font()).height()))

    def relayout(self) -> None:
        """The text size changed: forget everything placed or hit-tested with the old metrics; the next paint lays out
        again (the run, the replay position and the chosen frame are untouched)."""
        self._fit_height()
        self._layout_key = None
        self._rects = {}
        self._geo = {}
        self._solids = []
        self.hide_tip()
        self._slots = []
        self._zones = {}
        self._boxes = []
        self._labels = []
        self._qdrawn = []
        self.update()

    def _pos(self, node: str) -> QPointF:
        """Where a device sits: the centre of its picture once the layout exists (kept inside the canvas), else its
        share of the canvas."""
        if node in self._geo and self._rects_size == (self.width(), self.height()):
            return self._geo[node]["image"].center()
        fx, fy = NODE_POS.get(node, (0.5, 0.5))
        return QPointF(fx * self.width(), fy * self.height())

    def _v2_layout(self) -> Dict[str, Any]:
        """Place every device of a schema-2 graph, down devices included, from the graph alone: columns are hop distance
        from the control centre, rows come from a tidy tree over the breadth-first spanning tree, and every cable gets an
        own path: a straight line from port to port, or, for two devices in one column, a bracket with its own channel, so
        two cables never share a line except where they meet at a device. Cached per run and text size."""
        key = (self._blk_gen, id(self.blk), self.font().key())
        if self._v2_memo is not None and self._v2_memo[0] == key:
            return self._v2_memo[1]
        topo = self.blk["topology"]
        nodes, links = topo["nodes"], topo["links"]
        ids = [n["id"] for n in nodes]
        adj: Dict[str, List[str]] = {i: [] for i in ids}
        for lk in links[::2]:
            adj[lk["src"]].append(lk["dst"]); adj[lk["dst"]].append(lk["src"])
        root = "control" if "control" in adj else ids[0]
        depth, kids, order = {root: 0}, {i: [] for i in ids}, [root]
        for nid in order:
            for nxt in sorted(adj[nid]):
                if nxt not in depth:
                    depth[nxt] = depth[nid] + 1
                    kids[nid].append(nxt)
                    order.append(nxt)
        for nid in ids:                                  # a device the walk cannot reach still gets a place (not expected)
            if nid not in depth:
                depth[nid] = 0
                kids[root].append(nid)
        row: Dict[str, float] = {}
        leaves = [0]

        def assign(nid: str) -> None:
            if not kids[nid]:
                row[nid] = float(leaves[0]); leaves[0] += 1
                return
            for c in kids[nid]:
                assign(c)
            row[nid] = (row[kids[nid][0]] + row[kids[nid][-1]]) / 2
        assign(root)
        fm, bold_fm = QFontMetrics(self.font()), QFontMetrics(self._bold())
        box_w = max(max(bold_fm.horizontalAdvance(n["label"]) for n in nodes),
                    fm.horizontalAdvance("active  received 9999"), fm.horizontalAdvance("DOWN  received 9999")) + 28
        ih = max(float(PIC_MIN), PIC_TARGET * fm.height())          # the picture: PIC_TARGET text lines tall, as in schema 1
        pw = {}
        for n in nodes:
            asp = self.art.aspect(v2_asset(n)) or DEFAULT_ASPECT
            pw[n["id"]] = ih * asp
        box_w = max(box_w, max(pw.values()) + 28)
        box_h = ih + 2 * fm.height() + 18                # picture, the name, then the state and count underneath
        row_gap = max(36, fm.height() + 20)                # room between two boxes of a column for a cable and the word DOWN
        row_step = box_h + row_gap
        cables = []                                      # (cable index, shallower end, deeper end)
        for i in range(0, len(links), 2):
            a, b = links[i]["src"], links[i]["dst"]
            cables.append((i // 2, a, b) if depth[a] <= depth[b] else (i // 2, b, a))
        n_cols = max(depth.values()) + 1
        top = 52 + box_h / 2
        places = {nid: QPointF(0.0, top + row[nid] * row_step) for nid in ids}
        pcy = {nid: places[nid].y() - box_h / 2 + 4 + ih / 2 for nid in ids}       # the picture's own vertical centre
        # Each cable meets a device at its own height along the box edge (ports, ordered by the row of the far end), so
        # two cables that reach one device, or leave one, are never drawn on the same line.
        right: Dict[str, List[Tuple[int, str]]] = {i: [] for i in ids}
        leftp: Dict[str, List[Tuple[int, str]]] = {i: [] for i in ids}
        kind: Dict[int, str] = {}                        # "line" (columns apart), "vertical" (neighbours in a column), "bracket"
        for idx, a, b in cables:
            if depth[a] != depth[b]:
                kind[idx] = "line"
            else:
                between = [n for n in ids if n not in (a, b) and depth[n] == depth[a]
                           and min(row[a], row[b]) < row[n] < max(row[a], row[b])]
                kind[idx] = "bracket" if between else "vertical"
            if kind[idx] == "vertical":
                continue
            right[a].append((idx, b))
            (right if depth[a] == depth[b] else leftp)[b].append((idx, a))
        port: Dict[Tuple[int, str, str], float] = {}
        for side, table in (("r", right), ("l", leftp)):
            for nid, lst in table.items():
                lst.sort(key=lambda e: (row[e[1]], e[1], e[0]))
                step = min(10.0, (ih - 12) / max(1, len(lst) - 1)) if len(lst) > 1 else 0.0
                for i, (idx, _other) in enumerate(lst):
                    port[(idx, nid, side)] = pcy[nid] + (i - (len(lst) - 1) / 2) * step
        owners: List[List[Any]] = [[] for _ in range(n_cols)]      # per gap right of a column: who needs a vertical run
        for idx, a, b in cables:
            if kind[idx] == "bracket":                   # only a cable that must go round a box needs a channel
                owners[depth[a]].append(("same", idx))
        gap_w = [max(70, fm.horizontalAdvance("DOWN") + 56, 28 + 18 * len(o)) for o in owners]
        if self._busy[0]:                                # room for the queue bars of the cables that queue or drop in this run
            need = max(fm.horizontalAdvance("100/100") + 14,
                       fm.horizontalAdvance(f"{max(self._most_dropped.values(), default=1)} dropped") + 8) + 28
            for idx, a, b in cables:
                if depth[a] != depth[b] and ({2 * idx, 2 * idx + 1} & self._busy[0]):
                    gap_w[depth[a]] = max(gap_w[depth[a]], need)
        left = [30.0]
        for g in range(n_cols - 1):
            left.append(left[-1] + box_w + gap_w[g])
        for nid in ids:
            places[nid].setX(left[depth[nid]] + box_w / 2)
        paths: Dict[int, List[QPointF]] = {}
        tags: Dict[int, QPointF] = {}
        for idx, a, b in cables:
            gap, same = depth[a], depth[a] == depth[b]
            if kind[idx] == "vertical":                  # straight down the middle from the lower edge of one box to the upper of the next
                up, dn = (a, b) if row[a] < row[b] else (b, a)
                x = places[up].x()
                pts = [QPointF(x, places[up].y() + box_h / 2), QPointF(x, places[dn].y() - box_h / 2)]
                paths[idx] = pts if links[2 * idx]["src"] == up else pts[::-1]
                tags[idx] = QPointF(x, (pts[0].y() + pts[1].y()) / 2)
                continue
            ya, yb = port[(idx, a, "r")], port[(idx, b, "r" if same else "l")]
            xa = places[a].x() + pw[a] / 2                 # cables meet the picture's edge
            xb = places[b].x() + (pw[b] / 2 if same else -pw[b] / 2)
            if not same:                                 # a straight line from port to port: its own path, never on another's
                pts = [QPointF(xa, ya), QPointF(xb, yb)]
            else:
                k = owners[gap].index(("same", idx))
                x = left[gap] + box_w + gap_w[gap] * (k + 1) / (len(owners[gap]) + 1)
                pts = [QPointF(xa, ya), QPointF(x, ya), QPointF(x, yb), QPointF(xb, yb)]
            paths[idx] = pts if links[2 * idx]["src"] == a else pts[::-1]
            seg = max(zip(pts, pts[1:]), key=lambda sg: math.hypot(sg[1].x() - sg[0].x(), sg[1].y() - sg[0].y()))
            half = (fm.horizontalAdvance("DOWN") + 12) / 2 + 4        # where the word DOWN goes: the middle of the longest run,
            lo, hi = left[gap] + box_w + half, left[min(gap + 1, n_cols - 1)] - half if gap + 1 < n_cols else 1e9
            if not same and xb != xa:                    # a straight line: the word sits on it, in the middle of the gap
                gx = min(max((left[gap] + box_w + left[gap + 1]) / 2, lo), max(lo, hi))
                f = min(max((gx - xa) / (xb - xa), 0.0), 1.0)
                tags[idx] = QPointF(gx, ya + f * (yb - ya))
            else:
                tags[idx] = QPointF(min(max((seg[0].x() + seg[1].x()) / 2, lo), max(lo, hi)), (seg[0].y() + seg[1].y()) / 2)
        graph_bottom = top + max(row.values()) * row_step + box_h / 2 + 24
        row_h = fm.height() + 12
        status_top = graph_bottom + fm.height() + 14
        status_w = max(fm.horizontalAdvance(f"{lk['cable']}  active  100000 kbit/s  50 ms  999 waiting  999 dropped")
                       for lk in links[::2])
        width = int(max(left[-1] + box_w + 40, status_w + 40, fm.horizontalAdvance("Cables and queues (both directions)") + 40))
        height = int(status_top + len(cables) * row_h + 16)
        graph_width = int(max(left[-1] + box_w + 40, fm.horizontalAdvance("t = 99999.999 ms  |  Partial mesh  |  99 not transmitted") + 28))
        out = {"places": places, "box_w": box_w, "box_h": box_h, "paths": paths, "tags": tags, "width": width, "height": height,
               "status_top": status_top, "row_h": row_h, "graph_bottom": graph_bottom, "graph_width": graph_width,
               "pic_h": ih, "pic_w": pw}
        self._v2_memo = (key, out)
        return out

    def _v2_zones(self, lay: Dict[str, Any], fm: QFontMetrics) -> Dict[int, Tuple[QRectF, Optional[QRectF], QPointF]]:
        """Where each queueing direction's bar goes on the schema-2 picture: (bar, room for its drop count or None, the
        point of the cable just outside the sending device that the bar is tied to). The
        bar sits at the sending end of the direction's own cable path, on its own side of the cable first (the right of
        its direction of travel), slid along the cable and outwards until it is clear of every device box, the header
        line, the word DOWN, every cable and the bars already placed. Only directions that ever queue or drop in this run
        get one, so the bars never move while the run is replayed. Kept in the cached layout (``lay``)."""
        if "zones" in lay:
            return lay["zones"]
        topo = self.blk["topology"]
        links = topo["links"]
        box_w, box_h = lay["box_w"], lay["box_h"]
        qh = fm.height() + 2
        bh = qh + QUEUE_GAUGE + 2
        half_frame = (fm.height() + 4) / 2 + 2           # a frame box riding its own cable reaches this far to either side
        bounds = QRectF(2, 8 + fm.height() + 4 + 4, lay["graph_width"] - 4, lay["graph_bottom"] - 2 - (8 + fm.height() + 8))
        boxes = {nid: QRectF(c.x() - box_w / 2, c.y() - box_h / 2, box_w, box_h) for nid, c in lay["places"].items()}
        solid: List[QRectF] = [r.adjusted(-1, -1, 1, 1) for r in boxes.values()]
        solid.append(QRectF(14, 8, lay["graph_width"] - 28, fm.height() + 4))      # the header line
        failure = topo.get("scheduled_failure") if self.blk.get("schema_version") == 3 else None
        for k in range(len(links) // 2):                 # the word DOWN, where a cable could be shown down in this run
            lk = links[2 * k]
            if not lk["active"] or (failure and (lk["cable"] == failure.get("cable")
                                                 or failure.get("device") in (lk["src"], lk["dst"]))):
                mid, w = lay["tags"][k], fm.horizontalAdvance("DOWN") + 12
                solid.append(QRectF(mid.x() - w / 2 - 2, mid.y() - fm.height() / 2 - 4, w + 4, fm.height() + 8))
        segments = [(k, a, b) for k, pts in lay["paths"].items() for a, b in zip(pts, pts[1:])]

        def clear(r: QRectF, own: int) -> bool:
            if not bounds.contains(r) or any(r.intersects(o) for o in solid):
                return False
            return all(self._seg_rect_dist(a, b, r) >= (half_frame if k == own else 3.0) for k, a, b in segments)

        zones: Dict[int, Tuple[QRectF, Optional[QRectF], QPointF]] = {}
        taken: List[QRectF] = []
        stuck = 0
        for lid in sorted(self._busy[0]):
            if lid >= len(links):
                continue
            cap = links[lid]["waiting_cap"]
            drops = self._most_dropped.get(lid, 0)
            bw = fm.horizontalAdvance(f"{cap}/{cap}") + 14
            tw = fm.horizontalAdvance(f"{max(drops, 1)} dropped") + 8
            pts = lay["paths"][lid // 2]
            if lid % 2:                                  # the reverse direction walks the cable's path back
                pts = pts[::-1]
            out = boxes[links[lid]["src"]].adjusted(-3, -3, 3, 3)
            for n_, (a, b) in enumerate(zip(pts, pts[1:])):          # the point where the cable leaves its sending device
                length = math.hypot(b.x() - a.x(), b.y() - a.y())
                step = next((t for t in range(0, int(length) + 1)
                             if not out.contains(QPointF(a.x() + (b.x() - a.x()) * t / max(1.0, length),
                                                         a.y() + (b.y() - a.y()) * t / max(1.0, length)))), None)
                if step is not None:
                    pts = [QPointF(a.x() + (b.x() - a.x()) * step / max(1.0, length),
                                   a.y() + (b.y() - a.y()) * step / max(1.0, length))] + pts[n_ + 1:]
                    break
            anchor = pts[0]

            def options(bar: QRectF) -> List[Optional[QRectF]]:
                if not drops:
                    return [None]
                return [QRectF(bar.center().x() - tw / 2, bar.bottom() + 1, tw, qh),
                        QRectF(bar.center().x() - tw / 2, bar.top() - qh - 1, tw, qh),
                        QRectF(bar.right() + 2, bar.top(), tw, qh), QRectF(bar.left() - 2 - tw, bar.top(), tw, qh)]

            def fits(bar: QRectF, txt: Optional[QRectF]) -> bool:
                parts = [bar] + ([txt] if txt is not None else [])
                if not all(clear(r, lid // 2) and not any(r.intersects(o) for o in taken) for r in parts):
                    return False
                near = QPointF(min(max(anchor.x(), bar.left()), bar.right()), min(max(anchor.y(), bar.top()), bar.bottom()))
                return all(self._seg_rect_dist(near, anchor, r) > 0.5 for r in boxes.values())     # the tie crosses no device

            found = None
            first = None
            samples: List[Tuple[QPointF, float, float, float]] = []       # (start of a step, ux, uy, distance along)
            walked = 0.0
            for a, b in zip(pts, pts[1:]):               # points along the path from its sending end
                length = math.hypot(b.x() - a.x(), b.y() - a.y())
                if length < 1.0:
                    continue
                ux, uy = (b.x() - a.x()) / length, (b.y() - a.y()) / length
                for s_ in range(0, int(length) + 1, 8):
                    if walked + s_ <= 260:
                        samples.append((a, ux, uy, s_))
                walked += length
            for side in (1, -1):                         # the direction's own side first, then the other
                for a, ux, uy, s_ in samples:
                    ix, iy = -uy * side, ux * side
                    for extra in (0, 6, 14, 26, 40):
                        d = half_frame + self._support(bw, bh, ix, iy) + extra
                        along = self._support(bw, bh, ux, uy)
                        cx, cy = a.x() + ux * (s_ + along) + ix * d, a.y() + uy * (s_ + along) + iy * d
                        bar = QRectF(cx - bw / 2, cy - bh / 2, bw, bh)
                        for txt in options(bar):
                            first = first or (bar, txt)
                            if fits(bar, txt):
                                found = (bar, txt)
                                break
                        if found:
                            break
                    if found:
                        break
                if found:
                    break
            if found is None:                            # anywhere free on the picture, nearest the sending end first
                cells = [(x_, y_) for y_ in range(int(bounds.top()), int(bounds.bottom() - bh), 6)
                         for x_ in range(int(bounds.left()), int(bounds.right() - bw), 6)]
                cells.sort(key=lambda c: (c[0] + bw / 2 - anchor.x()) ** 2 + (c[1] + bh / 2 - anchor.y()) ** 2)
                for x_, y_ in cells:
                    bar = QRectF(x_, y_, bw, bh)
                    for txt in options(bar):
                        if fits(bar, txt):
                            found = (bar, txt)
                            break
                    if found:
                        break
            if found is None:                            # nowhere is clear: the first try, overlapping something
                stuck += 1
                found = first or (QRectF(anchor.x(), anchor.y(), bw, bh), None)
            zones[lid] = found + (anchor,)
            taken += [r for r in found if r is not None]
        lay["zones"] = zones
        lay["zones_stuck"] = stuck
        return zones

    def _fit_v2_size(self) -> None:
        if self.blk and self.blk.get("schema_version") in (2, 3):
            if self._fit:                                # Fit: the picture is scaled to the view, so it needs no room of its own
                self.setMinimumSize(120, 80)
            else:
                lay = self._v2_layout()
                self.setMinimumSize(lay["width"], lay["height"])

    def set_fit(self, on: bool) -> None:
        """Fit (the whole graph scaled down to the view, never up) or Actual size (the text size as chosen, scrolling)."""
        if on == self._fit:
            return
        self._fit = on
        self._fit_v2_size()
        self._rects = {}
        self._geo = {}
        self.hide_tip()
        self.update()

    def fit_mode(self) -> bool:
        return self._fit

    def _v2_view(self) -> Tuple[float, float]:
        """(scale, left offset in picture pixels) of the schema-2 picture: 1 and 0 at Actual size; at Fit the largest
        uniform scale, never above ``max_scale`` (1 in the tab), at which the graph (without the cable list) shows whole in
        the view, centred sideways."""
        if not self._fit or not self.blk or self.blk.get("schema_version") not in (2, 3):
            return 1.0, 0.0
        lay = self._v2_layout()
        s = min(self.max_scale, self.width() / lay["graph_width"], self.height() / lay["graph_bottom"])
        return s, max(0.0, (self.width() / s - lay["graph_width"]) / 2)

    def _v2_top(self, s: float) -> float:
        """Top offset (picture pixels) of the schema-2 picture: 0 in the tab; centred down in the full-screen view."""
        if not (self.presentation and self._fit and self.blk and self.blk.get("schema_version") in (2, 3)):
            return 0.0
        return max(0.0, (self.height() / s - self._v2_layout()["graph_bottom"]) / 2)

    def _to_logical(self, pos) -> QPointF:
        """A point of the widget (a mouse position) in the picture's own pixels: the paint transform undone."""
        s, ox = self._xf
        return QPointF(pos.x() / s - ox, pos.y() / s - self._oy)

    def _to_device(self, r: QRectF) -> QRectF:
        s, ox = self._xf
        return QRectF((r.x() + ox) * s, (r.y() + self._oy) * s, r.width() * s, r.height() * s)

    def cable_rows(self) -> List[str]:
        """One line per cable (state, speed, delay, queue, drops), the words under the schema-2 graph: painted there at
        Actual size and listed in the collapsible section at Fit."""
        if not self.blk or self.st is None or self.blk.get("schema_version") not in (2, 3):
            return []
        links = self.blk["topology"]["links"]
        rows = []
        for k in range(len(links) // 2):
            lk = links[2 * k]
            q = len(self.st.waiting[2 * k]) + len(self.st.waiting[2 * k + 1])
            drops = self.st.drops[2 * k] + self.st.drops[2 * k + 1]
            rows.append(f"{lk['cable']}  {'active' if self._link_active(lk) else 'DOWN'}  "
                        f"{lk['rate_bps'] / 1000:g} kbit/s  {lk['prop_ns'] / 1e6:g} ms  {q} waiting  {drops} dropped")
        return rows

    def _link_active(self, lk: Dict[str, Any]) -> bool:
        if self.blk and self.blk.get("schema_version") == 3 and self.st and self.st.failed:
            failure = self.blk["topology"]["scheduled_failure"]
            return lk["cable"] != failure["cable"] and failure["device"] not in (lk["src"], lk["dst"])
        return lk["active"]

    def _node_active(self, node: Dict[str, Any]) -> bool:
        if self.blk and self.blk.get("schema_version") == 3 and self.st and self.st.failed:
            return node["id"] != self.blk["topology"]["scheduled_failure"]["device"]
        return node["active"]

    def _node(self, nid: str) -> Optional[Dict[str, Any]]:
        """The topology's record of a device, looked up in the run on show every time."""
        if not self.blk:
            return None
        node = next((n for n in self.blk["topology"]["nodes"] if n.get("id") == nid), None)
        if node is None:
            return None
        return dict(node, active=self._node_active(node)) if self.blk.get("schema_version") in (2, 3) else node

    @staticmethod
    def _node_name(node: Dict[str, Any]) -> str:
        label = node.get("label")
        return label if isinstance(label, str) and label else node["id"]

    def _box_cap(self) -> float:
        """Widest a device box may be: room for every real label, and never so wide that a box leaves the canvas or
        meets its neighbours (a label may be up to 64 characters; longer text is elided, full text in the record)."""
        return max(150.0, 0.3 * self.width())

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        self._rects = {}                                 # positions belong to a size; the next paint lays out again
        self._geo = {}
        self._layout_key = None
        self.hide_tip()

    def _bold(self) -> QFont:
        f = QFont(self.font()); f.setBold(True)
        return f

    def _picture_height(self, fm: QFontMetrics) -> float:
        """Height of a device's picture: PIC_TARGET text lines (about 72 px at 14 pt), less only when the stage runs out
        of room (the text never shrinks; the pictures give way first, a step at a time through ``_pic_scale``, to PIC_MIN
        and, when even that cannot be laid out clear, below it). The two right-hand devices must fit one above the other."""
        room = (self._right_height(fm) - 12 - GAP) / 2 - 2 * fm.height() - 2
        full = min(PIC_TARGET * fm.height(), room, 0.22 * self.width())
        floor = PIC_MIN if self._pic_scale >= 0.7 else float(fm.height())
        return float(max(floor, full * self._pic_scale))

    def _half_width(self, node: Dict[str, Any], fm: QFontMetrics, fmb: QFontMetrics) -> float:
        """Half the width of a device's name and count (its picture is never wider than these at the sizes that matter)."""
        name = fmb.elidedText(self._node_name(node), Qt.ElideRight, int(self._box_cap()))
        return (max(fmb.horizontalAdvance(name) + 6, fm.horizontalAdvance("received 888") + 6)) / 2

    def _clear_of_key(self, cx: float, half: float, fm: QFontMetrics) -> bool:
        """True when a device centred at cx with this half width lies wholly to the right of the key, so it may use the
        canvas down to its bottom edge (the others stop above the key)."""
        return cx - half - GAP >= self._key_rect(fm).right()

    def _right_height(self, fm: QFontMetrics) -> float:
        """Height the two right-hand devices share: the whole canvas when the key stops short of them, else the stage."""
        fmb = QFontMetrics(self._bold())
        W = float(self.width())
        half = 0.0
        for node in self.blk["topology"]["nodes"]:
            if node["id"] in ("rtu", "relay"):
                half = max(half, self._half_width(node, fm, fmb))
        cx = min(max(NODE_POS["rtu"][0] * W, half + 6), W - half - 6)
        return float(self.height()) if self._clear_of_key(cx, half, fm) else float(self._stage_height(fm))

    def _node_rects(self, fm: QFontMetrics) -> Dict[str, QRectF]:
        """Place every device: its picture (image_rect), its bold name (label_rect), its received count (counter_rect,
        none for the switch) and the area that answers the pointer (hit_rect, a few pixels larger than the three
        together). The four rectangles are made together and the whole device is kept on the canvas. Returns each
        device's box (the union of picture, name and count), sized for up to three-digit counts so that nothing
        changes size during a replay."""
        fmb = QFontMetrics(self._bold())
        ih = self._picture_height(fm)
        cap = self._box_cap()
        W = float(self.width())
        geo: Dict[str, Dict[str, QRectF]] = {}
        for node in self.blk["topology"]["nodes"]:
            nid = node["id"]
            asp = self.art.aspect(ASSET_FILES.get(nid)) or DEFAULT_ASPECT
            iw = min(ih * asp, cap)
            name = fmb.elidedText(self._node_name(node), Qt.ElideRight, int(cap))
            lw = fmb.horizontalAdvance(name) + 6
            has_count = nid != "switch"
            cw = fm.horizontalAdvance("received 888") + 6 if has_count else 0.0
            bw = max(iw, lw, cw)
            bh = ih + 2 + fmb.height() + fm.height()          # the same for every device, so same-height pictures line up
            fx, fy = NODE_POS[nid]
            cx = min(max(fx * W, bw / 2 + 6), W - bw / 2 - 6)
            # a device the key does not reach may use the canvas to its bottom edge; the others stop above the key
            H = float(self.height()) if self._clear_of_key(cx, bw / 2, fm) else float(self._stage_height(fm))
            top = min(max(fy * H - bh / 2, 6.0), max(6.0, H - 6 - bh))
            image = QRectF(cx - iw / 2, top, iw, ih)
            label = QRectF(cx - lw / 2, image.bottom() + 2, lw, fmb.height())
            counter = QRectF(cx - cw / 2, label.bottom(), cw, fm.height()) if has_count else QRectF()
            geo[nid] = {"image": image, "label": label, "counter": counter}
        if "rtu" in geo and "relay" in geo:              # the two right-hand devices never overlap, whatever the height
            def box(n):
                return geo[n]["image"].united(geo[n]["label"]).united(geo[n]["counter"])
            over = box("rtu").bottom() + GAP - box("relay").top()
            if over > 0:
                up = min(over / 2, box("rtu").top() - 6)
                for k, dy in (("rtu", -up), ("relay", over - up)):
                    for r in geo[k]:
                        geo[k][r] = geo[k][r].translated(0, dy) if not geo[k][r].isNull() else geo[k][r]
        out = {}
        for nid, g in geo.items():
            b = g["image"].united(g["label"]).united(g["counter"])
            g["hit"] = b.adjusted(-4, -4, 4, 4)
            out[nid] = b
        self._geo = geo
        self._solids = [r for g in geo.values() for r in (g["image"], g["label"], g["counter"]) if not r.isNull()]
        return out

    def _cable(self, lid: int) -> Tuple[QPointF, QPointF]:
        """The visible stretch of a cable's centre line: from just outside one device box to just outside the other,
        leaving room for a frame box at each end."""
        if self._cable_for is not self._geo:               # the memo belongs to one set of device positions
            self._cable_for, self._cable_memo = self._geo, {}
        if lid in self._cable_memo:
            return self._cable_memo[lid]
        found = self._cable_calc(lid)
        self._cable_memo[lid] = found
        return found

    def _cable_calc(self, lid: int) -> Tuple[QPointF, QPointF]:
        lk = self.blk["topology"]["links"][lid]
        a, b = self._pos(lk["src"]), self._pos(lk["dst"])
        dx, dy = b.x() - a.x(), b.y() - a.y()
        m = QFontMetrics(self.font()).height() / 2 + 8

        def out_t(nid: str, sx: float, sy: float) -> float:
            """Fraction of the way to the other end where the cable has left device ``nid`` (the other end lies in the
            direction sx, sy from it): clear of the picture by the margin, and of the name and count where they are in
            the way (to the sides, and below)."""
            g = self._geo.get(nid)
            if g is None:
                return 0.17
            img = g["image"]
            solid = img.united(g["label"]).united(g["counter"])
            hx = solid.width() / 2
            hy = img.height() / 2 if sy <= 0 else solid.bottom() - img.center().y()
            tx = (hx + m) / abs(dx) if dx else float("inf")
            ty = (hy + m) / abs(dy) if dy else float("inf")
            return min(tx, ty)

        t0, t1 = out_t(lk["src"], dx, dy), 1.0 - out_t(lk["dst"], -dx, -dy)
        if t1 - t0 < 0.02:                                 # boxes all but touch: a short lane in the middle of the gap
            mid = (t0 + t1) / 2
            t0, t1 = mid - 0.01, mid + 0.01
        return QPointF(a.x() + dx * t0, a.y() + dy * t0), QPointF(a.x() + dx * t1, a.y() + dy * t1)

    def _lane(self, lid: int) -> Tuple[QPointF, QPointF]:
        """Start and end points of a directed link, offset to its own side of the cable."""
        a, b = self._cable(lid)
        dx, dy = b.x() - a.x(), b.y() - a.y()
        n = max(1.0, (dx * dx + dy * dy) ** 0.5)
        ox, oy = -dy / n * 9, dx / n * 9                 # right-hand side of the direction of travel
        return QPointF(a.x() + ox, a.y() + oy), QPointF(b.x() + ox, b.y() + oy)

    def _outward(self, lid: int) -> Tuple[float, float]:
        """Unit normal of a cable that points away from the middle of the network (upwards on a tie). Cable labels
        go on this side; queue bars go on the other, so the two never meet."""
        a, b = self._cable(lid)
        dx, dy = b.x() - a.x(), b.y() - a.y()
        n = max(1.0, (dx * dx + dy * dy) ** 0.5)
        nx, ny = dy / n, -dx / n
        mid = QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)
        cx = sum(self._pos(k).x() for k in NODE_POS) / len(NODE_POS)
        cy = sum(self._pos(k).y() for k in NODE_POS) / len(NODE_POS)
        away = (mid.x() - cx) * nx + (mid.y() - cy) * ny
        if away < -1e-6 or (abs(away) <= 1e-6 and ny > 0):
            nx, ny = -nx, -ny
        return nx, ny

    @staticmethod
    def _support(w: float, h: float, nx: float, ny: float) -> float:
        """How far a w x h box reaches along the unit direction (nx, ny) from its centre."""
        return w / 2 * abs(nx) + h / 2 * abs(ny)

    def _clear_of_frames(self, fm: QFontMetrics) -> float:
        """Distance from a cable's centre line beyond which no frame box reaches (lanes sit 9 px either side)."""
        return 9 + (fm.height() + 4) / 2 + 4

    def _layout(self, fm: QFontMetrics) -> None:
        """Place everything that stays put during a replay: the device boxes, a waiting bar (and drop count) for each
        direction that ever queues (or drops) in this run, and the cable labels. Each is placed clear of the devices,
        the frame lanes, the key, the clock and everything placed before it. Recomputed only when the run, the size or
        the font changes, so nothing jumps while the replay plays."""
        key = (self._blk_gen, self.width(), self.height(), self.font().key(), fm.height(),
               tuple(sorted(self._busy[0])), tuple(sorted(self._busy[1])))
        if key == self._layout_key:
            return
        self._layout_key = key
        # Pictures shrink, a step at a time, before the clear space gives way; each attempt is a whole new arrangement,
        # and the first with every label and bar in a clear spot is kept (else the one with the fewest left over).
        best = None
        for gap, scale, thorough in ((GAP, 1.0, True), (GAP, 0.7, False), (8, 1.0, True), (8, 0.7, False), (0, 0.7, False)):
            self._gap_now, self._pic_scale = gap, scale
            stuck = self._arrange(fm, thorough)
            if best is None or stuck < best[0]:
                best = (stuck, gap, scale, thorough)
            if not stuck:
                return
        if (self._gap_now, self._pic_scale) != best[1:3]:  # none was clean: keep the one with the fewest left over
            self._gap_now, self._pic_scale = best[1], best[2]
            self._arrange(fm, best[3])

    def _arrange(self, fm: QFontMetrics, thorough: bool = True) -> int:
        """One complete arrangement at the current picture scale; returns how many labels and bars found no clear spot."""
        self._rects = self._node_rects(fm)
        self._rects_size = (self.width(), self.height())
        self._sync_targets()
        base = list(self._solids) + [self._key_rect(fm), self._clock_rect(fm)]      # what is painted, not the empty corners of a box
        links = self.blk["topology"]["links"]
        bs = fm.height() + 4
        badges = [QRectF(self._lane(k)[0].x() - bs / 2, self._lane(k)[0].y() - bs / 2, bs, bs)    # a frame box at rest: at
                  for k in range(len(links))]                                                   # the sending end of its lane

        def rate_text(bps):
            return f"{bps / 1e6:g} Mbit/s" if bps >= 1_000_000 else f"{bps / 1e3:g} kbit/s"

        def build(zones_first: bool, narrow: bool = False, order: Tuple[int, ...] = (0, 2, 4)):
            """One arrangement of the labels and bars; returns (slots, zones, how many had nowhere clear to go).
            ``narrow`` puts every cable label on two lines (the tall, narrow variant first); ``order`` is the order the
            cable labels are placed in (each takes the best spot left, so the order decides whether all of them fit)."""
            taken = list(base)
            slots: List[Tuple[QRectF, str]] = []
            zones: Dict[int, Tuple[QRectF, Optional[QRectF]]] = {}
            self._stuck = 0

            def put(lid: int, parts: List[str], outward: bool) -> None:
                one, two = ", ".join(parts), "\n".join(parts)        # one line if there is room, else two
                variants = [(one, (fm.horizontalAdvance(one) + 8, fm.height() + 2)),
                            (two, (max(fm.horizontalAdvance(t) for t in parts) + 8, fm.height() * len(parts) + 2))]
                if narrow:
                    variants.reverse()
                r, vi = self._place_label(lid, [v[1] for v in variants], outward, taken + badges)
                taken.append(r)
                slots.append((r, variants[vi][0]))

            def labels() -> None:
                for lid in order:                        # the link speed is what 2.2 varies
                    lk, back = links[lid], links[lid + 1]
                    put(lid, [rate_text(lk["rate_bps"]), f"{lk['prop_ns'] / 1e6:g} ms"], True)
                    if back["rate_bps"] != lk["rate_bps"]:       # show both directions when they differ
                        put(lid, ["return", rate_text(back["rate_bps"])], False)

            def bars() -> None:
                for lid in sorted(self._busy[0], key=lambda k: (-self._most_dropped.get(k, 0), k)):
                    bar, txt = self._place_zone(lid, fm, self._most_dropped.get(lid, 0), taken)
                    zones[lid] = (bar, txt)
                    taken.extend([bar] + ([txt] if txt is not None else []))

            for step in ((bars, labels) if zones_first else (labels, bars)):
                step()
            return slots, zones, self._stuck

        best = build(False)                              # labels first: they say what the run varies
        if best[2]:                                      # something had nowhere clear: other label orders, bars first, two-line labels
            tries = [(False, False, o) for o in itertools.permutations((0, 2, 4))][1:] if thorough else []   # every order: costly
            tries += [(True, False, (0, 2, 4)), (False, True, (0, 2, 4)), (True, True, (0, 2, 4))]
            for zones_first, narrow, order in tries:
                other = build(zones_first, narrow, order)
                if other[2] < best[2]:
                    best = other
                if not best[2]:
                    break
        self._slots, self._zones = best[0], best[1]
        return best[2]

    def _place_zone(self, lid: int, fm: QFontMetrics, drops: int,
                    taken: List[QRectF]) -> Tuple[QRectF, Optional[QRectF]]:
        """A waiting bar beside the sending end of a direction's lane (its own side of the cable first, sliding along
        the lane and outwards until clear), with room beside, below or above it for the drop count when that
        direction drops frames in this run (``drops`` is the count reached by the end)."""
        a, b = self._cable(lid)
        dx, dy = b.x() - a.x(), b.y() - a.y()
        n = max(1.0, (dx * dx + dy * dy) ** 0.5)
        ux, uy = dx / n, dy / n
        bw, qh = fm.horizontalAdvance("100/100") + 14, fm.height() + 2
        bh = qh + QUEUE_GAUGE + 2                          # the count on its own capsule, the gauge just under it
        tw = fm.horizontalAdvance(f"{max(drops, 1)} dropped") + 8
        bounds = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        first = None
        sw = self._geo.get("switch")
        if sw is not None and self.blk["topology"]["links"][lid]["src"] == "switch":
            lab = sw["label"]                              # a queue at the switch: just under the switch's name, 6 px clear
            bar = QRectF(lab.center().x() - bw / 2, lab.bottom() + 6, bw, bh)
            under = (bar.center().x() - tw / 2, bar.bottom() + 2)
            spots = [under, (bar.right() + 6, bar.top()), (bar.left() - 6 - tw, bar.top())] if drops else [None]
            for spot in spots:
                txt = QRectF(spot[0], spot[1], tw, qh) if spot else None
                parts = [bar] + ([txt] if txt is not None else [])
                if all(bounds.contains(r) for r in parts) and not any(r.intersects(o) for r in parts for o in taken) \
                        and not any(self._on_a_cable(r, fm) for r in parts):
                    return bar, txt
        for side in (1, -1):                               # the lane's own side (right of travel), then the other
            ix, iy = -uy * side, ux * side
            for more in range(0, int(0.6 * n) + 1, 6):
                for extra in (0, 6, 10, 20, 30):
                    d = self._clear_of_frames(fm) + self._support(bw, bh, ix, iy) + extra
                    along = self._support(bw, bh, ux, uy) + 2 + more
                    cx, cy = a.x() + ux * along + ix * d, a.y() + uy * along + iy * d
                    bar = QRectF(cx - bw / 2, cy - bh / 2, bw, bh)
                    if drops:
                        ahead = (bar.right() + 2, bar.top()) if ux >= 0 else (bar.left() - 2 - tw, bar.top())
                        behind = (bar.left() - 2 - tw, bar.top()) if ux >= 0 else (bar.right() + 2, bar.top())
                        spots = [ahead, behind, (cx - tw / 2, bar.bottom() + 1), (cx - tw / 2, bar.top() - qh - 1)]
                    else:
                        spots = [None]
                    for spot in spots:
                        txt = QRectF(spot[0], spot[1], tw, qh) if spot else None
                        parts = [bar] + ([txt] if txt is not None else [])
                        first = first or (bar, txt)
                        if all(bounds.contains(r) for r in parts) \
                                and not any(r.intersects(o) for r in parts for o in taken) \
                                and not any(self._on_a_cable(r, fm) for r in parts):
                            return bar, txt

        def drop_spots(bar_r: QRectF) -> List[List[QRectF]]:
            if not drops:
                return [[]]
            return [[QRectF(bar_r.right() + 2, bar_r.top(), tw, qh)], [QRectF(bar_r.left() - 2 - tw, bar_r.top(), tw, qh)],
                    [QRectF(bar_r.center().x() - tw / 2, bar_r.bottom() + 1, tw, qh)],
                    [QRectF(bar_r.center().x() - tw / 2, bar_r.top() - qh - 1, tw, qh)]]

        found = self._nearest_free(bw, bh, a, taken, fm, drop_spots)
        if found:
            return found[0], (found[1][0] if found[1] else None)
        bar_only = self._nearest_free(bw, bh, a, taken, fm)             # the count may sit apart from its bar
        if bar_only:
            if not drops:
                return bar_only[0], None
            apart = self._nearest_free(tw, qh, bar_only[0].center(), taken + [bar_only[0]], fm)
            if apart:
                return bar_only[0], apart[0]
        self._stuck += 1                                   # nowhere is clear: the first try, overlapping something
        return first

    def _place_label(self, lid: int, sizes: List[Tuple[float, float]], outward: bool,
                     taken: List[QRectF]) -> Tuple[QRectF, int]:
        """A spot beside the middle of a cable that is at least GAP clear of everything in ``taken`` and of every frame lane. Tries the preferred
        side first (``outward``: away from the middle of the network), sliding along the cable and further out, then
        the other side; each text variant in ``sizes`` (one line, then two) in turn. Returns the rectangle and the
        variant used."""
        fm = QFontMetrics(self.font())
        a, b = self._cable(lid)
        mid = QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)
        nx, ny = self._outward(lid)
        if not outward:
            nx, ny = -nx, -ny
        bounds = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        length = ((b.x() - a.x()) ** 2 + (b.y() - a.y()) ** 2) ** 0.5
        ux, uy = (b.x() - a.x()) / max(1.0, length), (b.y() - a.y()) / max(1.0, length)
        for vi, (w, h) in enumerate(sizes):
            for sx_, sy_ in ((nx, ny), (-nx, -ny)):
                base = self._clear_of_frames(fm) + self._support(w, h, sx_, sy_)
                for shift in (0.0, -0.15, 0.15, -0.3, 0.3):        # the middle of the cable first, then either way
                    ax, ay = mid.x() + ux * shift * length, mid.y() + uy * shift * length
                    for extra in range(0, 100, 6):
                        d = base + extra
                        r = QRectF(ax + sx_ * d - w / 2, ay + sy_ * d - h / 2, w, h)
                        if not bounds.contains(r) or self._on_a_cable(r, fm):
                            break                              # further out leaves the canvas or meets a cable
                        if not any(r.adjusted(-self._gap_now, -self._gap_now, self._gap_now, self._gap_now).intersects(o) for o in taken):
                            return r, vi
        for vi, (w, h) in enumerate(sizes):                    # anywhere free, as near the cable's middle as possible
            found = self._nearest_free(w, h, mid, taken, fm, gap=self._gap_now)
            if found:
                return found[0], vi
        self._stuck += 1
        w, h = sizes[0]                                        # nowhere is clear: nearest spot, kept on the canvas
        d = self._clear_of_frames(fm) + self._support(w, h, nx, ny)
        x = min(max(4.0, mid.x() + nx * d - w / 2), self.width() - w - 4)
        y = min(max(4.0, mid.y() + ny * d - h / 2), self.height() - h - 4)
        return QRectF(x, y, w, h), 0

    @staticmethod
    def _seg_rect_dist(a: QPointF, b: QPointF, r: QRectF) -> float:
        """Shortest distance between the segment a-b and the rectangle r (0 when they touch or cross)."""
        ax, ay, bx, by = a.x(), a.y(), b.x(), b.y()

        def pt_rect(px, py):
            ddx = max(r.left() - px, 0.0, px - r.right())
            ddy = max(r.top() - py, 0.0, py - r.bottom())
            return (ddx * ddx + ddy * ddy) ** 0.5

        def pt_seg(px, py):
            vx, vy = bx - ax, by - ay
            L = vx * vx + vy * vy
            t = 0.0 if L == 0 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L))
            qx, qy = ax + t * vx - px, ay + t * vy - py
            return (qx * qx + qy * qy) ** 0.5

        if r.contains(a) or r.contains(b):
            return 0.0
        corners = [(r.left(), r.top()), (r.right(), r.top()), (r.right(), r.bottom()), (r.left(), r.bottom())]

        def cross(o, p_, q):
            return (p_[0] - o[0]) * (q[1] - o[1]) - (p_[1] - o[1]) * (q[0] - o[0])

        for k in range(4):                                 # does the segment cross an edge of the rectangle?
            c, d = corners[k], corners[(k + 1) % 4]
            d1, d2 = cross(c, d, (ax, ay)), cross(c, d, (bx, by))
            d3, d4 = cross((ax, ay), (bx, by), c), cross((ax, ay), (bx, by), d)
            if d1 * d2 < 0 and d3 * d4 < 0:
                return 0.0
        return min([pt_rect(ax, ay), pt_rect(bx, by)] + [pt_seg(cx, cy) for cx, cy in corners])

    def _on_a_cable(self, r: QRectF, fm: QFontMetrics) -> bool:
        """True if r comes closer to any cable's centre line than the frames on its lanes reach."""
        base = self._clear_of_frames(fm) - 0.5
        half = (fm.height() + 4) / 2
        for lid in (0, 2, 4):
            a, b = self._cable(lid)
            length = math.hypot(b.x() - a.x(), b.y() - a.y()) or 1.0
            reach = 9 + half * (abs(b.x() - a.x()) + abs(b.y() - a.y())) / length + 1   # a slanted cable: the box corner reaches further
            if self._seg_rect_dist(a, b, r) < max(base, reach):
                return True
        return False

    def _nearest_free(self, w: float, h: float, anchor: QPointF, taken: List[QRectF], fm: QFontMetrics,
                      extra: Optional[Callable[[QRectF], List[List[QRectF]]]] = None, gap: float = 0.0):
        """Last resort for a label or a bar: the free spot nearest to ``anchor`` on a 5-pixel grid over the canvas,
        clear of ``taken`` and of every frame lane. ``extra(rect)`` may offer companion rectangles (a drop count) in
        several arrangements; the first arrangement that is also free is used. Returns (rect, companions) or None."""
        bounds = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        left, top = int(bounds.left()), int(bounds.top())
        nx_, ny_ = int((bounds.right() - w) - left) // 5 + 1, int((bounds.bottom() - h) - top) // 5 + 1
        cells = [(i, j) for j in range(max(0, ny_)) for i in range(max(0, nx_))]
        cells.sort(key=lambda c: (left + 5 * c[0] + w / 2 - anchor.x()) ** 2 + (top + 5 * c[1] + h / 2 - anchor.y()) ** 2)   # nearest first
        # a cell (gx, gy) is blocked by a taken rectangle when gx and gy lie strictly inside its box grown by the size and gap
        blocked = set()
        for o in taken:
            i0, i1 = math.floor((o.left() - w - gap - left) / 5) + 1, math.ceil((o.right() + gap - left) / 5) - 1
            j0, j1 = math.floor((o.top() - h - gap - top) / 5) + 1, math.ceil((o.bottom() + gap - top) / 5) - 1
            for j in range(max(0, j0), min(ny_ - 1, j1) + 1):
                for i in range(max(0, i0), min(nx_ - 1, i1) + 1):
                    blocked.add((i, j))
        plain = [(o.left(), o.right(), o.top(), o.bottom()) for o in taken]
        for ci, cj in cells:
            if (ci, cj) in blocked:
                continue
            gx, gy = left + 5 * ci, top + 5 * cj
            r = QRectF(gx, gy, w, h)
            if self._on_a_cable(r, fm):
                continue
            companions: List[QRectF] = []
            if extra is not None:
                for option in extra(r):
                    if all(bounds.contains(c) and not any(c.left() < x1 and c.right() > x0 and c.top() < y1 and c.bottom() > y0
                                                          for x0, x1, y0, y1 in plain)
                           and not self._on_a_cable(c, fm) for c in option):
                        companions = option
                        break
                else:
                    continue
            return r, companions
        return None

    def _clock_rect(self, fm: QFontMetrics) -> QRectF:
        return QRectF(8, 6, fm.horizontalAdvance("t = 0000.000 ms") + 8, fm.height() + 4)

    def _key_cols(self, fm: QFontMetrics) -> Tuple[int, float]:
        """(columns, column width) of the key to the frame boxes: one row along the bottom edge when its four entries
        fit the canvas width, else two by two."""
        s = fm.height() + 4
        col_w = s + 6 + max(fm.horizontalAdvance(PROTO_NAME[k]) for k in PROTO_LETTER) + 14
        return (4 if 4 * col_w <= self.width() - 16 else 2), col_w

    def _key_rect(self, fm: QFontMetrics) -> QRectF:
        """Where the key to the frame boxes is drawn: a single row along the bottom edge (or two by two when the canvas
        is too narrow for one row)."""
        s = fm.height() + 4
        cols, col_w = self._key_cols(fm)
        rows = 4 // cols
        return QRectF(8, self.height() - rows * (s + 4) - 2, cols * col_w, rows * (s + 4))

    def _stage_height(self, fm: QFontMetrics) -> float:
        """Height of the part of the canvas above the key: the devices are placed in it, so none can meet the key."""
        return self._key_rect(fm).top() - 4

    # ---- devices: tooltips, keyboard focus, details (all read-only: nothing here runs the engine, moves the replay
    # or writes a record)
    def _node_at(self, pos) -> Optional[str]:
        """The device under a point, or None. Only answers for a layout made for the canvas's present size."""
        if not self.blk or not self._geo or self._rects_size != (self.width(), self.height()):
            return None
        pt = self._to_logical(QPointF(pos))
        best = None
        for nid, g in self._geo.items():
            if g["hit"].contains(pt):
                d = (g["hit"].center().x() - pt.x()) ** 2 + (g["hit"].center().y() - pt.y()) ** 2
                if best is None or d < best[0]:
                    best = (d, nid)
        return best[1] if best else None

    def tooltip_text(self, nid: str) -> Optional[str]:
        """Plain text for one device, built now from the run on show; None when the run has no such device."""
        node = self._node(nid)
        return "\n".join(x for x in (device_tooltip(node), self._role_line(nid)) if x) if node else None

    def show_tip(self, nid: str) -> None:
        text = self.tooltip_text(nid)
        g = self._geo.get(nid)
        if text is None or g is None:
            self.hide_tip()
            return
        # the text is escaped and kept on its own lines, so no address or label can be read as rich text
        shown = '<div style="white-space:pre">' + html.escape(text) + "</div>"
        hit = self._to_device(g["hit"])
        below = self.mapToGlobal(QPoint(int(hit.center().x()), int(hit.bottom())))
        QToolTip.showText(below - QPoint(0, 8), shown, self, hit.toRect())
        self._tip_node = nid

    def hide_tip(self) -> None:
        if self._tip_node is not None:
            self._tip_node = None
            QToolTip.hideText()

    def _sync_targets(self) -> None:
        """Keep one focusable stand-in over each device's hit area, with its name and address status for screen readers."""
        for nid, t in self._targets.items():
            g = self._geo.get(nid)
            node = self._node(nid)
            if g is None or node is None:
                t.setFocusPolicy(Qt.NoFocus); t.hide()
                continue
            t.setGeometry(self._to_device(g["hit"]).toRect().intersected(self.rect()))
            t.setFocusPolicy(Qt.StrongFocus)
            t.show()
        self._name_targets(self.blk)

    def _name_targets(self, blk) -> None:
        nodes = {n.get("id"): (self._node(n["id"]) if blk is self.blk else n)
                 for n in blk["topology"]["nodes"]} if blk else {}
        for nid, t in self._targets.items():
            node = nodes.get(nid)
            if node is None:
                continue
            lines = device_tooltip(node).split("\n")
            t.setAccessibleName(lines[0])
            t.setAccessibleDescription(", ".join(lines[1:]) + ". Press Enter for details.")

    def _focus_in(self, nid: str) -> None:
        self._focus_node = nid
        parent = self.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                parent.ensureWidgetVisible(self._targets[nid])
                break
            parent = parent.parentWidget()
        self.show_tip(nid)
        self.update()

    def _focus_out(self, nid: str) -> None:
        if self._focus_node == nid:
            self._focus_node = None
            self.hide_tip()
            self.update()

    def show_details(self, nid: str) -> None:
        """A small window with the device's identity, the same facts as the tooltip plus its role."""
        node = self._node(nid)
        if node is None:
            return
        self.hide_tip()
        if self._details is not None:
            self._details.close()
        dlg = QDialog(self)
        dlg.setWindowTitle(self._node_name(node))
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(16, 16, 16, 12); lay.setSpacing(8)
        title = QLabel(self._node_name(node)); title.setFont(self._bold())
        lay.addWidget(title)
        facts = device_tooltip(node).split("\n")[1:]
        for text in [ROLE_TEXT.get(node.get("kind"), "A device on the simulated network.")] + facts + \
                [x for x in (self._role_line(nid),) if x] + [HONESTY_LINE]:
            lab = QLabel(text); lab.setWordWrap(True); lab.setTextFormat(Qt.PlainText)
            lay.addWidget(lab)
        box = QDialogButtonBox(QDialogButtonBox.Close)
        box.rejected.connect(dlg.close)
        lay.addWidget(box)
        dlg.setMinimumWidth(max(320, 24 * QFontMetrics(self.font()).averageCharWidth()))
        dlg.destroyed.connect(lambda _o=None: setattr(self, "_details", None) if self._details is dlg else None)
        self._details = dlg
        dlg.open()

    def event(self, ev):
        t = ev.type()
        if t == QEvent.ToolTip:
            nid = self._node_at(ev.pos())
            if nid:
                self.show_tip(nid)
            else:
                self.hide_tip()
            ev.accept()
            return True
        if t == QEvent.Leave:
            if self._hover is not None:
                self._hover = None
                self.update()
            if self._focus_node is None:
                self.hide_tip()
        elif t in (QEvent.FontChange, QEvent.PaletteChange, QEvent.Hide):
            self.hide_tip()
        return super().event(ev)

    def keyPressEvent(self, ev):  # noqa: N802
        if ev.key() == Qt.Key_Escape and self._tip_node:
            self.hide_tip()
            ev.accept()
            return
        super().keyPressEvent(ev)

    def mouseMoveEvent(self, ev):  # noqa: N802
        nid = self._node_at(ev.position())
        if nid != self._hover:
            self._hover = nid
            self.setCursor(Qt.PointingHandCursor if nid else Qt.ArrowCursor)
            self.update()
        super().mouseMoveEvent(ev)

    def mousePressEvent(self, ev):  # noqa: N802
        for r, fid in self._boxes:                       # frames first: a frame beside a device still selects the frame
            if r.contains(self._to_logical(ev.position())):
                self.selected = fid
                self.on_pick(fid)
                self.update()
                return
        nid = self._node_at(ev.position())
        if nid:
            self.show_details(nid)

    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        self.hide_tip()
        self.update()

    def _frame_box(self, p: QPainter, c: QPointF, fid: int, fm: QFontMetrics) -> None:
        fr = self.blk["frames"][fid]
        letter = PROTO_LETTER.get(fr["protocol"], "?")
        fill, ink = self.theme.protocol_colors(fr["protocol"])
        s = fm.height() + 4
        r = QRectF(c.x() - s / 2, c.y() - s / 2, s, s)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(fill))
        p.drawRoundedRect(r, 3, 3)
        if fid == self.selected:                        # two strokes: one against the box, one against the canvas
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(self.theme.selection_in), 2)); p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 3, 3)
            p.setPen(QPen(QColor(self.theme.selection_out), 2)); p.drawRoundedRect(r.adjusted(-2, -2, 2, 2), 4, 4)
        p.setPen(QColor(ink))
        p.drawText(r, Qt.AlignCenter, letter)
        self._boxes.append((r, fid))

    def _paint_grid(self, p: QPainter) -> None:
        """A faint dot grid and a thin border: the canvas reads as a panel, and nothing meaningful sits on a dot."""
        c = QColor(self.theme.border); c.setAlpha(110)
        p.setPen(QPen(c, 1.4, Qt.SolidLine, Qt.RoundCap))
        for gx in range(24, self.width() - 8, 24):
            for gy in range(24, self.height() - 8, 24):
                p.drawPoint(QPointF(gx, gy))
        p.setPen(QPen(QColor(self.theme.border), 1)); p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5))

    def _paint_devices(self, p: QPainter, fm: QFontMetrics, text: QColor) -> None:
        st, blk = self.st, self.blk
        dpr = self.devicePixelRatioF()
        bold = self._bold()
        for node in blk["topology"]["nodes"]:
            nid = node["id"]
            g = self._geo[nid]
            img = g["image"]
            pm = self.art.scaled(ASSET_FILES.get(nid), int(round(img.width())), int(round(img.height())), dpr)
            if pm is not None:
                p.drawPixmap(QPointF(img.left(), img.top()), pm)
            else:
                self._paint_fallback(p, img, node.get("kind") or nid)
            if nid == self._hover and nid != self._focus_node:        # hovered: a thin outline in the focus blue
                p.setPen(QPen(QColor(self.theme.focus), 1.5)); p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(g["hit"].adjusted(1, 1, -1, -1), 4, 4)
            if nid == self._focus_node:                                # keyboard focus: a firmer outline
                p.setPen(QPen(QColor(self.theme.focus), 3)); p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(g["hit"].adjusted(1.5, 1.5, -1.5, -1.5), 4, 4)
            p.setPen(text)
            p.setFont(bold)
            p.drawText(g["label"], Qt.AlignHCenter | Qt.AlignVCenter,
                       QFontMetrics(bold).elidedText(self._node_name(node), Qt.ElideRight, int(self._box_cap())))
            p.setFont(self.font())
            if not g["counter"].isNull():
                p.drawText(g["counter"], Qt.AlignHCenter | Qt.AlignVCenter, f"received {st.at_node.get(nid, 0)}")

    def _paint_fallback(self, p: QPainter, r: QRectF, kind: str) -> None:
        """A themed panel with a plain line-art glyph, for a device with no picture file (or an unreadable one)."""
        t = self.theme
        p.save()
        p.setPen(QPen(QColor(t.border), FALLBACK_BORDER)); p.setBrush(QColor(t.alt_base))
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), FALLBACK_RADIUS, FALLBACK_RADIUS)
        pen = QPen(QColor(t.cable), max(1.4, r.height() / 36), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.setPen(pen); p.setBrush(Qt.NoBrush)
        self.fallback_drawn[kind] = (FALLBACK_RADIUS, FALLBACK_BORDER, round(pen.widthF(), 3))   # what was used, for the tests

        def X(f): return r.left() + f * r.width()
        def Y(f): return r.top() + f * r.height()
        if kind in ("master", "control"):                            # a console: screen, stand and base
            p.drawRoundedRect(QRectF(X(.2), Y(.18), r.width() * .6, r.height() * .42), 2, 2)
            p.drawLine(QPointF(X(.5), Y(.6)), QPointF(X(.5), Y(.74)))
            p.drawLine(QPointF(X(.34), Y(.78)), QPointF(X(.66), Y(.78)))
            p.drawPolyline([QPointF(X(.27), Y(.46)), QPointF(X(.4), Y(.34)), QPointF(X(.52), Y(.44)), QPointF(X(.73), Y(.26))])
        elif kind == "switch":                                       # a flat box with a row of ports
            p.drawRoundedRect(QRectF(X(.12), Y(.32), r.width() * .76, r.height() * .36), 2, 2)
            for i in range(6):
                p.drawRect(QRectF(X(.2 + i * .105), Y(.47), r.width() * .07, r.height() * .13))
            p.drawPoint(QPointF(X(.2), Y(.39))); p.drawPoint(QPointF(X(.29), Y(.39)))
        elif kind in ("outstation", "rtu"):                          # a box with terminals and an aerial
            p.drawRoundedRect(QRectF(X(.2), Y(.3), r.width() * .6, r.height() * .5), 2, 2)
            for i in range(3):
                p.drawLine(QPointF(X(.3), Y(.42 + i * .12)), QPointF(X(.7), Y(.42 + i * .12)))
            p.drawLine(QPointF(X(.68), Y(.3)), QPointF(X(.68), Y(.14)))
        elif kind in ("ied", "relay"):                               # a relay: dial, needle and two contacts
            p.drawRoundedRect(QRectF(X(.2), Y(.16), r.width() * .6, r.height() * .68), 2, 2)
            c = QPointF(X(.5), Y(.4)); rad = min(r.width(), r.height()) * .17
            p.drawEllipse(c, rad, rad)
            p.drawLine(c, QPointF(c.x() + rad * .6, c.y() - rad * .6))
            for fx in (.34, .66):
                p.drawEllipse(QPointF(X(fx), Y(.7)), r.width() * .03, r.width() * .03)
        else:                                                        # anything else: a plain device
            p.drawRoundedRect(QRectF(X(.25), Y(.28), r.width() * .5, r.height() * .44), 2, 2)
            p.drawEllipse(QPointF(X(.5), Y(.5)), r.width() * .06, r.width() * .06)
        p.restore()

    def _paint_v2(self, p: QPainter, fm: QFontMetrics, text: QColor) -> None:
        """The schema-2 picture: device boxes and orthogonal cables from ``_v2_layout``, and one status row per cable
        underneath. Every state a colour or a dash shows (down, active) is also written as text."""
        lay = self._v2_layout()
        nodes, links = self.blk["topology"]["nodes"], self.blk["topology"]["links"]
        base = self.palette().base().color()
        bold = self._bold()
        box_w, box_h = lay["box_w"], lay["box_h"]
        self._geo, self._rects, self._labels, self._qdrawn, self._label_texts = {}, {}, [], [], []
        self._qtexts = []
        self._role_drawn = {}
        ih, line = lay["pic_h"], fm.height() + 4
        for n in nodes:
            c = lay["places"][n["id"]]
            r = QRectF(c.x() - box_w / 2, c.y() - box_h / 2, box_w, box_h)       # picture, name and state: the whole device
            pw = lay["pic_w"][n["id"]]
            self._rects[n["id"]] = r
            self._geo[n["id"]] = {"image": QRectF(c.x() - pw / 2, r.top() + 4, pw, ih),
                                  "label": QRectF(r.left(), r.top() + 6 + ih, box_w, line),
                                  "counter": QRectF(r.left(), r.top() + 6 + ih + line, box_w, line), "hit": r}
        self._rects_size = (self.width(), self.height())
        self._sync_targets()

        def on_path(lid: int, frac: float) -> QPointF:
            pts = lay["paths"][lid // 2]
            if lid % 2:                                  # a cable's path runs in its first direction; the reverse lane walks it back
                pts = pts[::-1]
            lengths = [math.hypot(b.x() - a.x(), b.y() - a.y()) for a, b in zip(pts, pts[1:])]
            target = sum(lengths) * max(0.12, min(0.88, frac))
            for a, b, length in zip(pts, pts[1:], lengths):
                if target <= length:
                    q = target / max(1.0, length)
                    return QPointF(a.x() + (b.x() - a.x()) * q, a.y() + (b.y() - a.y()) * q)
                target -= length
            return pts[-1]

        for k in range(len(links) // 2):
            lk = links[2 * k]
            active = self._link_active(lk)
            p.setPen(QPen(QColor(self.theme.cable if active else self.theme.drop), 3 if active else 4,
                          Qt.SolidLine if active else Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(lay["paths"][k])
        active_links = [dict(lk, active=self._link_active(lk)) for lk in links]
        flows = {(f["src"], f["dst"]) for f in self.blk["frames"]}
        flows.update((a["src"], a["dst"]) for a in self.blk.get("attempts", []))
        highlighted = {lid // 2 for src, dst in flows for lid in (_v2_route(active_links, src, dst) or [])}
        self._highlighted_cables = set(highlighted)
        for k in sorted(highlighted):
            if self._link_active(links[2 * k]):
                p.setPen(QPen(QColor(self.theme.focus), 5, Qt.DashLine))
                p.drawPolyline(lay["paths"][k])
        for k in range(len(links) // 2):                 # the word DOWN sits on each failed cable, so the dash is not the only sign
            if not self._link_active(links[2 * k]):
                mid = lay["tags"][k]
                w = fm.horizontalAdvance("DOWN") + 12
                r = QRectF(mid.x() - w / 2, mid.y() - fm.height() / 2 - 2, w, fm.height() + 4)
                p.setPen(QPen(QColor(self.theme.drop), 2)); p.setBrush(base)
                p.drawRect(r)
                p.setPen(text)
                p.drawText(r, Qt.AlignCenter, "DOWN")
        self._paint_v2_queues(p, fm, lay, text)
        dpr = self.devicePixelRatioF() * max(1.0, self._xf[0])      # enlarged in the full-screen view: pictures stay sharp
        self._v2_drawn = {}
        for node in nodes:
            nid = node["id"]
            r, g = self._rects[nid], self._geo[nid]
            img = g["image"]
            name = v2_asset(node)
            pm = self.art.scaled(name, int(round(img.width())), int(round(img.height())), dpr)
            if not self._node_active(node):
                p.setOpacity(0.45)                       # a down device is dimmed, outlined with dashes and says DOWN
            if pm is not None:
                p.drawPixmap(QPointF(img.left(), img.top()), pm)
                self._v2_drawn[nid] = name
            else:
                self._paint_fallback(p, img, node.get("kind") or nid)
                self._v2_drawn[nid] = ""
            p.setOpacity(1.0)
            if not self._node_active(node):
                p.setPen(QPen(QColor(self.theme.drop), 3, Qt.DashLine)); p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(r.adjusted(1.5, 1.5, -1.5, -1.5), 8, 8)
            p.setPen(text)
            p.setFont(bold)
            p.drawText(g["label"], Qt.AlignCenter, node["label"])
            p.setFont(self.font())
            status = ("active" if self._node_active(node) else "DOWN") + f"  received {self.st.at_node.get(nid, 0)}"
            p.drawText(g["counter"], Qt.AlignCenter, status)
            role = self.endpoint_role(nid)
            if role:                                     # the chosen From / To device: an outline and the word, not colour alone
                p.setPen(QPen(QColor(self.theme.focus), 2)); p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
                p.setFont(bold)
                badge = QRectF(r.left() + 3, r.top() + 3, QFontMetrics(bold).horizontalAdvance(role) + 10, fm.height() + 2)
                p.setPen(QPen(QColor(self.theme.focus), 1.5)); p.setBrush(base)
                p.drawRect(badge)
                p.setPen(text)
                p.drawText(badge, Qt.AlignCenter, role)
                self._role_drawn[nid] = (role, badge)
                p.setFont(self.font()); p.setBrush(Qt.NoBrush)
            if nid == self._hover and nid != self._focus_node:
                p.setPen(QPen(QColor(self.theme.focus), 1.5)); p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(r.adjusted(-2, -2, 2, 2), 9, 9)
            if nid == self._focus_node:
                p.setPen(QPen(QColor(self.theme.focus), 3)); p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(r.adjusted(-3, -3, 3, 3), 9, 9)
        p.setPen(text)
        cw = lay["graph_width"] if self._fit else self.width()
        p.drawText(QRectF(14, 8, cw - 28, fm.height() + 4), Qt.AlignLeft,
                   f"t = {self.t_ns / 1e6:.3f} ms  |  {PRESET_LABELS.get(self.blk['topology']['preset'], 'Network')}  |  "
                   f"{len(self.blk['attempts'])} not transmitted  |  dashed = route in use")
        if not self._fit:                                # at Fit the cable list is the collapsible section under the picture
            p.setFont(bold)
            p.drawText(QRectF(14, lay["status_top"] - fm.height() - 8, self.width() - 28, fm.height() + 4), Qt.AlignLeft,
                       "Cables and queues (both directions)")
            p.setFont(self.font())
        for k, label in enumerate(self.cable_rows()):
            self._label_texts.append(label)
            if self._fit:
                continue
            rect = QRectF(14, lay["status_top"] + k * lay["row_h"], self.width() - 28, fm.height() + 4)
            p.setPen(text)
            p.drawText(rect, Qt.AlignLeft | Qt.AlignVCenter, label)
            self._labels.append(QRectF(rect.left(), rect.top(), min(rect.width(), fm.horizontalAdvance(label) + 4),
                                       rect.height()))
        for lid, fid in enumerate(self.st.service):
            if fid is not None:
                self._frame_box(p, on_path(lid, .15), fid, fm)
        for fid, lid in self.st.flight.items():
            self._frame_box(p, on_path(lid, self.replay.flight_fraction(fid, lid, self.t_ns)), fid, fm)

    def _paint_v2_queues(self, p: QPainter, fm: QFontMetrics, lay: Dict[str, Any], text: QColor) -> None:
        """A bar for every direction that has frames waiting or has dropped any so far: the count as ``waiting/capacity``
        on a capsule, a fill gauge under it (in the drop colour from 90 % of the capacity, so a nearly full queue stands
        out) and, once it has dropped, ``N dropped`` in the drop colour. Each bar is tied to its direction's sending end."""
        st, links = self.st, self.blk["topology"]["links"]
        self._qdrawn, self._qtexts = [], []
        zones = self._v2_zones(lay, fm)
        qh = fm.height() + 2
        p.setBrush(Qt.NoBrush)
        for lid, (bar, txt, a) in zones.items():
            q, drops, cap = len(st.waiting[lid]), st.drops[lid], links[lid]["waiting_cap"]
            if not (q or drops):
                continue
            near = QPointF(min(max(a.x(), bar.left()), bar.right()), min(max(a.y(), bar.top()), bar.bottom()))
            if (near.x() - a.x()) ** 2 + (near.y() - a.y()) ** 2 > 36:   # tie the bar to its direction's sending end
                p.setPen(QPen(QColor(self.theme.cable), 1, Qt.DotLine))
                p.drawLine(near, a)
            nearly_full = q >= 0.9 * max(1, cap)
            capsule = QRectF(bar.left(), bar.top(), bar.width(), qh)         # the count, never over the fill
            gauge = QRectF(bar.left(), bar.bottom() - QUEUE_GAUGE, bar.width(), QUEUE_GAUGE)
            p.setPen(Qt.NoPen); p.setBrush(QColor(self.theme.queue_capsule))
            p.drawRect(capsule)
            p.setPen(QColor(self.theme.queue_text))
            p.drawText(capsule, Qt.AlignCenter, f"{q}/{cap}")
            p.setPen(Qt.NoPen); p.setBrush(QColor(self.theme.drop if nearly_full else self.theme.queue_fill))
            p.drawRect(QRectF(gauge.left(), gauge.top(), gauge.width() * min(1.0, q / max(1, cap)), gauge.height()))
            p.setPen(QPen(QColor(self.theme.drop) if nearly_full else text, 2 if nearly_full else 1)); p.setBrush(Qt.NoBrush)
            p.drawRect(gauge)
            self._qdrawn.append(bar)
            self._qtexts.append(f"{q}/{cap}")
            if drops:
                txt = txt or QRectF(bar.right() + 2, bar.top(), fm.horizontalAdvance(f"{drops} dropped") + 8, qh)
                p.setPen(QColor(self.theme.drop))
                p.drawText(txt, Qt.AlignCenter, f"{drops} dropped")
                self._qdrawn.append(txt)
                self._qtexts.append(f"{drops} dropped")

    def paintEvent(self, _ev):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        pal = self.palette()
        text, base = pal.windowText().color(), pal.base().color()
        p.fillRect(self.rect(), base)
        self._boxes = []
        self._xf = (1.0, 0.0)
        self._oy = 0.0
        fm = QFontMetrics(p.font())
        self._paint_grid(p)
        if not self.blk or self.st is None:
            p.setPen(text)
            p.drawText(self.rect().adjusted(12, 12, -12, -12), Qt.AlignCenter | Qt.TextWordWrap,
                       "Run a Lab 2 experiment to watch its frames cross the network.")
            return
        if self.blk.get("schema_version") in (2, 3):
            self._xf = self._v2_view()
            self._oy = self._v2_top(self._xf[0])
            p.scale(self._xf[0], self._xf[0])            # Fit: one uniform scale, so text, boxes and cables keep their proportions
            p.translate(self._xf[1], self._oy)
            self._paint_v2(p, fm, text)
            return
        st, blk = self.st, self.blk
        links = blk["topology"]["links"]
        self._layout(fm)
        # cables and their two directions
        for lid, lk in enumerate(links):
            a, b = self._lane(lid)
            p.setPen(QPen(QColor(self.theme.cable), 2))
            p.drawLine(a, b)
            dx, dy = b.x() - a.x(), b.y() - a.y()
            n = max(1.0, (dx * dx + dy * dy) ** 0.5)
            ux, uy = dx / n, dy / n
            tip = QPointF(b.x(), b.y())
            p.drawLine(tip, QPointF(tip.x() - ux * 9 - uy * 5, tip.y() - uy * 9 + ux * 5))
            p.drawLine(tip, QPointF(tip.x() - ux * 9 + uy * 5, tip.y() - uy * 9 - ux * 5))
        # cable labels (rate and delay of the device-to-switch direction)
        p.setPen(text)
        self._labels = [r for r, _t in self._slots]
        for r, t in self._slots:
            p.drawText(r, Qt.AlignCenter, t)
        # queues and drops at the transmitting end of each direction
        self._qdrawn = []
        serving: List[Tuple[QPointF, int]] = []
        for lid in range(len(links)):
            a, _b = self._lane(lid)
            q = len(st.waiting[lid])
            cap = links[lid]["waiting_cap"]
            if q or st.drops[lid]:
                dropped = f"{st.drops[lid]} dropped"
                if lid not in self._zones:                 # not expected (the run's events say which ones queue)
                    self._zones[lid] = self._place_zone(lid, fm, max(1, st.drops[lid]), [])
                bar, txt = self._zones[lid]
                qh = fm.height() + 2
                txt = txt or QRectF(bar.right() + 2, bar.top(), fm.horizontalAdvance(dropped) + 8, qh)
                near = QPointF(min(max(a.x(), bar.left()), bar.right()), min(max(a.y(), bar.top()), bar.bottom()))
                if (near.x() - a.x()) ** 2 + (near.y() - a.y()) ** 2 > 36:   # tie the bar to its lane's sending end
                    p.setPen(QPen(QColor(self.theme.cable), 1, Qt.DotLine))
                    p.drawLine(near, a)
                capsule = QRectF(bar.left(), bar.top(), bar.width(), qh)   # the count, never over the fill
                gauge = QRectF(bar.left(), bar.bottom() - QUEUE_GAUGE, bar.width(), QUEUE_GAUGE)
                p.setPen(Qt.NoPen); p.setBrush(QColor(self.theme.queue_capsule))
                p.drawRect(capsule)
                p.setPen(QColor(self.theme.queue_text))
                p.drawText(capsule, Qt.AlignCenter, f"{q}/{cap}")
                p.setPen(Qt.NoPen); p.setBrush(QColor(self.theme.queue_fill))
                p.drawRect(QRectF(gauge.left(), gauge.top(), gauge.width() * min(1.0, q / max(1, cap)), gauge.height()))
                p.setPen(QPen(text, 1)); p.setBrush(Qt.NoBrush)
                p.drawRect(gauge)
                self._qdrawn.append(bar)
                if st.drops[lid]:
                    p.setPen(QColor(self.theme.drop))
                    p.drawText(txt, Qt.AlignCenter, dropped)
                    self._qdrawn.append(txt)
            if st.service[lid] is not None:
                serving.append((a, st.service[lid]))
        # devices: the pictures, then their names and received counts as real text
        self._paint_devices(p, fm, text)
        # frames being sent, then frames propagating (above the devices, so a frame at a device is never hidden)
        for a, fid in serving:
            self._frame_box(p, a, fid, fm)
        for fid, lid in st.flight.items():
            a, b = self._lane(lid)
            frac = self.replay.flight_fraction(fid, lid, self.t_ns) if self.replay else 0.5
            self._frame_box(p, QPointF(a.x() + (b.x() - a.x()) * frac, a.y() + (b.y() - a.y()) * frac), fid, fm)
        # clock
        p.setPen(text)
        p.drawText(QRectF(8, 6, self.width() - 16, fm.height() + 4), Qt.AlignLeft | Qt.AlignVCenter,
                   f"t = {self.t_ns / 1e6:.3f} ms")
        # key to the frame boxes, along the bottom edge
        key = self._key_rect(fm)
        cols, col_w = self._key_cols(fm)
        s = fm.height() + 4
        for k, (proto, letter) in enumerate(PROTO_LETTER.items()):
            x = key.left() + (k % cols) * col_w
            y = key.top() + (k // cols) * (s + 4)
            r = QRectF(x, y, s, s)
            fill, ink = self.theme.protocol_colors(proto)
            p.setPen(Qt.NoPen); p.setBrush(QColor(fill)); p.drawRoundedRect(r, 3, 3)
            p.setPen(QColor(ink)); p.drawText(r, Qt.AlignCenter, letter)
            p.setPen(text)
            p.drawText(QRectF(x + s + 6, y, col_w - s - 6, s), Qt.AlignLeft | Qt.AlignVCenter, PROTO_NAME[proto])


# ------------------------------------------------------------------------------------------------ panel
SPEEDS = {"0.25x": 0.25, "0.5x": 0.5, "1x": 1.0, "2x": 2.0, "4x": 4.0}
TICK_MS = 40
PLAY_SECONDS = 15.0                                      # 1x plays the whole run in about this long


class _BarHandle(QSplitterHandle):
    """A splitter handle drawn as a bar (darker under the mouse) so it is plain that it can be dragged."""

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pal = self.palette()
        p.setPen(Qt.NoPen)
        p.setBrush(pal.highlight() if self.underMouse() else pal.mid())
        horizontal_bar = self.orientation() == Qt.Vertical          # a vertical splitter has a flat handle between its halves
        w, h = self.width(), self.height()
        r = QRectF(w * 0.2, h / 2 - 2, w * 0.6, 4) if horizontal_bar else QRectF(w / 2 - 2, h * 0.2, 4, h * 0.6)
        p.drawRoundedRect(r, 2, 2)

    def enterEvent(self, ev) -> None:  # noqa: N802
        self.update()
        super().enterEvent(ev)

    def leaveEvent(self, ev) -> None:  # noqa: N802
        self.update()
        super().leaveEvent(ev)


class BarSplitter(QSplitter):
    """The canvas / inspector splitter of Lab 2 and Lab 4, with a visible handle bar."""

    def __init__(self, orientation, name: str) -> None:
        super().__init__(orientation)
        self.setObjectName(name)
        self.setToolTip("Drag the bar to give the canvas or the frame details more room")

    def createHandle(self) -> QSplitterHandle:  # noqa: N802
        return _BarHandle(self.orientation(), self)


def inspector_min_height(tabs: QTabWidget) -> int:
    """The lower area of a roomy window never gets shorter than its tab bar and three lines of text, so nothing clips."""
    return tabs.tabBar().sizeHint().height() + 3 * tabs.fontMetrics().lineSpacing() + 8


class NetworkPanel(QWidget):
    def __init__(self, on_inspect: Optional[Callable[[Dict[str, Any]], None]] = None, mono: Optional[QFont] = None):
        super().__init__()
        self.blk: Optional[Dict[str, Any]] = None
        self.replay: Optional[Replay] = None
        self.index = -1
        self.t_ns = 0.0
        self.frame: Optional[int] = None
        self.on_inspect = on_inspect or (lambda d: None)
        self.theme: Theme = DEFAULT
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.mono = mono or mono_font()
        self.fullscreen: Optional["FullScreenNetwork"] = None      # the full-screen view while it is open

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)               # tight margins: the page must fit a laptop window
        self.header = QLabel("No Lab 2 result yet.")
        self.header.setWordWrap(True)
        self.header.setAccessibleName("Current event, in words")
        self.expand_btn = QPushButton("Expand")           # beside the event line, so the playback row stays as narrow as it was
        self.expand_btn.setAccessibleName("Expand the network to full screen")
        self.expand_btn.setToolTip("Show the network full screen, with the replay controls floating over it. Esc closes it.")
        self.expand_btn.clicked.connect(lambda: self.open_fullscreen())
        top_row = QHBoxLayout()
        top_row.addWidget(self.header, 1)
        top_row.addWidget(self.expand_btn, 0, Qt.AlignTop)
        lay.addLayout(top_row)
        split = BarSplitter(Qt.Vertical, "netSplit")
        top = QWidget(); tl = QVBoxLayout(top); tl.setContentsMargins(0, 0, 0, 0)
        self.canvas = NetworkCanvas(self.select_frame)
        self.view_bar = QWidget()                        # schema 2 only: how the graph is shown, and the cable list at Fit
        vb = QHBoxLayout(self.view_bar); vb.setContentsMargins(0, 0, 0, 0)
        self.fit_btn, self.actual_btn = QPushButton("Fit"), QPushButton("Actual size")
        self.rows_btn = QPushButton("Cables and queues")
        group = QButtonGroup(self.view_bar); group.setExclusive(True)
        for b, name in ((self.fit_btn, "Fit the whole network in the view"),
                        (self.actual_btn, "Actual size, scroll to see all of the network")):
            b.setCheckable(True); b.setAccessibleName(name); group.addButton(b); vb.addWidget(b)
        self.fit_btn.setChecked(True)
        self.rows_btn.setCheckable(True)
        self.rows_btn.setAccessibleName("Show or hide the list of cables and queues")
        vb.addWidget(self.rows_btn)
        vb.addStretch(1)
        self.fit_btn.clicked.connect(lambda: self.set_fit(True))
        self.actual_btn.clicked.connect(lambda: self.set_fit(False))
        self.rows_btn.toggled.connect(lambda _on: self._sync_rows())
        self.view_bar.hide()
        tl.addWidget(self.view_bar)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)        # the canvas draws its own border
        self.scroll.setWidget(self.canvas)
        self.scroll.setAccessibleName("Scrollable network graph")
        tl.addWidget(self.scroll, 1)
        self.rows_view = QPlainTextEdit()                # the cable rows as text, in their own section at Fit
        self.rows_view.setReadOnly(True)
        self.rows_view.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.rows_view.setAccessibleName("Cables and queues, both directions")
        self.rows_view.hide()
        tl.addWidget(self.rows_view)
        row = QHBoxLayout()
        self.first_btn, self.back_btn = QPushButton("|< First"), QPushButton("< Back")
        self.play_btn, self.next_btn, self.last_btn = QPushButton("Play"), QPushButton("Next >"), QPushButton("Last >|")
        for b, fn in ((self.first_btn, lambda: self.go(-1)), (self.back_btn, lambda: self.step(-1)),
                      (self.play_btn, self.toggle_play), (self.next_btn, lambda: self.step(1)),
                      (self.last_btn, lambda: self.go(len(self.blk["events"]) - 1 if self.blk else -1))):
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        tl.addLayout(row)
        srow = QHBoxLayout()
        srow.addWidget(QLabel("Scrub"))
        self.scrub = QSlider(Qt.Horizontal)
        self.scrub.setAccessibleName("Scrub through events")
        self.scrub.valueChanged.connect(lambda v: self.go(v - 1))
        srow.addWidget(self.scrub, 1)
        srow.addWidget(QLabel("Speed"))                  # beside the scrub bar, so the button row stays narrow
        self.speed = QComboBox(); self.speed.addItems(list(SPEEDS)); self.speed.setCurrentText("1x")
        self.speed.setAccessibleName("Playback speed")
        self.speed.currentTextChanged.connect(lambda _t: self.fullscreen.sync_speed() if self.fullscreen else None)
        srow.addWidget(self.speed)
        tl.addLayout(srow)
        split.addWidget(top)

        self.tabs = QTabWidget()
        self.events = QTableView()
        self.event_model = _EventModel()
        self.events.setModel(self.event_model)
        self.events.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.events.setSelectionMode(QAbstractItemView.SingleSelection)
        self.events.verticalHeader().setVisible(False)
        self.events.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        # every column fits its header and values, the last one too (a stretched last column falls back to Qt's 100 px
        # default when the others fill the view, which cut its header); the Role column takes whatever width is left over,
        # so the table fits the panel without a sideways scroll bar, which would also cover the last row
        self.events.horizontalHeader().setStretchLastSection(False)
        self.events.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.events.setTextElideMode(Qt.ElideRight)
        self.events.viewport().installEventFilter(self)     # a narrower table gives up the stretch (see _fit_event_columns)
        self.events.setAccessibleName("Event list")
        self._syncing = False                         # set while the panel itself moves a table's selection
        self.events.selectionModel().currentRowChanged.connect(self._event_row_changed)
        self.tabs.addTab(self.events, "Events")
        insp = QWidget(); il = QVBoxLayout(insp)
        il.setContentsMargins(0, 4, 0, 0); il.setSpacing(4)
        frow = QHBoxLayout()
        frow.addWidget(QLabel("Frame"))
        self.frame_pick = QComboBox(); self.frame_pick.setAccessibleName("Frame to inspect")
        self.frame_pick.currentIndexChanged.connect(lambda i: self.select_frame(i) if i >= 0 and self.blk else None)
        frow.addWidget(self.frame_pick, 1)
        il.addLayout(frow)
        self.frame_info = QLabel(""); self.frame_info.setWordWrap(True)
        il.addWidget(self.frame_info)
        isplit = QSplitter(Qt.Horizontal)
        self.fields = QTableView(); self.field_model = _FieldModel(); self.fields.setModel(self.field_model)
        self.fields.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.fields.setSelectionMode(QAbstractItemView.SingleSelection)
        self.fields.verticalHeader().setVisible(False)
        self.fields.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.fields.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.fields.setTextElideMode(Qt.ElideRight)
        self.fields.setWordWrap(False)
        self.fields.setAccessibleName("Decoded fields")
        self.fields.selectionModel().currentRowChanged.connect(self._field_row_changed)
        isplit.addWidget(self.fields)
        self.hex = QPlainTextEdit(); self.hex.setReadOnly(True); self.hex.setFont(self.mono)
        self.hex.setAccessibleName("Frame bytes in hexadecimal")
        self.hex.setLineWrapMode(QPlainTextEdit.NoWrap)
        isplit.addWidget(self.hex)
        self.hex.setFixedWidth(self._hex_width())        # exactly eight bytes a line; the fields get the rest
        isplit.setStretchFactor(0, 1); isplit.setStretchFactor(1, 0)
        il.addWidget(isplit, 1)
        self._keep_rows()                                       # the canvas takes most of the page (CANVAS_SHARE); these keep five rows
        self.tabs.addTab(insp, "Frame inspector")
        split.addWidget(self.tabs)
        split.setStretchFactor(0, 3); split.setStretchFactor(1, 2)
        split.setSizes([360, 330])
        self.split, self._split_user = split, False       # until the user drags the handle, the canvas keeps its share
        split.splitterMoved.connect(lambda *_: setattr(self, "_split_user", True))
        lay.addWidget(split, 1)
        # Scoped to this panel: the QKD stepper uses the same keys, and two window-wide shortcuts would cancel out.
        for key, fn in ((Qt.Key_Right, lambda: self.step(1)), (Qt.Key_Left, lambda: self.step(-1)),
                        (Qt.Key_Space, self.toggle_play)):
            sc = QShortcut(QKeySequence(key), self, activated=fn)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self._set_enabled(False)

    def set_fit(self, on: bool) -> None:
        self.canvas.set_fit(on)
        (self.fit_btn if on else self.actual_btn).setChecked(True)
        self._sync_rows()

    def open_fullscreen(self, full: bool = True) -> Optional["FullScreenNetwork"]:
        """Open the network in its own full-screen window (the one already open if there is one), sharing this panel's
        replay. ``full=False`` shows it as an ordinary window (the self-test sizes it)."""
        if not self.blk or self.replay is None:
            return None
        if self.fullscreen is None:
            self.fullscreen = FullScreenNetwork(self)
            self.fullscreen.show_view(full)
        else:
            self.fullscreen.raise_()
            self.fullscreen.activateWindow()
        return self.fullscreen

    def _fullscreen_closed(self, view: "FullScreenNetwork") -> None:
        if self.fullscreen is view:
            self.fullscreen = None
        self.expand_btn.setFocus()                       # back where the student pressed Expand
        win = self.window()
        win.raise_()
        win.activateWindow()

    def _sync_rows(self) -> None:
        """The bar and the collapsible cable list follow the run on show: only schema 2 has them, and the list is a
        separate section only at Fit (at Actual size the canvas paints it under the graph)."""
        v2 = bool(self.blk and self.blk.get("schema_version") in (2, 3))
        self.view_bar.setVisible(v2)
        show = v2 and self.canvas.fit_mode()
        self.rows_btn.setVisible(show)
        self.rows_view.setVisible(show and self.rows_btn.isChecked())
        if show and self.rows_btn.isChecked():
            rows = self.canvas.cable_rows()
            self.rows_view.setPlainText("\n".join(rows))
            self.rows_view.setFixedHeight(min(len(rows), 6) * self.rows_view.fontMetrics().lineSpacing() + 16)

    CANVAS_SHARE_V2 = 0.60                               # a schema-2 graph is bigger, so it gets more of the split by default
    CANVAS_SHARE = 0.50                                  # the canvas gets at least this share of the tab's split area by default
    FOCUS_INSPECTOR_SHARE = 0.50                           # in Focus view the frame inspector gets half of the split

    def set_roomy(self, roomy: bool) -> None:
        """Focus view has the whole window: the inspector keeps three lines or more and half of the split."""
        self._roomy = roomy
        self.tabs.setMinimumHeight(inspector_min_height(self.tabs) if roomy else 0)
        self._split_user = False
        QTimer.singleShot(0, self._default_split)

    def _default_split(self) -> None:
        """Give the canvas CANVAS_SHARE of the splitter's height (the rest goes to the events and the frame inspector);
        stops once the user has moved the handle."""
        if self._split_user or self.height() < 100:
            return
        lay = self.split.widget(0).layout()
        extra = self.first_btn.sizeHint().height() + self.scrub.sizeHint().height() + 2 * lay.spacing()   # the rows under the canvas
        total = self.split.height()
        v2 = bool(self.blk and self.blk.get("schema_version") in (2, 3))
        if getattr(self, "_roomy", False):
            top = total - int(self.FOCUS_INSPECTOR_SHARE * total)      # Focus view: the inspector gets its share of the whole split
        else:
            top = int((self.CANVAS_SHARE_V2 if v2 else self.CANVAS_SHARE) * total) + extra
        top = max(self.split.widget(0).minimumSizeHint().height(), min(top, total - max(self.tabs.minimumHeight(), self.tabs.minimumSizeHint().height())))
        if self.split.sizes()[0] != top:
            self.split.setSizes([top, max(0, total - top)])

    def resizeEvent(self, ev) -> None:  # noqa: N802
        super().resizeEvent(ev)
        QTimer.singleShot(0, self._default_split)          # after the layout has given the splitter its new height

    def showEvent(self, ev) -> None:  # noqa: N802
        super().showEvent(ev)
        QTimer.singleShot(0, self._default_split)

    def eventFilter(self, obj, ev) -> bool:  # noqa: N802
        if obj is self.events.viewport() and ev.type() == QEvent.Resize:
            QTimer.singleShot(0, self._fit_event_columns)
        return super().eventFilter(obj, ev)

    def _fit_event_columns(self) -> None:
        """The Role column stretches to fill the table, but never below its title: when the other columns leave it less
        than that (a long 2.2 run in a narrow window), it keeps exactly its title's width, its values are elided, and the
        table scrolls sideways a little."""
        hh, model = self.events.horizontalHeader(), self.event_model
        need = hh.sectionSizeFromContents(4).width()
        others = sum(hh.sectionSize(c) for c in range(model.columnCount()) if c != 4)
        mode = QHeaderView.Stretch if self.events.viewport().width() - others >= need else QHeaderView.Interactive
        if hh.sectionResizeMode(4) != mode:
            hh.setSectionResizeMode(4, mode)
        if mode == QHeaderView.Interactive and hh.sectionSize(4) != need:
            hh.resizeSection(4, need)

    def _hex_width(self) -> int:
        return QFontMetrics(self.mono).horizontalAdvance("0" * (6 + 3 * HEX_PER_LINE)) + 36

    def _keep_rows(self) -> None:
        """The events, the decoded fields and the bytes each keep five readable rows (the page scrolls, and the user can still
        drag the handle). Measured from each view's own font, so a text size change is followed."""
        for view in (self.events, self.fields, self.hex):
            view.setMinimumHeight(5 * (view.fontMetrics().lineSpacing() + 6) + 8)

    def set_mono(self, mono: QFont) -> None:
        """The text size changed: the hex view's font and width, the field columns and the canvas layout are measured
        again. The replay, the chosen frame and field and the hex highlight stay as they are."""
        self.mono = mono
        self.hex.setFont(mono)
        self.hex.setFixedWidth(self._hex_width())
        self._keep_rows()
        if self.frame is not None:
            self._fit_field_columns()
        self.canvas.relayout()
        if self.fullscreen is not None:
            self.fullscreen.refresh_look()

    # ---- keyboard and mouse selection in the two tables (arrow keys work the same as clicks)
    def _event_row_changed(self, cur, _prev) -> None:
        if not self._syncing and cur.isValid():
            self.pause()
            self.go(cur.row(), from_table=True)

    def _field_row_changed(self, cur, _prev) -> None:
        if not self._syncing and cur.isValid():
            self.select_field(cur.row())

    # ---- data
    def set_block(self, blk: Dict[str, Any], endpoints: Optional[Tuple[Any, Any]] = None) -> None:
        """Validate first; raise NetworkBlockError (the caller shows the reason and keeps the static views).
        ``endpoints`` = (From device ids, To device ids) of the run, marked on the picture; without it the block's own
        ``selected_endpoints`` (a run whose From and To were chosen) is used."""
        validate_block(blk)
        self.pause()
        if endpoints is None:
            sel = blk.get("selected_endpoints")
            ok = isinstance(sel, dict) and isinstance(sel.get("from"), str) and isinstance(sel.get("to"), str)
            endpoints = ((sel["from"],), (sel["to"],)) if ok else ((), ())
        self.canvas.set_endpoints(*endpoints)
        self.blk = blk
        self.replay = Replay(blk)
        if blk["schema_version"] == 1:
            self.canvas._fit_height()
        self.event_model.set_block(blk)
        self._fit_event_columns()
        self.frame_pick.blockSignals(True)
        self.frame_pick.clear()
        for fr in blk["frames"]:
            b = blk["byte_store"][fr["byte_id"]]
            self.frame_pick.addItem(f"{fr['id'] + 1}. {fr['role']} ({b['length']} bytes)")
        self.frame_pick.setCurrentIndex(-1)
        self.frame_pick.blockSignals(False)
        self.scrub.blockSignals(True)
        self.scrub.setRange(0, len(blk["events"]))
        self.scrub.blockSignals(False)
        self._set_enabled(True)
        self.frame = None
        self.field_model.set_rows([])
        self.hex.setPlainText("")
        self.frame_info.setText(" ".join(x for x in (
            "Pick a frame (click a box on the network, a row in Events, or the list above)." if blk["frames"] else
            "This run sent no frame.", attempts_text(blk)) if x))
        self.frame_info.setToolTip("")
        if blk["schema_version"] in (2, 3):
            self.canvas._fit_v2_size()
        QTimer.singleShot(0, self._default_split)
        self.go(-1)

    def clear(self) -> None:
        self.pause()
        if self.fullscreen is not None:
            self.fullscreen.close()                      # nothing left to show
        self.blk = self.replay = None
        self.index, self.t_ns, self.frame = -1, 0.0, None
        self.event_model.set_block(None)
        self.field_model.set_rows([])
        self.frame_pick.clear()
        self.hex.setPlainText("")
        self.frame_info.setText("")
        self.frame_info.setToolTip("")
        self.header.setText("No Lab 2 result yet.")
        self.canvas.clear()
        self.canvas._fit_height()
        self._sync_rows()
        self._set_enabled(False)

    def _set_enabled(self, on: bool) -> None:
        for w in (self.first_btn, self.back_btn, self.play_btn, self.next_btn, self.last_btn, self.scrub, self.speed,
                  self.frame_pick, self.expand_btn):
            w.setEnabled(on)

    # ---- navigation (pure reads)
    def go(self, i: int, t_ns: Optional[float] = None, from_table: bool = False) -> None:
        if not self.blk:
            return
        n = len(self.blk["events"])
        i = max(-1, min(n - 1, int(i)))
        self.index = i
        self.t_ns = t_ns if t_ns is not None else (self.blk["events"][i]["t_ns"] if i >= 0 else 0.0)
        st = self.replay.state(i)
        self.canvas.show_state(self.blk, self.replay, st, self.t_ns)
        if self.scrub.value() != i + 1:
            self.scrub.blockSignals(True); self.scrub.setValue(i + 1); self.scrub.blockSignals(False)
        if i >= 0:
            self.header.setText(" ".join(t for t in (describe_event(self.blk, i), busiest_queue_text(self.blk, st)) if t))
            if t_ns is None and not from_table:
                self._syncing = True
                self.events.selectRow(i)
                self._syncing = False
        else:
            suppressed = len(self.blk.get("attempts", []))
            suffix = f" {suppressed} application attempt(s) not transmitted." if suppressed else ""
            self.header.setText(f"Start: nothing sent yet. {n} events in this run; press Next or Play.{suffix}")
        self._sync_rows()
        if self.fullscreen is not None:
            self.fullscreen.refresh(st)

    def step(self, d: int) -> None:
        self.pause()
        self.go(self.index + d)

    def toggle_play(self) -> None:
        if self.timer.isActive():
            self.pause()
            return
        if not self.blk or not self.blk["events"]:
            return
        if self.index >= len(self.blk["events"]) - 1:
            self.go(-1)
        self.timer.start(TICK_MS)
        self.play_btn.setText("Pause")
        if self.fullscreen is not None:
            self.fullscreen.sync_play()

    def pause(self) -> None:
        self.timer.stop()
        self.play_btn.setText("Play")
        if self.fullscreen is not None:
            self.fullscreen.sync_play()

    def _tick(self) -> None:
        dur = max(1, self.blk["duration_ns"])
        rate = dur / PLAY_SECONDS * SPEEDS[self.speed.currentText()]      # simulated ns per real second
        t = self.t_ns + rate * TICK_MS / 1000.0
        if t >= dur:
            self.pause()
            self.go(len(self.blk["events"]) - 1)
            return
        self.go(self.replay.index_at_time(t), t_ns=t)

    # ---- inspection
    def select_frame(self, fid: int) -> None:
        if not self.blk or not 0 <= fid < len(self.blk["frames"]):
            return
        self.frame = fid
        self.canvas.selected = fid
        self.canvas.update()
        if self.fullscreen is not None:
            self.fullscreen.canvas.selected = fid
            self.fullscreen.canvas.update()
        if self.frame_pick.currentIndex() != fid:
            self.frame_pick.blockSignals(True); self.frame_pick.setCurrentIndex(fid); self.frame_pick.blockSignals(False)
        fr = self.blk["frames"][fid]
        b = self.blk["byte_store"][fr["byte_id"]]
        status = "decoded" if b.get("parse") == "ok" else f"could not be decoded: {b.get('error')}"
        layers = " / ".join(b.get("layers") or [])
        route = ""
        if self.blk["schema_version"] in (2, 3):
            route = f" Route: {_route_words(self.blk, fr['src'], fr['route'])}."
        summary = (f"Frame {fid + 1}: {fr['role']}, {device_name(self.blk, fr['src'])} to {device_name(self.blk, fr['dst'])}, "
                   f"{b['length']} bytes, {status}.{route} "
                   f"{b.get('summary') or ''}").strip()
        self.frame_info.setText(summary)                 # replaced by the chosen field's reading when a field is picked
        self.frame_info.setToolTip(summary + (f"\nLayers, outermost first: {layers}" if layers else ""))
        self._syncing = True
        self.field_model.set_rows(b["fields"])
        self._syncing = False
        self._fit_field_columns()
        self._show_hex(b["hex"], None)
        self.tabs.setCurrentIndex(1)

    def _fit_field_columns(self) -> None:
        self.fields.resizeColumnsToContents()            # then keep long names from pushing Value out of sight;
        fmf = self.fields.fontMetrics()                  # every cell has its full text as a tooltip
        for col, cap in ((0, fmf.horizontalAdvance("DNP3 application") + 16),
                         (1, fmf.horizontalAdvance("Destination address") + 16)):
            self.fields.setColumnWidth(col, min(self.fields.columnWidth(col), cap))

    def select_field(self, row: int) -> None:
        if self.frame is None:
            return
        fr = self.blk["frames"][self.frame]
        b = self.blk["byte_store"][fr["byte_id"]]
        if not 0 <= row < len(b["fields"]):
            return
        f = b["fields"][row]
        if f[4] <= 0:
            span = f"no bytes of its own (at offset {f[3]} of {b['length']})"
        elif f[4] == 1:
            span = f"byte {f[3]} of {b['length']}"
        else:
            span = f"bytes {f[3]} to {f[3] + f[4] - 1} of {b['length']}"
        self.frame_info.setText(f"{f[1]} ({f[0]}) = {f[2]}, {span}")
        self._show_hex(b["hex"], (f[3], f[4]))
        self.on_inspect({"frame": self.frame, "role": fr["role"], "protocol": fr["protocol"], "layer": f[0],
                         "field": f[1], "value": f[2], "offset": f[3], "length": f[4], "byte_id": fr["byte_id"]})

    def set_theme(self, theme: Theme) -> None:
        """New colors only: the replay, the chosen frame and field, and the hex text are left exactly as they are."""
        self.theme = theme
        self.canvas.set_theme(theme)
        self.play_btn.setStyleSheet(theme.primary_css(py=3))
        if self.fullscreen is not None:
            self.fullscreen.set_theme(theme)
        sels = self.hex.extraSelections()
        if sels:                                         # recolor the highlighted bytes in place
            fmt = self._hex_format()
            for sel in sels:
                sel.format = fmt
            self.hex.setExtraSelections(sels)

    def _hex_format(self) -> QTextCharFormat:
        fmt = QTextCharFormat()
        fmt.setBackground(QColor(self.theme.hex_fill))
        fmt.setForeground(QColor(self.theme.hex_text))
        return fmt

    def _show_hex(self, hx: str, span: Optional[Tuple[int, int]]) -> None:
        data = bytes.fromhex(hx)
        lines = []
        for off in range(0, len(data), HEX_PER_LINE):     # decimal offsets, matching the Bytes column
            chunk = data[off:off + HEX_PER_LINE]
            lines.append(f"{off:4d}  " + " ".join(f"{x:02x}" for x in chunk))
        self.hex.setPlainText("\n".join(lines))
        if span is None or span[1] <= 0:
            self.hex.setExtraSelections([])
            return
        sels = []
        fmt = self._hex_format()
        for k in range(span[0], span[0] + span[1]):
            line, col = divmod(k, HEX_PER_LINE)
            start = self.hex.document().findBlockByNumber(line).position() + 6 + col * 3
            cur = QTextCursor(self.hex.document())
            cur.setPosition(start); cur.setPosition(start + 2, QTextCursor.KeepAnchor)
            sel = QTextEdit.ExtraSelection(); sel.cursor = cur; sel.format = fmt
            sels.append(sel)
        self.hex.setExtraSelections(sels)
        if sels:                                         # scroll to the field without selecting (a selection would
            at = QTextCursor(self.hex.document())        # paint its first byte in the selection color instead)
            at.setPosition(sels[0].cursor.selectionStart())
            self.hex.setTextCursor(at)
            self.hex.ensureCursorVisible()


# ------------------------------------------------------------------------------------------------ full screen
FULLSCREEN_MAX_SCALE = 2.5                                # the full-screen view enlarges the picture up to this much (the tab never does)
BAR_ALPHA = 236                                           # the floating controls' background: about 92 % opaque


class _Scrub(QSlider):
    """The scrub bar, with a mark at the moment of the live failure (a line and a triangle, never colour alone: the
    failure line next to it says the same in words)."""

    def __init__(self):
        super().__init__(Qt.Horizontal)
        self.mark: Optional[int] = None                  # slider value just after the failure event, None without a failure
        self.mark_color = QColor(DEFAULT.drop)           # the theme's failure color; set_theme sets it again

    def paintEvent(self, ev):  # noqa: N802
        super().paintEvent(ev)
        if self.mark is None or self.maximum() <= self.minimum():
            return
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self)
        handle = self.style().subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, self)
        span = max(1, groove.width() - handle.width())
        x = groove.left() + handle.width() / 2 + QStyle.sliderPositionFromValue(self.minimum(), self.maximum(), self.mark, span)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        tri = QPolygonF([QPointF(x - 6, 0), QPointF(x + 6, 0), QPointF(x, 9)])
        p.setPen(QPen(self.palette().base().color(), 1)); p.setBrush(self.mark_color)
        p.drawPolygon(tri)
        p.setPen(QPen(self.palette().base().color(), 5)); p.drawLine(QPointF(x, 9), QPointF(x, self.height()))
        p.setPen(QPen(self.mark_color, 3)); p.drawLine(QPointF(x, 9), QPointF(x, self.height()))


class _FloatingBar(QFrame):
    """The panel that floats over the full-screen view: a rounded, semi-transparent surface in the theme's colours."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.fill = QColor(DEFAULT.window)
        self.edge = QColor(DEFAULT.border)

    def paintEvent(self, _ev):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(QPen(self.edge, 1)); p.setBrush(self.fill)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 10, 10)


class FullScreenNetwork(QWidget):
    """The network in its own full-screen window. It shows the panel's own replay (position, play state, speed and the
    chosen frame are the panel's; this window only asks the panel to change them and shows what the panel says), drawn
    by a second ``NetworkCanvas`` on the same code as the tab's, enlarged to fill the screen. The replay controls float
    over the bottom of the view; the canvas stops above them, so they never hide a device. Keys: Space play or pause,
    Left and Right step, Home and End first and last, Esc closes. A click on a device opens its details."""

    MARGIN = 14

    def __init__(self, panel: "NetworkPanel"):
        super().__init__(panel.window(), Qt.Window)
        self.panel = panel
        self.setWindowTitle("Network, full screen")
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setAccessibleName("Network, full screen")
        self.canvas = NetworkCanvas(panel.select_frame, art=panel.canvas.art)     # the same pictures, decoded once
        self.canvas.setParent(self)
        self.canvas.presentation = True
        self.canvas.max_scale = FULLSCREEN_MAX_SCALE
        self.canvas.setMinimumSize(0, 0)
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self.canvas.setAccessibleName("Network animation, full screen")
        self.bar = _FloatingBar(self)
        self.bar.setAccessibleName("Replay controls")
        lay = QVBoxLayout(self.bar)
        lay.setContentsMargins(16, 10, 16, 10); lay.setSpacing(6)
        self.event_line = QLabel(""); self.event_line.setWordWrap(True)
        self.event_line.setAccessibleName("Current event, in words")
        self.failure_line = QLabel(""); self.failure_line.setWordWrap(True)
        self.failure_line.setAccessibleName("Failure")
        self.route_line = QLabel(""); self.route_line.setWordWrap(True)
        self.route_line.setAccessibleName("Route before and after the failure")
        for lab in (self.event_line, self.failure_line, self.route_line):
            lab.setTextFormat(Qt.PlainText)
            lay.addWidget(lab)
        row = QHBoxLayout(); row.setSpacing(6)
        self.first_btn, self.back_btn = QPushButton("|< First"), QPushButton("< Back")
        self.play_btn, self.next_btn, self.last_btn = QPushButton("Play"), QPushButton("Next >"), QPushButton("Last >|")
        for b, name, fn in ((self.first_btn, "Go to the start of the run (Home)", lambda: panel.go(-1)),
                            (self.back_btn, "Back one event (Left arrow)", lambda: panel.step(-1)),
                            (self.play_btn, "Play or pause the replay (Space)", panel.toggle_play),
                            (self.next_btn, "Next event (Right arrow)", lambda: panel.step(1)),
                            (self.last_btn, "Go to the end of the run (End)", self._go_last)):
            b.setAccessibleName(name); b.clicked.connect(fn); row.addWidget(b)
        row.addSpacing(12)
        row.addWidget(QLabel("Speed"))
        self.speed = QComboBox(); self.speed.addItems(list(SPEEDS))
        self.speed.setAccessibleName("Playback speed")
        self.speed.currentTextChanged.connect(self._speed_chosen)
        row.addWidget(self.speed)
        row.addStretch(1)
        self.close_btn = QPushButton("Close")
        self.close_btn.setAccessibleName("Close the full-screen view (Esc)")
        self.close_btn.clicked.connect(self.close)
        row.addWidget(self.close_btn)
        lay.addLayout(row)
        srow = QHBoxLayout()
        self.scrub_label = QLabel("Scrub")
        srow.addWidget(self.scrub_label)
        self.scrub = _Scrub()
        self.scrub.setAccessibleName("Scrub through events")
        self.scrub.valueChanged.connect(lambda v: panel.go(v - 1))
        srow.addWidget(self.scrub, 1)
        lay.addLayout(srow)
        order = [self.first_btn, self.back_btn, self.play_btn, self.next_btn, self.last_btn, self.speed, self.close_btn,
                 self.scrub, self.canvas]                 # the order the eye reads them in
        for a, b in zip(order, order[1:]):
            QWidget.setTabOrder(a, b)
        # Scoped to this window, like the panel's own keys; a device that has keyboard focus keeps Space (its details).
        for key, fn in ((Qt.Key_Space, panel.toggle_play), (Qt.Key_Left, lambda: panel.step(-1)),
                        (Qt.Key_Right, lambda: panel.step(1)), (Qt.Key_Home, lambda: panel.go(-1)),
                        (Qt.Key_End, self._go_last), (Qt.Key_Escape, self.close)):
            sc = QShortcut(QKeySequence(key), self, activated=fn)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
        self.set_theme(panel.theme)
        self.refresh_look()
        self.sync_speed()

    # ---- showing
    def show_view(self, full: bool = True) -> None:
        self.refresh()
        if full:
            self.showFullScreen()
        else:
            self.resize(1280, 800)
            self.show()
        self._place()
        self.canvas.setFocus()
        self.raise_()
        self.activateWindow()

    def reserved_height(self) -> int:
        """Height of the strip under the canvas that the floating controls use: the canvas never extends into it."""
        return self.height() - self.canvas.height()

    def _place(self) -> None:
        w, h, m = self.width(), self.height(), self.MARGIN
        bw = max(120, min(w - 2 * m, max(720, 80 * self.fontMetrics().averageCharWidth())))
        lay = self.bar.layout()
        lay.activate()
        bh = lay.totalHeightForWidth(bw)
        if bh <= 0:
            bh = lay.sizeHint().height()
        bh = min(bh, max(40, h - 2 * m - 80))
        self.bar.setGeometry((w - bw) // 2, h - m - bh, bw, bh)
        self.canvas.setGeometry(0, 0, w, max(1, h - bh - 2 * m))
        self.bar.raise_()

    def resizeEvent(self, ev) -> None:  # noqa: N802
        super().resizeEvent(ev)
        self._place()

    def paintEvent(self, _ev) -> None:  # noqa: N802
        QPainter(self).fillRect(self.rect(), self.palette().base())     # under the controls the surface matches the canvas

    def closeEvent(self, ev) -> None:  # noqa: N802
        self.canvas.hide_tip()
        super().closeEvent(ev)
        self.panel._fullscreen_closed(self)

    # ---- what the panel says
    def _go_last(self) -> None:
        if self.panel.blk:
            self.panel.go(len(self.panel.blk["events"]) - 1)

    def refresh(self, st: Optional[State] = None) -> None:
        """Show the panel's replay as it is now. Called by the panel after every move."""
        p = self.panel
        if not p.blk or p.replay is None:
            self.close()
            return
        cv = self.canvas
        if cv.endpoints != p.canvas.endpoints:
            cv.set_endpoints(*p.canvas.endpoints)
        cv.selected = p.canvas.selected
        cv.show_state(p.blk, p.replay, st if st is not None else p.replay.state(p.index), p.t_ns)
        n = len(p.blk["events"])
        for lab, text in ((self.event_line, p.header.text()), (self.failure_line, failure_text(p.blk, p.index)),
                          (self.route_line, route_text(p.blk, p.index))):
            if lab.text() != text:
                lab.setText(text)
            lab.setVisible(bool(text))
        self.scrub.blockSignals(True)
        self.scrub.setRange(0, n)
        self.scrub.setValue(p.index + 1)
        at = next((i for i, e in enumerate(p.blk["events"]) if e["kind"] in ("cable_failed", "device_failed")), None)
        self.scrub.mark = None if at is None or p.blk.get("schema_version") != 3 else at + 1
        self.scrub.setAccessibleDescription("" if self.scrub.mark is None else
                                            f"The failure happens at event {self.scrub.mark}.")
        self.scrub.blockSignals(False)
        self.scrub.update()
        self.sync_play()
        self._place()

    def sync_play(self) -> None:
        self.play_btn.setText(self.panel.play_btn.text())

    def sync_speed(self) -> None:
        if self.speed.currentText() != self.panel.speed.currentText():
            self.speed.blockSignals(True)
            self.speed.setCurrentText(self.panel.speed.currentText())
            self.speed.blockSignals(False)

    def _speed_chosen(self, text: str) -> None:
        if self.panel.speed.currentText() != text:
            self.panel.speed.setCurrentText(text)

    # ---- look: the app's theme and text size
    def set_theme(self, theme: Theme) -> None:
        pal = theme.qpalette()
        self.setPalette(pal)
        self.canvas.set_theme(theme)
        fill = QColor(theme.window); fill.setAlpha(BAR_ALPHA)
        self.bar.fill, self.bar.edge = fill, QColor(theme.border)
        self.scrub.mark_color = QColor(theme.drop)
        self.play_btn.setStyleSheet(theme.primary_css(py=3))
        self.bar.update(); self.scrub.update(); self.update()

    def refresh_look(self) -> None:
        """The text size: the window and the canvas take the tab's fonts, and everything is measured again."""
        self.setFont(self.panel.font())
        self.canvas.setFont(self.panel.canvas.font())
        self.canvas.relayout()
        self.bar.layout().invalidate()
        self._place()


__all__ = ["WINDOW_FEATURES", "NetworkBlockError", "validate_block", "attempts_text", "Replay", "State", "describe_event",
           "NetworkCanvas", "NetworkPanel", "FullScreenNetwork"]
