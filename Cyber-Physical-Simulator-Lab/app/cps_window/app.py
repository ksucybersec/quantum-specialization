"""The QuAM Education Lab window (PySide6 Widgets). Plain, MATLAB-style tool layout; no browser.

Layout: Labs tree (left) | Figure / Table / Background / Stepper / Network tabs, or a lab's quiz page (centre) | Parameters
and Setups (right) | Notes, Command Window, Provenance and Progress (bottom). Lessons are data (see ``content.py``): each
lab is a versioned JSON pack, so new experiments and wording arrive as updates. Results are drawn from the engine's generic
``figure`` / ``table`` / ``metrics`` blocks plus two optional replays (the QKD ``trace`` and the Lab 2 ``network``).

Course flow (``course.py``): labs open in order, Lab 1 first. Every experiment can be run freely; two optional setups (A and
B) fill in the controls for a suggested comparison, and the notes box is a free notebook. Each lab ends with one multiple
choice quiz (the last item under the lab in the tree); passing it (70 %) opens the next lab, with unlimited retries. The
answers to the simulation questions are computed when the lesson pack is built, never from the student's own runs. All
engine calls run off the UI thread.
"""
from __future__ import annotations

import gc
import html
import math
import re
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QRect, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction, QActionGroup, QBrush, QColor, QDesktopServices, QFont, QFontDatabase, QFontInfo, QFontMetrics, QIcon,
    QKeySequence, QPalette, QShortcut, QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication, QDialog, QBoxLayout, QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QFormLayout, QFrame, QHBoxLayout, QHeaderView,
    QLabel, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QSpinBox,
    QSplitter, QStatusBar, QStackedWidget, QStyle, QStyleFactory, QProxyStyle, QStyledItemDelegate, QTableWidget, QTableWidgetItem, QTabWidget, QTextBrowser, QToolBar, QToolButton, QToolTip, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from cps_window import __version__ as WINDOW_VERSION, assessment, course, gated as gated_mod, launch, policy
from cps_window.activity import ActivityPanel
from cps_window.assistant import Assistant
from cps_window.client import EngineClient, EngineError
from cps_window.content import load_packs, missing_engine_features
from cps_window.engine import EngineManager, EngineStartError, identity_of, identity_problems, same_identity
from cps_window.network import NetworkBlockError, NetworkPanel, mono_font
from cps_window import capture_model, security_model
from cps_window.capture_view import CaptureWorksheet
from cps_window.security_model import SecurityBlockError, build_model as build_security_model
from cps_window.security_view import SecurityPanel
from cps_window.energy_view import EnergyPanel
from cps_window.plotwidget import LinePlot
from cps_window.history import History
from cps_window import notes_sidecar, progress as progress_mod
from cps_window.progress import ProgressStore, data_dir
from cps_window.quiz import QuizPage
from cps_window.wrapbutton import WrapCheck, WrapPush
from cps_window.settings import TEXT_SIZES, Settings
from cps_window.signin import SignInDialog
from cps_window.slides import SlideSection
from cps_window.students import Session
from cps_window.stepper import StepperPanel, VisualBlockError
from cps_window.theme import (
    APPEARANCE_LABELS, APPEARANCES, COLOR_SET_LABELS, COLOR_SETS, HEADING_SECTION, Theme, theme_for,
)

class _SimulationWindow(QDialog):
    """The Simulation panel in a window of its own. Closing it (or Dock back) hands the panel back to the tab."""

    def __init__(self, main: "MainWindow", title: str = "Simulation", dock=None) -> None:
        super().__init__(main)
        self._main = main
        self._dock = dock or main.dock_simulation           # what hands the panel back to its tab
        self.setWindowTitle(title)
        self.setModal(False)
        self.setSizeGripEnabled(True)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 0)
        self.dock_btn = QPushButton("Dock back")
        self.dock_btn.setToolTip("Put the simulation back in the tab")
        self.max_btn = QPushButton("Maximize")
        self.max_btn.setToolTip("Fill the screen with the simulation, or go back to the usual size")
        self.max_btn.clicked.connect(self.toggle_maximized)
        bar.addStretch(1); bar.addWidget(self.max_btn); bar.addWidget(self.dock_btn)
        self._lay.addLayout(bar)
        self._panel: Optional[QWidget] = None

    def toggle_maximized(self) -> None:
        self.showNormal() if self.isMaximized() else self.showMaximized()

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.WindowStateChange:
            self.max_btn.setText("Restore" if self.isMaximized() else "Maximize")

    def hold(self, panel: QWidget) -> None:
        self._panel = panel
        self._lay.addWidget(panel)
        panel.setVisible(True)

    def release(self) -> None:
        if self._panel is not None:
            self._lay.removeWidget(self._panel)
            self._panel = None

    def done(self, result: int) -> None:  # noqa: N802
        self._dock()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._dock()
        super().closeEvent(event)


class _StatusBar(QStatusBar):
    """A status message too long for the space left of the Signed in / Engine labels is cut with an ellipsis (the whole text is
    in the tooltip and, for anything that matters, in the console) instead of running underneath them."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._full = ""
        self._until = 0.0

    def _room(self) -> int:
        used = sum(w.width() + 8 for w in self.findChildren(QWidget, options=Qt.FindDirectChildrenOnly)
                   if w.isVisible() and w.width() < self.width() // 2)
        return max(120, self.width() - used - 24)

    def _elide(self) -> str:
        one = " ".join(self._full.split())
        shown = self.fontMetrics().elidedText(one, Qt.ElideRight, self._room()) if one else ""
        self.setToolTip(self._full if shown != one else "")
        return shown

    def showMessage(self, text: str, timeout: int = 0) -> None:  # noqa: N802
        self._full = str(text)
        self._until = time.monotonic() + timeout / 1000 if timeout > 0 else 0.0
        super().showMessage(self._elide(), timeout)

    def _reelide(self) -> None:
        """The window or the text size changed: cut the message showing now to the room there is now (timeout kept as running)."""
        if self._full and super().currentMessage():
            left = max(1, int((self._until - time.monotonic()) * 1000)) if self._until else 0
            super().showMessage(self._elide(), left)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._reelide()

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() in (QEvent.FontChange, QEvent.StyleChange):
            self._reelide()

    def currentMessage(self) -> str:  # noqa: N802
        return self._full if super().currentMessage() else ""

    def clearMessage(self) -> None:  # noqa: N802
        self._full = ""
        super().clearMessage()


class _SnugTabStyle(QProxyStyle):
    """The application style with less side padding on a tab (a style sheet would stop the tabs following the text size)."""

    def pixelMetric(self, metric, option=None, widget=None):
        value = super().pixelMetric(metric, option, widget)
        return max(value - 10, 8) if metric == QStyle.PM_TabBarTabHSpace else value


class _SnugTabs(QTabWidget):
    """Tabs with less air around each word, so all seven names fit beside the Focus view button instead of the last ones
    ("Capture", "Energy") being cut to a letter or two behind a scroll arrow."""

    def __init__(self):
        super().__init__()
        self._snug = _SnugTabStyle(QStyleFactory.create(QApplication.style().objectName()))
        self.tabBar().setStyle(self._snug)


class _PopSlot(QWidget):
    """A tab page that holds one panel (Energy, Capture). The panel can move to a window of its own; a short line then
    takes its place here. The panel is the same object either way, so nothing about it is reset."""

    def __init__(self, panel: QWidget, name: str) -> None:
        super().__init__()
        self.panel = panel
        self.popped = False
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.addWidget(panel)
        self.placeholder = QLabel(f"{name} is open in its own window. Close it to bring it back.")
        self.placeholder.setWordWrap(True)
        self.placeholder.setMargin(12)
        self.placeholder.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._lay.addWidget(self.placeholder)
        self.placeholder.setVisible(False)

    def release(self) -> None:
        """The panel leaves for its own window."""
        self._lay.removeWidget(self.panel)
        self.popped = True
        self.placeholder.setVisible(True)

    def take_back(self) -> None:
        """The panel returns to the page."""
        self._lay.insertWidget(0, self.panel)
        self.popped = False
        self.placeholder.setVisible(False)
        self.panel.setVisible(True)


class _SimulationHost(QWidget):
    """The Network tab's page: the Lab 2 network replay, or (for a Lab 4 run) the Lab 4 simulation. Only the page on show
    takes part in the layout (a stacked widget would size itself for the taller of the two), so Lab 2 keeps the exact
    size it always had. The simulation page can be popped out: a Pop out button (in the tab bar's corner) offers it, and while it lives in its
    own window a short line takes its place."""

    pop_requested = Signal()
    pop_changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._pages: List[QWidget] = []
        self._popable: Optional[QWidget] = None
        self.popped = False
        self.pop_ok = False
        self.pop_btn = QPushButton("Pop out")          # lives in the tab bar's corner (app.py), so it adds no height
        self.pop_btn.setToolTip("Show the simulation in its own window that you can resize and move")
        self.pop_btn.setAccessibleName("Pop out the simulation")
        self.pop_btn.clicked.connect(self.pop_requested)
        self.placeholder = QLabel("Simulation is open in its own window. Close it to bring it back.")
        self.placeholder.setWordWrap(True)
        self.placeholder.setMargin(12)
        self.placeholder.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self._lay.addWidget(self.placeholder)
        self.placeholder.setVisible(False)
        self.pop_btn.setVisible(False)

    def set_popable(self, page: QWidget) -> None:
        self._popable = page

    def addWidget(self, page: QWidget) -> None:  # noqa: N802
        self._pages.append(page)
        self._lay.addWidget(page)
        page.setVisible(len(self._pages) == 1)

    def currentWidget(self) -> Optional[QWidget]:  # noqa: N802
        if self.popped and self.placeholder.isVisibleTo(self):
            return self._popable
        return next((pg for pg in self._pages if not pg.isHidden()), None)

    def setCurrentWidget(self, page: QWidget) -> None:  # noqa: N802
        away = self.popped and page is self._popable           # this page is in its own window: show the line instead
        for pg in self._pages:
            if not (self.popped and pg is self._popable):      # the popped page is in its own window; leave it be
                pg.setVisible(pg is page)
        self.placeholder.setVisible(away)
        self.pop_ok = page is self._popable and not self.popped
        self.pop_changed.emit()

    def release(self, page: QWidget) -> None:
        """The page leaves the layout for its own window."""
        self._lay.removeWidget(page)
        self.popped = True

    def take_back(self, page: QWidget) -> None:
        """The page returns to the layout; the caller then re-selects what is on show."""
        self._lay.addWidget(page)
        self.popped = False


APP_NAME = "QuAM Education Lab"
FONT_FAMILY, FONT_PT, MONO_PT = "Times New Roman", 14, 13
QUIZ_ID = "quiz"                                         # the last item under each lab in the Labs tree (not an experiment id)
EDGE_W = 4                                               # the selected-row bar in the Labs tree, in pixels
UNIT = 8                                                 # spacing unit: section padding 12-16, related controls 6-8
AUTO_DELAY_MS = 400
POPOUT_SIZE = (1200, 850)                             # the Simulation pop-out window opens this big (less on a small screen)
LAB4_NETWORK = ("topology", "traffic_set", "attacker_site")   # the network menus of every Lab 4 experiment (Goal 20)
SIM_OPS = ("lab.sec.forged_command", "lab.sec.authorization", "lab.sec.flood", "lab.sec.qan", "lab.sec.anonymity")   # runs with a Simulation
TAB_FIGURE, TAB_TABLE, TAB_BACKGROUND, TAB_STEPPER, TAB_NETWORK, TAB_CAPTURE, TAB_ENERGY = range(7)
FOCUS_TABS = (TAB_STEPPER, TAB_NETWORK, TAB_CAPTURE, TAB_ENERGY)     # the simulation tabs that offer Focus view
ENERGY_KEYS = {("lab1", "1.1"), ("lab1", "1.2"), ("lab1", "1.3"), ("lab1", "1.4"), ("capstone", "C.1")}   # experiments with an Energy replay
PROTOCOL_DEFAULT_PAIR = {"modbus": ("control", "rtu"), "dnp3": ("control", "rtu"), "iec104": ("control", "relay"),
                         "goose": ("rtu", "relay")}      # Lab 2.1: From and To when none is chosen (the engine keeps the same table)
SIDE_DOCK_W = 350                                    # the Labs and Parameters docks open this wide (their minimums are a little less)
ABOUT = (
    "<b>QuAM Education Lab</b><br><br>"
    "A teaching simulator for microgrid cybersecurity. Every result is computed by simplified models "
    "(mostly analytic, per-step or steady-state, and a teaching packet model for Lab 2), chosen to show ideas clearly.<br><br>"
    "<b>What it is not:</b> a digital twin, an electromagnetic-transient study, a protection-coordination "
    "study, a certified security evaluation, ns-3, or a hardware QKD result. Attacks and defenses are "
    "simulated; nothing here can touch a real device.<br><br>"
    "Each result's <i>Provenance</i> tab says which model produced it.")


def apply_typography(app: QApplication, text_pt: int = FONT_PT) -> Tuple[str, QFont]:
    """Times New Roman at ``text_pt`` for the whole window, as an absolute size (never a multiple of a font that was
    already scaled); the fixed-width font is 13/14 of it. Returns (resolved family, mono font)."""
    f = QFont(FONT_FAMILY, text_pt)
    app.setFont(f)
    QToolTip.setFont(f)
    return QFontInfo(f).family(), mono_font(MONO_PT * text_pt / FONT_PT)


def lab_short(lab: str, packs: Dict[str, Any]) -> str:
    """"Lab N" for a numbered lab, "Capstone" for the Capstone (never "Lab 6")."""
    if lab in policy.LABS:
        return policy.LABS[lab].name
    return f"Lab {packs[lab]['order']}" if lab in packs else lab


def lab_head(pack: Dict[str, Any]) -> str:
    """The heading of a lab: "Lab 2: title"; the Capstone's own title already says Capstone."""
    return pack["title"] if pack["lab"] == "capstone" else f"Lab {pack['order']}: {pack['title']}"


def _net_id(ex: Dict[str, Any]) -> Optional[str]:
    """"2.1" or "2.2" for the two experiments with From and To menus, by their operation so the Capstone's C.2 (the same
    burst run) behaves like 2.2; None for any other experiment."""
    if ex.get("id") in ("2.1", "2.2"):
        return ex["id"]
    return "2.2" if ex.get("engine_experiment") == "lab.net.burst" else None


def _short_id(value: Any) -> str:
    """The first 16 hex digits of an identity hash, or 'not recorded' (results from engines before digest scheme 2)."""
    return f"{value[:16]}..." if isinstance(value, str) and value else "not recorded"


def _summary_text(ex: Dict[str, Any], metrics: Dict[str, Any]) -> str:
    """The experiment's summary line; a run that sent no frame (and says why) gets the pack's plain sentence instead of
    numbers about a first frame that never existed."""
    if ex.get("summary_no_frame") and metrics.get("no_frame_reason"):
        return ex["summary_no_frame"].format(**metrics)
    if ex.get("summary_endpoints") and "destination_text" in metrics:       # a run whose From and To were chosen
        return ex["summary_endpoints"].format(**metrics)
    alt = ex.get("summary_alt")
    if alt and alt["requires"] in metrics:                                   # a result of another panel (Lab 5.2)
        return alt["text"].format(**metrics)
    return ex["summary"].format(**metrics)


def _same(a: Any, b: Any) -> bool:
    try:
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            return float(a) == float(b)
    except (TypeError, ValueError):
        pass
    return a == b


def _now() -> str:
    t = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)) + f".{int((t % 1) * 1e6):06d}"


# ---------------------------------------------------------------- background threads
class StartupThread(QThread):
    progress = Signal(str)
    ready = Signal()
    failed = Signal(str)

    def __init__(self, manager: EngineManager):
        super().__init__()
        self.manager = manager

    def run(self) -> None:
        try:
            self.manager.start(self.progress.emit)
            self.manager.check_handshake()
            self.ready.emit()
        except EngineStartError as e:
            self.failed.emit(str(e))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"The lab engine could not start ({type(e).__name__}: {e}).")


class JobThread(QThread):
    done = Signal(dict)       # final job view (done / cancelled / failed)
    failed = Signal(str)

    def __init__(self, client: EngineClient, lesson: str, experiment: str, params: Dict[str, Any], seed: int):
        super().__init__()
        self.client, self.lesson, self.experiment = client, lesson, experiment
        self.params, self.seed = params, seed
        self._cancel = False

    def request_cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            self.done.emit(self.client.run(self.lesson, self.experiment, self.params, self.seed,
                                           should_cancel=lambda: self._cancel))
        except EngineError as e:
            self.failed.emit(e.message or e.code)


class StartupPage(QWidget):
    retry = Signal()

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.addStretch(2)
        self.title = title = QLabel(APP_NAME)
        self.retype()
        title.setAlignment(Qt.AlignCenter)
        self.status = QLabel("Starting the lab engine...")
        self.status.setAlignment(Qt.AlignCenter); self.status.setWordWrap(True)
        self.status.setAccessibleName("Startup status")
        self.bar = QProgressBar(); self.bar.setRange(0, 0); self.bar.setMaximumWidth(360); self.bar.setTextVisible(False)
        self.retry_btn = QPushButton("Try again"); self.retry_btn.hide(); self.retry_btn.clicked.connect(self.retry)
        self.quit_btn = QPushButton("Quit"); self.quit_btn.hide(); self.quit_btn.clicked.connect(QApplication.quit)
        row = QHBoxLayout(); row.addStretch(); row.addWidget(self.retry_btn); row.addWidget(self.quit_btn); row.addStretch()
        lay.addWidget(title); lay.addSpacing(12); lay.addWidget(self.status); lay.addSpacing(8)
        c = QHBoxLayout(); c.addStretch(); c.addWidget(self.bar); c.addStretch(); lay.addLayout(c)
        lay.addLayout(row); lay.addStretch(3)

    def retype(self) -> None:
        """The title is bold at 1.6 times the current base size (an absolute size, rebuilt from the application font)."""
        f = QFont(QApplication.font()); f.setPointSize(round(f.pointSize() * 1.6)); f.setBold(True); self.title.setFont(f)

    def show_progress(self, msg: str) -> None:
        self.status.setText(msg)

    def show_error(self, msg: str, locked: bool = False) -> None:
        self.bar.hide()
        self.status.setText(("This lab is locked.\n\n" if locked else "The lab could not start.\n\n") + msg)
        self.retry_btn.show(); self.quit_btn.show(); self.retry_btn.setFocus()

    def reset(self) -> None:
        self.bar.show(); self.retry_btn.hide(); self.quit_btn.hide()
        self.status.setText("Starting the lab engine...")


class SliderNumber(QWidget):
    """A spin box with a linked slider that moves in the pack's tick steps (exact endpoints kept)."""

    def __init__(self, prm: Dict[str, Any], spin):
        super().__init__()
        self.prm, self.spin = prm, spin
        lo, hi, tick = prm["min"], prm["max"], prm["tick"]
        self.n = int(math.ceil((hi - lo) / tick - 1e-9))
        self.box = QBoxLayout(QBoxLayout.LeftToRight, self); self.box.setContentsMargins(0, 0, 0, 0)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, self.n)
        self.slider.setAccessibleName(prm.get("label", prm["name"]) + " slider")
        self.retype()
        self.box.addWidget(self.slider, 2)
        self.box.addWidget(spin, 1)
        self.slider.valueChanged.connect(self._from_slider)
        spin.valueChanged.connect(self._from_spin)
        self._from_spin(spin.value())

    def retype(self) -> None:
        """Wide enough to drag precisely; a long label then moves the slider onto its own line (WrapLongRows). Measured
        from the current font, so it is set again when the text size changes."""
        self.slider.setMinimumWidth(max(140, QFontMetrics(self.font()).averageCharWidth() * 18))
        self.updateGeometry()

    # slider and number share a line when there is room, else the number goes under the slider (never a sideways scroll)
    def _gap(self) -> int:
        return max(0, self.box.spacing())

    def _side(self, w: int) -> bool:
        return w >= self.slider.minimumWidth() + self._gap() + self.spin.minimumSizeHint().width()

    def _stacked(self) -> bool:
        return self.box.direction() == QBoxLayout.TopToBottom

    def _height(self) -> int:
        """The height of the arrangement in use now. A form that asks for a height at a given width (heightForWidth)
        asks with a width a little larger than the one the field gets in the end, and an answer for the wrong
        arrangement left the number box squeezed, so the height here follows the arrangement chosen for the real width
        (resizeEvent), which asks for a new layout whenever it changes."""
        hs, hp = self.slider.sizeHint().height(), self.spin.sizeHint().height()
        return hs + self._gap() + hp if self._stacked() else max(hs, hp)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(max(self.slider.minimumWidth(), self.spin.minimumSizeHint().width()), self._height())

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.slider.minimumWidth() * 2 + self._gap() + self.spin.sizeHint().width(), self._height())

    def resizeEvent(self, ev) -> None:  # noqa: N802
        want = QBoxLayout.LeftToRight if self._side(ev.size().width()) else QBoxLayout.TopToBottom
        if self.box.direction() != want:
            self.box.setDirection(want)
            self.updateGeometry()
        super().resizeEvent(ev)

    def _value_at(self, i: int):
        lo, hi, tick = self.prm["min"], self.prm["max"], self.prm["tick"]
        v = hi if i >= self.n else lo + i * tick
        return int(round(v)) if self.prm["type"] == "int" else round(v, 10)

    def _from_slider(self, i: int) -> None:
        self.spin.blockSignals(False)
        self.spin.setValue(self._value_at(i))

    def _from_spin(self, v) -> None:
        i = int(round((v - self.prm["min"]) / self.prm["tick"]))
        self.slider.blockSignals(True)
        self.slider.setValue(max(0, min(self.n, i)))
        self.slider.blockSignals(False)

    def setEnabled(self, on: bool) -> None:  # noqa: N802
        super().setEnabled(on)
        self.slider.setEnabled(on)
        self.spin.setEnabled(on)


class FitScroll(QScrollArea):
    """Shows its page at exactly the visible size, and scrolls only when the page cannot fit there.

    QScrollArea's own resizing gives a page with word-wrapped text its preferred height, which is taller than it
    needs, so it would scroll even when everything fits. This sizes the page to the larger of the visible area and
    the page's true minimum for that width (wrapped labels included)."""

    def __init__(self, page: QWidget):
        super().__init__()
        self.setFrameShape(QFrame.NoFrame)
        self.setWidgetResizable(False)
        self.setWidget(page)
        page.installEventFilter(self)
        self._fitting = False
        self._keep: List[QWidget] = []

    def _min_height(self, page: QWidget, width: int) -> int:
        lay = page.layout()
        h = page.minimumSizeHint().height()
        if lay is not None and lay.hasHeightForWidth():
            h = max(h, lay.minimumHeightForWidth(width))
        return h

    def fit(self) -> None:
        page = self.widget()
        if page is None or self._fitting:
            return
        self._fitting = True
        try:
            vb = self.verticalScrollBar().sizeHint().width()
            hb = self.horizontalScrollBar().sizeHint().height()
            w_all, h_all = self.width(), self.height()
            min_w = page.minimumSizeHint().width()
            vbar = self._min_height(page, max(min_w, w_all)) > h_all   # a vertical bar takes width ...
            w = max(min_w, w_all - (vb if vbar else 0))
            hbar = w > w_all - (vb if vbar else 0)                     # ... which can call for a horizontal one
            need_h = self._min_height(page, w)
            if not vbar and need_h > h_all - (hb if hbar else 0):
                vbar = True
                w = max(min_w, w_all - vb)
                hbar = w > w_all - vb
                need_h = self._min_height(page, w)
            page.resize(w, max(need_h, h_all - (hb if hbar else 0)))
        finally:
            self._fitting = False

    def refit(self) -> None:
        """Measure the page again (its text size changed) and fit it to the visible area."""
        page = self.widget()
        if page is not None and page.layout() is not None:
            page.layout().invalidate()
        if page is not None:
            page.updateGeometry()
        self.fit()

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        self.fit()

    def keep_visible(self, *widgets: QWidget) -> None:
        """Scroll each of these into view when it takes the keyboard focus (a click, Tab, or the window asking)."""
        for wid in widgets:
            wid.installEventFilter(self)
            self._keep.append(wid)

    def eventFilter(self, obj, ev):  # noqa: N802
        if obj is self.widget() and ev.type() == QEvent.LayoutRequest:
            QTimer.singleShot(0, self.fit)                 # its text changed height: fit again once laid out
        elif ev.type() == QEvent.FocusIn and any(obj is wid for wid in self._keep):
            self._show_whole(obj)
        return super().eventFilter(obj, ev)

    def _show_whole(self, wid: QWidget) -> None:
        """Scroll so all of ``wid`` is in view, or its top when it is taller than the view. (ensureWidgetVisible
        would only bring a text box's cursor into view, leaving most of the box below the edge.)"""
        bar = self.verticalScrollBar()
        top = wid.mapTo(self.widget(), QPoint(0, 0)).y()
        if top + wid.height() > bar.value() + self.viewport().height():
            bar.setValue(top + wid.height() - self.viewport().height())
        if top < bar.value():
            bar.setValue(top)


# ---------------------------------------------------------------- main window
class BackgroundSplit(QSplitter):
    """The Background tab: the text above, the lecture slides below. It opens with the text taking 45 % of the height and
    the slides the rest; a student's drag of the divider is kept until the text size changes or the slides appear again.
    Neither half can be dragged away (so nothing is clipped); each half scrolls or scales inside its own share."""
    TEXT_SHARE = 0.45

    def __init__(self, text: QWidget, slides: QWidget):
        super().__init__(Qt.Vertical)
        self.setChildrenCollapsible(False)
        self.addWidget(text)
        self.addWidget(slides)
        self._placed = False

    def rebalance(self) -> None:
        self._placed = False
        self._place()

    def _place(self) -> None:
        if self._placed or self.height() < 60 or not self.widget(1).isVisibleTo(self):
            return
        total = self.height() - self.handleWidth()
        top = int(total * self.TEXT_SHARE)
        self.setSizes([top, total - top])
        self._placed = True

    def resizeEvent(self, ev) -> None:  # noqa: N802
        super().resizeEvent(ev)
        self._place()


class _EdgeDelegate(QStyledItemDelegate):
    """Labs tree rows: the selected row (filled with the palette's selected surface) also gets a bar of the focus color
    along the left edge of the tree. ``edge`` is set by the window from the theme."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.edge = QColor()

    def paint(self, p, option, index) -> None:
        super().paint(p, option, index)
        if option.state & QStyle.State_Selected and self.edge.isValid():
            p.save()
            p.fillRect(QRect(0, option.rect.top(), EDGE_W, option.rect.height()), self.edge)
            p.restore()


class MainWindow(QMainWindow):
    def __init__(self, manager: EngineManager, store: Optional[ProgressStore] = None, mono: Optional[QFont] = None,
                 session: Optional[Session] = None, data_root: Optional[str] = None,
                 screen_size: Optional[Callable[[], Tuple[int, int]]] = None, selected_lab: Optional[str] = None,
                 preflight: Optional[Callable[[], Optional[str]]] = None):
        store = store or ProgressStore(session.record_dir if session else None)
        root = data_root or (session.data_root if session else store.dir)   # settings, shared packs
        settings = Settings(root)                             # appearance and text size, kept apart from the course record
        prefs, prefs_damaged = settings.load()
        _fam, mono_f = apply_typography(QApplication.instance(), prefs["text_pt"])   # before any widget exists
        super().__init__()
        self.setStatusBar(_StatusBar(self))                   # before anything is added to the bar
        self.manager = manager
        self.session = session                                # None: no sign-in (tests, tools): today's behaviour
        self.store, self.data_root, self.settings = store, root, settings
        self.history = History(self.store.dir)               # every finished run, recorded automatically
        self.text_pt: int = prefs["text_pt"]
        self.reduce_motion: bool = bool(prefs.get("reduce_motion", False))   # the 3.3 Stepper's Reduce motion choice
        self.mono = mono if mono is not None and self.text_pt == FONT_PT else mono_f
        self.avail_size = screen_size or self._screen_avail   # (width, height) a window may use; injectable for tests
        self._need: Optional[Dict[int, Tuple[int, int]]] = None   # window size each text size needs (measured once ready)
        self.packs, self.pack_problems = load_packs(self.data_root)
        # Gated (student) mode: only when a lab was selected at launch. The window then shows that lab alone, and every
        # decision comes from policy.py over a verified record. Without selected_lab the older behaviour is kept (tests, tools).
        self.selected_lab: Optional[str] = selected_lab
        self.gated: bool = selected_lab is not None
        self.preflight = preflight                            # None, or a callable returning a Docker problem text; run after admission
        self.gstore: Optional[gated_mod.GatedStore] = None
        self.gstate: Optional[gated_mod.GatedState] = None    # the verified record, None when it cannot be verified
        self.gate_why: str = ""
        if self.gated:
            self.packs, self.pack_problems = self._approve_packs(self.packs, self.pack_problems)
        self.caps: Dict[str, Any] = {}
        self.blocked: Dict[str, str] = {}        # experiment id -> reason it cannot run
        self.current_pack: Optional[Dict[str, Any]] = None
        self.current_ex: Optional[Dict[str, Any]] = None
        self.param_widgets: Dict[str, QWidget] = {}
        self._rows: Dict[str, QWidget] = {}                   # parameter name -> the widget placed in the form row
        self.thread: Optional[JobThread] = None
        self.last_view: Optional[Dict[str, Any]] = None       # the result currently displayed
        self.last_ctx: Optional[Dict[str, Any]] = None        # ...and the run context that produced it
        self._tab_before_run: Optional[int] = None            # the tab the student is on for the current run
        self._tab_guard = False                               # set while the window itself changes the tab
        self._focus_back: Optional[QWidget] = None            # focus inside the Network or Stepper page when a run began
        self.run_ctx: Optional[Dict[str, Any]] = None         # the run in flight (captured before it is sent)
        self.results: Dict[Any, Dict[str, Any]] = {}          # (lab, experiment id) -> {"view", "ctx", "saved"}
        self.notes: Dict[Any, str] = notes_sidecar.load(self.store.dir, self._notes_student())   # (lab, experiment id) -> the student's notes
        self.ran: set = set()                                 # experiments run at least once in this session
        self.inspections: Dict[str, List[Dict[str, Any]]] = {}   # job id -> frame fields the student inspected
        self.held: Optional[Dict[str, Any]] = None
        self.pending_auto: Optional[Any] = None
        self._warned_awards: set = set()
        self.idx: Dict[str, Any] = self._load_idx()
        self._loading_form = False
        self.current_key: Any = None
        self._quiz_layout: Optional[Any] = None               # the window's dock arrangement saved while a quiz page is open
        self._stepper_focus_docks: Optional[Dict[QDockWidget, bool]] = None
        self._stepper_focus_size = None
        self._view_focus_docks: Optional[Dict[QDockWidget, bool]] = None   # Focus view of the Simulation / Network tab
        self._view_focus_size = None
        self._view_focus_tab: Optional[int] = None           # the tab that Focus view was started on
        self._pop_windows: Dict[int, _SimulationWindow] = {}   # Energy / Capture pop-out windows, made on first use
        self._startup_thread: Optional[StartupThread] = None
        self.auto_timer = QTimer(self); self.auto_timer.setSingleShot(True); self.auto_timer.setInterval(AUTO_DELAY_MS)
        self.auto_timer.timeout.connect(self._auto_fire)
        self.setWindowTitle(self._title())
        self.theme: Theme = theme_for(prefs["appearance"], prefs["colors"])
        QApplication.instance().setPalette(self.theme.qpalette())   # before any widget exists
        scr = QApplication.primaryScreen()                     # 1440x900, or less on a smaller screen
        avail = scr.availableGeometry() if scr is not None else None
        self.resize(min(1440, avail.width()) if avail else 1440, min(900, avail.height()) if avail else 900)

        self.stack = QStackedWidget(); self.setCentralWidget(self.stack)
        self.startup = StartupPage(); self.startup.retry.connect(self.begin)
        self.stack.addWidget(self.startup)
        self.stack.addWidget(self._build_workspace())
        self._build_docks()
        self.who_label = QLabel(self._who()); self.who_label.setAccessibleName("Signed in as")
        self._build_menus()
        self.engine_label = QLabel("Engine: starting"); self.engine_label.setContentsMargins(0, 0, 22, 0)
        self.statusBar().addPermanentWidget(self.engine_label)
        self.assistant = Assistant(self, self.stack)          # the "Chat bot" bar, bottom right; its panel floats over the central area
        self.statusBar().addPermanentWidget(self.assistant)
        self._fill_tree()
        self._set_workspace_visible(False)
        self._apply_theme(self.theme)
        self._apply_headings()
        if prefs_damaged:
            self._log("note: the appearance settings could not all be read, so Light mode, Standard colors and 14 pt are "
                      "used where they were unclear.")

    # ---- appearance
    def _apply_theme(self, theme: Theme) -> None:
        """Recolor everything in place. Nothing is reselected, reloaded or reset: the experiment, its result, notes,
        held run, replay position, chosen frame and field, stepper pulse and any pending run all stay as they are."""
        self.theme = theme
        pal = theme.qpalette()
        QApplication.instance().setPalette(pal)          # dialogs and anything outside this window
        self.setPalette(pal)                             # this window and its docks, at once (not via queued events)
        QToolTip.setPalette(pal)
        self.plot.set_theme(theme)
        self.network.set_theme(theme)
        self.security.set_theme(theme)
        self.energy.set_theme(theme)
        if self.sim_window is not None:
            self.sim_window.setPalette(pal)
        for win in self._pop_windows.values():
            win.setPalette(pal)
        self.stepper.set_theme(theme)
        self._restyle_pages()
        self._restyle_chrome()
        self._restyle_tree()
        for group, current in ((self.appearance_group, theme.appearance), (self.colors_group, theme.colors)):
            for act in group.actions():
                act.setChecked(act.data() == current)
        self.update()

    def _restyle_pages(self) -> None:
        """The rich-text pages take the theme's colors and the heading sizes of the text size; same text, so the cursor,
        selection and scroll positions carry over."""
        css = self.theme.html_css(self.text_pt)
        for tb, render in ((self.background, self._rerender_background), (self.progress_view, self._update_progress_view)):
            tb.document().setDefaultStyleSheet(css)        # applies when the page is next set, so set it again
            cur = tb.textCursor()
            anchor, at = cur.anchor(), cur.position()
            h, v = tb.horizontalScrollBar().value(), tb.verticalScrollBar().value()
            render()
            last = max(0, tb.document().characterCount() - 1)
            c = tb.textCursor()
            c.setPosition(min(anchor, last))
            c.setPosition(min(at, last), QTextCursor.KeepAnchor)
            tb.setTextCursor(c)
            tb.horizontalScrollBar().setValue(h)
            tb.verticalScrollBar().setValue(v)

    def _restyle_chrome(self) -> None:
        """The header strip, the primary-action buttons and the tree's selected edge, from the theme's roles. A widget
        with a style sheet takes the application font only when its sheet is applied again, so a text size change calls
        this too."""
        th = self.theme
        self.header_host.setStyleSheet(th.header_css())
        for bar in (self.main_bar, self.view_bar):
            bar.setStyleSheet(th.toolbar_css())
        self.run_btn.setStyleSheet(th.primary_css())
        self.main_bar.widgetForAction(self.act_run).setStyleSheet(th.primary_css("QToolButton", 1, 8))
        for btn in (self.network.play_btn, self.security.play_btn, self.stepper.play_btn):
            btn.setStyleSheet(th.primary_css())
        self.quiz.set_theme(th)
        self.slides.set_theme(th)
        self.assistant.set_theme(th)
        self.tree_edge.edge = QColor(th.focus)
        self.tree.viewport().update()
        self._tint_controls()

    def _tint_controls(self) -> None:
        """Sliders and progress bars draw their filled part in the palette's Highlight, which is now the pale selected
        surface; these controls take the focus blue instead, so the filled part reads in both modes. Called on every theme
        change and after a parameter form is built (its sliders are new)."""
        th = self.theme
        for wd in self.findChildren(QSlider) + self.findChildren(QProgressBar):
            pal = QPalette(wd.palette())
            pal.setColor(QPalette.Active, QPalette.Highlight, QColor(th.focus))
            pal.setColor(QPalette.Inactive, QPalette.Highlight, QColor(th.focus))
            pal.setColor(QPalette.Disabled, QPalette.Highlight, QColor(th.border))
            wd.setPalette(pal)

    def _apply_headings(self) -> None:
        """Panel headings (the question, the Setups title) are bold at HEADING_SECTION times the text size;
        the pages' titles are sized by the style sheet of the rich-text pages. Never smaller than the body text. The
        header strip's name stays at the body size (bold) so that the strip adds no height."""
        f = QFont(QApplication.font()); f.setBold(True)
        f.setPointSizeF(self.text_pt * HEADING_SECTION)
        self.question.setFont(f)
        self.activity.header.setFont(f)
        hf = QFont(QApplication.font()); hf.setBold(True)       # the name in the header strip: bold body size, so the strip
        self.header_title.setFont(hf)                           # is no taller than the menu bar it shares a row with

    def _rerender_background(self) -> None:
        if not self.current_key:
            return
        lab, ex_id = self.current_key
        pack = self.packs.get(lab)
        if not pack:
            return
        ex = next((e for e in pack["experiments"] if e["id"] == ex_id), None) if ex_id else None
        self._render_background(pack, ex, not self._unlocked(lab))

    def _restyle_tree(self) -> None:
        """Planned and locked experiments are drawn in the muted text color of the current theme."""
        muted = self.palette().placeholderText()
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for j in range(top.childCount()):
                it = top.child(j)
                lab, ex_id = it.data(0, Qt.UserRole)
                pack = self.packs.get(lab) or {}
                ex = next((e for e in pack.get("experiments", []) if e["id"] == ex_id), None)
                quiet = (ex is None and ex_id != QUIZ_ID) or (ex is not None and ex["status"] != "ready") \
                    or not self._unlocked(lab)
                it.setForeground(0, muted if quiet else QBrush())

    def set_appearance(self, appearance: str) -> None:
        self._choose(appearance, self.theme.colors)

    def set_colors(self, colors: str) -> None:
        self._choose(self.theme.appearance, colors)

    def _choose(self, appearance: str, colors: str) -> None:
        if (appearance, colors) != theme_for(appearance, colors).key:
            return                                          # not one of the four; nothing changes
        if (appearance, colors) != self.theme.key:
            self._apply_theme(theme_for(appearance, colors))
        self._save_prefs("appearance")

    def _save_prefs(self, what: str) -> None:
        """Write the whole preference triple (a change to one choice never drops another). A failed save keeps the live
        choice and says so; it touches no record."""
        err = self.settings.save({"appearance": self.theme.appearance, "colors": self.theme.colors, "text_pt": self.text_pt,
                                  "reduce_motion": self.reduce_motion})
        if err:
            msg = f"The new {what} is in use but your preferences could not be remembered for next time ({err})."
            self._log("note: " + msg)
            self.statusBar().showMessage(msg, 10000)

    def _set_reduce_motion(self, on: bool) -> None:
        self.reduce_motion = bool(on)
        self.energy.set_reduce_motion(self.reduce_motion)
        self._save_prefs("Reduce motion choice")

    # ---- text size
    def set_text_pt(self, pt: int) -> None:
        """One of the eight sizes (anything else changes nothing): applied live, then remembered with the other choices."""
        if type(pt) is not int or pt not in TEXT_SIZES:
            return
        if pt != self.text_pt:
            self._apply_text_pt(pt)
            QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)
            self._size_side_docks()
        self._update_text_actions()
        self._save_prefs("text size")

    def step_text(self, d: int) -> None:
        """A larger (+1) or smaller (-1) neighbouring size, unless it is greyed out or past the end."""
        i = TEXT_SIZES.index(self.text_pt) + d
        if 0 <= i < len(TEXT_SIZES) and self.text_fits(TEXT_SIZES[i]):
            self.set_text_pt(TEXT_SIZES[i])

    def _apply_text_pt(self, pt: int) -> None:
        """Make every piece of text ``pt`` points, in place. Fonts are set as absolute sizes. Nothing is reselected,
        reloaded, rerun or saved here: tab, notes, forms, held run, selections, replay, timers and focus stay as they are."""
        self.text_pt = pt
        _fam, self.mono = apply_typography(QApplication.instance(), pt)    # the application and tooltip fonts
        QCoreApplication.sendPostedEvents(None, QEvent.ApplicationFontChange)   # Qt hands the new font to the widgets lazily
        base = QApplication.font()
        self.startup.retype()
        self.activity.retype()
        self.quiz.retype()
        self.slides.retype()
        self.assistant.retype()
        self._apply_headings()
        for tb in (self.background, self.progress_view):
            self._refont(tb, base)
        self._restyle_pages()                               # the headings of the pages follow the size
        self._restyle_chrome()
        for ed in (self.console, self.prov):
            ed.setFont(self.mono)
        self.network.set_mono(self.mono)
        self.security.retype()
        self.energy.retype()
        for holder in self._rows.values():
            if isinstance(holder, SliderNumber):
                holder.retype()
        self._fit_spins()
        self._notes_height()
        self._row_heights()
        if self.table.columnCount():
            self.table.resizeColumnsToContents()
        self.plot.retype()
        self.stepper.retype()
        QCoreApplication.sendPostedEvents(None, QEvent.LayoutRequest)    # let the layouts settle, then fit the pages
        self._arrange_bars()
        self.background_page.rebalance()
        self._show_hold_info()
        for fit in (self.tabs.widget(TAB_STEPPER), self.tabs.widget(TAB_NETWORK), self.notes_fit):
            fit.refit()
        self.update()

    def _refont(self, tb: QTextBrowser, font: QFont) -> None:
        """New default font for a rich-text page; its text, links, theme styling, selection and first visible line stay."""
        cur = tb.textCursor()
        anchor, at = cur.anchor(), cur.position()
        top = tb.cursorForPosition(QPoint(0, 0)).position()
        tb.document().setDefaultFont(font)
        last = max(0, tb.document().characterCount() - 1)
        c = tb.textCursor()
        c.setPosition(min(anchor, last))
        c.setPosition(min(at, last), QTextCursor.KeepAnchor)
        tb.setTextCursor(c)
        first = QTextCursor(tb.document())
        first.setPosition(min(top, last))
        bar = tb.verticalScrollBar()
        bar.setValue(bar.value() + tb.cursorRect(first).top())

    def _row_heights(self) -> None:
        """Table rows are as tall as the text in them plus the usual 9 px (30 px at 14 pt), whatever the size."""
        for view in (self.table, self.network.events, self.network.fields):
            view.verticalHeader().setDefaultSectionSize(view.fontMetrics().height() + 9)

    def _show_hold_info(self) -> None:
        """The held run's one-line description, shortened to the room there is now (the full text is the tooltip)."""
        self.hold_info.setText(self.hold_info.fontMetrics().elidedText(self.hold_full, Qt.ElideRight, max(200, self.hold_info.width())))

    def _notes_height(self) -> None:
        box = self.notes_edit
        box.setMinimumHeight(2 * box.fontMetrics().lineSpacing() + 2 * int(box.document().documentMargin())
                             + 2 * box.frameWidth())

    # greying: a size is offered only if the window it needs fits the screen
    def _screen_avail(self) -> Tuple[int, int]:
        scr = self.screen() or QApplication.primaryScreen()
        if scr is None:
            return 1 << 20, 1 << 20
        g = scr.availableGeometry()
        fr, ge = self.frameGeometry(), self.geometry()
        return g.width() - (fr.width() - ge.width()), g.height() - (fr.height() - ge.height())   # minus the title bar

    def _required(self) -> Tuple[int, int]:
        """The smallest window the current text size works in: every dock and tab at its minimum, the two scrolling
        pages wide enough that they need no sideways scroll, and every toolbar button in view."""
        page_w = max(self.tabs.widget(i).widget().minimumSizeHint().width() for i in (TAB_STEPPER, TAB_NETWORK))
        hint = self.minimumSizeHint()
        chrome = hint.width() - self.stack.minimumSizeHint().width()
        chrome += sum(max(0, SIDE_DOCK_W - d.minimumWidth()) for d in (self.d_labs, self.d_params))   # docks open wider than their minimum
        vbar = self.tabs.widget(TAB_NETWORK).verticalScrollBar().sizeHint().width()                  # a page may scroll up and down
        w = max(hint.width(), chrome + page_w + vbar + 4, self.main_bar.sizeHint().width(), self.view_bar.sizeHint().width())
        self._arrange_bars(w)                                  # the second toolbar row, if this width needs one, costs height
        return (w, self.minimumSizeHint().height())

    def _arrange_bars(self, width: Optional[int] = None) -> None:
        """The Run toolbar and the view toolbar share one row while they fit the window; otherwise the view toolbar
        takes a second row (a toolbar break). Judged from the measured widths, so it follows the text size and the window."""
        if not hasattr(self, "view_bar"):
            return
        both = self.main_bar.sizeHint().width() + self.view_bar.sizeHint().width() + 8
        wrap = both > (self.width() if width is None else width)
        if wrap != self._bars_wrapped:
            self._bars_wrapped = wrap
            if wrap:
                self.insertToolBarBreak(self.view_bar)
            else:
                self.removeToolBarBreak(self.view_bar)

    def resizeEvent(self, ev) -> None:  # noqa: N802
        super().resizeEvent(ev)
        self._arrange_bars()
        QTimer.singleShot(0, self._keep_setups_reachable)

    def _keep_setups_reachable(self) -> None:
        """A small window can squeeze the Setups dock until "Load setup B" scrolls out of sight. When that happens, give the
        dock its natural height again (the Labs tree scrolls instead); a layout the student arranged is left alone."""
        try:
            if (self.isVisible() and self.d_activity.isVisible() and self.d_labs.isVisible()
                    and self.activity.scroll.verticalScrollBar().maximum() > 0):
                self._size_side_docks()
        except RuntimeError:
            pass                                              # the window is closing

    def refresh_text_limits(self) -> None:
        """Measure what each of the eight sizes needs (once the workspace is shown), then grey out the ones that do not
        fit. The live size is restored; nothing is saved."""
        live, need, size = self.text_pt, {}, self.size()
        in_quiz = self._quiz_layout is not None
        self._leave_quiz_layout()                              # measure with every dock in place, as for an experiment
        self.setUpdatesEnabled(False)
        try:
            for pt in TEXT_SIZES:
                self._apply_text_pt(pt)
                need[pt] = self._required()
        finally:
            self._apply_text_pt(live)
            if self.size() != size:
                self.resize(size)                              # a big size must not leave the window larger
            self.setUpdatesEnabled(True)
            if in_quiz:
                self._enter_quiz_layout()
        self._need = need
        self._update_text_actions()

    def text_fits(self, pt: int) -> bool:
        if self._need is None:
            return True                                      # not measured yet
        w, h = self.avail_size()
        return self._need[pt][0] <= w and self._need[pt][1] <= h

    def _update_text_actions(self) -> None:
        pt = self.text_pt
        for act in self.size_group.actions():
            size = act.data()
            fits = self.text_fits(size) or size == pt
            act.setEnabled(fits)
            act.setChecked(size == pt)
            tip = f"{size} pt" if fits else f"{size} pt needs a larger screen"
            act.setToolTip(tip); act.setStatusTip(tip)
        i = TEXT_SIZES.index(pt)
        self.act_bigger.setEnabled(i + 1 < len(TEXT_SIZES) and self.text_fits(TEXT_SIZES[i + 1]))
        self.act_smaller.setEnabled(i > 0)
        self.size_label.setText(f" {pt} pt ")

    # ---- construction
    def _build_workspace(self) -> QWidget:
        self.tabs = _SnugTabs()
        fig = QWidget(); fl = QVBoxLayout(fig); fl.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        self.hold_btn = QPushButton("Hold this result")
        self.hold_btn.setToolTip("Keep this result on the figure so the next run of this experiment can be compared with it")
        self.clear_hold_btn = QPushButton("Clear held result")
        self.hold_btn.clicked.connect(self.hold_result); self.clear_hold_btn.clicked.connect(self.clear_held)
        self.hold_info = QLabel("")
        bar.addWidget(self.hold_btn); bar.addWidget(self.clear_hold_btn); bar.addWidget(self.hold_info, 1)
        fl.addLayout(bar)
        self.plot = LinePlot()
        fl.addWidget(self.plot, 1)
        self.compare = QLabel(""); self.compare.setWordWrap(True); self.compare.setTextFormat(Qt.PlainText)
        self.compare.setAccessibleName("Comparison with the held result")
        fl.addWidget(self.compare)
        self.table = QTableWidget(0, 0)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAccessibleName("Results table")
        self.background = QTextBrowser(); self.background.setOpenLinks(False)
        self.background.setAccessibleName("Background")
        self.background.document().setDefaultFont(self.font())        # rich text never falls back to another family
        self.slides = SlideSection()                                   # the lab's lecture slides, under the text
        self.background_page = BackgroundSplit(self.background, self.slides)   # text above, slides below
        self.slides.appeared.connect(self.background_page.rebalance)
        self.stepper = StepperPanel(on_index=self._sync_table_row, on_reduce_motion=self._set_reduce_motion)
        self.stepper.set_reduce_motion(self.reduce_motion)
        self.stepper.restore_panels_btn.clicked.connect(lambda: self.focus_stepper(False))
        self.network = NetworkPanel(on_inspect=self._on_inspect, mono=self.mono)
        self.security = SecurityPanel()                                # the Lab 4 pictures share the Network tab
        self.energy = EnergyPanel()
        self.energy.set_reduce_motion(self.reduce_motion)
        self.sim_host = _SimulationHost()
        self.sim_host.addWidget(self.network)
        self.sim_host.addWidget(self.security)
        self.sim_host.set_popable(self.security)
        self.focus_btn = QPushButton("Focus view")                    # next to Pop out, in the tab bar's corner (no extra height)
        self.focus_btn.setToolTip("Hide the side panels so this tab can use the whole window (Esc or Ctrl+Shift+V restores them)")
        self.focus_btn.setAccessibleName("Focus view of the simulation")
        self.focus_btn.setVisible(False)
        self.focus_btn.clicked.connect(self._toggle_focus)
        corner = QWidget()
        cl = QHBoxLayout(corner); cl.setContentsMargins(0, 0, 0, 0); cl.setSpacing(UNIT // 2)
        cl.addWidget(self.focus_btn); cl.addWidget(self.sim_host.pop_btn)
        self.tabs.setCornerWidget(corner, Qt.TopRightCorner)
        self.sim_host.pop_requested.connect(self.pop_out_current)
        self.sim_host.pop_changed.connect(self._sync_pop_btn)
        self.sim_window: Optional[QDialog] = None                      # made on the first Pop out, then kept (size and place)
        self.tabs.addTab(fig, "Figure")
        self.tabs.addTab(self.table, "Table")
        self.tabs.addTab(self.background_page, "Background")
        self.tabs.addTab(self._scrolled(self.stepper), "Stepper")   # enabled only for results that carry a QKD trace
        self.tabs.addTab(self._scrolled(self.sim_host), "Network")   # Lab 2 results; a Lab 4 run shows its Simulation here
        self.capture = CaptureWorksheet(capture_model.CaptureSession(recorder=self._capture_record))   # Lab 4.7 blind capture
        self.capture.session.after_freeze = self._update_progress_view
        self.capture.run_requested.connect(self._capture_start)
        self.capture.pair_finished.connect(self._capture_credit)
        self.capture.session.student_fn = lambda: getattr(self.session, "student_id", "") or ""
        self._capture_ctx: Optional[Tuple[str, Dict[str, Any]]] = None
        self._capture_meta: Dict[str, str] = {}
        self.capture_slot = _PopSlot(self.capture, "Capture")
        self.tabs.addTab(self._scrolled(self.capture_slot), "Capture")   # enabled only for 4.7 on an engine with qan_capture_v1
        self.energy_slot = _PopSlot(self.energy, "Energy replay")
        self.tabs.addTab(self._scrolled(self.energy_slot), "Energy")
        self.tabs.setTabEnabled(TAB_ENERGY, False)
        self.tabs.setTabEnabled(TAB_STEPPER, False)
        self.tabs.setTabEnabled(TAB_NETWORK, False)
        self.tabs.setTabEnabled(TAB_CAPTURE, False)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.hold_full = ""
        self._row_heights()
        self._update_hold_controls()
        self.quiz = QuizPage(self._quiz_submit, self._quiz_load, self._quiz_draw, self._next_lab_info, self.open_next_lab)
        self.center = QStackedWidget()                      # the experiment tabs, or a lab's quiz page
        self.center.addWidget(self.tabs)
        self.center.addWidget(self.quiz)
        return self.center

    def pop_out_simulation(self) -> None:
        """Move the one Simulation panel (state and all) into its own window; the tab keeps a short line."""
        if self.sim_host.popped:
            return
        self.focus_view(False)                              # the docks come back before the panel leaves
        if self.sim_window is None:
            dlg = _SimulationWindow(self)
            avail = QApplication.primaryScreen().availableGeometry() if QApplication.primaryScreen() else None
            dlg.resize(min(POPOUT_SIZE[0], avail.width()) if avail else POPOUT_SIZE[0],
                       min(POPOUT_SIZE[1], avail.height()) if avail else POPOUT_SIZE[1])   # room for the picture and the details
            dlg.dock_btn.clicked.connect(dlg.close)
            dlg.setPalette(self.theme.qpalette())
            self.sim_window = dlg
        self.sim_host.release(self.security)
        self.sim_window.hold(self.security)
        self.security.set_roomy(True)
        self.sim_window.show()
        self.sim_window.raise_()
        self.sim_host.setCurrentWidget(self.security)

    def dock_simulation(self) -> None:
        """Bring the panel back into the tab (the pop-out window closed, or Dock back)."""
        if not self.sim_host.popped:
            return
        self.sim_window.release()
        self.security.set_roomy(False)
        self.sim_window.hide()                              # a no-op when it was the window's own close that got us here
        self.sim_host.take_back(self.security)
        self.sim_host.setCurrentWidget(self.security if self.tabs.tabText(TAB_NETWORK) == "Simulation" else self.network)

    # ---- Pop out and Focus view for the simulation tabs (Network / Simulation, Energy, Capture; Stepper has Focus view only)
    def _pop_info(self, index: int):
        """(slot, panel, window title) of an Energy / Capture tab, or None."""
        return {TAB_ENERGY: (self.energy_slot, self.energy, "Energy"),
                TAB_CAPTURE: (self.capture_slot, self.capture, "Capture")}.get(index)

    def _tab_popped(self, index: int) -> bool:
        info = self._pop_info(index)
        return info[0].popped if info else (index == TAB_NETWORK and self.sim_host.popped)

    def pop_out_current(self) -> None:
        """Pop out whichever simulation tab is on show."""
        if self._pop_info(self.tabs.currentIndex()) is not None:
            self.pop_out_tab(self.tabs.currentIndex())
        else:
            self.pop_out_simulation()

    def pop_out_tab(self, index: int) -> None:
        """Move the Energy / Capture panel (state and all) into its own window; its tab keeps a short line."""
        info = self._pop_info(index)
        if info is None or info[0].popped:
            return
        slot, panel, title = info
        self.focus_view(False)                              # the docks come back before the panel leaves
        dlg = self._pop_windows.get(index)
        if dlg is None:
            dlg = _SimulationWindow(self, title, dock=lambda i=index: self.dock_tab(i))
            avail = QApplication.primaryScreen().availableGeometry() if QApplication.primaryScreen() else None
            dlg.resize(min(POPOUT_SIZE[0], avail.width()) if avail else POPOUT_SIZE[0],
                       min(POPOUT_SIZE[1], avail.height()) if avail else POPOUT_SIZE[1])
            dlg.dock_btn.clicked.connect(dlg.close)
            dlg.setPalette(self.theme.qpalette())
            self._pop_windows[index] = dlg
        slot.release()
        dlg.hold(panel)
        if panel is self.energy:
            self.energy.set_roomy(True)
        dlg.show()
        dlg.raise_()
        self._sync_pop_btn()

    def dock_tab(self, index: int) -> None:
        """Bring an Energy / Capture panel back into its tab (its window closed, or Dock back)."""
        info = self._pop_info(index)
        if info is None or not info[0].popped:
            return
        slot, panel, _title = info
        dlg = self._pop_windows[index]
        dlg.release()
        if panel is self.energy:
            self.energy.set_roomy(self._view_focus_tab == TAB_ENERGY)
        dlg.hide()                                          # a no-op when it was the window's own close that got us here
        slot.take_back()
        self._sync_pop_btn()

    def _sync_pop_btn(self) -> None:
        """Pop out and Focus view are offered only on a simulation tab that is on show with its panel docked."""
        idx = self.tabs.currentIndex()
        enabled = self.tabs.isTabEnabled(idx)
        if idx == TAB_NETWORK:
            self.sim_host.pop_btn.setVisible(self.sim_host.pop_ok)
            docked = not self.sim_host.placeholder.isVisibleTo(self.sim_host)
        else:
            info = self._pop_info(idx)
            self.sim_host.pop_btn.setVisible(info is not None and enabled and not info[0].popped)
            docked = not (info and info[0].popped)
        self.focus_btn.setVisible(idx in FOCUS_TABS and enabled and docked)
        self._sync_focus_btn()

    def _sync_focus_btn(self) -> None:
        focused = (self._stepper_focus_docks is not None) if self.tabs.currentIndex() == TAB_STEPPER else self._view_focus_docks is not None
        self.focus_btn.setText("Show panels" if focused else "Focus view")
        self.focus_btn.setAccessibleName("Show the panels hidden by Focus view" if focused else "Focus view of the simulation")

    def _sync_focus_esc(self) -> None:
        if hasattr(self, "sc_focus_esc"):
            focused = self._view_focus_docks is not None or self._stepper_focus_docks is not None
            self.sc_focus_esc.setEnabled(focused and not self._running())

    def _toggle_focus(self) -> None:
        if self.tabs.currentIndex() == TAB_STEPPER:
            self.focus_stepper(self._stepper_focus_docks is None)
        else:
            self.focus_view(self._view_focus_docks is None)

    def _leave_focus(self) -> None:
        """Esc: leave whichever Focus view is on."""
        self.focus_view(False)
        self.focus_stepper(False)

    def focus_view(self, on: bool) -> None:
        """Save each dock's visibility and give the whole window to the Simulation / Network, Energy or Capture tab
        until restored."""
        idx = self.tabs.currentIndex()
        if on and (idx not in (TAB_NETWORK, TAB_ENERGY, TAB_CAPTURE) or not self.tabs.isTabEnabled(idx) or self._tab_popped(idx)
                   or self.center.currentWidget() is not self.tabs):
            return
        if not on and self._view_focus_docks is None:
            return
        if on and self._view_focus_docks is None:
            if self._stepper_focus_docks is not None:
                self.focus_stepper(False)
            self._view_focus_docks = {d: d.isVisible() for d in self._stepper_docks()}
            self._view_focus_tab = idx
            self._view_focus_size = self.size()
            for d in self._stepper_docks():
                d.hide()
            self.layout().invalidate(); self.layout().activate()
            w, h = self.avail_size()
            self.resize(min(self.width(), w), min(self.height(), h))
        elif not on and self._view_focus_docks is not None:
            saved, self._view_focus_docks = self._view_focus_docks, None
            self._view_focus_tab = None
            for d, was_visible in saved.items():
                d.setVisible(was_visible)
            self.layout().invalidate(); self.layout().activate()
            if self._view_focus_size is not None:
                self.resize(self._view_focus_size)
            self._view_focus_size = None
        focused = self._view_focus_docks is not None
        sim_focus = focused and self._view_focus_tab == TAB_NETWORK
        for pg in (self.network, self.security):
            if not (self.sim_host.popped and pg is self.security):
                pg.set_roomy(sim_focus)
        if not self.energy_slot.popped:                       # a popped Energy panel stays roomy in its own window
            self.energy.set_roomy(focused and self._view_focus_tab == TAB_ENERGY)
        self._sync_focus_btn()
        self.act_focus_view.setChecked(focused)
        self._sync_focus_esc()

    def _on_tab_changed(self, index: int) -> None:
        if index != self._view_focus_tab:
            self.focus_view(False)
        self._sync_pop_btn()
        if index != TAB_NETWORK and not self.sim_host.popped:
            self.security.pause()
        if index != TAB_STEPPER:
            self.stepper.pause()
            if self._stepper_focus_docks is not None:
                self.focus_stepper(False)
        else:
            self._auto_focus_stepper()
        if index != TAB_ENERGY and not self.energy_slot.popped:
            self.energy.pause()
        if not self._tab_guard and self._running():
            self._tab_before_run = index                      # the student picked another tab while the run was going

    @staticmethod
    def _scrolled(page: QWidget) -> "FitScroll":
        """A detailed tab page in its own scroll area: on a small screen the page scrolls instead of forcing the whole
        window to be larger than the screen."""
        return FitScroll(page)

    def _sync_table_row(self, i: int) -> None:
        if 0 <= i < self.table.rowCount():
            self.table.selectRow(i)

    def _stepper_docks(self) -> Tuple[QDockWidget, ...]:
        return (self.d_labs, self.d_params, self.d_activity, self.d_notes,
                self.d_console, self.d_prov, self.d_progress)

    def focus_stepper(self, on: bool) -> None:
        """Save each dock's visibility and give a small screen to Stepper until restored."""
        if on and self.stepper.trace is None:
            return
        if on and self.tabs.currentIndex() != TAB_STEPPER:
            self.tabs.setCurrentIndex(TAB_STEPPER)
        if on and self._stepper_focus_docks is None:
            self._stepper_focus_docks = {d: d.isVisible() for d in self._stepper_docks()}
            self._stepper_focus_size = self.size()
            for d in self._stepper_docks():
                d.hide()
            self.layout().invalidate(); self.layout().activate()
            w, h = self.avail_size()
            self.resize(min(self.width(), w), min(self.height(), h))
        elif not on and self._stepper_focus_docks is not None:
            saved, self._stepper_focus_docks = self._stepper_focus_docks, None
            for d, was_visible in saved.items():
                d.setVisible(was_visible)
            self.layout().invalidate(); self.layout().activate()
            if self._stepper_focus_size is not None:
                self.resize(self._stepper_focus_size)
            self._stepper_focus_size = None
        focused = self._stepper_focus_docks is not None
        self.stepper.set_focus_layout(focused)
        self.act_focus_stepper.setChecked(focused)
        self.stepper.restore_panels_btn.setVisible(focused)
        self._sync_focus_btn()
        self._sync_focus_esc()

    def _auto_focus_stepper(self) -> None:
        if self.stepper.visual is None or self._stepper_focus_docks is not None:
            return
        w, h = self.avail_size()
        normal = self._need.get(self.text_pt) if self._need else self._required()
        if w < normal[0] or h < normal[1]:
            self.focus_stepper(True)

    def _dock(self, title: str, widget: QWidget, area) -> QDockWidget:
        d = QDockWidget(title, self)
        d.setObjectName(title.replace(" ", "_")); d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetClosable)
        self.addDockWidget(area, d)
        return d

    def _build_docks(self) -> None:
        # Labs tree
        self.tree = QTreeWidget(); self.tree.setHeaderHidden(True); self.tree.setAccessibleName("Labs")
        self.tree_edge = _EdgeDelegate(self.tree); self.tree.setItemDelegate(self.tree_edge)
        self.tree.currentItemChanged.connect(self._on_select)
        self.d_labs = self._dock("Labs", self.tree, Qt.LeftDockWidgetArea)
        self.d_labs.setMinimumWidth(345)                  # the Setups buttons need this without clipping
        # Parameters (scrolls at any font size)
        pw = QWidget(); pl = QVBoxLayout(pw)
        pl.setContentsMargins(UNIT + 4, UNIT, UNIT + 4, UNIT + 4); pl.setSpacing(UNIT)
        self.question = QLabel(""); self.question.setWordWrap(True); self.question.setTextFormat(Qt.PlainText)
        qf = QFont(self.question.font()); qf.setBold(True); self.question.setFont(qf)
        pl.addWidget(self.question)
        self.form_host = QWidget(); self.form = QFormLayout(self.form_host); self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.form.setVerticalSpacing(UNIT - 2); self.form.setHorizontalSpacing(UNIT - 2)
        pl.addWidget(self.form_host)
        self.seed = QSpinBox(); self.seed.setRange(0, 2 ** 31 - 1); self.seed.setAccessibleName("Random seed")
        self.form.addRow("Random seed", self.seed)
        self.form.labelForField(self.seed).setWordWrap(True)
        row = QHBoxLayout(); row.setSpacing(UNIT - 2)
        self.run_btn = WrapPush("Run (explore)"); self.stop_btn = WrapPush("Stop")
        self.run_btn.setToolTip("Run with the settings above (Ctrl+R).")
        self.stop_btn.setToolTip("Stop the running job (Esc)")
        self.run_btn.clicked.connect(self.run); self.stop_btn.clicked.connect(self.stop)
        row.addWidget(self.run_btn); row.addWidget(self.stop_btn); pl.addLayout(row)
        self.auto_check = WrapCheck("Rerun when I change a control")
        self.auto_check.setChecked(True)
        self.auto_check.setToolTip("Available after your first run of this experiment in this session. These runs "
                                   "are recorded in your run history.")
        pl.addWidget(self.auto_check)
        self.run_blocked = QLabel(""); self.run_blocked.setWordWrap(True); pl.addWidget(self.run_blocked)
        pl.addStretch()
        ps = QScrollArea(); ps.setWidgetResizable(True); ps.setFrameShape(QFrame.NoFrame); ps.setWidget(pw)
        ps.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.d_params = self._dock("Parameters", ps, Qt.RightDockWidgetArea)
        self.d_params.setMinimumWidth(340)
        # Setups: two optional presets per experiment
        self.activity = ActivityPanel(self.load_setup)
        self.d_activity = self._dock("Setups", self.activity, Qt.LeftDockWidgetArea)
        self.splitDockWidget(self.d_labs, self.d_activity, Qt.Vertical)      # under the Labs tree, which is short
        # Notes: one free notebook per experiment; the panel scrolls when it is too short for the box's minimum height.
        nw = QWidget(); nl = QVBoxLayout(nw); nl.setContentsMargins(UNIT + 4, UNIT - 2, UNIT + 4, UNIT - 2); nl.setSpacing(UNIT - 2)
        self.notes_edit = QPlainTextEdit(); self.notes_edit.setAccessibleName("Your notes")
        self.notes_edit.setPlaceholderText("Your notes for this experiment")
        self._notes_timer = QTimer(self); self._notes_timer.setSingleShot(True); self._notes_timer.setInterval(1500)
        self._notes_timer.timeout.connect(self._notes_flush)
        self.notes_edit.textChanged.connect(self._notes_typed)
        self._notes_height()
        nl.addWidget(self.notes_edit)
        self.notes_fit = notes = FitScroll(nw); notes.keep_visible(self.notes_edit)
        self.d_notes = self._dock("Notes", notes, Qt.BottomDockWidgetArea)
        # Command window, provenance, progress
        self.console = QPlainTextEdit(); self.console.setReadOnly(True); self.console.setFont(self.mono)
        self.console.setAccessibleName("Command window")
        self.console.setMaximumBlockCount(5000)
        self.d_console = self._dock("Command Window", self.console, Qt.BottomDockWidgetArea)
        self.prov = QPlainTextEdit(); self.prov.setReadOnly(True); self.prov.setFont(self.mono)
        self.prov.setAccessibleName("Provenance")
        self.d_prov = self._dock("Provenance", self.prov, Qt.BottomDockWidgetArea)
        self.progress_view = QTextBrowser(); self.progress_view.setAccessibleName("Course progress")
        self.progress_view.document().setDefaultFont(self.font())
        self.next_btn = WrapPush(""); self.next_btn.setAccessibleName("Start the next lab")   # the home area's Start Lab N+1
        self.next_btn.clicked.connect(self.open_next_lab); self.next_btn.hide()
        self.capstone_btn = WrapPush(""); self.capstone_btn.setAccessibleName("Start the Capstone")   # separate from the next-lab button
        self.capstone_btn.clicked.connect(self.open_capstone); self.capstone_btn.hide()
        pbox = QWidget(); pbl = QVBoxLayout(pbox); pbl.setContentsMargins(0, 0, 0, 0)
        pbl.addWidget(self.next_btn); pbl.addWidget(self.capstone_btn); pbl.addWidget(self.progress_view)
        self.d_progress = self._dock("Progress", pbox, Qt.BottomDockWidgetArea)
        self.tabifyDockWidget(self.d_notes, self.d_console)
        self.tabifyDockWidget(self.d_console, self.d_prov)
        self.tabifyDockWidget(self.d_prov, self.d_progress)
        self.d_notes.raise_()
        self.resizeDocks([self.d_notes], [190], Qt.Vertical)
        # side panels just wide enough for their contents, so the Network page fits a 1280x800 window without scrolling
        self.resizeDocks([self.d_labs, self.d_params], [SIDE_DOCK_W, SIDE_DOCK_W], Qt.Horizontal)
        self._log("QuAM Education Lab. Choose an experiment in the Labs tree.")

    def _build_menus(self) -> None:
        mb = self.menuBar()
        fm = mb.addMenu("&File")
        self.act_save = QAction("&Submit run to my record", self, shortcut=QKeySequence.Save, triggered=self.save)
        self.act_save.setEnabled(False)
        fm.addAction(self.act_save)
        fm.addAction(QAction("Open my &records folder", self, triggered=self.open_records))
        self.act_switch = QAction("S&witch student...", self, triggered=self.switch_user)
        self.act_switch.setEnabled(self.session is not None)
        fm.addAction(self.act_switch)
        fm.addSeparator()
        fm.addAction(QAction("&Quit", self, shortcut=QKeySequence.Quit, triggered=self.close))
        rm = mb.addMenu("&Run")
        self.act_run = QAction("&Run (explore)", self, shortcut=QKeySequence("Ctrl+R"), triggered=self.run)
        self.act_stop = QAction("&Stop", self, shortcut=QKeySequence("Esc"), triggered=self.stop)
        rm.addAction(self.act_run); rm.addAction(self.act_stop)
        vm = mb.addMenu("&View")
        for d in (self.d_labs, self.d_params, self.d_activity, self.d_notes, self.d_console, self.d_prov, self.d_progress):
            vm.addAction(d.toggleViewAction())
        vm.addSeparator()
        self.act_focus_stepper = QAction("Focus Stepper", self, checkable=True, shortcut=QKeySequence("Ctrl+Shift+F"))
        self.act_focus_stepper.setEnabled(False)
        self.act_focus_stepper.triggered.connect(self.focus_stepper)
        vm.addAction(self.act_focus_stepper)
        self.act_focus_view = QAction("Focus view (Simulation, Energy, Capture)", self, checkable=True, shortcut=QKeySequence("Ctrl+Shift+V"))
        self.act_focus_view.triggered.connect(self.focus_view)
        self.sc_focus_esc = QShortcut(QKeySequence("Esc"), self, activated=self._leave_focus)
        self.sc_focus_esc.setEnabled(False)                   # Esc leaves Focus view; while a run is going it stays Stop
        vm.addAction(self.act_focus_view)
        vm.addAction(QAction("Restore panels", self, triggered=lambda: (self.focus_stepper(False), self.focus_view(False))))
        vm.addSeparator()
        am = vm.addMenu("&Appearance")
        self.appearance_group = QActionGroup(self)
        for key in APPEARANCES:
            act = QAction(APPEARANCE_LABELS[key], self, checkable=True)
            act.setData(key)
            act.triggered.connect(lambda _checked=False, k=key: self.set_appearance(k))
            self.appearance_group.addAction(act); am.addAction(act)
        cm = vm.addMenu("&Colors")
        self.colors_group = QActionGroup(self)
        for key in COLOR_SETS:
            act = QAction(COLOR_SET_LABELS[key], self, checkable=True)
            act.setData(key)
            act.triggered.connect(lambda _checked=False, k=key: self.set_colors(k))
            self.colors_group.addAction(act); cm.addAction(act)
        vm.addSeparator()
        tm = vm.addMenu("&Text size")
        tm.setToolTipsVisible(True)
        self.act_bigger = QAction("&Increase", self, triggered=lambda: self.step_text(1))
        self.act_bigger.setShortcuts([QKeySequence("Ctrl+="), QKeySequence("Ctrl++")])
        self.act_smaller = QAction("&Decrease", self, triggered=lambda: self.step_text(-1))
        self.act_smaller.setShortcut(QKeySequence("Ctrl+-"))
        self.act_reset_size = QAction(f"&Reset to {FONT_PT} pt", self, triggered=lambda: self.set_text_pt(FONT_PT))
        self.act_reset_size.setShortcut(QKeySequence("Ctrl+0"))
        for act in (self.act_bigger, self.act_smaller, self.act_reset_size):
            tm.addAction(act)
        tm.addSeparator()
        self.size_group = QActionGroup(self)
        for pt in TEXT_SIZES:
            act = QAction(f"{pt} pt", self, checkable=True)
            act.setData(pt)
            act.triggered.connect(lambda _checked=False, k=pt: self.set_text_pt(k))
            self.size_group.addAction(act); tm.addAction(act)
        tm.aboutToShow.connect(self._update_text_actions)       # the screen may have changed since the sizes were measured
        vm.addSeparator()
        vm.addAction(QAction("Clear command window", self, triggered=self.console.clear))
        hm = mb.addMenu("&Help")
        hm.addAction(QAction("Course progress", self, triggered=lambda: (self.d_progress.show(), self.d_progress.raise_())))
        hm.addAction(QAction("About and model limits", self, triggered=self.about))
        hm.addAction(QAction("Content and engine versions", self, triggered=self.show_versions))
        # The header strip: the application's name on the left, the Light mode / Dark mode choice on the right (the same
        # two actions as the View menu, so there is one source of truth), over a gradient from the theme. Where the menus
        # are in the window it is the menu bar's own row (the name and the choice are its corner widgets, so it costs no
        # height); where the menus are in the system bar (macOS) it is a row of its own above the Run toolbar.
        self.header_title = QLabel(f" {APP_NAME} "); self.header_title.setAccessibleName("Application name")
        self.header_title.setObjectName("headerTitle")
        self.header_choice = choice = QWidget(); choice.setObjectName("headerChoice")      # kept: the menu bar does not own it
        cl = QHBoxLayout(choice); cl.setContentsMargins(0, 0, 6, 0); cl.setSpacing(4)
        self.appearance_buttons: Dict[str, QToolButton] = {}
        for act in self.appearance_group.actions():
            btn = QToolButton(); btn.setDefaultAction(act); btn.setToolButtonStyle(Qt.ToolButtonTextOnly)
            btn.setFocusPolicy(Qt.NoFocus)                     # a click here never takes the caret out of Notes
            btn.setAutoRaise(True)
            cl.addWidget(btn)
            self.appearance_buttons[act.data()] = btn
        if self._header_row():
            hb = QToolBar("Header"); hb.setMovable(False); hb.setObjectName("headerStrip")
            self.addToolBar(hb)
            self.addToolBarBreak()
            hb.addWidget(self.header_title)
            hb.addWidget(self._gap())
            hb.addWidget(choice)
            self.header_host: QWidget = hb
        else:
            mb.setObjectName("headerStrip")
            mb.setCornerWidget(self.header_title, Qt.TopLeftCorner)
            mb.setCornerWidget(choice, Qt.TopRightCorner)
            self.header_host = mb
        mb_ = QToolBar("Main"); mb_.setMovable(False); mb_.setObjectName("Main")
        mb_.addAction(self.act_run); mb_.addAction(self.act_stop); mb_.addSeparator(); mb_.addAction(self.act_save)
        self.main_bar = mb_
        self.addToolBar(mb_)
        # the same choices as the View menu in a toolbar of their own (on a Mac the menus sit at the top of the screen,
        # easy to miss). It shares the Run row while both fit the window and wraps to a second row when they do not.
        tb = QToolBar("View"); tb.setMovable(False); tb.setObjectName("View")
        self.view_bar = tb
        self.addToolBar(tb)
        self._bars_wrapped = False
        tb.addWidget(QLabel(" Colors: "))
        for act in self.colors_group.actions():
            tb.addAction(act)
        tb.addSeparator()
        self.act_smaller.setIconText("A-"); self.act_bigger.setIconText("A+")
        self.act_smaller.setToolTip("Smaller text (Ctrl+-)"); self.act_bigger.setToolTip("Larger text (Ctrl+=)")
        tb.addAction(self.act_smaller)
        self.size_label = QLabel(f" {self.text_pt} pt "); self.size_label.setAccessibleName("Text size")
        tb.addWidget(self.size_label)
        tb.addAction(self.act_bigger)
        tb.widgetForAction(self.act_smaller).setAccessibleName("Smaller text")
        tb.widgetForAction(self.act_bigger).setAccessibleName("Larger text")
        for act in list(self.colors_group.actions()) + [self.act_smaller, self.act_bigger]:
            tb.widgetForAction(act).setFocusPolicy(Qt.NoFocus)   # a click here never takes the caret out of Notes
        self._update_text_actions()
        self._arrange_bars()
        # who is signed in, bottom right, with a way to switch
        self.switch_btn = QPushButton("Switch"); self.switch_btn.setFocusPolicy(Qt.NoFocus)
        self.switch_btn.setToolTip("Sign in as another student")
        self.switch_btn.clicked.connect(self.switch_user)
        self.switch_btn.setVisible(self.session is not None)
        self.statusBar().addPermanentWidget(self.who_label)
        self.statusBar().addPermanentWidget(self.switch_btn)

    def _header_row(self) -> bool:
        """True when the header strip needs a row of its own: the menus are in the system menu bar (macOS), so the menu
        bar's row is not in the window."""
        return self.menuBar().isNativeMenuBar()

    @staticmethod
    def _gap() -> QWidget:
        g = QWidget(); g.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        return g

    def _set_workspace_visible(self, on: bool) -> None:
        for d in (self.d_labs, self.d_params, self.d_activity, self.d_notes, self.d_console, self.d_prov, self.d_progress):
            d.setVisible(on)
        if not on:
            self.assistant.setChecked(False)                  # the panel belongs to the workspace, like the docks
        self.assistant.setVisible(on)
        self.menuBar().setEnabled(True)

    def _size_side_docks(self) -> None:
        """The Setups dock is only as tall as its content; the Labs tree gets the rest of the left column (so all of a lab,
        quiz item included, shows without scrolling when there is room)."""
        if not (self.isVisible() and self.d_labs.isVisible() and self.d_activity.isVisible()):
            return
        body = self.activity.scroll.widget()
        want = body.layout().totalHeightForWidth(max(1, self.activity.scroll.viewport().width()))
        want += self.d_activity.height() - self.activity.scroll.viewport().height() + 4          # the dock's title and frame
        total = self.d_labs.height() + self.d_activity.height()
        self.resizeDocks([self.d_labs, self.d_activity], [max(1, total - want), want], Qt.Vertical)

    def _enter_quiz_layout(self) -> None:
        """A quiz page gets the whole centre: the Parameters, Setups and Notes docks and the bottom tab group are put away
        (their arrangement is remembered); the Labs dock stays."""
        if self._quiz_layout is not None:
            return
        self._quiz_layout = self.saveState()
        for d in self._quiz_docks():
            d.hide()
            d.toggleViewAction().setEnabled(False)

    def _leave_quiz_layout(self) -> None:
        """Put the docks back exactly as they were before the quiz page opened."""
        if self._quiz_layout is None:
            return
        state, self._quiz_layout = self._quiz_layout, None
        for d in self._quiz_docks():
            d.toggleViewAction().setEnabled(True)
        self.restoreState(state)
        self._size_side_docks()

    def _quiz_docks(self) -> Tuple[QDockWidget, ...]:
        return (self.d_params, self.d_activity, self.d_notes, self.d_console, self.d_prov, self.d_progress)

    # ---- who is signed in
    @staticmethod
    def _approve_packs(packs: Dict[str, Any], problems: List[str]) -> Tuple[Dict[str, Any], List[str]]:
        """Only packs whose assessment digests match the shipped manifest may issue credit (see assessment.py)."""
        builtin, _p = load_packs(None)
        try:
            manifest = assessment.load_manifest()
        except ValueError as e:
            return {}, list(problems) + [f"no content can issue credit: {e}"]
        approved, why = assessment.approved_packs(packs, builtin, manifest, policy.STUDENT_LABS)
        return approved, list(problems) + why

    @property
    def preview(self) -> bool:
        """An instructor in gated mode previews a lab: everything opens, nothing is recorded as credit."""
        return bool(self.gated and self.session is not None and self.session.role == "instructor")

    def _load_gated(self) -> None:
        """Read and verify the signed-in student's record (None and a message when it cannot be trusted)."""
        self.gstate, self.gate_why = None, ""
        self.gstore = None
        if self.session is None:
            self.gate_why = "Nobody is signed in, so no record can be kept."
            return
        if self.preview:
            return
        self.gstore = gated_mod.GatedStore(self.session.record_dir, self.data_root, self.session.student_id or "")
        self.gstate, self.gate_why = self.gstore.try_read()

    def _admit(self) -> str:
        """"" when the signed-in person may open the selected lab, else the reason. Runs before any engine call."""
        if not self.gated:
            return ""
        self.idx = self._load_idx()
        d = policy.can_enter_lab(self.selected_lab, self.gstate, self.packs, self.preview)
        if d:
            return ""
        return d.reason + (("\n\n" + self.gate_why) if self.gate_why else "")

    def _approved_ctx(self, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Gated mode: the run context rebuilt from the approved definition of the selected lab's stage. The caller's
        lesson, operation and preset are never used; a caller's experiment that differs from the approved one (by its
        stage digest), a key for another lab or stage, unknown parameters or out-of-range numbers refuse the run."""
        try:
            lab, stage = ctx["key"]
            ex = ctx["ex"]
            seed = ctx["seed"]
            params = ctx["params"]
            approved = next((e for e in self.packs[lab]["experiments"] if e["id"] == stage and e.get("status") == "ready"), None)
            if (lab != self.selected_lab or approved is None or ex.get("id") != stage
                    or assessment.stage_digest(ex) != assessment.stage_digest(approved)
                    or not isinstance(seed, int) or isinstance(seed, bool) or not isinstance(params, dict)):
                return None
            known = {p["name"]: p for p in approved.get("params", [])}
            if not set(params) <= set(known):
                return None
            for name, v in params.items():
                prm = known[name]
                if prm.get("type") in ("int", "float"):
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        return None
                    if ("min" in prm and v < prm["min"]) or ("max" in prm and v > prm["max"]):
                        return None
        except (KeyError, TypeError, AttributeError, ValueError):
            return None
        sid = self.session.student_id if self.session is not None else None
        return {**ctx, "ex": approved, "preset": approved.get("preset_version", "1"), "student": sid,
                "lab_gen": self.gstate.lab_gen.get(lab, 0) if self.gstate is not None else 0}

    def _has_simulation(self, lab: str, ex_id: Optional[str]) -> bool:
        """True for Lab 4 and for any stage (the Capstone's C.4) whose operation is a security run with a Simulation."""
        if lab == "lab4":
            return True
        ex = next((e for e in (self.packs.get(lab) or {}).get("experiments", []) if e["id"] == ex_id), None)
        return bool(ex and ex.get("engine_experiment") in SIM_OPS)

    def _lock_text(self, lab: str) -> str:
        """Why a lab is locked, for the pages that say so; the Capstone names every lab it still needs."""
        if lab in policy.LABS and len(policy.LABS[lab].prereqs) > 1:
            return policy.can_enter_lab(lab, self.gstate, self.packs, self.preview).reason or "This lab is locked."
        return course.lock_text(lab, self.packs)

    def _labs_shown(self) -> List[str]:
        """The labs the tree, targets and progress view list: the selected lab alone in gated mode."""
        if self.gated:
            return [self.selected_lab] if self.selected_lab in self.packs else []
        return course.COURSE_ORDER + sorted(set(self.packs) - set(course.COURSE_ORDER))

    def _stage_open(self, lab: str, stage: str) -> bool:
        if not self.gated:
            return self._unlocked(lab)
        return lab == self.selected_lab and bool(policy.can_run_stage(lab, stage, self.gstate, self.packs, self.preview))

    def _load_idx(self) -> Dict[str, Any]:
        """The cleaned record. An instructor session opens every lab in memory only: nothing is written to a record."""
        if self.gated:
            self._load_gated()
            idx = gated_mod.index_view(self.gstate, self.packs)
            if self.preview:
                idx["instructor_override"] = {"active": True, "reason": "instructor preview", "set_at": ""}
            return idx
        idx = course.clean_index(self.store.load())
        if self.session is not None and self.session.role == "instructor":
            idx = dict(idx)
            idx["instructor_override"] = {"active": True, "reason": "instructor sign-in", "set_at": ""}
        return idx

    def _title(self) -> str:
        return f"{APP_NAME} - {self.session.label}" if self.session else APP_NAME

    def _who(self) -> str:
        return f"Signed in as {self.session.label}  " if self.session else ""

    def switch_user(self) -> None:
        if self.session is None:
            return
        if self._running():
            QMessageBox.information(self, "Switch", "A run is going. Stop it or let it finish, then switch.")
            return
        unsubmitted = [k for k, r in self.results.items() if not r["saved"]]
        # the box shows only the current experiment; notes typed on the others are in self.notes
        other_notes = any(n.strip() for k, n in self.notes.items() if k != self.current_key)
        quiz_started = any(a for a in self.quiz.answers.values())
        if self.notes_edit.toPlainText().strip() or other_notes or quiz_started or unsubmitted:
            if QMessageBox.question(self, "Switch", "Any quiz answers you have not submitted and any run you have not "
                                    "submitted are not kept when you switch (every run is in your run history, and every "
                                    "submitted quiz is in your record). Your notes are saved on this computer and come back "
                                    "when you sign in again. Switch anyway?") \
                    != QMessageBox.Yes:
                return
        self._notes_flush()                                   # the notes stay on this computer, in this person's own folder
        dlg = SignInDialog(self.session.data_root, self)
        accepted, session = bool(dlg.exec()), dlg.session
        dlg.deleteLater()                                     # the dialog is a child of this window: free it now, not at exit
        del dlg
        if accepted and session is not None:
            self.adopt_session(session)

    def adopt_session(self, session: Session) -> None:
        """Make the window belong to another person: forget everything held for the previous one, then load theirs."""
        self._notes_flush()                                   # the previous person's notes go to their own folder first
        self.auto_timer.stop()
        self.clear_held()
        self._clear_result()
        self.capture.reset()                                  # a half-finished blind pair belongs to the person who started it
        self._capture_ctx = None
        for name, value in self._per_person_state().items():
            setattr(self, name, value)
        self.notes_edit.blockSignals(True)
        self.notes_edit.clear()
        self.notes_edit.blockSignals(False)
        self.quiz.answers, self.quiz.result = {}, {}
        self.session = session
        self.store = ProgressStore(session.record_dir)
        self.history = History(self.store.dir)
        self.notes = notes_sidecar.load(self.store.dir, self._notes_student())
        self.idx = self._load_idx()
        self.setWindowTitle(self._title())
        self.who_label.setText(self._who())
        self._log(f"Signed in as {session.label}. Records: {self.store.dir}")
        self._refresh_course(announce=False)
        why = self._admit()                                   # the new person may not be allowed into this lab
        if why:
            self._set_workspace_visible(False)
            self.stack.setCurrentIndex(0)
            self.startup.show_error(why)
            return
        if self.stack.currentIndex() == 0 and self.caps:      # back from a refusal: the engine is already running
            self.stack.setCurrentIndex(1)
            self._set_workspace_visible(True)
        lab, ex_id = self._first_target()
        self.current_key = None
        self._select_experiment(lab, ex_id)

    @staticmethod
    def _per_person_state() -> Dict[str, Any]:
        """Every attribute that belongs to the signed-in person, with its fresh value (checked by a self-test)."""
        return {"results": {}, "notes": {}, "ran": set(), "inspections": {}, "pending_auto": None,
                "_warned_awards": set(), "last_view": None, "last_ctx": None,
                "run_ctx": None, "_tab_before_run": None, "_focus_back": None, "held": None}

    # ---- course state
    def _unlocked(self, lab: str) -> bool:
        if self.gated:
            return lab == self.selected_lab and bool(policy.can_enter_lab(lab, self.gstate, self.packs, self.preview))
        return course.is_unlocked(lab, self.idx, self.packs)

    def _needs_engine(self, pack: Dict[str, Any]) -> bool:
        """True when the connected engine cannot run any ready experiment of this lab (Lab 5 on an engine without
        energy_cyber_v1): the lab stays listed but is marked, never hidden, so the student knows why it cannot run."""
        ready = [e["id"] for e in pack["experiments"] if e.get("status") == "ready"]
        return bool(ready) and all(self.blocked.get(i) for i in ready)

    def _lab_status(self, lab: str) -> Optional[Dict[str, Any]]:
        p = self.packs.get(lab)
        return course.lab_status(p, self.idx, self.packs) if p else None

    def _refresh_course(self, announce: bool = True) -> None:
        """Reload the record, warn once about any award that no longer checks out, then refresh the tree, the Setups pane
        and the progress view. (Awards are written only when a quiz is passed, by ``_quiz_submit``.)"""
        self.idx = self._load_idx()
        for lab, why in course.invalid_awards(self.idx, self.packs):
            if lab not in self._warned_awards:
                self._warned_awards.add(lab)
                self._log(f"warning: the completion record for {lab} is ignored because {why}.")
        self._fill_tree(keep=True)
        self._update_activity()
        self._update_progress_view()

    def _fill_tree(self, keep: bool = False) -> None:
        cur = self.current_key
        self.tree.blockSignals(True)
        self.tree.clear()
        ov_idx = self.idx.get("instructor_override") or {}
        override = ov_idx.get("active")
        ov_labs = ov_idx.get("labs")                        # a student exception names its labs; a preview or sign-in opens all
        if ov_labs is None:
            ov_labs = set(self._labs_shown())
        for lab in self._labs_shown():
            pack = self.packs.get(lab)
            if not pack:
                continue
            open_ = self._unlocked(lab)
            st = self._lab_status(lab)
            passed = bool(st and (st["awarded"] or st["quiz"]["passed"]))
            if not open_:
                tag = "  [locked]"
            else:
                tag = "  [quiz passed]" if passed else ""
                if override and lab in ov_labs and not (st and st["awarded"]):
                    tag += "  [exceptional access]" if ov_idx.get("exception") else "  [instructor access]"
                if self._needs_engine(pack):
                    tag += "  [needs a newer engine]"
            top = QTreeWidgetItem([f"{lab_head(pack)}{tag}"])
            top.setToolTip(0, f"{lab_head(pack)}{tag}")
            top.setData(0, Qt.UserRole, (lab, None))
            for ex in pack["experiments"]:
                label = f"{ex['id']}  {ex['title']}"
                if ex["status"] != "ready":
                    label += "   (planned)"
                it = QTreeWidgetItem([label])
                it.setToolTip(0, f"{ex['id']}  {ex['title']}")
                it.setData(0, Qt.UserRole, (lab, ex["id"]))
                if ex["status"] != "ready" or not open_ or (self.gated and ex["status"] == "ready" and not self._stage_open(lab, ex["id"])):
                    it.setForeground(0, self.palette().placeholderText())
                top.addChild(it)
            if pack.get("quiz"):
                qlabel = f"{lab_short(lab, self.packs)} quiz" + ("   (passed)" if passed else "")
                qi = QTreeWidgetItem([qlabel])
                qi.setToolTip(0, f"{lab_short(lab, self.packs)} quiz: {pack['quiz']['pass_pct']} % to pass")
                qi.setData(0, Qt.UserRole, (lab, QUIZ_ID))
                if not open_ or (self.gated and not self._quiz_open(lab)):
                    qi.setForeground(0, self.palette().placeholderText())
                top.addChild(qi)
            self.tree.addTopLevelItem(top)
            top.setExpanded(open_)
        self.tree.blockSignals(False)
        if keep and cur:
            for i in range(self.tree.topLevelItemCount()):
                t = self.tree.topLevelItem(i)
                for j in range(t.childCount()):
                    if t.child(j).data(0, Qt.UserRole) == cur:
                        self.tree.blockSignals(True); self.tree.setCurrentItem(t.child(j)); self.tree.blockSignals(False)

    def _select_experiment(self, lab: str, ex_id: str) -> None:
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for j in range(top.childCount()):
                if top.child(j).data(0, Qt.UserRole) == (lab, ex_id):
                    self.tree.setCurrentItem(top.child(j))
                    return

    def _notes_student(self) -> str:
        return (getattr(self.session, "student_id", "") or "") if self.session is not None else ""

    def _notes_typed(self) -> None:
        """Typing in the box: keep it in memory now and on disk a moment later (a separate file, never the signed record)."""
        if self.current_key is not None and self.current_key[1] != QUIZ_ID and self.notes_edit.isEnabled():
            self._notes_timer.start()

    def _notes_flush(self) -> None:
        self._notes_timer.stop()
        if self.current_key is not None and self.current_key[1] != QUIZ_ID and self.notes_edit.isEnabled():
            self.notes[self.current_key] = self.notes_edit.toPlainText()
        if getattr(self, "preview", False):
            return
        if not notes_sidecar.save(self.store.dir, self._notes_student(), self.notes):
            self._log("   your notes could not be saved on this computer; they stay in the window until you close it")

    def _on_select(self, cur: Optional[QTreeWidgetItem], _prev) -> None:
        if cur is None:
            return
        lab, ex_id = cur.data(0, Qt.UserRole)
        if self.current_key is not None and self.current_key[1] != QUIZ_ID:   # keep the notes with their experiment
            self.notes[self.current_key] = self.notes_edit.toPlainText()
            self._notes_flush()
        if self.current_key != (lab, ex_id):
            self.clear_held()                                 # a held result belongs to one experiment only
        self.auto_timer.stop()
        self.pending_auto = None
        self.current_key = (lab, ex_id)
        if not self._has_simulation(lab, ex_id):
            self.dock_simulation()                          # only Lab 4 (and Capstone C.4) has a Simulation: no empty pop-out stays open
        if (lab, ex_id) not in ENERGY_KEYS:
            self.dock_tab(TAB_ENERGY)
        pack = self.packs[lab]
        self.current_pack = pack
        locked = not self._unlocked(lab)
        if ex_id == QUIZ_ID:
            self._show_quiz(lab, pack, locked)
            return
        self._leave_quiz_layout()
        self.notes_edit.setEnabled(True)
        if self.current_key not in self.notes:                # a first visit: an older record's prediction and explanation come back as notes
            self.notes[self.current_key] = progress_mod.migrated_notes(self.idx, lab, ex_id)
        self.notes_edit.setPlainText(self.notes.get(self.current_key, ""))
        self.center.setCurrentWidget(self.tabs)
        ex = next((e for e in pack["experiments"] if e["id"] == ex_id), None) if ex_id else None
        stage_closed = bool(self.gated and ex and ex["status"] == "ready" and not locked and not self._stage_open(lab, ex["id"]))
        self.current_ex = ex if ex and ex["status"] == "ready" and not locked and not stage_closed else None
        if stage_closed:
            d = policy.can_run_stage(lab, ex["id"], self.gstate, self.packs, self.preview)
            self.statusBar().showMessage(d.reason, 8000)
            self._log("   " + d.reason)
        self._render_background(pack, ex, locked)
        self._build_form()
        stored = self.results.get(self.current_key)
        if stored and not locked and not stage_closed:        # this experiment's own last result, never another's
            self._render(stored["view"], stored["ctx"])
            self.act_save.setEnabled(not stored["saved"] and self._single_run_submittable())
        else:
            self._clear_result()
        self._update_controls()
        self._update_activity()
        self._sync_capture_tab()
        credited_by_pair = bool(self.current_ex is not None and self.current_ex.get("credit_evidence") and self.gated and not self.preview)
        self.run_btn.setText("Run (explore, not recorded)" if credited_by_pair else "Run (explore)")
        if (self.current_ex is not None and self.current_ex.get("credit_evidence") and not stored
                and self.tabs.isTabEnabled(TAB_CAPTURE)):
            self.tabs.setCurrentIndex(TAB_CAPTURE)            # 4.7 is recorded only from here (a blind A/B pair), never from one run
            QTimer.singleShot(0, self._show_capture_buttons)
            self.statusBar().showMessage(f"Experiment {self.current_ex['id']} is recorded from this Capture tab: finish runs A and B "
                                         "and the reflection.", 10000)
            return
        self.tabs.setCurrentIndex(TAB_FIGURE if stored and not locked and not stage_closed else TAB_BACKGROUND)

    # ---- the quiz page
    def _quiz_status_text(self, lab: str) -> str:
        st = self._lab_status(lab)
        q = st["quiz"] if st else {"attempts": 0, "best_pct": None, "passed": False}
        pack = self.packs.get(lab) or {}
        if st and st["awarded"] and not q["passed"]:
            return "Completed under the earlier course rules; this lab's quiz is optional practice."
        if not q["attempts"]:
            return "You have not tried this quiz yet."
        n = q["attempts"]
        times = f"{n} attempt{'s' if n != 1 else ''}"
        if q["passed"]:
            return f"Your record: passed (best {q['best_pct']:.0f} %, {times})."
        return f"Your record: not passed yet (best {q['best_pct']:.0f} %, {times}; pass mark {course.pass_pct_of(pack)} %)."

    def _show_quiz(self, lab: str, pack: Dict[str, Any], locked: bool) -> None:
        """A lab's quiz fills the centre; the experiment-only panels are emptied (no parameters, no run)."""
        self.current_ex = None
        self._enter_quiz_layout()
        self.notes_edit.setPlainText("")
        self.notes_edit.setEnabled(False)
        self._clear_result()
        self._build_form()
        self._update_controls()
        self._update_activity()
        if self.gated and not locked and not self._quiz_open(lab):
            locked, lock_why = True, policy.can_take_quiz(lab, self.gstate, self.packs, self.preview).reason
        else:
            lock_why = self._lock_text(lab) if locked and not self.gated else (
                policy.can_enter_lab(lab, self.gstate, self.packs, self.preview).reason if locked else "")
        self.quiz.show_quiz(lab, pack, status_text=self._quiz_status_text(lab),
                            locked_text=lock_why if locked else "",
                            can_load=bool(self.caps) and not self._running())
        self.center.setCurrentWidget(self.quiz)

    def _quiz_load(self, lab: str, ex_id: str, setup_id: str) -> None:
        """'Load this setup' on a simulation question: open that experiment and fill in the setup (the student presses
        Run, then returns to the quiz in the tree)."""
        if self._running() or not self._unlocked(lab):
            return
        if self.gated and not self._quiz_open(lab):            # a quiz-page setup button works only while the quiz is open
            return
        self._select_experiment(lab, ex_id)
        self.load_setup(setup_id)

    def _quiz_open(self, lab: str) -> bool:
        if not self.gated:
            return self._unlocked(lab)
        return lab == self.selected_lab and bool(policy.can_take_quiz(lab, self.gstate, self.packs, self.preview))

    def _quiz_key(self) -> str:
        """Who the quiz draw belongs to: the signed-in student's ID, the instructor, or "local" when nobody signed in."""
        if self.session is None:
            return "local"
        return self.session.student_id if self.session.role == "student" and self.session.student_id else "instructor"

    def _quiz_draw(self, lab: str) -> List[Tuple[str, List[int]]]:
        """The questions the next attempt at this lab's quiz serves (one per slot) and how their options are ordered."""
        pack = self.packs.get(lab)
        if not pack or not pack.get("quiz"):
            return []
        if self.gated:
            if not self._quiz_open(lab):                      # another lab, or a quiz that is not open: nothing is served
                return []
            if self.gstore is None:                           # a preview or an unverified record: a draw to look at, never recorded
                return course.draw_quiz(pack["quiz"], self._quiz_key(), [], lab)
            try:
                return self.gstore.expected_draw(lab, self.packs)
            except gated_mod.GatedError:
                return course.draw_quiz(pack["quiz"], self._quiz_key(), [], lab)
        return course.draw_quiz(pack["quiz"], self._quiz_key(), course.lab_attempts(self.store.load(), lab), lab)

    def _quiz_submit(self, lab: str, answers: Dict[str, int], served: Optional[List[str]] = None,
                     order: Optional[Dict[str, List[int]]] = None) -> Optional[Dict[str, Any]]:
        """Score and record one attempt. A pass writes the lab's award (replacing a broken one) and opens the next lab.
        ``served`` and ``order`` come from the quiz page (the draw it showed); without them the current draw is meant."""
        pack = self.packs.get(lab)
        if not pack or not pack.get("quiz") or not self._unlocked(lab):
            self.quiz.say("this lab's quiz is not open for you right now.")
            return None
        if self.gated:
            return self._quiz_submit_gated(lab, pack, answers, served, order)
        if served is None:
            drawn = self._quiz_draw(lab)
            served, order = [qid for qid, _ in drawn], {qid: o for qid, o in drawn}
        score = course.score_attempt(pack, answers, served)
        if not score["valid"]:
            self._log("   the quiz attempt does not match the lab's question slots and was not recorded.")
            self.quiz.say("the answers do not match the questions shown. Press Try again.")
            return None
        try:
            at = self.store.add_quiz_attempt(lab, pack["quiz"]["version"], answers, score["pct"], score["passed"],
                                             served=served, order=order)
        except OSError as e:
            self._log(f"   could not record the quiz attempt: {e}")
            return {"score": score, "note": f"This attempt could not be saved to your record ({e}), so it does not count."}
        n = course.COURSE_ORDER.index(lab) + 1 if lab in course.COURSE_ORDER else 0
        short = lab_short(lab, self.packs)
        nxt = course.COURSE_ORDER[n] if n and n < len(course.COURSE_ORDER) else None
        was_open = self._unlocked(nxt) if nxt else True
        note = ""
        self._log(f"   {short} quiz: {score['correct']} of {score['total']} ({score['pct']:.0f} %), "
                  + ("passed." if score["passed"] else "not passed."))
        if score["passed"]:
            fresh = course.clean_index(self.store.load())
            if not course.has_valid_award(lab, fresh, self.packs):
                broken = any(isinstance(a, dict) and a.get("lab") == lab for a in fresh.get("lab_awards", []))
                try:
                    self.store.award_lab(lab, course.CURRICULUM_ID, pack["content_version"],
                                         {"kind": "quiz", "attempt_at": at}, replace_invalid=broken)
                except OSError as e:
                    self._log(f"   could not record the completion of {short}: {e}")
                    note = f"The pass could not be saved to your record ({e})."
        self._refresh_course()
        if score["passed"] and not note:
            note = f"Lab {nxt[3:]} is now open." if nxt and not was_open and self._unlocked(nxt) else ""
            if lab == "capstone" and not note:
                note = "Capstone complete: you have finished every lab and the Capstone."
            if note:
                self._log("   " + note)
                self.statusBar().showMessage(f"{short} quiz passed. {note}", 10000)
        self.quiz.status_text = self._quiz_status_text(lab)
        return {"score": score, "note": note}

    def _quiz_submit_gated(self, lab: str, pack: Dict[str, Any], answers: Dict[str, int], served: Optional[List[str]],
                           order: Optional[Dict[str, List[int]]]) -> Optional[Dict[str, Any]]:
        """Gated mode: the store re-checks the course rules, the draw and the stages inside its lock, then writes the
        attempt (and on a pass the completion) in one authenticated replace. Nothing is recorded in any other way."""
        d = policy.can_take_quiz(lab, self.gstate, self.packs, self.preview)
        if not d or self.gstore is None:
            why = d.reason if not d else "an instructor preview records nothing."
            self._log("   the quiz result was not recorded: " + why)
            self.quiz.say(why)
            return None
        try:
            res = self.gstore.record_quiz(lab, answers, served, order, self.packs)
        except gated_mod.GatedError as e:
            self._log(f"   the quiz attempt was not recorded: {e.message}")
            self._refresh_course()
            sc = course.score_attempt(pack, answers, served) if served else {"valid": False}
            if not sc.get("valid"):
                self.quiz.say(e.message)
                return None
            return {"score": sc, "note": "This attempt could not be saved to your record, so it does not count. " + e.message}
        score = res["score"]
        self._log(f"   {lab_short(lab, self.packs)} quiz: {score['correct']} of {score['total']} ({score['pct']:.0f} %), "
                  + ("passed." if score["passed"] else "not passed."))
        self._refresh_course()
        self.quiz.status_text = self._quiz_status_text(lab)
        note = ""
        if score["passed"] and lab == "capstone" and policy.valid_completion(self.gstate, lab, self.packs):
            note = "Capstone complete: you have finished every lab and the Capstone."
            self._log("   " + note)
            self.statusBar().showMessage(note, 10000)
        return {"score": score, "note": note}

    def _render_background(self, pack: Dict[str, Any], ex: Optional[Dict[str, Any]], locked: bool) -> None:
        e = html.escape
        self.slides.show_lab(pack["lab"], locked, lab_head(pack))   # none for a locked lab or one without a deck
        out = [f"<h2>{e(lab_head(pack))}</h2>"]
        if locked:
            msg = self._lock_text(pack["lab"])
            out.append(f"<p><b>{e(msg)}</b></p><p>The lab's experiments, parameters and results stay hidden until it opens. "
                       "Your progress is in the Progress panel at the bottom.</p>")
            out.append(f"<p class='muted'>Content version {e(pack['content_version'])}</p>")
            self.background.setHtml("".join(out))
            return
        if self._needs_engine(pack):
            out.append("<p><b>This lab needs a newer lab engine.</b> Its experiments cannot run until the course pack is "
                       "re-installed. The text below still applies.</p>")
        out.append(f"<p>{e(pack['intro'])}</p>")
        bg = pack.get("background") or {}
        if bg.get("image"):
            img = os.path.join(pack["_dir"], "assets", bg["image"])
            if os.path.exists(img):
                out.append(f"<p><img src='{QUrl.fromLocalFile(img).toString()}' width='520'><br><i>{e(bg.get('caption', ''))}</i></p>")
        if ex:
            out.append(f"<h2>Experiment {e(ex['id'])}: {e(ex['title'])}</h2>")
            if ex["status"] == "ready":
                if ex.get("credit_evidence"):
                    out.append(f"<p><b>{e(ex['question'])}</b></p><p><b>This experiment is recorded from the Capture tab, not from "
                               "Run and Submit.</b> Open the Capture tab, run A and run B, answer which device sent each event, write "
                               "your reflection, and press Finish the pair. The ordinary Run button here is for exploring only; "
                               "nothing it makes is recorded. Use Notes (bottom) as your notebook.</p>")
                else:
                    out.append(f"<p><b>{e(ex['question'])}</b></p><p>Press Run to explore, or load one of the two setups "
                               "in the Setups pane (left) first. Use Notes (bottom) as your notebook.</p>")
            else:
                out.append("<p><i>Planned for a later update. It is not available yet.</i></p>")
        out.append(f"<p class='muted'>Content version {e(pack['content_version'])}</p>")
        self.background.setHtml("".join(out))

    def _build_form(self) -> None:
        self._loading_form = True
        for name, w in list(self.param_widgets.items()):
            self.form.removeRow(self._rows[name])
        self.param_widgets, self._rows = {}, {}
        ex = self.current_ex
        self.question.setText(ex["question"] if ex else "")
        if not ex:
            self._loading_form = False
            return
        for prm in ex["params"]:
            if prm["type"] == "choice":
                w = QComboBox()
                src = prm.get("choices_from")
                from_engine = self.caps.get(src, []) if isinstance(src, str) else []
                choices = [c for c in (from_engine if isinstance(from_engine, list) else []) if isinstance(c, str)] \
                    or prm.get("choices", []) or [prm["default"]]
                names = prm.get("choice_labels") or {}           # the student reads the label; the value is what is sent
                for c in choices:
                    w.addItem(str(names.get(c, c)), str(c))
                w.setCurrentIndex(max(0, w.findData(str(prm["default"]))))
                w.currentIndexChanged.connect(self._on_param_changed)
                if prm["name"] in LAB4_NETWORK and any(q["name"] == "attacker_site" for q in ex["params"]):   # Lab 4 only:
                    # a long cable name never widens the Parameters panel
                    w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                    w.setMinimumContentsLength(8)
            elif prm["type"] == "int":
                w = QSpinBox(); w.setRange(int(prm["min"]), int(prm["max"])); w.setValue(int(prm["default"]))
                if prm.get("step"):
                    w.setSingleStep(int(prm["step"]))
                w.valueChanged.connect(self._on_param_changed)
            else:
                w = QDoubleSpinBox(); w.setRange(prm["min"], prm["max"]); w.setSingleStep(prm.get("step", 1))
                w.setDecimals(prm.get("decimals", 1)); w.setValue(prm["default"])
                w.valueChanged.connect(self._on_param_changed)
            if prm.get("unit") and hasattr(w, "setSuffix"):
                w.setSuffix(f" {prm['unit']}")
            w.setAccessibleName(prm.get("label", prm["name"]))
            holder = SliderNumber(prm, w) if prm.get("ui_control") == "slider" else w
            self.form.insertRow(len(self.param_widgets), prm.get("label", prm["name"]), holder)
            self.form.labelForField(holder).setWordWrap(True)      # a long label wraps instead of widening the panel
            if prm.get("help"):                                    # one plain sentence on hover, on the label and the control
                for part in (self.form.labelForField(holder), holder, w):
                    part.setToolTip(prm["help"])
                w.setAccessibleDescription(prm["help"])
            self.param_widgets[prm["name"]] = w
            self._rows[prm["name"]] = holder
        self.seed.setValue(int((ex.get("seed") or {}).get("default", 0)))
        self.seed.setEnabled(bool((ex.get("seed") or {}).get("editable", True)))
        self._tint_controls()
        self._fit_spins()
        self._endpoint_default_pair = None
        self._sync_endpoints()
        self._sync_lab4_network()
        self._loading_form = False

    def _larger_rule_menus(self) -> Optional[Tuple[QComboBox, QComboBox]]:
        """(Network menu, Devices menu) of an experiment that has both a layout and a Smaller/Larger choice, else None."""
        pw = self.param_widgets
        if not self.current_ex or not all(k in pw for k in ("topology", "traffic_set")):
            return None
        if pw["topology"].currentData() not in security_model.PRESETS:
            return None
        if pw["traffic_set"].findData("common_endpoints") < 0 or pw["traffic_set"].findData("expanded_hierarchy") < 0:
            return None                                       # 4.6 and 4.7: only the Larger network, nothing to switch
        return pw["topology"], pw["traffic_set"]

    def _coerce_larger(self) -> None:
        """Quietly make a loaded setup or held run valid: a Larger network on a layout that has none loads as the Smaller one."""
        menus = self._larger_rule_menus()
        if menus and menus[1].currentData() == "expanded_hierarchy" and menus[0].currentData() not in security_model.LARGE_PRESETS:
            menus[1].setCurrentIndex(menus[1].findData("common_endpoints"))

    def _enforce_larger_rule(self) -> None:
        """The Larger network exists only in the Hierarchical and Meshed backbone layouts. Whichever of the two menus the student
        changed last wins: choosing Larger on another layout moves the layout to Hierarchical, and choosing another layout while
        Larger is selected moves Devices back to Smaller. One console line says what moved."""
        menus = self._larger_rule_menus()
        if not menus:
            return
        topo, traffic = menus
        if traffic.currentData() != "expanded_hierarchy" or topo.currentData() in security_model.LARGE_PRESETS:
            return
        sender = self.sender()
        if sender is traffic:
            topo.blockSignals(True)
            topo.setCurrentIndex(topo.findData("hierarchy"))
            topo.blockSignals(False)
            self._log("   The Larger network exists only in the Hierarchical and Meshed backbone networks, so the network is now "
                      f"{topo.currentText()}.")
        elif sender is topo:
            traffic.blockSignals(True)
            traffic.setCurrentIndex(traffic.findData("common_endpoints"))
            traffic.blockSignals(False)
            self._log(f"   The {topo.currentText()} network has only the Smaller network, so Devices is now {traffic.currentText()}.")

    def _sync_endpoints(self, reset: bool = False) -> None:
        """Keep the two device menus in step with the network and the selected protocol."""
        if not self.current_ex or _net_id(self.current_ex) is None:
            return
        pw = self.param_widgets
        if not all(k in pw for k in ("topology", "traffic_set", "source_device", "destination_device")):
            return
        expanded = pw["traffic_set"].currentData() == "expanded_hierarchy"
        topology = pw["topology"].currentData()
        ids = ["control", "rtu", "relay"]
        if expanded and topology in ("hierarchy", "meshed_backbone"):
            ids += ["rtu2", "relay2"]
        labels = {"control": "Control centre", "rtu": "RTU", "relay": "Protection relay",
                  "rtu2": "RTU 2", "relay2": "Protection relay 2", "__burst__": "RTU and RTU 2"}
        if _net_id(self.current_ex) == "2.1":
            proto = pw["protocol"].currentData()
            default = PROTOCOL_DEFAULT_PAIR.get(proto, ("control", "rtu"))
        else:
            default = ("control", "__burst__" if expanded and len(ids) == 5 else "rtu")
        old = (pw["source_device"].currentData(), pw["destination_device"].currentData())
        prior = getattr(self, "_endpoint_default_pair", None)
        use_default = reset or prior is None or old == prior
        for name, options, wanted in (("source_device", ids, default[0]),
                                      ("destination_device", (["__burst__"] if default[1] == "__burst__" else []) + ids,
                                       default[1])):
            widget = pw[name]
            previous = widget.currentData()
            widget.blockSignals(True)
            widget.clear()
            for device in options:
                widget.addItem(labels[device], device)
            choice = wanted if use_default or previous not in options else previous
            if name == "destination_device" and choice == "__burst__" and old[0] != default[0]:
                choice = "rtu" if old[0] != "rtu" else "rtu2"      # the burst is Control centre only; never the From device
            widget.setCurrentIndex(widget.findData(choice))
            widget.blockSignals(False)
        self._endpoint_default_pair = default

    def _sync_lab4_network(self) -> None:
        """A Lab 4 experiment's attacker (or observer) menu follows the chosen network: only a switch or cable that is in that
        picture. (The Larger network and the layout follow each other in _enforce_larger_rule.)"""
        pw = self.param_widgets
        if not self.current_ex or not all(k in pw for k in LAB4_NETWORK):
            return
        topo = pw["topology"].currentData()
        if topo not in security_model.PRESETS:
            return
        w = pw["attacker_site"]
        previous = w.currentData()
        w.blockSignals(True)
        w.clear()
        for c in security_model.site_choices(topo):
            w.addItem(security_model.site_label(c), c)
        w.setCurrentIndex(max(0, w.findData(previous)))
        w.blockSignals(False)

    def _lab4_run_choice(self, out: Dict[str, Any]) -> None:
        """Leave the three network keys out of a run that keeps the defaults; send topology and devices (and the site, if it
        is not the network's first switch) when any of them was changed. An omitted key is the old run, byte for byte."""
        if not all(k in out for k in LAB4_NETWORK):
            return
        prm = {p["name"]: p for p in self.current_ex["params"]}
        first = security_model.site_choices(out["topology"])[0] if out["topology"] in security_model.PRESETS else None
        if out["attacker_site"] == first:
            out.pop("attacker_site")
        if out["topology"] == prm["topology"]["default"] and out["traffic_set"] == prm["traffic_set"]["default"] \
                and "attacker_site" not in out:
            out.pop("topology"); out.pop("traffic_set")

    @staticmethod
    def _run_endpoints(ctx: Dict[str, Any]) -> Optional[Tuple[Tuple[str, ...], Tuple[str, ...]]]:
        """(From device ids, To device ids) of a 2.1 or 2.2 run, for the Network view's labels. A run that names its pair
        uses it; a run at the defaults is the usual exchange (2.1: the protocol's own pair; 2.2: the Control centre to the
        RTU, or to RTU and RTU 2 on the larger network). None for any other experiment."""
        eid, p = _net_id(ctx["ex"]), ctx["params"]
        if eid is None:
            return None
        if "source_device" in p:
            return (p["source_device"],), (p["destination_device"],)
        if eid == "2.2":
            return ("control",), ("rtu", "rtu2") if p.get("traffic_set") == "expanded_hierarchy" else ("rtu",)
        src, dst = PROTOCOL_DEFAULT_PAIR.get(p.get("protocol"), ("control", "rtu"))
        return (src,), (dst,)

    def _fit_spins(self) -> None:
        """Every number box in the parameters is at least one text line plus its padding tall at any text size, so its
        text is never cut at the bottom."""
        for sp in list(self.param_widgets.values()) + [self.seed]:
            if isinstance(sp, (QSpinBox, QDoubleSpinBox)):
                sp.setMinimumHeight(sp.fontMetrics().height() + 12)

    def _set_params(self, params: Dict[str, Any], seed: int) -> None:
        self._loading_form = True
        try:
            values = {p["name"]: params.get(p["name"], p["default"]) for p in self.current_ex["params"]}
            for name, v in values.items():
                w = self.param_widgets.get(name)
                if isinstance(w, QComboBox):
                    w.setCurrentIndex(max(0, w.findData(str(v))))
                elif w is not None:
                    w.setValue(v)
            self._coerce_larger()                             # a Larger network named on a layout without one loads as the Smaller
            self._sync_endpoints(reset=True)                  # the menus follow the network; the defaults are the pair
            self._sync_lab4_network()
            for name in ("attacker_site",):                   # its menu was just rebuilt for the layout
                w = self.param_widgets.get(name)
                if name in params and isinstance(w, QComboBox) and w.findData(str(params[name])) >= 0:
                    w.setCurrentIndex(w.findData(str(params[name])))
            for name in ("source_device", "destination_device"):
                w = self.param_widgets.get(name)
                if name in params and isinstance(w, QComboBox) and w.findData(str(params[name])) >= 0:
                    w.setCurrentIndex(w.findData(str(params[name])))      # a pair the setup names (none of the packs' do)
            self.seed.setValue(int(seed))
        finally:
            self._loading_form = False

    def _running(self) -> bool:
        return self.thread is not None and self.thread.isRunning()

    def _update_controls(self) -> None:
        running = self._running()
        reason = self.blocked.get(self.current_ex["id"]) if self.current_ex else None
        can = self.current_ex is not None and reason is None and bool(self.caps) and not running
        self.run_btn.setEnabled(can); self.act_run.setEnabled(can)
        self.stop_btn.setEnabled(running); self.act_stop.setEnabled(running)
        self._sync_focus_esc()
        for w in list(self.param_widgets.values()) + [self._rows.get(n) for n in self._rows]:
            if w is not None:
                w.setEnabled(not running)
        if self.current_key and not self._unlocked(self.current_key[0]):
            text = "This lab is locked. See the Background tab for what to finish first."
        elif self.current_key and self.current_key[1] == QUIZ_ID:
            text = "The quiz has no parameters. Choose an experiment to run it."
        else:
            text = reason or ("" if self.current_ex else "Select a ready experiment in the Labs tree.")
            if not self.current_ex and not reason and self.gated and self.current_key:
                d = policy.can_run_stage(self.current_key[0], self.current_key[1], self.gstate, self.packs, self.preview)
                if not d:
                    text = d.reason                           # a stage that is not open yet says what to finish first
        self.run_blocked.setText(text)
        self.auto_check.setEnabled(self._auto_allowed(check_box=False))
        self._update_hold_controls()
        self._update_activity()

    def _update_activity(self) -> None:
        if not hasattr(self, "activity"):
            return
        ex = self.current_ex
        if self.current_key and not self._unlocked(self.current_key[0]):
            self.activity.show_none(self._lock_text(self.current_key[0]))
            return
        if not ex:
            self.activity.show_none("Choose a ready experiment in the Labs tree.")
            return
        if not (ex.get("activity") or {}).get("setups"):
            self.activity.show_none("This lesson pack has no setups for this experiment. You can still explore with Run.")
            return
        can = self.current_ex is not None and not self.blocked.get(ex["id"]) and bool(self.caps)
        self.activity.show_activity(ex, can_run=can, running=self._running())
        self._size_side_docks()

    def _run_counts(self) -> Dict[Tuple[Any, Any], int]:
        """How many runs of each (lab, experiment) the student has finished: the run history plus the submitted runs."""
        seen: Dict[Tuple[Any, Any], set] = {}
        try:
            items, _bad = self.history.read()
        except Exception:      # noqa: BLE001  a bad history file must never stop the progress view
            items = []
        for it in items:
            seen.setdefault((it.get("lab"), it.get("experiment")), set()).add(it.get("run_id"))
        for r in self.idx.get("runs", []):
            if isinstance(r, dict):
                seen.setdefault((r.get("lab"), r.get("experiment")), set()).add(r.get("run_id"))
        return {k: len(v) for k, v in seen.items()}

    def _next_lab_info(self) -> Optional[Tuple[str, str]]:
        """(next lab id, button text) when this student has a valid stored pass of the selected lab and policy admits the
        next lab; else None. Derived from the verified record each time, so it survives a restart. An exception or an
        instructor preview is never a pass, and the last lab has no successor."""
        if not self.gated or self.preview or self.gstate is None or self.selected_lab not in policy.LABS:
            return None
        order = list(policy.LABS)
        i = order.index(self.selected_lab)
        if i + 1 >= len(order):
            return None
        nxt = order[i + 1]
        if nxt == "capstone" or nxt not in self.packs or self.selected_lab not in policy.LABS[nxt].prereqs:
            return None                                       # the Capstone has its own button, never "next lab"
        if not policy.valid_completion(self.gstate, self.selected_lab, self.packs):
            return None
        if not policy.can_enter_lab(nxt, self.gstate, self.packs, self.preview):
            return None
        pk = self.packs[nxt]
        return nxt, f"Start Lab {pk['order']}: {pk['title']}"

    def _capstone_info(self) -> Optional[Tuple[str, str]]:
        """("capstone", button text) when this student has a valid stored pass of each of Labs 1 to 4 and is not already in
        the Capstone. An exception or an instructor preview is never a pass, so it never shows this button."""
        if not self.gated or self.preview or self.gstate is None or self.selected_lab == "capstone":
            return None
        spec = policy.LABS.get("capstone")
        if spec is None or "capstone" not in self.packs:
            return None
        if not all(policy.valid_completion(self.gstate, p, self.packs) for p in spec.prereqs):
            return None
        if not policy.can_enter_lab("capstone", self.gstate, self.packs, self.preview):
            return None
        return "capstone", "Start Capstone: " + self.packs["capstone"]["title"].split(": ", 1)[-1]

    def _update_next_button(self) -> None:
        info = self._next_lab_info()
        self.next_btn.setVisible(info is not None)
        if info:
            self.next_btn.setText(info[1])
            self.next_btn.setStyleSheet(self.theme.primary_css(py=10, px=18))
        cap = self._capstone_info()
        self.capstone_btn.setVisible(cap is not None)
        if cap:
            self.capstone_btn.setText(cap[1])
            self.capstone_btn.setStyleSheet(self.theme.primary_css(py=10, px=18))

    def open_capstone(self) -> None:
        """Open the Capstone in this window (same steps as the next-lab button) once Labs 1 to 4 are passed."""
        self.open_next_lab(self._capstone_info())

    def open_next_lab(self, info: Optional[Tuple[str, str]] = None) -> None:
        """Open the next lab in this window: the same steps as starting with --lab labN (admission first, then the Docker
        check, then the lab's first target). The engine, already running, is kept."""
        if not isinstance(info, tuple):                       # a button click passes a bool; the Capstone passes its own info
            info = self._next_lab_info()
        if info is None:
            return
        if self._running():
            QMessageBox.information(self, "Next lab", "A run is going. Stop it or let it finish first.")
            return
        if self.caps:                                         # checks first: a refused admission must leave the student's work untouched
            prev_lab, self.selected_lab = self.selected_lab, info[0]
            why = self._admit()
            if not why and self.preflight is not None:
                why = self.preflight() or ""
            if why:
                self.selected_lab = prev_lab
                self._log(f"Cannot open {info[1][len('Start '):]}: {why}")
                self.statusBar().showMessage("Cannot open the next lab. See the message.", 10000)
                QMessageBox.warning(self, "Next lab", why)
                return
        self._notes_flush()                                   # this lab's notes go to the file first; the file keeps earlier labs' notes when the memory is cleared
        self.auto_timer.stop()
        self.clear_held()
        self._clear_result()
        self.capture.reset()
        self._capture_ctx = None
        for name, value in self._per_person_state().items():
            setattr(self, name, value)
        self.notes_edit.blockSignals(True); self.notes_edit.clear(); self.notes_edit.blockSignals(False)
        self.quiz.answers, self.quiz.result, self.quiz.draw = {}, {}, {}
        self.selected_lab = info[0]
        self.current_key = None
        self._log(f"Opening {info[1][len('Start '):]}.")
        if not self.caps:                                     # the engine never came up: the ordinary start does it all
            self.begin()
            return
        self.stack.setCurrentIndex(1)
        self._set_workspace_visible(True)
        self._refresh_course(announce=False)
        lab, ex_id = self._first_target()
        self._select_experiment(lab, ex_id)

    def _update_progress_view(self) -> None:
        e = html.escape
        self._update_next_button()
        out = ["<h3>Course progress</h3>"]
        ov = self.idx.get("instructor_override") or {}
        if ov.get("active") and ov.get("exception"):
            out.append("<p><b>Exceptional access; requirements incomplete.</b> Your instructor opened a lab for you "
                       "without its prerequisites. The experiments and the quiz still have to be done; "
                       "nothing is marked complete by this.</p>")
        elif ov.get("active"):
            out.append(f"<p><b>Instructor access; requirements incomplete.</b> All labs are open "
                       f"({e(ov.get('reason', ''))}). Nothing is marked complete by this.</p>")
        counts = self._run_counts()
        for lab in self._labs_shown():
            pack = self.packs.get(lab)
            if not pack:
                continue
            st = self._lab_status(lab)
            head = e(lab_head(pack))
            if not self._unlocked(lab):
                out.append(f"<p><b>{head}</b>: locked. {e(self._lock_text(lab))}</p>")
                continue
            q = st["quiz"]
            if q["passed"]:
                quiz = f"Quiz: best {q['best_pct']:.0f} %, passed."
            elif st["awarded"]:
                quiz = "Completed under the earlier course rules."
            elif q["attempts"]:
                quiz = f"Quiz: not passed yet (best {q['best_pct']:.0f} %)."
            else:
                quiz = "Quiz: not tried yet."
            out.append(f"<p><b>{head}</b>: {e(quiz)}</p><ul>")
            for ex in pack["experiments"]:
                if ex.get("status") != "ready":
                    continue
                n = counts.get((lab, ex["id"]), 0)
                out.append(f"<li>{e(ex['id'])} {e(ex['title'])}: {n} run{'s' if n != 1 else ''}</li>")
            out.append("</ul>")
        for lab, why in course.invalid_awards(self.idx, self.packs):
            out.append(f"<p><b>Note:</b> a completion record for {e(lab)} is ignored because {e(why)}. Passing the "
                       "quiz again replaces it.</p>")
        if self.idx.get("dropped"):
            out.append(f"<p><b>Note:</b> {self.idx['dropped']} damaged entr{'y' if self.idx['dropped'] == 1 else 'ies'} in "
                       "your record could not be read and are ignored. Nothing was deleted from the file.</p>")
        legacy = sum(1 for r in self.idx.get("runs", []) if r.get("legacy"))
        if legacy:
            out.append(f"<p>{legacy} run(s) saved by an earlier version of the course are kept in your record.</p>")
        if self.gated and self.gate_why:
            out.append(f"<p><b>Note:</b> {e(self.gate_why)}</p>")
        out.append(self._history_html(e))
        self.progress_view.setHtml("".join(out))

    def _history_html(self, e) -> str:
        """The Progress panel's run-history block: every finished run, recorded automatically."""
        try:
            items, bad = self.history.read()
        except Exception as err:       # a bad history file must never stop the window from being built or refreshed
            return f"<p><b>Run history</b>: could not be read ({e(str(err))}).</p>"
        if not items and not bad:
            return "<p><b>Run history</b>: no runs yet. Every run you finish is recorded here automatically.</p>"
        kinds = {k: sum(1 for it in items if it["kind"] == k) for k in ("explore", "task", "auto")}
        submitted = {r.get("run_id") for r in self.idx.get("runs", []) if isinstance(r, dict)}
        earlier = f", {kinds['task']} from the earlier guided tasks" if kinds["task"] else ""
        out = [f"<p><b>Run history</b> (recorded automatically on this computer): {len(items)} run(s): "
               f"{kinds['explore']} explored, {kinds['auto']} automatic reruns{earlier}. "
               f"{len(submitted & {it['run_id'] for it in items})} submitted to your record.</p><ul>"]
        for it in reversed(items[-8:]):
            what = {"explore": "explored", "task": f"task {it.get('task')}", "auto": "automatic rerun"}[it["kind"]]
            mark = ", submitted" if it["run_id"] in submitted else ""
            out.append(f"<li>{e(str(it.get('finished_at', ''))[:16].replace('T', ' '))} {e(str(it.get('experiment')))} "
                       f"({e(what)}{mark}): {e(str(it.get('summary', '')))}</li>")
        out.append("</ul>")
        if bad:
            out.append(f"<p>{bad} damaged line(s) in the run history could not be read and are ignored.</p>")
        return "".join(out)

    # ---- engine lifecycle
    def begin(self) -> None:
        self.startup.reset(); self.stack.setCurrentIndex(0)
        self._set_workspace_visible(False)
        why = self._admit()                                   # course rules first: a locked lab never reaches Docker or the engine
        if why:
            self.engine_label.setText("Engine: not started")
            self.startup.show_error(why, locked=True)
            return
        if self.preflight is not None:
            problem = self.preflight()
            if problem:
                self.engine_label.setText("Engine: not started")
                self.startup.show_error(problem)
                return
        self.engine_label.setText("Engine: starting")
        t = self._startup_thread = StartupThread(self.manager)
        t.progress.connect(self.startup.show_progress); t.ready.connect(self._ready); t.failed.connect(self._failed)
        t.start()

    def _ready(self) -> None:
        try:
            self.caps = self.manager.client.capabilities()
        except EngineError:
            self.caps = {}
        self.blocked = {}
        for pack in self.packs.values():
            self.blocked.update(missing_engine_features(pack, self.caps))
        v = self.manager.info.get("engine_version", "?")
        self.engine_label.setText(f"Engine: ready (v{v}, runs only on this computer)")
        self.stack.setCurrentIndex(1)
        self._set_workspace_visible(True)
        self.d_notes.raise_()
        self._log(f"Engine v{v} ready. Content: " + ", ".join(
            f"{p['lab']} {p['content_version']}" for p in sorted(self.packs.values(), key=lambda p: p['order'])))
        for prob in self.pack_problems:
            self._log(f"warning: skipped a content pack: {prob}")
        for p in self.store.problems:
            self._log(f"warning: {p}")
        self._refresh_course(announce=False)
        lab, ex_id = self._first_target()
        self._select_experiment(lab, ex_id)
        self.tree.setFocus()
        if self._need is None:
            self.refresh_text_limits()                      # the workspace is shown: measure what each size needs
        QTimer.singleShot(0, self._size_side_docks)         # once the window has its first layout

    def _first_target(self) -> Tuple[str, str]:
        """Lab 1's first experiment on first launch; later, the first experiment of the earliest open lab whose quiz is not
        passed that has not been run yet, or that lab's quiz when every experiment has been run."""
        counts = self._run_counts()
        for lab in (self._labs_shown() if self.gated else course.COURSE_ORDER):
            pack = self.packs.get(lab)
            st = self._lab_status(lab)
            if pack and self._unlocked(lab) and st and not st["awarded"]:
                ready = [e["id"] for e in pack["experiments"] if e.get("status") == "ready"]
                if self.gated:                                # the first stage not yet submitted; its quiz when all are
                    todo = [i for i in ready if not policy.valid_stage(self.gstate, lab, i, self.packs)]
                    if todo:
                        return lab, todo[0]
                    if ready and pack.get("quiz"):
                        return lab, QUIZ_ID
                fresh = [i for i in ready if not counts.get((lab, i))]
                if fresh:
                    return lab, fresh[0]
                if ready and pack.get("quiz"):
                    return lab, QUIZ_ID
        if self.gated and self.selected_lab in self.packs:
            ready = [e["id"] for e in self.packs[self.selected_lab]["experiments"] if e.get("status") == "ready"]
            return self.selected_lab, (ready[0] if ready else "")
        return "lab1", "1.1"

    def _failed(self, msg: str) -> None:
        self.engine_label.setText("Engine: not running")
        self.startup.show_error(msg)

    # ---- running
    def _log(self, line: str = "") -> None:
        self.console.appendPlainText(line)

    def _gather_params(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for prm in self.current_ex["params"]:
            w = self.param_widgets[prm["name"]]
            out[prm["name"]] = (w.currentData() if prm["type"] == "choice"
                                else int(w.value()) if prm["type"] == "int" else float(w.value()))
        if out.get("failure_timing") != "during_run":
            out.pop("failure_timing", None)
            out.pop("failure_time_ms", None)
        pair = (out.get("source_device"), out.get("destination_device"))
        if pair == getattr(self, "_endpoint_default_pair", None):
            out.pop("source_device", None)
            out.pop("destination_device", None)
        self._lab4_run_choice(out)
        return out

    def _guard(self) -> bool:
        """Every run, setup load and save entry point checks the lock itself, not only the buttons."""
        return bool(self.current_ex and self.current_key and self._unlocked(self.current_key[0])
                    and self._stage_open(self.current_key[0], self.current_ex["id"])
                    and not self.blocked.get(self.current_ex["id"]) and self.caps and self.manager.client is not None)

    def run(self) -> None:
        """Run with the current settings. Nothing has to be written first."""
        if not self._guard() or self._running():
            return
        ex = self.current_ex
        t = _now()
        self._start({"key": self.current_key, "ex": ex, "params": self._gather_params(), "seed": self.seed.value(),
                     "kind": "explore", "committed_at": t, "submitted_at": t, "preset": ex.get("preset_version", "1")})

    def load_setup(self, sid: str) -> None:
        """Fill in the controls (parameters and seed) from setup A or B. The student presses Run."""
        if not self._guard() or self._running():
            return
        setup = course.setup_by_id(self.current_ex, sid)
        if setup:
            self.auto_timer.stop()                            # nothing queued may run before the loaded setup is seen
            self.pending_auto = None
            self._set_params(setup["setup"]["params"], setup["setup"]["seed"])
            self._log(f"   Loaded setup {sid} ({setup['label']}). Press Run to run it.")
            self.statusBar().showMessage(f"Loaded setup {sid}: {setup['label']}", 6000)

    def _start(self, ctx: Dict[str, Any]) -> None:
        client = self.manager.client
        if client is None:
            return
        if not self._stage_open(ctx["key"][0], ctx["ex"]["id"]):   # a direct call is checked too, not only the buttons
            return
        if self.gated:
            ctx = self._approved_ctx(ctx)                     # what is sent to the engine comes from the approved stage
            if ctx is None:
                return
        if ("topology" in ctx["params"] or "traffic_set" in ctx["params"] or
                "failed_cable" in ctx["params"] or "failed_device" in ctx["params"]):
            feats = self.caps.get("features", [])
            if not isinstance(feats, list) or "network_topology_v2" not in feats:
                self.statusBar().showMessage("This topology needs a newer lab engine.", 6000)
                return
            if ctx["params"].get("failure_timing") == "during_run" and "network_topology_v3" not in feats:
                self.statusBar().showMessage("This topology needs a newer lab engine.", 6000)
                return
            if "source_device" in ctx["params"] and "network_endpoints_v1" not in feats:
                self.statusBar().showMessage("This needs a newer lab engine.", 6000)
                return
        if any(k in ctx["params"] for k in LAB4_NETWORK) and ctx["ex"]["engine_experiment"] in security_model.EXPERIMENTS:
            feats = self.caps.get("features", [])
            if not isinstance(feats, list) or "lab_network_choices_v1" not in feats:
                self.statusBar().showMessage("This network choice needs a newer lab engine.", 6000)
                return
        if ctx["params"].get("source_device") == ctx["params"].get("destination_device") and "source_device" in ctx["params"]:
            self.statusBar().showMessage("Choose two different devices.", 6000)
            self._log("   Run failed: Choose two different devices.")
            return
        ex = ctx["ex"]
        call = ", ".join([f"{k}={v!r}" for k, v in ctx["params"].items()] + [f"seed={ctx['seed']}"])
        tag = "  [automatic rerun]" if ctx["kind"] == "auto" else ""
        who = f"capstone.{ex['id']}" if ctx["key"][0] == "capstone" else f"{ex['lesson_id']}.{ex['engine_experiment'].rsplit('.', 1)[-1]}"
        self._log(f">> {who}({call}){tag}")                  # a Capstone stage reuses a lab's model: it is named for itself
        self.run_ctx = ctx
        self.ran.add(ctx["key"])
        if ctx["key"] == self.current_key:
            self._tab_before_run = self.tabs.currentIndex()   # read before _clear_result disables Stepper and Network
            self._focus_back = None
            self._tab_guard = True
            try:
                if self._tab_before_run in (TAB_STEPPER, TAB_NETWORK):
                    fw, page = QApplication.focusWidget(), self.tabs.widget(self._tab_before_run)
                    if fw is not None and page.isAncestorOf(fw):
                        self._focus_back = fw                 # given back if the result opens this page again
                        self.tabs.tabBar().setFocus()         # not the experiment list, where arrows change experiment
                    self.tabs.setCurrentIndex(TAB_FIGURE)     # else Qt moves off the disabled tab to Background
                self._clear_result()                          # no stale figure, stepper or network replay while it runs
            finally:
                self._tab_guard = False
        self.thread = JobThread(client, ex["lesson_id"], ex["engine_experiment"], ctx["params"], ctx["seed"])
        self.thread.done.connect(self._on_done); self.thread.failed.connect(self._on_failed)
        self.act_save.setEnabled(False)
        self.act_save.setToolTip("A run is going. Submit is available when it has finished.")
        self.statusBar().showMessage("Running... Submit is available when this run has finished." if ctx["kind"] == "auto"
                                     else "Running...", 6000)
        self.thread.start()
        self.results.pop(ctx["key"], None)                    # the previous result is replaced once the new run has started
        self._update_controls()

    def stop(self) -> None:
        self.auto_timer.stop()
        self.pending_auto = None
        if self._running():
            self.thread.request_cancel()
            self._log("   stopping...")

    # ---- automatic reruns (after the first run of the experiment in this session)
    def _auto_allowed(self, check_box: bool = True) -> bool:
        ex = self.current_ex
        if not ex or not self.current_key or not self._unlocked(self.current_key[0]):
            return False
        if not self._stage_open(self.current_key[0], ex["id"]):
            return False
        if check_box and not self.auto_check.isChecked():
            return False
        return self.current_key in self.ran

    def _on_param_changed(self, *_a) -> None:
        if not self._loading_form:
            self._enforce_larger_rule()
            self._sync_endpoints()
            self._sync_lab4_network()
        if self._loading_form or not self._auto_allowed():
            return
        self.auto_timer.start()

    def _auto_fire(self) -> None:
        if not self._auto_allowed() or not self._guard():
            self.pending_auto = None
            return
        if self._running():
            self.pending_auto = self.current_key           # keep only the latest settings; sent after this job ends
            return
        self.pending_auto = None
        t = _now()
        self._start({"key": self.current_key, "ex": self.current_ex, "params": self._gather_params(),
                     "seed": self.seed.value(), "kind": "auto",
                     "committed_at": t, "submitted_at": t, "preset": self.current_ex.get("preset_version", "1")})

    def _after_job(self) -> None:
        self._update_controls()
        if self.pending_auto is not None and self.pending_auto == self.current_key and not self._running():
            QTimer.singleShot(0, self._auto_fire)

    def _on_failed(self, msg: str) -> None:
        self.auto_timer.stop()
        self.pending_auto = None                              # an engine error cancels queued exploration
        self._log(f"   error: this run could not be done: {msg}")
        self._show_run_problem(msg)
        self._after_job()

    def _show_run_problem(self, msg: str) -> None:
        """A run that could not be done says why where the student is looking (the Figure area), in plain words, instead of
        leaving the generic empty-figure hint and a reason only in the Command Window."""
        msg = " ".join(str(msg or "").split()) or "The lab could not run these settings."
        if len(msg) > 400:
            msg = msg[:397] + "..."
        ctx = self.run_ctx
        here = ctx is None or ctx.get("key") == self.current_key
        self.statusBar().showMessage("Run failed: " + msg, 10000)
        if here:
            self.plot.empty_text = ("This run could not be done.\n\n" + msg +
                                    "\n\nChange the settings and press Run again.")
            self.plot.update()
            if self.tabs.isTabEnabled(TAB_FIGURE):
                self.tabs.setCurrentIndex(TAB_FIGURE)

    def _on_done(self, view: Dict[str, Any]) -> None:
        if view.get("state") != "done":
            self.auto_timer.stop()
            self.pending_auto = None
        try:
            self._show_view(view)
        except (KeyError, TypeError, IndexError, ValueError, AttributeError):
            ctx = self.run_ctx
            if ctx is not None:
                self.results.pop(ctx.get("key"), None)
            if ctx is None or ctx.get("key") == self.current_key:
                self._clear_result()
            self.last_view = None
            self.act_save.setEnabled(False)
            self._log("   error: the lab engine sent a result this window does not understand, so nothing was "
                      "recorded. The engine and the window are probably from different course packs. "
                      "Re-install the course pack and try again.")
            self.statusBar().showMessage("Result not understood", 8000)
        finally:
            self._after_job()                                 # always: the run button and a queued rerun depend on it

    def _check_binding(self, view: Dict[str, Any], ctx: Optional[Dict[str, Any]]) -> None:
        """The result must be the run that was submitted: job ids, lesson, operation, preset, seed and parameters."""
        ident = view["result"]["identity"]
        if ctx is None:
            raise ValueError("no submitted run")
        sub = view.get("submitted_job_id")
        if not sub or view.get("job_id") != sub or ident["job_id"] != sub:
            raise ValueError("the result is not from the job this window submitted")
        conn = identity_of(self.manager.info)              # recorded at the handshake with the connected engine
        got = identity_of(ident)
        if identity_problems(got):                          # validated on its own first: 2.0 or true never pass for 2
            raise ValueError("the result's engine identity is malformed: " + "; ".join(identity_problems(got)))
        if not got.get("source_digest") or got.get("source_digest") != conn.get("source_digest"):
            raise ValueError("the result does not come from the connected engine (different code digest)")
        if "digest_scheme" in conn and not same_identity(got, conn):
            raise ValueError("the result's engine identity differs from the connected engine's")
        ex = ctx["ex"]
        if (ident["experiment_id"], ident["lesson_id"], ident["preset_version"]) != (
                ex["engine_experiment"], ex["lesson_id"], ctx["preset"]) or ident["seed"] != ctx["seed"]:
            raise ValueError("result does not match the submitted run")
        req = ident.get("requested_params")
        if not isinstance(req, dict) or set(req) != set(ctx["params"]) or not all(
                _same(req[k], ctx["params"][k]) for k in req):
            raise ValueError("the engine was asked for different parameters")
        echoed = ident.get("params")
        if not isinstance(echoed, dict) or not echoed or not all(
                _same(echoed[k], v) for k, v in ctx["params"].items() if k in echoed):
            raise ValueError("parameters differ from the submitted run")

    def _landing_tab(self, ctx: Dict[str, Any]) -> int:
        """The tab a finished run of the experiment on screen opens: a Lab 2 run opens its packet playback (paused at
        the start); everything else opens the Figure. An automatic exploration rerun returns the student to the Network
        or Stepper tab if they were on it when it started and did not pick another tab meanwhile, else it shows the
        Figure."""
        before = self._tab_before_run
        if ctx["kind"] == "auto":
            if before in (TAB_NETWORK, TAB_STEPPER) and self.tabs.isTabEnabled(before):
                return before
            return TAB_FIGURE
        return TAB_NETWORK if self.tabs.isTabEnabled(TAB_NETWORK) else TAB_FIGURE   # disabled: no or a malformed block

    def _show_view(self, view: Dict[str, Any]) -> None:
        ctx = self.run_ctx
        state = view.get("state")
        if state == "cancelled":
            self._log("   cancelled. Nothing was recorded, and a cancelled run cannot be graded.")
            self.statusBar().showMessage("Run cancelled", 6000)
            return
        if state != "done":
            err = view.get("error") or {}
            self._log(f"   error: the run did not finish: {err.get('message', state)}")
            self._show_run_problem(err.get("message") or "The run did not finish.")
            return
        if capture_model.has_investigation(view.get("result")):
            # A blind capture carries its answer key. Only the Capture tab may open one, and it builds the public
            # projection first; this generic path would put the key into the Figure, history and Simulation.
            self._log("   this is a blind capture result; it opens only from the Capture tab, so it was not shown or recorded here.")
            return
        self._check_binding(view, ctx)
        summary = _summary_text(ctx["ex"], view["result"]["metrics"])     # KeyError -> handled by caller
        self.results[ctx["key"]] = {"view": view, "ctx": ctx, "saved": False}
        ex_ = view["result"]["execution"]
        self._log(f"   done in {ex_['duration_s']} s.")
        self._log("   " + summary)
        for n in view["result"]["semantics"]["notes"]:
            self._log(f"   note: {n}")
        trace_ = view["result"].get("trace")
        if isinstance(trace_, dict) and "shown" in trace_:        # only a QKD trace has pulses to step through
            self._log(f"   step through the first {trace_['shown']} pulses in the Stepper tab.")
        if view["result"].get("network"):
            self._log("   watch the frames in the Network tab (press Play or Next); click any frame to read its bytes.")
        self._record_history(view, ctx, summary)
        if ctx["kind"] == "auto":
            self._log("   (automatic rerun: recorded in your run history)")
        if ctx["key"] == self.current_key:
            self._render(view, ctx)
            self._tab_guard = True
            try:
                self.tabs.setCurrentIndex(self._landing_tab(ctx))
            finally:
                self._tab_guard = False
            fb, self._focus_back = self._focus_back, None
            try:
                if fb is not None and self.tabs.currentWidget().isAncestorOf(fb) and fb.isEnabled():
                    fb.setFocus()
            except RuntimeError:                              # the widget went away with the old result
                pass
            self.act_save.setEnabled(self._single_run_submittable())
        else:
            self._log(f"   (this result belongs to experiment {ctx['ex']['id']}; select it to see and save it)")
        self.statusBar().showMessage("Run finished", 6000)

    # ---- Lab 4.7 blind capture (the worksheet owns the flow; this window only runs jobs and records history)
    def _sync_capture_tab(self) -> None:
        feats = self.caps.get("features", []) if isinstance(self.caps, dict) else []
        ex = self.current_ex
        on = bool(ex and ex.get("engine_experiment") == capture_model.EXPERIMENT and isinstance(feats, list)
                  and capture_model.FEATURE in feats and not self.blocked.get(ex["id"]))
        if not on:
            self.dock_tab(TAB_CAPTURE)
        self.tabs.setTabEnabled(TAB_CAPTURE, on)
        self.tabs.setTabToolTip(TAB_CAPTURE, "Read a blind metadata capture and guess the senders" if on else
                                "Available for experiment 4.7 on an engine that supports blind captures")

    def _capture_start(self, label: str) -> None:
        ex, client = self.current_ex, self.manager.client
        slot = self.capture.session.slots.get(label)
        feats = self.caps.get("features", []) if isinstance(self.caps, dict) else []
        if (slot is None or ex is None or client is None or self._running() or not self._guard()
                or ex.get("engine_experiment") != capture_model.EXPERIMENT
                or not isinstance(feats, list) or capture_model.FEATURE not in feats):
            self.capture.run_failed(label, "the lab engine is not ready for a blind capture")
            return
        self._capture_ctx = (label, {"ex": ex, "params": dict(slot.params), "seed": slot.seed, "preset": "1"})
        self._capture_meta = {"lab": self.current_key[0], "ex_id": ex["id"]}
        self._log(f">> blind capture run {label} ({slot.params['n_events']} events, cover rate {slot.params['cover_rate_per_s']:g}, "
                  f"{slot.params['scope']})")                 # the seed is not printed: it would let a student replay the answer key
        self.thread = JobThread(client, ex["lesson_id"], ex["engine_experiment"], dict(slot.params), slot.seed)
        self.thread.done.connect(self._capture_done); self.thread.failed.connect(self._capture_failed)
        self.capture.set_busy(True)
        self.statusBar().showMessage("Running...", 4000)
        self.thread.start()
        self._update_controls()

    def _capture_done(self, view: Dict[str, Any]) -> None:
        pending, self._capture_ctx = self._capture_ctx, None
        try:
            if pending is None:
                return
            label, ctx = pending
            if view.get("state") != "done":
                self.capture.run_failed(label, "the run was cancelled or failed")
                return
            try:
                self._check_binding(view, ctx)
                self.capture.run_finished(label, view["result"])    # the public projection is built inside, first
            except (KeyError, TypeError, IndexError, ValueError, AttributeError):
                self.capture.run_failed(label, "the engine sent a result this window does not understand")
        finally:
            view = None                                       # nothing here keeps the answer key
            self.capture.set_busy(False)
            self._after_job()

    def _capture_failed(self, msg: str) -> None:
        pending, self._capture_ctx = self._capture_ctx, None
        if pending is not None:
            self.capture.run_failed(pending[0], msg)
        self.capture.set_busy(False)
        self._after_job()

    def _capture_credit(self) -> None:
        """The finished A/B pair and reflection become the one 4.7 milestone, through the authenticated store only."""
        ex, lab = self.current_ex, (self.current_key[0] if self.current_key else None)
        if ex is None or lab is None or not ex.get("credit_evidence") or ex["id"] != self._capture_meta.get("ex_id"):
            self.capture.set_credit_message("Pair complete. This experiment is not credited from a capture pair.")
            return
        d = policy.can_submit_stage(lab, ex["id"], self.gstate, self.packs, self.preview)
        if not d or self.gstore is None:
            msg = d.reason if not d else "An instructor preview records nothing."
            self._log("   not submitted: " + msg)
            self.capture.set_credit_message("Pair complete. Not recorded: " + msg)
            return
        binding = {"student": self.session.student_id, "lab": lab, "stage": ex["id"],
                   "lab_gen": self.gstate.lab_gen.get(lab, 0) if self.gstate is not None else 0}
        try:
            rec, created = self.gstore.submit_capture_pair(lab, ex["id"], self.capture.session.evidence(), self.packs, binding)
        except (gated_mod.GatedError, capture_model.CaptureError) as e:
            msg = getattr(e, "message", None) or str(e)
            self._log(f"   could not submit: {msg}")
            self.capture.set_credit_message("Pair complete, but it could not be recorded: " + msg + " You can retry.", retry=True)
            return
        self._log(f"   submitted as the record of experiment {ex['id']}" + ("" if created else " (it was already submitted)"))
        self._refresh_course()                                # so the next-step sentence reads the record just written
        nxt = self._after_submit_text(lab)
        self.statusBar().showMessage(f"Submitted experiment {ex['id']}." + nxt, 10000)
        if nxt:
            self._log("  " + nxt)
        self.capture.set_credit_message("Pair complete. Experiment " + ex["id"] + " is recorded in your course record." + nxt)
        self.act_save.setEnabled(False)
        self._refresh_course()
        self._update_controls()
        QTimer.singleShot(0, lambda: self._ensure_visible(self.capture.reflect_msg))

    def _after_submit_text(self, lab: str) -> str:
        """What a student can do now that a stage is recorded: the next experiment, or the lab's quiz."""
        if not self.gated or self.gstate is None or self.preview or lab not in self.packs:
            return ""
        try:
            missing = policy.missing_stages(self.gstate, lab, self.packs)
            if missing:
                return f" Experiment {missing[0]} is now open."
            if policy.can_take_quiz(lab, self.gstate, self.packs, self.preview):
                return " Every experiment is submitted: the quiz at the end of this lab is now open."
        except Exception:      # noqa: BLE001  a hint must never break a submit
            return ""
        return ""

    def _ensure_visible(self, widget) -> None:
        try:
            page = self.tabs.widget(TAB_CAPTURE)
            if hasattr(page, "ensureWidgetVisible"):
                page.ensureWidgetVisible(widget, 20, 40)
        except RuntimeError:
            pass

    def _capture_record(self, label: str, result: Dict[str, Any], params: Dict[str, Any], seed: int, worksheet: str) -> None:
        """Called by the session when answers are submitted, before anything is revealed. A failure here keeps the answers hidden."""
        meta = self._capture_meta
        if not meta:
            raise RuntimeError("no capture run is active")
        t = _now()
        run_id = str(result["identity"]["job_id"])
        # The full canonical worksheet travels inside the saved result file (never truncated); the index line only
        # carries a short note. Nothing reveal-bearing may stay on disk unless this whole write succeeded and reads back.
        saved = dict(result)
        saved["capture_worksheet"] = worksheet
        hist = self.history
        index_size = os.path.getsize(hist.index) if os.path.exists(hist.index) else 0
        try:
            line = hist.record(
                run_id=run_id, lab=meta["lab"], experiment=meta["ex_id"], kind="explore",
                task=None, activity_version=None, params=params, seed=seed,
                prediction="Blind capture worksheet (stored in full with the saved result).", committed_at=t,
                submitted_at=t, duration_s=result["execution"]["duration_s"],
                summary=f"Blind capture run {label}: answers submitted", result=saved, prune=False)
            back = hist.load_result(line)
            if not isinstance(back, dict) or back.get("capture_worksheet") != worksheet:
                raise OSError("the saved worksheet did not read back")
        except BaseException as exc:
            if not self._capture_rollback(run_id, index_size):
                if not isinstance(exc, Exception):
                    raise
                raise capture_model.RecordUncertain(f"{type(exc).__name__}") from None
            raise
        try:
            hist.prune()
        except Exception as exc:                              # noqa: BLE001  the run is saved and frozen; only old files were not trimmed
            self._log(f"   history could not be trimmed ({exc}).")
        self._log(f"   blind capture run {label}: answers recorded in your run history.")

    def _capture_rollback(self, run_id: str, index_size: int) -> bool:
        """Remove what a failed capture record left behind: the result file (it holds the answer key) and any index line.
        Returns True only when the result file is confirmed gone."""
        hist = self.history
        try:
            if os.path.exists(hist.index) and os.path.getsize(hist.index) > index_size:
                os.truncate(hist.index, index_size)
        except OSError:
            pass
        path = os.path.join(hist.dir, "history", f"{run_id}.json.gz")
        try:
            os.unlink(path)
        except OSError:
            pass
        return not os.path.exists(path)

    def _clear_result(self) -> None:
        self.focus_view(False)
        if self._stepper_focus_docks is not None:
            self.focus_stepper(False)
        self.act_focus_stepper.setEnabled(False)
        self.last_view = self.last_ctx = None
        self.stepper.clear()
        self.tabs.setTabEnabled(TAB_STEPPER, False)
        self.network.clear()
        self.security.clear()
        self.energy.clear()
        self.tabs.setTabEnabled(TAB_ENERGY, False)
        self.tabs.setTabToolTip(TAB_ENERGY, "")
        self._show_network_page(False)
        self.tabs.setTabEnabled(TAB_NETWORK, False)
        if self.current_ex is not None and self.current_key and self._has_simulation(*self.current_key):
            self.tabs.setTabText(TAB_NETWORK, "Simulation")   # a Lab 4 student is told where the Simulation will appear
            self.tabs.setTabToolTip(TAB_NETWORK, "Run the experiment to watch it step by step here.")
        else:
            self.tabs.setTabToolTip(TAB_NETWORK, "")          # no stale hint from an earlier result
        self.plot.empty_text = "No figure yet. Choose an experiment and press Run."
        self.plot.set_figure(None)
        self.plot.hold(None)
        self.compare.setText("")
        self.table.setRowCount(0); self.table.setColumnCount(0)
        self.prov.setPlainText("")
        self.act_save.setEnabled(False)
        self._update_hold_controls()

    def _show_network_page(self, simulation: bool) -> None:
        """The Network tab shows the Lab 2 replay, or a Lab 4 run's Simulation (the tab is then named for it)."""
        self.sim_host.setCurrentWidget(self.security if simulation else self.network)
        self.tabs.setTabText(TAB_NETWORK, "Simulation" if simulation else "Network")

    def _render_security(self, res: Dict[str, Any], ctx: Dict[str, Any]) -> None:
        """A Lab 4 run with a valid schema-1 visual block opens its Simulation, paused at the start. The engine must
        advertise security_visual_v1; a missing, unknown or malformed block leaves the Figure and Table as they were."""
        if "security_visual" not in res:
            return
        feats = self.caps.get("features", [])
        if not isinstance(feats, list) or "security_visual_v1" not in feats:
            return
        try:
            model = build_security_model(ctx["ex"]["engine_experiment"], res)
        except SecurityBlockError as e:
            self.tabs.setTabToolTip(TAB_NETWORK, f"Simulation unavailable: {e}")
            self._log(f"   simulation unavailable for this result ({e}); the figure and table still show it.")
            return
        self.security.set_model(model)
        self._show_network_page(True)
        self.tabs.setTabEnabled(TAB_NETWORK, True)
        self._sync_pop_btn()
        self.tabs.setTabToolTip(TAB_NETWORK, "Replay this run's recorded steps on the network picture")
        self._log("   watch the recorded steps in the Simulation tab (press Next or Play); the Figure and Table are one click away.")

    def _render(self, view: Dict[str, Any], ctx: Dict[str, Any]) -> None:
        res = view["result"]
        fig, tab, metrics = res["figure"], res["table"], res["metrics"]
        summary = _summary_text(ctx["ex"], metrics)
        ident, ex_ = res["identity"], res["execution"]
        self.last_view, self.last_ctx = view, ctx
        energy_ops = {"lab.power.solar_day", "lab.power.wind_day",
                      "lab.power.mix_day", "lab.power.freq_event"}
        if ctx["key"] in ENERGY_KEYS and ctx["ex"].get("engine_experiment") in energy_ops:
            self.energy.set_result(ctx["ex"]["engine_experiment"], res)
            self.tabs.setTabEnabled(TAB_ENERGY, True)
            self.tabs.setTabToolTip(TAB_ENERGY, "Replay this run's recorded power or frequency series" if self.energy.model
                                    else self.energy.canvas.message)
        else:
            self.energy.clear()
            self.dock_tab(TAB_ENERGY)                       # no Energy replay for this result: no empty pop-out stays open
            self.tabs.setTabEnabled(TAB_ENERGY, False)
            self.tabs.setTabToolTip(TAB_ENERGY, "")
        kind = "automatic rerun" if ctx["kind"] == "auto" else "this run"
        self.plot.set_figure(fig, summary=summary, run_label=f"{kind}, run {ident['job_id'][:6]}")
        if self.held and self.held["key"] == ctx["key"] and self.held["job"] != ident["job_id"]:
            self.plot.hold(self.held["fig"], self.held["label"])
        else:
            self.plot.hold(None)
        self._update_compare()
        if res.get("trace"):
            try:
                self.stepper.set_trace(res["trace"], res)
                self.tabs.setTabEnabled(TAB_STEPPER, True)
                self.tabs.setTabToolTip(TAB_STEPPER, self.stepper.visual_notice or "Replay the first recorded pulses")
            except (VisualBlockError, KeyError, TypeError, ValueError) as exc:
                self.stepper.clear()
                self.tabs.setTabEnabled(TAB_STEPPER, False)
                self.tabs.setTabToolTip(TAB_STEPPER, f"Stepper unavailable: {exc}")
                self._log("   No step-by-step replay is available for this result; the figure, table and Simulation tab still show it.")
        else:
            self.stepper.clear()
            self.tabs.setTabEnabled(TAB_STEPPER, False)
        self.act_focus_stepper.setEnabled(self.tabs.isTabEnabled(TAB_STEPPER))
        self.security.clear()
        self._show_network_page(False)
        if res.get("network"):
            try:
                self.network.set_block(res["network"], self._run_endpoints(ctx))
                self.tabs.setTabEnabled(TAB_NETWORK, True)
                self._sync_pop_btn()
                self.tabs.setTabToolTip(TAB_NETWORK, "Watch this run's frames")
            except NetworkBlockError as e:
                self.network.clear()
                self.tabs.setTabEnabled(TAB_NETWORK, False)
                self.tabs.setTabToolTip(TAB_NETWORK, f"Network view unavailable: {e}")
                self._log(f"   network view unavailable for this result ({e}); the figure and table still show it.")
        else:
            self.network.clear()
            self.tabs.setTabEnabled(TAB_NETWORK, False)
            self._render_security(res, ctx)
        self.table.setColumnCount(len(tab["columns"])); self.table.setHorizontalHeaderLabels(tab["columns"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.setRowCount(len(tab["rows"]))
        for i, row in enumerate(tab["rows"]):
            for j, cell in enumerate(row):
                item = QTableWidgetItem(f"{cell:.4f}".rstrip("0").rstrip(".") if isinstance(cell, float) else str(cell))
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()
        if self.tabs.isTabEnabled(TAB_STEPPER):
            self._sync_table_row(self.stepper.index)
            if self.tabs.currentIndex() == TAB_STEPPER:
                self._auto_focus_stepper()
        task = "automatic rerun" if ctx["kind"] == "auto" else "run"
        self.prov.setPlainText("\n".join([
            f"experiment          : {ctx['ex']['id']} {ctx['ex']['title']}",
            f"kind of run         : {task}",
            f"lesson / engine op  : {ident['lesson_id']} / {ident['experiment_id']} (preset {ident['preset_version']})",
            f"parameters          : {ident['params'] if len(str(ident['params'])) < 160 else '(' + str(len(ident['params'])) + ' values)'}",
            f"random seed         : {ident['seed']}",
            f"run id              : {ident['job_id']}",
            f"origin              : {ex_['origin']} (computed by the installed lab engine)",
            f"model               : " + ", ".join(f"{k} = {v}" for k, v in ex_['backends']['actual'].items()),
            f"engine version      : {ident['engine_version']}",
            f"engine code digest  : {ident['source_digest'][:16]}... (digest scheme {ident.get('digest_scheme', 1)})",
            f"education engine    : {_short_id(ident.get('education_source_sha256'))}",
            "research simulator  : " + (f"commit {ident['research_commit'][:12]}, content "
                                        f"{_short_id(ident.get('research_content_sha256'))}"
                                        if ident.get("research_commit") else "not recorded"),
            f"run took            : {ex_['duration_s']} s",
            f"counts for grading  : {'yes' if res['grading_eligible'] else 'no'}",
            "model notes         : " + " ".join(res["semantics"]["notes"]),
        ]))
        self._update_hold_controls()

    # ---- hold and compare
    def hold_result(self) -> None:
        if not self.last_view or not self.last_ctx or self.last_ctx["key"] != self.current_key:
            return
        ident = self.last_view["result"]["identity"]
        p = self.last_ctx["params"]
        self.held = {"key": self.current_key, "job": ident["job_id"], "fig": self.last_view["result"]["figure"],
                     "metrics": self.last_view["result"]["metrics"], "params": dict(p),
                     "label": f"held run {ident['job_id'][:6]}"}
        self.plot.hold(None)
        full = f"Held run {ident['job_id'][:6]}: " + ", ".join(f"{k} {v}" for k, v in p.items())
        self.hold_full = full
        self._show_hold_info()
        self.hold_info.setToolTip(full + ". Run again with different settings to compare.")
        self._update_compare()
        self._update_hold_controls()

    def clear_held(self) -> None:
        self.held = None
        self.plot.hold(None)
        self.hold_full = ""
        self.hold_info.setText("")
        self.compare.setText("")
        self._update_hold_controls()

    def _update_hold_controls(self) -> None:
        if not hasattr(self, "hold_btn"):
            return
        self.hold_btn.setEnabled(bool(self.last_view and self.last_ctx and self.last_ctx["key"] == self.current_key))
        self.clear_hold_btn.setEnabled(self.held is not None)

    def _update_compare(self) -> None:
        h = self.held
        if not h or not self.last_view or not self.last_ctx or h["key"] != self.last_ctx["key"] \
                or h["job"] == self.last_view["result"]["identity"]["job_id"]:
            self.compare.setText("")
            return
        if self.plot.compare_note:
            self.compare.setText(self.plot.compare_note)
            return
        now = self.last_view["result"]["metrics"]
        diff = [k for k in self.last_ctx["params"] if not _same(self.last_ctx["params"][k], h["params"].get(k))]
        parts = []
        summary_keys = re.findall(r"{(\w+)", self.last_ctx["ex"]["summary"])        # the quantities the summary reports
        keys = [k for k in dict.fromkeys(summary_keys) if k in now] or list(now)
        for k in keys:
            v = now[k]
            hv = h["metrics"].get(k)
            if isinstance(v, (int, float)) and isinstance(hv, (int, float)) and not isinstance(v, bool) \
                    and not isinstance(hv, bool) and not _same(v, hv):
                parts.append(f"{k}: {hv:.6g} (held) to {v:.6g} (now)")
            if len(parts) >= 4:
                break
        def show(v: Any) -> str:
            return f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
        changed = ("Changed settings: " + ", ".join(f"{k} {show(h['params'].get(k))} to {show(self.last_ctx['params'][k])}"
                                                    for k in diff) + ". ") if diff else "Same settings as the held run. "
        self.compare.setText(changed + ("Differences: " + "; ".join(parts) + "." if parts else
                          "None of the headline numbers changed. Look at the Figure and Table for any change in the curves."))

    # ---- inspection (Lab 2.3 tasks)
    def _on_inspect(self, rec: Dict[str, Any]) -> None:
        if not self.last_view or not self.last_ctx or self.last_ctx["key"] != self.current_key:
            return
        jid = self.last_view["result"]["identity"]["job_id"]
        self.inspections.setdefault(jid, []).append(dict(rec))
        self._log(f"   inspected frame {rec['frame'] + 1} ({rec['role']}): {rec['layer']} / {rec['field']} = {rec['value']}")

    # ---- records, checkpoints, dialogs
    def _record_history(self, view: Dict[str, Any], ctx: Dict[str, Any], summary: str) -> None:
        """Record a finished run in the student's run history. A failure is reported and never blocks the result."""
        res = view["result"]
        kind = "auto" if ctx["kind"] == "auto" else "explore"
        try:
            self.history.record(
                run_id=str(res["identity"]["job_id"]), lab=ctx["key"][0], experiment=ctx["ex"]["id"], kind=kind,
                task=None, activity_version=None, params=ctx["params"], seed=ctx["seed"],
                prediction="", committed_at=ctx.get("committed_at"),
                submitted_at=ctx.get("submitted_at"), duration_s=res["execution"]["duration_s"], summary=summary,
                result=res, prune=False)
        except Exception as e:      # noqa: BLE001  history is best effort: no failure here may stop the run display
            self._log(f"   could not record this run in your run history ({e}); you can still submit it.")
            return
        try:
            self.history.prune()
        except Exception as e:      # noqa: BLE001  the run is already recorded; only the tidying of old entries failed
            self._log(f"   recorded in your run history, but the history could not be updated ({e}); "
                      "you can still submit this run.")
        else:
            if kind != "auto":
                self._log("   recorded in your run history.")
        self._update_progress_view()

    def _show_capture_buttons(self) -> None:
        """The Run A / Run B buttons sit below the long explanation: scroll the Capture page so they are in view."""
        try:
            page = self.tabs.widget(TAB_CAPTURE)
            if hasattr(page, "ensureWidgetVisible"):
                page.ensureWidgetVisible(self.capture.run_a, 20, 40)
        except RuntimeError:
            pass

    def _single_run_submittable(self) -> bool:
        """False for a stage that is credited only from worksheet evidence (4.7): a single run can never be its record, so the
        Submit button stays off and says why. (A preview or an ungated window records nothing from a pair either.)"""
        ex = self.current_ex
        off = bool(self.gated and ex and ex.get("credit_evidence") and not self.preview)
        tip = ("Experiment %s is not recorded from a single run. Use the Capture tab: run A and B, answer, and press Finish the pair."
               % ex["id"]) if off else "Keep this run in your record"
        self.act_save.setToolTip(tip)
        return not off

    def _say_save(self, text: str) -> None:
        """Say why a Submit did nothing (a button that silently does nothing is a bug): status bar and console."""
        self._log("   not submitted: " + text)
        self.statusBar().showMessage("Not submitted: " + text, 10000)

    def save(self) -> None:
        """Optional: keep this run in the student's record. (Notes are not part of a gated record: they are kept apart, on this computer.)"""
        try:
            self._save()
        except Exception as e:      # noqa: BLE001  a Qt slot must never raise: say what happened instead
            self._log(f"   could not submit: {type(e).__name__}: {e}")
            self.statusBar().showMessage("Could not save. See the console.", 10000)

    def _save(self) -> None:
        if not self.current_key or not self._unlocked(self.current_key[0]):
            self._say_save("this lab is not open for you right now.")
            return
        if self._running():
            self._say_save("a run is going. Wait for it to finish, then submit.")
            return
        if not self.last_view or not self.last_ctx or self.last_ctx["key"] != self.current_key:
            self._say_save("there is no finished run of this experiment on screen. Run it first.")
            return
        stored = self.results.get(self.current_key)
        if stored is None:
            self._say_save("the result of this run is no longer held. Run the experiment again.")
            return
        if stored["saved"]:
            self._say_save("this run is already in your record.")
            return
        ctx, ex = self.last_ctx, self.last_ctx["ex"]
        if self.gated:
            if ex.get("credit_evidence") and not self.preview:
                # a stage credited only from worksheet evidence (4.7): a single run can never be its record
                self.statusBar().showMessage(f"This run is not recorded. For experiment {ex['id']}, use the Capture tab: run A and B, "
                                             "answer, and press Finish the pair.", 10000)
                self._log(f"   Experiment {ex['id']} is not submitted from a single run. Use the Capture tab: finish runs A and B "
                          "and the reflection, and the pair is recorded for you.")
                if self.tabs.isTabEnabled(TAB_CAPTURE):
                    self.tabs.setCurrentIndex(TAB_CAPTURE)
                return
            self._save_gated(ctx, ex)
            return
        kw = {"committed_at": ctx.get("committed_at"), "submitted_at": ctx.get("submitted_at")}
        try:
            n = self.store.add_run(self.current_key[0], ex["id"], self.last_view["result"],
                                   {"notes": self.notes_edit.toPlainText().strip(),
                                    "parameters": ctx["params"], "seed": ctx["seed"]}, **kw)
        except Exception as e:      # noqa: BLE001  any failure is reported, never raised into the Qt slot
            self._log(f"   could not submit: {e}")
            self.statusBar().showMessage("Could not save. See the console.", 10000)
            return
        stored["saved"] = True
        self.act_save.setEnabled(False)
        self._log(f"   submitted as run {n} in {self.store.dir}")
        self.statusBar().showMessage(f"Submitted as run {n}", 6000)
        self._refresh_course()
        self._update_controls()

    def _save_gated(self, ctx: Dict[str, Any], ex: Dict[str, Any]) -> None:
        """The explicit Submit: a verified result of this stage is written to the authenticated record, once."""
        lab = self.current_key[0]
        d = policy.can_submit_stage(lab, ex["id"], self.gstate, self.packs, self.preview)
        if not d or self.gstore is None:
            msg = d.reason if not d else "An instructor preview records nothing."
            self._log("   not submitted: " + msg)
            self.statusBar().showMessage(msg, 8000)
            return
        view = self.last_view
        binding = {"student": ctx.get("student"), "lab": ctx["key"][0], "stage": ctx["key"][1],
                   "lab_gen": ctx.get("lab_gen"), "state": view.get("state"), "job_id": view.get("submitted_job_id"),
                   "seed": ctx.get("seed"), "preset": ctx.get("preset"), "params": ctx.get("params")}
        try:
            rec, created = self.gstore.submit_stage(lab, ctx["key"][1], view["result"], self.packs, binding)
        except gated_mod.GatedError as e:
            self._log(f"   could not submit: {e.message}")
            self.statusBar().showMessage("Could not submit. See the console.", 8000)
            return
        except Exception as e:      # noqa: BLE001  nothing else may escape into the Qt slot
            self._log(f"   could not submit: {type(e).__name__}: {e}")
            self.statusBar().showMessage("Could not submit. See the console.", 8000)
            return
        held = self.results.get(ctx["key"])
        if held is not None:
            held["saved"] = True
        self.act_save.setEnabled(False)
        self._log(f"   submitted as the record of experiment {ex['id']}" + ("" if created else " (it was already submitted)"))
        self._refresh_course()                                # so the next-step sentence reads the record just written
        nxt = self._after_submit_text(lab)
        self.statusBar().showMessage(f"Submitted experiment {ex['id']}." + nxt, 10000)
        if nxt:
            self._log("  " + nxt)
        self._refresh_course()
        self._update_controls()

    def open_records(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.store.dir))

    def about(self) -> None:
        QMessageBox.about(self, "About", ABOUT)

    def versions_text(self) -> str:
        info = self.manager.info
        lines = [f"Window: v{WINDOW_VERSION}",
                 f"Engine: v{info.get('engine_version', '?')}  (schema {info.get('schema_version', '?')})",
                 f"Engine code digest: {_short_id(info.get('source_digest'))} (digest scheme {info.get('digest_scheme', 1)}); "
                 f"education engine {_short_id(info.get('education_source_sha256'))}; research simulator "
                 + (f"commit {info['research_commit'][:12]}" if info.get("research_commit") else "not recorded"),
                 f"Engine features: {', '.join(self.caps.get('features', [])) or 'none'}", ""]
        for p in sorted(self.packs.values(), key=lambda p: p["order"]):
            ready = sum(1 for e in p["experiments"] if e["status"] == "ready")
            lines.append(f"{lab_short(p['lab'], self.packs)}  {p['title']}: content {p['content_version']} (pack schema {p['pack_schema']})  "
                         f"({ready} ready, {len(p['experiments']) - ready} planned)")
        for exid, why in self.blocked.items():
            lines.append(f"  experiment {exid} unavailable: {why}")
        for prob in self.pack_problems:
            lines.append(f"Skipped pack: {prob}")
        lines += ["", f"Updated content packs go in: {os.path.join(self.data_root, 'content')}"]
        return "\n".join(lines)

    def show_versions(self) -> None:
        QMessageBox.information(self, "Content and engine versions", self.versions_text())

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.sim_window is not None:
            self.sim_window.close()                         # docks the panel back, then the window goes with this one
        for win in list(self._pop_windows.values()):
            win.close()
        self.auto_timer.stop()
        self.pending_auto = None
        self._notes_flush()
        self.stepper.pause()
        self.network.pause()
        self.security.pause()
        if self.thread is not None and self.thread.isRunning():
            self.thread.request_cancel()
            self.thread.wait(5000)
        if self._startup_thread is not None:
            self._startup_thread.wait(60000)
        try:
            self.manager.stop()
        finally:
            super().closeEvent(event)


APP_ICON_SIZES = (16, 32, 64, 128, 256, 512)
WINDOWS_APP_ID = "QuAM.CyberPhysicalLab"


def app_icon() -> QIcon:
    """The lab's own icon (Dock, taskbar, window corner), built from the shipped PNG sizes. A missing file is skipped, so
    the window opens with whatever sizes exist (or none)."""
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "app")
    icon = QIcon()
    for size in APP_ICON_SIZES:
        path = os.path.join(folder, f"icon-{size}.png")
        if os.path.isfile(path):
            icon.addFile(path, QSize(size, size))
    return icon


GC_INTERVAL_MS = 1000


def install_main_thread_gc(app: QApplication) -> QTimer:
    """Run Python's cyclic garbage collector only on the main (interface) thread. Left automatic, it runs on whichever
    thread allocates first (the engine's server thread or a job thread), and a Qt widget wrapper freed there is deleted
    later on the main thread, which can delete an object Qt has already deleted and crash. Reference counting still frees
    everything that is not in a cycle at once; the timer collects the cycles every second."""
    gc.disable()
    timer = QTimer(app)
    timer.setInterval(GC_INTERVAL_MS)
    timer.timeout.connect(gc.collect)
    timer.start()
    app._cps_gc_timer = timer                             # kept: the application owns the timer for its whole life
    return timer


def main(argv=None, selection: Optional[launch.Selection] = None) -> int:
    if sys.platform == "win32":                           # a taskbar icon of our own, not the Python interpreter's
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(WINDOWS_APP_ID)
        except Exception:
            pass
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    try:
        app.setWindowIcon(app_icon())                     # the Mac Dock icon at run time, and the Windows window icon
    except Exception:
        pass
    app.setStyle("Fusion")
    if selection is None:                                 # a direct call without the launcher: the same rules, Lab 1
        selection = launch.Selection(launch.DEFAULT_LAB)
    root = launch.resolve_root(selection.data_dir)
    os.environ["CPS_LAB_DATA"] = root                     # every module that asks for the data folder gets this one
    try:
        lock = launch.gui_lock(root)
        lock.__enter__()
    except launch.GuiBusy as e:
        QMessageBox.warning(None, APP_NAME, str(e))
        print(str(e), file=sys.stderr)
        return 3                                          # exit status 3: another lab window holds this data folder (2 is a bad option)
    prefs, _damaged = Settings(root).load()
    family, mono = apply_typography(app, prefs["text_pt"])       # the saved size, before any widget exists
    app.setPalette(theme_for(prefs["appearance"], prefs["colors"]).qpalette())   # the sign-in window in your colours
    install_main_thread_gc(app)
    dlg = SignInDialog(root)
    accepted, session = bool(dlg.exec()), dlg.session
    del dlg                                               # freed here, on the main thread, with its buttons
    if not accepted or session is None:
        lock.__exit__(None, None, None)
        return 0
    win = MainWindow(EngineManager(), mono=mono, session=session, data_root=root, selected_lab=selection.lab,
                     preflight=launch.docker_preflight)
    if family != FONT_FAMILY:
        win._log(f"note: {FONT_FAMILY} is not installed on this computer, so text is shown in {family}.")
    win.show()
    win.begin()
    try:
        return app.exec()
    finally:
        lock.__exit__(None, None, None)
        gc.enable()
