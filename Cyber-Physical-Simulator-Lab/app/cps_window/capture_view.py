"""Lab 4.7 blind capture worksheet (Qt side). It shows ``capture_model.PublicCapture`` only: the captured rows, the filters,
the answer form and, after a submission, the reveal text the session returns. The truth never reaches this widget before a
submission, because the session builds the public projection before handing anything over. The widget starts no job
itself; it asks its owner to (``run_requested``) and is given the engine result afterwards through ``run_finished``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from cps_window import capture_model as cm
from cps_window.capture_model import CaptureError, CaptureSession, PublicCapture

SCOPE_NAMES = {"global": "Whole network", "node_tap": "One device tapped", "edge_tap": "One link tapped"}
WHOLE_RUN = "Whole run (all rows)"
ALL = "All"
HEADERS = ["Capture id", "Time (ms)", "Source", "Target", "Observed size (modeled)", "Scoring event"]


class _Num(QTableWidgetItem):
    """A cell that sorts by its number, not its text."""

    def __init__(self, value: int):
        super().__init__(str(value))
        self._v = value
        self.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def __lt__(self, other: object) -> bool:
        return self._v < other._v if isinstance(other, _Num) else super().__lt__(other)


def _wrapped(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return lab


class CaptureWorksheet(QWidget):
    run_requested = Signal(str)                       # "A" or "B"
    pair_finished = Signal()                          # both runs submitted and the reflection saved: the owner may now record credit

    def __init__(self, session: CaptureSession):
        super().__init__()
        self.session = session
        self._cap: Optional[PublicCapture] = None
        self._label: Optional[str] = None             # the run whose capture is on show
        self._answer_widgets: Dict[str, Dict[str, Any]] = {}
        self._busy = False
        self.setAccessibleName("Blind capture worksheet")
        root = QVBoxLayout(self)
        title = QLabel("Experiment 4.7 blind capture")
        title.setAccessibleName("Blind capture title")
        f = title.font(); f.setBold(True); title.setFont(f)
        root.addWidget(title)
        self.banner = QLabel(cm.LABEL)
        self.banner.setAccessibleName("Capture label")
        fb = self.banner.font(); fb.setBold(True); self.banner.setFont(fb)
        root.addWidget(self.banner)
        root.addWidget(_wrapped(
            "You read a capture of emitted-message metadata and guess which of mg1 to mg4 sent each event, before you see "
            "the truth. Run A has no background cover traffic. Run B has heavy cover traffic. Your answers freeze when you "
            "submit them, and only then are the real senders and the automated observer's guesses shown. If you close the "
            "window or switch student before finishing, the pair is discarded and you start a new one."))
        self.limits = _wrapped("  ".join(cm.LIMITS))
        root.addWidget(self.limits)

        # ---- setup and runs
        self.setup_box = QGroupBox("Setup")
        g = QGridLayout(self.setup_box)
        self.scope = QComboBox(); self.scope.setAccessibleName("Observation scope")
        for k in cm.SCOPES:
            self.scope.addItem(SCOPE_NAMES[k], k)
        self.tap = QComboBox(); self.tap.setAccessibleName("Tapped candidate")
        for c in cm.CANDIDATES:
            self.tap.addItem(c, c)
        self.events = QComboBox(); self.events.setAccessibleName("Number of events")
        for n in cm.EVENT_COUNTS:
            self.events.addItem(str(n), n)
        self.events.setCurrentIndex(cm.EVENT_COUNTS.index(8))
        self.rate_b = QDoubleSpinBox(); self.rate_b.setRange(1, 12); self.rate_b.setValue(cm.RATE_B_DEFAULT)
        self.rate_b.setDecimals(0); self.rate_b.setAccessibleName("Run B cover rate per second")
        for r, (name, w) in enumerate([("Scope", self.scope), ("Tapped candidate (one device or link)", self.tap),
                                       ("Events", self.events), ("Run B cover rate (messages per second)", self.rate_b)]):
            g.addWidget(QLabel(name), r, 0); g.addWidget(w, r, 1)
        g.addWidget(QLabel("Run A cover rate is fixed at 0."), 4, 0, 1, 2)
        self.rate_note = _wrapped("Credit needs run B at cover rate 8. Other rates are practice only (not credited).")
        self.rate_note.setVisible(False)
        g.addWidget(self.rate_note, 5, 0, 1, 2)
        self.rate_b.valueChanged.connect(self._sync_rate_note)
        self.run_a = QPushButton("Run A (no cover)"); self.run_a.setAccessibleName("Run A")
        self.run_b = QPushButton("Run B (heavy cover)"); self.run_b.setAccessibleName("Run B")
        self.new_pair = QPushButton("Start a new pair"); self.new_pair.setAccessibleName("Start a new pair")
        row = QHBoxLayout(); row.addWidget(self.run_a); row.addWidget(self.run_b); row.addWidget(self.new_pair); row.addStretch(1)
        g.addLayout(row, 6, 0, 1, 2)
        self.status = _wrapped("")
        self.status.setAccessibleName("Capture status")
        g.addWidget(self.status, 7, 0, 1, 2)                  # its own row: on row 6 it covered the three buttons
        root.addWidget(self.setup_box)
        self.scope.currentIndexChanged.connect(self._sync_tap)
        self.run_a.clicked.connect(lambda: self._request("A"))
        self.run_b.clicked.connect(lambda: self._request("B"))
        self.new_pair.clicked.connect(self.start_new_pair)

        # ---- reader
        self.reader = QGroupBox("Capture")
        v = QVBoxLayout(self.reader)
        fl = QHBoxLayout()
        self.f_event = QComboBox(); self.f_event.setAccessibleName("Event filter")
        self.f_source = QComboBox(); self.f_source.setAccessibleName("Source filter")
        self.f_target = QComboBox(); self.f_target.setAccessibleName("Target filter")
        self.reset_btn = QPushButton("Reset filters"); self.reset_btn.setAccessibleName("Reset filters")
        for lab, w in (("Show", self.f_event), ("Source", self.f_source), ("Target", self.f_target)):
            fl.addWidget(QLabel(lab)); fl.addWidget(w)
        fl.addWidget(self.reset_btn); fl.addStretch(1)
        v.addLayout(fl)
        self.counts = QLabel(""); self.counts.setAccessibleName("Visible and total rows")
        v.addWidget(self.counts)
        self.table = QTableWidget(0, len(HEADERS)); self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.setAccessibleName("Captured rows")
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSortingEnabled(True)
        self.table.setMinimumHeight(220)
        v.addWidget(self.table)
        self.details = _wrapped("Select a row to read its fields."); self.details.setAccessibleName("Row details")
        v.addWidget(self.details)
        self.reader.setVisible(False)
        root.addWidget(self.reader)
        for w in (self.f_event, self.f_source, self.f_target):
            w.currentIndexChanged.connect(self._refilter)
        self.reset_btn.clicked.connect(self._reset_filters)
        self.table.itemSelectionChanged.connect(self._show_details)

        # ---- answers
        self.answers_box = QGroupBox("Your answers")
        self.answers_lay = QGridLayout(self.answers_box)
        self.submit_btn = QPushButton("Submit answers"); self.submit_btn.setAccessibleName("Submit answers")
        self.submit_btn.clicked.connect(self._submit)
        self.answer_msg = _wrapped(""); self.answer_msg.setAccessibleName("Answer message")
        self.answers_box.setVisible(False)
        root.addWidget(self.answers_box)

        # ---- reveal
        self.reveal_box = QGroupBox("Reveal")
        rv = QVBoxLayout(self.reveal_box)
        self.reveal = QPlainTextEdit(); self.reveal.setReadOnly(True); self.reveal.setAccessibleName("Reveal")
        self.reveal.setMinimumHeight(180)
        rv.addWidget(self.reveal)
        self.reveal_box.setVisible(False)
        root.addWidget(self.reveal_box)

        # ---- reflection
        self.reflect_box = QGroupBox("Reflection")
        fl2 = QVBoxLayout(self.reflect_box)
        fl2.addWidget(_wrapped("In a few sentences: what timing or count evidence did you cite, where was the capture "
                               "ambiguous, how did run B differ from run A, and one limit of this model."))
        self.reflect = QPlainTextEdit(); self.reflect.setAccessibleName("Reflection")
        self.reflect.setMinimumHeight(90)
        fl2.addWidget(self.reflect)
        self.finish_btn = QPushButton("Finish the pair"); self.finish_btn.setAccessibleName("Finish the pair")
        self.finish_btn.clicked.connect(self._finish)
        self.reflect_msg = _wrapped("")
        self.retry_btn = QPushButton("Retry saving credit"); self.retry_btn.setAccessibleName("Retry saving credit")
        self.retry_btn.setVisible(False)
        self.retry_btn.clicked.connect(self._retry_credit)
        fl2.addWidget(self.finish_btn); fl2.addWidget(self.retry_btn); fl2.addWidget(self.reflect_msg)
        self.reflect_box.setVisible(False)
        root.addWidget(self.reflect_box)
        root.addStretch(1)
        self._sync_tap()
        self._refresh()

    # ---- owner interface
    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._refresh()

    def start_new_pair(self) -> None:
        if self._busy:
            return
        self.reset()

    def reset(self) -> None:
        """Drop everything: the session (private parts included), the table, the answers and the reveal text."""
        self.session.reset()
        self._cap, self._label = None, None
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        self.table.setSortingEnabled(True)
        self._clear_answers()
        self.reveal.clear(); self.reflect.clear(); self.reflect_msg.setText(""); self.retry_btn.setVisible(False)
        self.status.setText("")
        self.details.setText("Select a row to read its fields.")
        self._refresh()

    def run_finished(self, label: str, result: Dict[str, Any]) -> None:
        """The owner has checked the result against the job it sent. The public projection is built here, first."""
        try:
            cap = self.session.ingest(label, result)
        except CaptureError as exc:
            self.status.setText(f"Run {label} could not be used: {exc}. Nothing was kept; run it again.")
            self._refresh()
            return
        self._show_capture(label, cap)
        self.status.setText(f"Run {label} captured: {cap.row_count} rows, {cap.n_events} events. Answer every event, then submit.")
        self._refresh()

    def run_failed(self, label: str, message: str) -> None:
        self.session.abandon(label)
        self.status.setText(f"Run {label} did not finish: {message}. Nothing was kept; run it again.")
        self._refresh()

    # ---- internals
    def _sync_rate_note(self) -> None:
        self.rate_note.setVisible(self.rate_b.value() != cm.RATE_B_DEFAULT)

    def _sync_tap(self) -> None:
        self.tap.setEnabled(self.scope.currentData() != "global" and not self.session.slots)

    def _request(self, label: str) -> None:
        if self._busy:
            return
        try:
            if label == "A" and not self.session.slots:
                self.session.configure(scope=self.scope.currentData(), tap_candidate=self.tap.currentData(),
                                       n_events=self.events.currentData(), cover_rate_b=self.rate_b.value())
            self.session.begin_run(label)
        except CaptureError as exc:
            self.status.setText(str(exc))
            return
        self.status.setText(f"Running {label}...")
        self._refresh()
        self.run_requested.emit(label)

    def _show_capture(self, label: str, cap: PublicCapture) -> None:
        self._cap, self._label = cap, label
        for box, items in ((self.f_event, [WHOLE_RUN] + [f"Scoring interval of {e[0]}" for e in cap.events]),
                           (self.f_source, [ALL] + list(cap.candidates)), (self.f_target, [ALL, cap.receiver])):
            box.blockSignals(True); box.clear(); box.addItems(items); box.setCurrentIndex(0); box.blockSignals(False)
        self.f_event.setCurrentIndex(1)                       # the default is the first event's scoring interval
        self._refilter()
        self._build_answers(cap)
        self.reveal.clear()

    def _reset_filters(self) -> None:
        for w in (self.f_event, self.f_source, self.f_target):
            w.blockSignals(True)
        self.f_event.setCurrentIndex(0); self.f_source.setCurrentIndex(0); self.f_target.setCurrentIndex(0)
        for w in (self.f_event, self.f_source, self.f_target):
            w.blockSignals(False)
        self._refilter()

    def _refilter(self) -> None:
        cap = self._cap
        if cap is None:
            return
        ev = self.f_event.currentIndex()
        src, dst = self.f_source.currentText(), self.f_target.currentText()
        rows = [r for r in cap.rows
                if (ev <= 0 or r[5] == cap.events[ev - 1][0]) and (src in ("", ALL) or r[2] == src)
                and (dst in ("", ALL) or r[3] == dst)]
        t = self.table
        t.setSortingEnabled(False)
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            t.setItem(i, 0, QTableWidgetItem(r[0]))
            t.setItem(i, 1, _Num(r[1]))
            t.setItem(i, 2, QTableWidgetItem(r[2]))
            t.setItem(i, 3, QTableWidgetItem(r[3]))
            t.setItem(i, 4, _Num(r[4]))
            t.setItem(i, 5, QTableWidgetItem(r[5] or "outside every interval"))
        t.setSortingEnabled(True)
        t.resizeColumnsToContents()
        self.counts.setText(f"Showing {len(rows)} of {cap.row_count} rows. {cm.LABEL}.")

    def _show_details(self) -> None:
        cap, items = self._cap, self.table.selectedItems()
        if cap is None or not items:
            return
        cid = self.table.item(items[0].row(), 0).text()
        r = next((x for x in cap.rows if x[0] == cid), None)
        if r:
            self.details.setText(f"{r[0]}: at {r[1]} ms, {r[2]} sent to {r[3]}, modeled observed size {r[4]}, "
                                 f"{('inside the scoring interval of ' + r[5]) if r[5] else 'outside every scoring interval'}. "
                                 f"{cm.LABEL}.")

    def _clear_answers(self) -> None:
        while self.answers_lay.count():
            it = self.answers_lay.takeAt(0)
            wd = it.widget()
            if wd is not None and wd not in (self.submit_btn, self.answer_msg):
                wd.deleteLater()
        self._answer_widgets = {}

    def _build_answers(self, cap: PublicCapture) -> None:
        self._clear_answers()
        for c, h in enumerate(("Event", "Sender", "Confidence", "Reason (cite capture ids or a time range)")):
            self.answers_lay.addWidget(QLabel(h), 0, c)
        for i, e in enumerate(cap.events, start=1):
            sender = QComboBox(); sender.setAccessibleName(f"{e[0]} sender")
            sender.addItem("Choose...", None)
            for c in list(cap.candidates) + [cm.ABSTAIN]:
                sender.addItem(c, c)
            conf = QComboBox(); conf.setAccessibleName(f"{e[0]} confidence")
            conf.addItem("Choose...", None)
            for c in cm.CONFIDENCES:
                conf.addItem(c, c)
            reason = QLineEdit(); reason.setMaxLength(cm.MAX_REASON); reason.setAccessibleName(f"{e[0]} reason")
            self.answers_lay.addWidget(QLabel(f"{e[0]} at {e[1]} s"), i, 0)
            self.answers_lay.addWidget(sender, i, 1); self.answers_lay.addWidget(conf, i, 2); self.answers_lay.addWidget(reason, i, 3)
            self._answer_widgets[e[0]] = {"sender": sender, "confidence": conf, "reason": reason}
        n = len(cap.events) + 1
        self.answers_lay.addWidget(self.submit_btn, n, 0, 1, 2)
        self.answers_lay.addWidget(self.answer_msg, n + 1, 0, 1, 4)
        self.answer_msg.setText("")

    def _collect(self) -> Dict[str, Dict[str, str]]:
        return {eid: {"sender": w["sender"].currentData() or "", "confidence": w["confidence"].currentData() or "",
                      "reason": w["reason"].text()} for eid, w in self._answer_widgets.items()}

    def _submit(self) -> None:
        label = self._label
        if label is None:
            self.status.setText("Nothing to submit yet. Run A or B first, then fill in your answers.")
            return
        try:
            summary = self.session.submit(label, self._collect())
        except CaptureError as exc:
            self.answer_msg.setText(str(exc))
            return
        self.answer_msg.setText(summary.get("notice") or "Submitted. These answers are frozen.")
        self.status.setText(f"Run {label} answers submitted and frozen. " + ("Now run B." if label == "A" else "Now write your reflection and finish the pair."))
        self.reveal.setPlainText(self._reveal_text(summary))
        self._refresh()

    @staticmethod
    def _reveal_text(s: Dict[str, Any]) -> str:
        n = s["n_events"]
        lines = [f"Run {s['label']} reveal ({cm.LABEL})",
                 f"Scope: {SCOPE_NAMES[s['scope']]}; tapped candidate {s['tap_candidate']}; cover rate {s['cover_rate_per_s']:g} per second.",
                 f"You: {s['your_correct']} of {n} correct ({s['your_pct']:.0f} %), {s['your_abstentions']} marked insufficient evidence "
                 "(counted as incorrect).",
                 f"Automated observer on the same events and tap: {s['automated_correct']} of {n} correct "
                 f"({s['automated_pct']:.0f} %), {s['automated_abstentions']} abstentions.",
                 f"Chance with four candidates: {s['chance_pct']:.0f} %.",
                 "The automated observer has scope-specific priors and weights in addition to the visible rows, so equal "
                 "capture does not mean equal decision rules. One short run has sampling noise; do not read it as a proof.", ""]
        for e in s["events"]:
            lines.append(f"{e['event_id']}: you said {e['your_answer']} ({e['confidence']}), true sender {e['true_sender']}, "
                         f"automated guess {e['automated_guess']}; {e['rows_in_interval']} rows in its interval.")
        return "\n".join(lines)

    def _finish(self) -> None:
        try:
            self.session.finish(self.reflect.toPlainText())
        except CaptureError as exc:
            self.reflect_msg.setText(str(exc))
            return
        self.reflect_msg.setText("Pair complete.")
        self._refresh()
        self.pair_finished.emit()

    def set_credit_message(self, text: str, retry: bool = False) -> None:
        self.reflect_msg.setText(text)
        self.retry_btn.setVisible(retry)

    def _retry_credit(self) -> None:
        self.retry_btn.setVisible(False)
        self.pair_finished.emit()                         # the store is idempotent, so a second try cannot double-record

    def _refresh(self) -> None:
        ph = self.session.phase()
        slots = self.session.slots
        a, b = slots.get("A"), slots.get("B")
        self.scope.setEnabled(not slots and not self._busy)
        self.events.setEnabled(not slots and not self._busy)
        self.rate_b.setEnabled(not slots and not self._busy)
        self._sync_tap()
        self.run_a.setEnabled(not self._busy and b is None and not (a is not None and a.frozen))
        self.run_b.setEnabled(bool(not self._busy and ph != "done" and a is not None and a.frozen and (b is None or not b.frozen)))
        self.new_pair.setEnabled(not self._busy and bool(slots))
        cur = slots.get(self._label) if self._label else None
        showing = cur is not None and cur.public is not None
        self.reader.setVisible(showing)
        self.answers_box.setVisible(showing)
        frozen = bool(cur and cur.frozen)
        self.submit_btn.setEnabled(showing and not frozen and not self._busy)
        for w in self._answer_widgets.values():
            for x in w.values():
                x.setEnabled(showing and not frozen)
        self.reveal_box.setVisible(frozen)
        both = bool(a and a.frozen and b and b.frozen)
        self.reflect_box.setVisible(both)
        self.finish_btn.setEnabled(both and ph != "done")
        self.reflect.setReadOnly(ph == "done")
        if not slots and not self._busy:
            self.status.setText(self.status.text() or "Choose the setup, then press Run A.")
