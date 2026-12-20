"""The end-of-lab quiz page: numbered multiple-choice questions, a Submit button, and the marked result. Qt widgets only.

The page holds the student's selections for the session and draws what the window tells it; scoring, the record and the
unlocking are the window's job (``app.py`` and ``course.py``). All pack text is shown as plain text. The window also says
which questions to show (one per slot of the pack) and in what order to show each question's options (``on_draw``); the page
keeps answers in the pack's own option positions and only translates clicks and marks through that order.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QFrame, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget,
)

from cps_window.theme import HEADING_TITLE, Theme

COLUMN_EMS = 60              # the quiz column is at most this many letter widths wide, centred, so lines stay readable
from cps_window.wrapbutton import WrapPush, WrapRadio


def _label(text: str = "", name: str = "") -> QLabel:
    lab = QLabel()
    lab.setTextFormat(Qt.PlainText)
    lab.setText(text)
    lab.setWordWrap(True)
    lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
    if name:
        lab.setAccessibleName(name)
    return lab


def _bold(lab: QLabel, scale: float = 1.0) -> None:
    f = QFont(QApplication.font()); f.setBold(True)
    f.setPointSizeF(f.pointSizeF() * scale)
    lab.setFont(f)


class QuizPage(QWidget):
    """``on_submit(lab, answers, served, order)`` returns the window's verdict
    ``{"score": course.score_attempt(...), "note": text}``; ``on_load(lab, experiment, setup)`` loads a setup into its
    experiment; ``on_draw(lab)`` returns the next attempt's ``[(question id, option display order)]``."""

    def __init__(self, on_submit: Callable[[str, Dict[str, int], List[str], Dict[str, List[int]]], Dict[str, Any]],
                 on_load: Callable[[str, str, str], None],
                 on_draw: Callable[[str], List[Tuple[str, List[int]]]],
                 next_info: Optional[Callable[[], Optional[Tuple[str, str]]]] = None,
                 on_next: Optional[Callable[[], None]] = None):
        super().__init__()
        self.on_submit, self.on_load, self.on_draw = on_submit, on_load, on_draw
        self.next_info, self.on_next = next_info, on_next        # (lab, button text) when the next lab is open to this student
        self.next_btn: Optional[WrapPush] = None
        self.theme: Optional[Theme] = None
        self.pack: Optional[Dict[str, Any]] = None
        self.lab: Optional[str] = None
        self.status_text, self.locked_text, self.can_load = "", "", True
        self.answers: Dict[str, Dict[str, int]] = {}             # lab -> {question id: option position in the pack}, per session
        self.draw: Dict[str, List[Tuple[str, List[int]]]] = {}   # lab -> the questions shown now and their option order
        self.order: Dict[str, List[int]] = {}                    # question id -> pack positions in display order (this page)
        self.result: Dict[str, Dict[str, Any]] = {}              # lab -> the last verdict shown (cleared by Try again)
        self.groups: Dict[str, QButtonGroup] = {}
        self.radios: Dict[str, List[WrapRadio]] = {}
        self.setup_buttons: List[WrapPush] = []
        self.submit_btn: Optional[WrapPush] = None
        self.retry_btn: Optional[WrapPush] = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll)
        self.body: Optional[QWidget] = None

    # ---- showing
    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        if self.submit_btn is not None:
            self.submit_btn.setStyleSheet(theme.primary_css())
        if self.next_btn is not None:
            self.next_btn.setStyleSheet(theme.primary_css(py=10, px=18))
        if self.pack is not None and self.result.get(self.lab):
            self._build()                                        # the verdict colors follow the theme

    def retype(self) -> None:
        """The text size changed: draw the page again at the new size (selections and the shown result stay)."""
        if self.pack is not None:
            self._build()

    def show_quiz(self, lab: str, pack: Dict[str, Any], *, status_text: str, locked_text: str = "",
                  can_load: bool = True) -> None:
        self.lab, self.pack = lab, pack
        self.status_text, self.locked_text, self.can_load = status_text, locked_text, can_load
        if not locked_text and lab not in self.result:           # a marked page keeps the draw it was answered with
            self.draw[lab] = self.on_draw(lab)
        self._build()

    def _build(self) -> None:
        assert self.pack is not None and self.lab is not None
        old = self.body
        body = QWidget()                                         # the whole scrolled page: a centred column between two gaps
        row0 = QHBoxLayout(body)
        row0.setContentsMargins(0, 0, 0, 0)
        self.column = QWidget()
        self.column.setMaximumWidth(COLUMN_EMS * QFontMetrics(QApplication.font()).horizontalAdvance("M"))
        row0.addStretch(1)
        row0.addWidget(self.column, 1000)
        row0.addStretch(1)
        lay = QVBoxLayout(self.column)
        lay.setContentsMargins(16, 12, 16, 16)
        lay.setSpacing(10)
        self.groups, self.radios, self.setup_buttons, self.order = {}, {}, [], {}
        self.submit_btn = self.retry_btn = self.next_btn = None
        self.title = _label(f"{self.pack['title']}: quiz", name="Quiz title")
        _bold(self.title, HEADING_TITLE)
        lay.addWidget(self.title)
        if self.locked_text:
            self.info = _label(self.locked_text, name="Quiz locked")
            lay.addWidget(self.info)
            lay.addStretch(1)
            self._swap(old, body)
            return
        quiz = self.pack["quiz"]
        self.info = _label(f"Pass mark {quiz['pass_pct']} %. You can retry as often as you like.", name="Quiz rules")
        lay.addWidget(self.info)
        shown = self.draw.get(self.lab, [])
        pool = len(quiz["questions"])
        if shown and len(shown) >= pool:                       # no spare questions: a retry shows these again
            pool_text = (f"This quiz has {pool} questions and every attempt asks all of them, so a retry shows the same "
                         "questions again. Use the explanations to learn from the ones you missed.")
        else:
            pool_text = (f"Each attempt draws {len(shown)} questions from a pool of {pool}. "
                         "A retry after a fail gives different questions where the pool has them.")
        self.pool_note = _label(pool_text, name="Quiz pool")
        lay.addWidget(self.pool_note)
        self.status = _label(self.status_text, name="Quiz record")
        lay.addWidget(self.status)
        res = self.result.get(self.lab)
        self.verdict = _label("", name="Quiz result")
        _bold(self.verdict)
        lay.addWidget(self.verdict)
        mine = self.answers.setdefault(self.lab, {})
        wrong = set(res["score"]["wrong"]) if res else set()
        by_id = {q["id"]: q for q in quiz["questions"]}
        for n, (qid, order) in enumerate(shown, 1):
            self.order[qid] = list(order)
            lay.addWidget(self._question(n, by_id[qid], mine, res is not None, qid in wrong))
        row = QHBoxLayout()
        self.submit_btn = WrapPush("Submit quiz")
        self.submit_btn.setAccessibleName("Submit the quiz")
        self.submit_btn.clicked.connect(self._submit)
        self.retry_btn = WrapPush("Try again")
        self.retry_btn.setAccessibleName("Clear the answers and try the quiz again")
        self.retry_btn.clicked.connect(self._retry)
        row.addWidget(self.submit_btn)
        row.addWidget(self.retry_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.next_btn = WrapPush("")
        self.next_btn.setAccessibleName("Start the next lab")
        self.next_btn.clicked.connect(lambda: self.on_next() if self.on_next else None)
        lay.addWidget(self.next_btn)
        lay.addStretch(1)
        if self.theme is not None:
            self.submit_btn.setStyleSheet(self.theme.primary_css())
            self.next_btn.setStyleSheet(self.theme.primary_css(py=10, px=18))
        self._refresh(res)
        self._swap(old, body)

    def _swap(self, old: Optional[QWidget], body: QWidget) -> None:
        bar = self.scroll.verticalScrollBar().value() if old is not None else 0
        self.body = body
        self.scroll.setWidget(body)                              # the scroll area deletes the old page
        self.scroll.verticalScrollBar().setValue(bar)

    def _question(self, n: int, q: Dict[str, Any], mine: Dict[str, int], submitted: bool, is_wrong: bool) -> QFrame:
        card = QFrame()
        card.setFrameShape(QFrame.StyledPanel)
        lay = QVBoxLayout(card)
        prompt = _label(f"{n}. {q['prompt']}", name=f"Question {n}")
        _bold(prompt)
        lay.addWidget(prompt)
        if q["kind"] == "simulation":
            refs = [q["setup_ref"]] if "setup_ref" in q else q["setups"]
            ex_by_id = {e["id"]: e for e in self.pack["experiments"]}
            for r in refs:
                ex = ex_by_id[r["experiment"]]
                st = next(t for t in ex["activity"]["setups"] if t["id"] == r["setup"])
                text = (f"Load this setup: {st['label']}" if len(refs) == 1
                        else f"Load setup {st['id']}: {st['label']}")
                b = WrapPush(text)
                b.setAccessibleName(f"Question {n}: load setup {st['id']} of experiment {ex['id']}")
                b.setEnabled(self.can_load)
                b.clicked.connect(lambda _=False, e=ex["id"], s=st["id"]: self.on_load(self.lab, e, s))
                lay.addWidget(b, 0, Qt.AlignLeft)
                self.setup_buttons.append(b)
        group = QButtonGroup(card)
        self.groups[q["id"]], self.radios[q["id"]] = group, []
        for i, pos in enumerate(self.order[q["id"]]):            # shown in this attempt's order; pos is the pack's position
            opt = q["options"][pos]
            rb = WrapRadio(opt)
            rb.setAccessibleName(f"Question {n} answer: {opt}")
            group.addButton(rb, i)
            lay.addWidget(rb)
            self.radios[q["id"]].append(rb)
            if mine.get(q["id"]) == pos:
                rb.setChecked(True)
                if submitted:
                    rb.setText(f"{opt} (your answer)")
            if submitted:                                        # marked: no longer changeable, but never greyed out
                rb.setAttribute(Qt.WA_TransparentForMouseEvents, True)
                rb.setFocusPolicy(Qt.NoFocus)
        group.idClicked.connect(lambda i, qid=q["id"]: self._picked(qid, i))
        if submitted:
            verdict = _label("Not correct." if is_wrong else "Correct.", name=f"Question {n} result")
            _bold(verdict)
            if self.theme is not None:                           # a color from the theme, and always the word as well
                verdict.setStyleSheet(f"color: {self.theme.bad if is_wrong else self.theme.good};")
            lay.addWidget(verdict)
            if is_wrong:
                lay.addWidget(_label(f"Explanation: {q['explanation']}", name=f"Question {n} explanation"))
        return card

    # ---- actions
    def _picked(self, qid: str, i: int) -> None:
        """Option ``i`` in display order was clicked; the answer is kept as the pack's own position."""
        if self.lab is None:
            return
        self.answers.setdefault(self.lab, {})[qid] = self.order[qid][i]
        self._refresh(self.result.get(self.lab))

    def _refresh(self, res: Optional[Dict[str, Any]]) -> None:
        quiz = self.pack["quiz"]
        mine = self.answers.get(self.lab, {})
        shown = [qid for qid, _ in self.draw.get(self.lab, [])]
        done = bool(shown) and all(qid in mine for qid in shown)
        self.submit_btn.setEnabled(done and res is None)
        self.retry_btn.setVisible(res is not None)
        nxt = self.next_info() if self.next_info else None       # stored pass + policy; never after a failed attempt just marked
        show_next = nxt is not None and (res is None or bool(res["score"]["passed"]))
        self.next_btn.setVisible(show_next)
        if show_next:
            self.next_btn.setText(nxt[1])
        if res is None:
            n_left = sum(1 for qid in shown if qid not in mine)
            self.verdict.setText(f"{n_left} question{'s' if n_left != 1 else ''} still to answer." if n_left else
                                 "All questions answered. Press Submit quiz.")
            return
        s = res["score"]
        head = (f"Score: {s['correct']} of {s['total']} ({s['pct']:.0f} %). "
                + ("Passed." if s["passed"] else f"Not passed yet: you need {quiz['pass_pct']} %."))
        self.verdict.setText(f"{head} {res.get('note', '')}".strip())

    def _submit(self) -> None:
        if self.lab is None or not self.submit_btn.isEnabled():
            return
        shown = self.draw.get(self.lab, [])
        served = [qid for qid, _ in shown]
        mine = {qid: self.answers.get(self.lab, {})[qid] for qid in served}
        verdict = self.on_submit(self.lab, mine, served, {qid: list(o) for qid, o in shown})
        if not verdict:                                          # the window refused: it has said why (see ``say``)
            return
        self.draw[self.lab] = shown                              # the window may have redrawn the page meanwhile
        self.result[self.lab] = verdict
        self._build()

    def _retry(self) -> None:
        if self.lab is None:
            return
        self.answers[self.lab] = {}
        self.result.pop(self.lab, None)
        self.draw[self.lab] = self.on_draw(self.lab)             # the attempt just made is in the record: a new draw
        self._build()

    # ---- for the window and the tests
    def choose(self, qid: str, position: int) -> None:
        """Select one option of one question (what a click does). ``position`` is the pack's own option position, whatever
        order the options are shown in."""
        if self.lab is not None and qid in self.radios and self.result.get(self.lab) is None:
            i = self.order[qid].index(position)
            self.radios[qid][i].setChecked(True)
            self._picked(qid, i)

    def submit(self) -> None:
        self._submit()

    def say(self, text: str) -> None:
        """Show why a Submit did nothing, in the result line (a button that silently does nothing is a bug)."""
        if self.lab is None:
            return
        target = self.verdict if self.submit_btn is not None else getattr(self, "info", None)   # a locked page has no result line
        if target is not None:
            target.setText(f"Not submitted: {text}")

    def retry(self) -> None:
        self._retry()
