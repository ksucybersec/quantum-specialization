"""Lab 4.7 blind metadata capture, data side (no Qt). The engine's ``investigation_v1`` block has a ``public`` part (the
captured rows) and a ``reveal`` part (the true sender and the automated observer's outcome for every event). This module
is the only place that ever holds both:

* ``project`` validates the block and BUILDS a ``PublicCapture`` field by field from an allowlist. The reveal part is
  never copied into it, so nothing the UI, a table, a history path or a console line is given can contain it.
* ``CaptureSession`` keeps the private part in memory only, per run, until that run's answers are submitted. Submitting
  first writes the now-revealable result through the caller's recorder; if that fails the answers stay unfrozen and
  hidden. After the freeze the reveal can be read, never before.

Nothing is stored on disk by this module, so a half-finished A/B pair does not survive a restart. Every capture is
modeled metadata (no packet bytes); the label below is shown wherever rows are.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import secrets
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

FEATURE = "qan_capture_v1"
EXPERIMENT = "lab.sec.anonymity"
SCHEMA_KEY = "investigation_v1"
LABEL = "MODELED METADATA, not PCAP"
ABSTAIN = "insufficient evidence"
CANDIDATES = ("mg1", "mg2", "mg3", "mg4")
RECEIVER = "mg0"
SCOPES = ("global", "node_tap", "edge_tap")
EVENT_COUNTS = (4, 8, 12, 16)
RATE_A = 0.0
RATE_B_DEFAULT = 8.0
CONFIDENCES = ("low", "medium", "high")
MAX_ROWS = 20000
# The engine's public rows contract (qan_ops.run_investigation): event i is at FIRST + STEP * i seconds, scored over
# +/- WINDOW seconds; each interval holds, per observable sender, one real-or-cover row plus the true sender's extra row.
EVENT_FIRST_S = 20
EVENT_STEP_S = 20
WINDOW_S = 5
MAX_REASON = 160
MIN_REFLECTION, MAX_REFLECTION = 20, 1500
CHANCE_PCT = 25.0
LABELS = ("A", "B")
LIMITS = (
    "Each row is a modeled emitted message on a logical sender-to-receiver link. There are no packet bytes, and this is not a PCAP.",
    "Source means the emitter, which is not necessarily the real notifier. Observed size is the analyzer's normalized "
    "value, not a wire length.",
    "Each candidate sends one synchronization cover per event even when the background cover rate is zero.",
    "The model has no routed delivery, loss, congestion, physical tap or quantum hardware. The automated observer is one "
    "heuristic, not an anonymity proof, and one short A/B pair has sampling noise.",
)
_ID = re.compile(r"^c\d{5,}$")
_EV = re.compile(r"^ev\d{1,3}$")
_CITE = re.compile(r"\bc\d{5,}\b")


class CaptureError(ValueError):
    pass


def _int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


@dataclass(frozen=True)
class PublicCapture:
    """What the student may see before submitting. Built from an allowlist; it has no seed and no reveal field."""
    run_id: str
    scope: str
    tap_candidate: str
    cover_rate_per_s: float
    n_events: int
    receiver: str
    candidates: Tuple[str, ...]
    events: Tuple[Tuple[str, float, int, int], ...]          # (event_id, time_s, scoring_start_ms, scoring_end_ms)
    rows: Tuple[Tuple[str, int, str, str, int, Optional[str]], ...]   # capture_id, time_ms, source, target, size, scoring_event
    size_note: str
    label: str = LABEL

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def interval_counts(self) -> Dict[str, int]:
        out = {e[0]: 0 for e in self.events}
        for r in self.rows:
            if r[5] in out:
                out[r[5]] += 1
        return out

    def as_dict(self) -> Dict[str, Any]:
        """Plain-data form of the public projection (used by the self-test leak walk and by renderers)."""
        return {"run_id": self.run_id, "scope": self.scope, "tap_candidate": self.tap_candidate,
                "cover_rate_per_s": self.cover_rate_per_s, "n_events": self.n_events, "receiver": self.receiver,
                "candidates": list(self.candidates), "label": self.label, "size_note": self.size_note,
                "events": [{"event_id": e[0], "time_s": e[1], "scoring_start_ms": e[2], "scoring_end_ms": e[3]}
                           for e in self.events],
                "rows": [{"capture_id": r[0], "time_ms": r[1], "source": r[2], "target": r[3],
                          "observed_size": r[4], "scoring_event": r[5]} for r in self.rows]}


class RecordUncertain(Exception):
    """Raised by a recorder when saving failed AND the saved answer key could not be proven removed. The session then
    freezes the worksheet and reveals (the key may be on disk), and tells the student so."""


def has_investigation(result: Any) -> bool:
    data = result.get("data") if isinstance(result, dict) else None
    return isinstance(data, dict) and SCHEMA_KEY in data


def project(result: Dict[str, Any]) -> Tuple[PublicCapture, Dict[str, Any]]:
    """Validate an engine result and split it. Returns (public projection, private bundle). Raises CaptureError on
    anything incomplete or inconsistent; the caller then keeps nothing."""
    try:
        return _project(result)
    except CaptureError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise CaptureError(f"the capture is malformed ({type(exc).__name__})") from None


def _project(result: Dict[str, Any]) -> Tuple[PublicCapture, Dict[str, Any]]:
    block = result["data"][SCHEMA_KEY]
    if not isinstance(block, dict) or block.get("schema_version") != 1:
        raise CaptureError("unsupported capture version")
    pub, rev = block["public"], block["reveal"]
    if pub.get("complete") is not True:
        raise CaptureError("the capture is not complete")
    scope, tap, rate, n_events = pub["scope"], pub["tap_candidate"], pub["cover_rate_per_s"], pub["n_events"]
    if scope not in SCOPES or tap not in CANDIDATES or not _num(rate) or not 0 <= rate <= 12:
        raise CaptureError("the capture settings are not valid")
    if not _int(n_events) or n_events not in EVENT_COUNTS:
        raise CaptureError("the event count is not valid")
    if tuple(pub["candidates"]) != CANDIDATES or pub["receiver"] != RECEIVER:
        raise CaptureError("unexpected candidates or receiver")
    events_in, rows_in = pub["events"], pub["rows"]
    if not isinstance(events_in, list) or len(events_in) != n_events:
        raise CaptureError("the event list does not match the event count")
    if not isinstance(rows_in, list) or len(rows_in) > MAX_ROWS or pub.get("row_count") != len(rows_in):
        raise CaptureError("the row count is not valid")
    events: List[Tuple[str, float, int, int]] = []
    for i, e in enumerate(events_in):
        eid = e["event_id"]
        if eid != f"ev{i}" or not _EV.match(eid) or not _num(e["time_s"]) or not _int(e["scoring_start_ms"]) \
                or not _int(e["scoring_end_ms"]) or e["scoring_start_ms"] >= e["scoring_end_ms"]:
            raise CaptureError("an event is not valid")
        t_ev = EVENT_FIRST_S + EVENT_STEP_S * i
        if e["time_s"] != t_ev or e["scoring_start_ms"] != (t_ev - WINDOW_S) * 1000 \
                or e["scoring_end_ms"] != (t_ev + WINDOW_S) * 1000:
            raise CaptureError("an event time or scoring interval is outside the capture schedule")
        events.append((eid, e["time_s"], e["scoring_start_ms"], e["scoring_end_ms"]))
    bounds = {e[0]: (e[2], e[3]) for e in events}
    rows: List[Tuple[str, int, str, str, int, Optional[str]]] = []
    seen = set()
    last_t = -1
    counted = {e[0]: 0 for e in events}
    per_src: Dict[str, Dict[str, int]] = {e[0]: {} for e in events}
    outside = 0
    for r in rows_in:
        cid, t, src, dst, size, owner = (r["capture_id"], r["time_ms"], r["source"], r["target"],
                                         r["observed_size"], r["scoring_event"])
        if not isinstance(cid, str) or not _ID.match(cid) or cid in seen:
            raise CaptureError("capture ids are not unique")
        seen.add(cid)
        if not _int(t) or t < 0 or t < last_t or src not in CANDIDATES or dst != RECEIVER or not _int(size) or size <= 0:
            raise CaptureError("a row is not plausible")
        last_t = t
        want = next((eid for eid, (lo, hi) in bounds.items() if lo <= t <= hi), None)
        if owner != want:
            raise CaptureError("a row's scoring interval is inconsistent")
        if scope != "global" and src != tap:
            raise CaptureError("a row is not from a node this tap can observe")
        if owner is not None:
            counted[owner] += 1
            per_src[owner][src] = per_src[owner].get(src, 0) + 1
        else:
            outside += 1
        rows.append((cid, t, src, dst, size, owner))
    seed = result["identity"]["seed"]
    if not _int(seed) or seed < 0:
        raise CaptureError("the seed is not valid")
    if not rows:
        raise CaptureError("the capture has no rows")
    if any(c < 1 for c in counted.values()):
        raise CaptureError("an event has no rows in its scoring interval")
    if rate == 0 and outside:
        raise CaptureError("a no-cover capture has rows outside the scoring intervals")
    run_id = str(result["identity"]["job_id"])
    public = PublicCapture(run_id=run_id, scope=scope, tap_candidate=tap, cover_rate_per_s=float(rate),
                           n_events=n_events, receiver=RECEIVER, candidates=CANDIDATES, events=tuple(events),
                           rows=tuple(rows), size_note=str(pub.get("size_note", ""))[:200])
    rev_events = rev["events"]
    if not isinstance(rev_events, list) or [x["event_id"] for x in rev_events] != [e[0] for e in events]:
        raise CaptureError("the reveal does not match the events")
    for x in rev_events:
        if x["true_sender"] not in CANDIDATES or (x["guess"] is not None and x["guess"] not in CANDIDATES) \
                or not isinstance(x["abstained"], bool) or x["n_obs_window"] != counted[x["event_id"]]:
            raise CaptureError("the reveal does not match the capture")
        _check_coverage(scope, tap, rate, x["true_sender"], per_src[x["event_id"]])
        if not isinstance(x["correct"], bool) or x["abstained"] != (x["guess"] is None) \
                or x["correct"] != (x["guess"] is not None and x["guess"] == x["true_sender"]):
            raise CaptureError("the observer's outcome is inconsistent")
        post, ent = x["posterior"], x["entropy_bits"]
        if not isinstance(post, dict) or set(post) != set(CANDIDATES) or not all(_num(v) and 0 <= v <= 1 for v in post.values()) \
                or abs(sum(post.values()) - 1.0) > 1e-3 or not _num(ent) or not 0 <= ent <= 2.0001 \
                or abs(ent + sum(v * math.log2(v) for v in post.values() if v > 0)) > 0.01:
            raise CaptureError("the observer's probabilities are not valid")
    private = {"result": result, "reveal_events": copy.deepcopy(rev_events),
               "seed": seed, "run_id": run_id}
    return public, private


def _check_coverage(scope: str, tap: str, rate: float, true_sender: str, got: Dict[str, int]) -> None:
    """Complete coverage of one scoring interval, as the engine emits it: every observable node is present (the whole
    network: all four candidates; a tap: only the tapped node) and the true sender holds its extra row. With no cover
    traffic the count is exact."""
    nodes = CANDIDATES if scope == "global" else (tap,)
    if set(got) != set(nodes):
        raise CaptureError("an interval is missing a node's rows or holds a node this scope cannot observe")
    for n in nodes:
        need = 2 if n == true_sender else 1
        if got[n] < need or (rate == 0 and got[n] != need):
            raise CaptureError("an interval's row count does not match the capture")


@dataclass
class _Slot:
    label: str
    params: Dict[str, Any]
    seed: int
    public: Optional[PublicCapture] = None
    private: Optional[Dict[str, Any]] = None
    student: str = ""                       # the signed-in student who started this run
    frozen: Optional[str] = None            # canonical JSON of the frozen worksheet
    digest: Optional[str] = None


class CaptureSession:
    """One student's A/B pair, in memory only. ``recorder(label, private_result, params, seed, worksheet_json)`` is called
    before a submission is accepted; if it raises, the submission fails and the answers stay hidden."""

    def __init__(self, recorder: Optional[Callable[..., None]] = None, seed_fn: Optional[Callable[[], int]] = None):
        self.recorder = recorder
        self.after_freeze: Optional[Callable[[], None]] = None   # guarded, runs once the run is frozen
        self.student_fn: Callable[[], str] = lambda: ""      # the window sets this; the student is bound into each frozen worksheet
        self.seed_fn = seed_fn or (lambda: secrets.randbelow(2 ** 31 - 1) + 1)
        self.reset()

    # ---- state
    def reset(self) -> None:
        self.settings = {"scope": "global", "tap_candidate": "mg1", "n_events": 8, "cover_rate_b": RATE_B_DEFAULT}
        self.slots: Dict[str, _Slot] = {}
        self.reflection: Optional[str] = None
        self._used_seeds: set = set()

    def configure(self, *, scope: str, tap_candidate: str, n_events: int, cover_rate_b: float) -> None:
        if self.slots:
            raise CaptureError("the setup is fixed once run A has started; start a new pair to change it")
        if scope not in SCOPES or tap_candidate not in CANDIDATES or not _int(n_events) or n_events not in EVENT_COUNTS \
                or not _num(cover_rate_b) or not 1 <= cover_rate_b <= 12:
            raise CaptureError("these setup values are not allowed")
        self.settings = {"scope": scope, "tap_candidate": tap_candidate, "n_events": n_events,
                         "cover_rate_b": float(cover_rate_b)}

    def phase(self) -> str:
        a, b = self.slots.get("A"), self.slots.get("B")
        if self.reflection is not None:
            return "done"
        if b is not None:
            return "b_revealed" if b.frozen else ("b_capture" if b.public else "b_running")
        if a is not None:
            return "a_revealed" if a.frozen else ("a_capture" if a.public else "a_running")
        return "setup"

    def params_for(self, label: str) -> Dict[str, Any]:
        s = self.settings
        return {"mode": "investigation", "cover_rate_per_s": RATE_A if label == "A" else s["cover_rate_b"],
                "n_events": s["n_events"], "scope": s["scope"], "tap_candidate": s["tap_candidate"]}

    # ---- runs
    def begin_run(self, label: str) -> Tuple[Dict[str, Any], int]:
        """Reserve a run and return (engine parameters, fresh seed). The seed is not shown anywhere."""
        if label not in LABELS:
            raise CaptureError("unknown run")
        if label == "B":
            a = self.slots.get("A")
            if a is None or not a.frozen:
                raise CaptureError("submit run A first")
        old = self.slots.get(label)
        if old is not None and old.frozen:
            raise CaptureError("this run is already submitted; start a new pair to run it again")
        if label == "A" and "B" in self.slots:
            raise CaptureError("start a new pair to rerun A")
        self.slots.pop(label, None)                           # an unsubmitted capture is dropped, private part and all
        seed = self.seed_fn()
        while seed in self._used_seeds:
            seed = self.seed_fn()
        self._used_seeds.add(seed)
        self.slots[label] = _Slot(label, self.params_for(label), seed, student=str(self.student_fn() or ""))
        return dict(self.slots[label].params), seed

    def abandon(self, label: str) -> None:
        """A run that failed, was cancelled or failed binding leaves nothing behind."""
        s = self.slots.get(label)
        if s is not None and not s.frozen:
            self.slots.pop(label, None)

    def ingest(self, label: str, result: Dict[str, Any]) -> PublicCapture:
        slot = self.slots.get(label)
        if slot is None or slot.frozen or slot.public is not None:
            raise CaptureError("no run of this kind is waiting for a result")
        try:
            ident = result["identity"]
            if ident["seed"] != slot.seed or ident["experiment_id"] != EXPERIMENT:
                raise CaptureError("the result is not the run that was started")
            public, private = project(result)
            want = slot.params
            for key in ("params", "requested_params"):
                got = ident.get(key)
                if not (isinstance(got, dict) and got.get("mode") == "investigation"
                        and all(got.get(k) == want[k] for k in ("scope", "tap_candidate", "n_events"))
                        and _num(got.get("cover_rate_per_s")) and float(got["cover_rate_per_s"]) == float(want["cover_rate_per_s"])):
                    raise CaptureError("the result does not match the setup")
            if (public.scope, public.tap_candidate, public.n_events, public.cover_rate_per_s) != (
                    want["scope"], want["tap_candidate"], want["n_events"], float(want["cover_rate_per_s"])):
                raise CaptureError("the result does not match the setup")
        except CaptureError:
            self.abandon(label)
            raise
        except (KeyError, TypeError):
            self.abandon(label)
            raise CaptureError("the result does not carry the capture") from None
        slot.public, slot.private = public, private
        return public

    def public(self, label: str) -> Optional[PublicCapture]:
        s = self.slots.get(label)
        return s.public if s else None

    # ---- answers
    def check_answers(self, label: str, answers: Any) -> List[str]:
        s = self.slots.get(label)
        if s is None or s.public is None:
            return ["There is no capture to answer."]
        if s.frozen:
            return ["These answers are already submitted."]
        if not isinstance(answers, dict):
            return ["Answers are missing."]
        ids = {r[0] for r in s.public.rows}
        problems: List[str] = []
        want = [e[0] for e in s.public.events]
        if sorted(answers) != sorted(want):
            problems.append("Every event needs an answer.")
        for eid in want:
            a = answers.get(eid)
            if not isinstance(a, dict) or set(a) != {"sender", "confidence", "reason"}:
                problems.append(f"{eid}: answer is incomplete.")
                continue
            if a["sender"] not in CANDIDATES + (ABSTAIN,):
                problems.append(f"{eid}: choose a sender or {ABSTAIN}.")
            if a["confidence"] not in CONFIDENCES:
                problems.append(f"{eid}: choose a confidence.")
            reason = a["reason"].strip() if isinstance(a["reason"], str) else ""
            if not reason:
                problems.append(f"{eid}: write a short reason that cites capture ids or a time range.")
            elif len(reason) > MAX_REASON:
                problems.append(f"{eid}: keep the reason under {MAX_REASON} characters.")
            else:
                for cid in _CITE.findall(reason):
                    if cid not in ids:
                        problems.append(f"{eid}: {cid} is not a row of this capture.")
        return problems

    def submit(self, label: str, answers: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
        """Freeze this run's worksheet, record it, then reveal. Returns the reveal summary."""
        problems = self.check_answers(label, answers)
        if problems:
            raise CaptureError(problems[0])
        s = self.slots[label]
        clean = {eid: {"sender": answers[eid]["sender"], "confidence": answers[eid]["confidence"],
                       "reason": answers[eid]["reason"].strip()} for eid in sorted(answers, key=lambda x: int(x[2:]))}
        frozen = json.dumps({"label": label, "run_id": s.public.run_id, "student": s.student, "answers": clean},
                            sort_keys=True, separators=(",", ":"))
        notice = ""
        if self.recorder is not None:
            try:
                self.recorder(label, s.private["result"], dict(s.params), s.seed, frozen)
            except RecordUncertain as exc:                       # saved answers may remain: freeze, never leave them editable
                notice = ("The answers may have been saved, but the saved copy could not be confirmed removed, so they are "
                          f"frozen and the reveal is shown ({exc}). Your credit may need a retry.")
            except Exception as exc:                              # noqa: BLE001  the answer stays hidden and unfrozen
                raise CaptureError(f"could not record the answers ({exc}); nothing was revealed") from None
        s.frozen = frozen
        s.digest = hashlib.sha256(frozen.encode()).hexdigest()
        if self.after_freeze is not None:
            try:
                self.after_freeze()
            except Exception:                                    # noqa: BLE001  a refresh problem never unfreezes a saved run
                notice = notice or "The answers are saved and frozen; the progress view could not be refreshed."
        out = self.reveal(label)
        if notice:
            out["notice"] = notice
        return out

    def reveal(self, label: str) -> Dict[str, Any]:
        s = self.slots.get(label)
        if s is None or not s.frozen:
            raise CaptureError("answers must be submitted before the reveal")
        mine = json.loads(s.frozen)["answers"]
        counts = s.public.interval_counts()
        rows, st_ok, auto_ok, st_abs, auto_abs = [], 0, 0, 0, 0
        for x in s.private["reveal_events"]:
            eid = x["event_id"]
            ans = mine[eid]["sender"]
            st_correct = ans == x["true_sender"]
            st_ok += st_correct
            st_abs += ans == ABSTAIN
            auto_ok += bool(x["correct"])
            auto_abs += bool(x["abstained"])
            rows.append({"event_id": eid, "your_answer": ans, "confidence": mine[eid]["confidence"],
                         "true_sender": x["true_sender"], "your_correct": st_correct,
                         "automated_guess": x["guess"] or ABSTAIN, "automated_correct": bool(x["correct"]),
                         "rows_in_interval": counts[eid]})
        n = len(rows)
        return {"label": s.label, "n_events": n, "your_correct": st_ok, "automated_correct": auto_ok,
                "your_abstentions": st_abs, "automated_abstentions": auto_abs,
                "your_pct": 100.0 * st_ok / n, "automated_pct": 100.0 * auto_ok / n, "chance_pct": CHANCE_PCT,
                "scope": s.public.scope, "tap_candidate": s.public.tap_candidate,
                "cover_rate_per_s": s.public.cover_rate_per_s, "events": rows}

    # ---- reflection and evidence
    def finish(self, text: str) -> None:
        if not all(self.slots.get(k) is not None and self.slots[k].frozen for k in LABELS):
            raise CaptureError("submit both runs first")
        if self.slots["A"].student != self.slots["B"].student:
            raise CaptureError("both runs must be made by the same student")
        t = text.strip() if isinstance(text, str) else ""
        if len(t) < MIN_REFLECTION or len(t) > MAX_REFLECTION:
            raise CaptureError(f"write a reflection of {MIN_REFLECTION} to {MAX_REFLECTION} characters")
        self.reflection = t

    def evidence(self) -> Dict[str, Any]:
        """The completed pair, for the credit step (``gated.submit_capture_pair``). Only exists after both submissions and
        the reflection. Each run carries its engine result, which is revealable only because its answers are frozen."""
        if self.reflection is None:
            raise CaptureError("the pair is not complete")
        return {"reflection": self.reflection, "student": self.slots["A"].student,
                "runs": {k: {"run_id": s.public.run_id, "seed": s.seed, "params": dict(s.params),
                             "worksheet": s.frozen, "worksheet_sha256": s.digest,
                             "result": s.private["result"]} for k, s in self.slots.items()}}
