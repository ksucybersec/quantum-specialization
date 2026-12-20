"""Course order, the end-of-lab quiz and lab completion. Pure Python, no Qt.

Order is fixed here (not in replaceable lesson packs): Lab 1, then Lab 2, then Lab 3, then Lab 4, then Lab 5. Lab 1 is always open.
A later lab opens when the previous lab has a valid completion award, or when an instructor override is active (it comes
only from records made by an earlier version; no command or window sets it; it opens labs but completes nothing).

Each lab ends with one multiple-choice quiz (theory and simulation questions) carried by its pack. A student may attempt it
as often as they like; every attempt is kept. The score of an attempt is never read from the record: it is recomputed from
the answers the attempt stored and the pack's answer key, so an edited ``passed`` or ``score_pct`` changes nothing. An
attempt passes at ``quiz.pass_pct`` (70 %) or more. A passing attempt earns the lab's award, whose evidence names that
attempt; an award is valid only while that attempt, re-scored against the current pack key, still passes. An award carried
over from record version 2 (``migrated_v2``) was checked under the old rules once, when the record was migrated, and stays
valid. A pack's questions are grouped in slots (one concept of one experiment, 1 to 3 variants); an attempt is served exactly
one variant per slot (``draw_quiz``), so a retry after a fail changes the questions where a slot has a second variant. The
attempt stores which questions it served and the order its options were shown in; only the served list matters for scoring
(an attempt without one, from before slots, is taken to have served the questions it answered). A simulation question's answer is computed at pack build time from a fixed setup on the deterministic engine and
stored in the pack; it never depends on the student's own runs. Runs, notes and the old checkpoints stay in the record
for reference and decide nothing.
"""
from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

COURSE_ORDER = ["lab1", "lab2", "lab3", "lab4", "lab5"]
CURRICULUM_ID = "edu-lab-v1"
Results = Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]
Packs = Dict[str, Dict[str, Any]]


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _opt(v: Any, kind) -> bool:
    return v is None or (isinstance(v, kind) and not isinstance(v, bool)) if kind is not bool else v is None or isinstance(v, bool)


def clean_index(index: Any) -> Dict[str, Any]:
    """A safe view of a progress index: malformed entries (hand edits, damage) are left out and counted, never trusted.

    The stored file is not changed. Returns the same object when it is already a cleaned view."""
    if isinstance(index, dict) and index.get("_clean") is True:
        return index
    src = index if isinstance(index, dict) else {}
    out: Dict[str, Any] = {"_clean": True, "runs": [], "checkpoints": [], "lab_awards": [], "quiz_attempts": [],
                           "dropped": 0, "instructor_override": {"active": False}}
    for r in src.get("runs") if isinstance(src.get("runs"), list) else []:
        ok = (isinstance(r, dict) and isinstance(r.get("run_id"), str) and isinstance(r.get("lab"), str)
              and isinstance(r.get("experiment"), str) and r.get("task") in ("A", "B", None) and _is_int(r.get("n"))
              and _opt(r.get("activity_version"), int) and isinstance(r.get("legacy", False), bool)
              and all(_opt(r.get(k), str) for k in ("prediction", "explanation", "notes", "committed_at", "submitted_at",
                                                     "result_file"))
              and _opt(r.get("params"), dict) and _opt(r.get("seed"), int) and _opt(r.get("inspect"), dict))
        if ok:
            out["runs"].append(r)
        else:
            out["dropped"] += 1
    for c in src.get("checkpoints") if isinstance(src.get("checkpoints"), list) else []:
        ok = (isinstance(c, dict) and isinstance(c.get("lab"), str) and isinstance(c.get("experiment"), str)
              and _is_int(c.get("activity_version")) and isinstance(c.get("runs"), list) and len(c["runs"]) == 2
              and all(isinstance(x, str) for x in c["runs"]) and isinstance(c.get("correct"), bool))
        if ok:
            out["checkpoints"].append(c)
        else:
            out["dropped"] += 1
    for a in src.get("lab_awards") if isinstance(src.get("lab_awards"), list) else []:
        ev = a.get("evidence") if isinstance(a, dict) else None
        ev_ok = ((isinstance(ev, list) and all(isinstance(x, str) for x in ev))
                 or (isinstance(ev, dict) and isinstance(ev.get("kind"), str)))
        if isinstance(a, dict) and isinstance(a.get("lab"), str) and ev_ok:
            out["lab_awards"].append(a)
        else:
            out["dropped"] += 1
    for q in src.get("quiz_attempts") if isinstance(src.get("quiz_attempts"), list) else []:
        ok = (isinstance(q, dict) and isinstance(q.get("lab"), str) and isinstance(q.get("at"), str)
              and isinstance(q.get("answers"), dict)
              and all(isinstance(k, str) and _is_int(v) for k, v in q["answers"].items())
              and ("served" not in q or (isinstance(q["served"], list) and all(isinstance(x, str) for x in q["served"])))
              and ("order" not in q or (isinstance(q["order"], dict) and all(
                  isinstance(k, str) and isinstance(v, list) and all(_is_int(x) for x in v) for k, v in q["order"].items()))))
        if ok:
            out["quiz_attempts"].append(q)
        else:
            out["dropped"] += 1
    ov = src.get("instructor_override")
    if isinstance(ov, dict) and isinstance(ov.get("active", False), bool):
        # normalized copy: only text reaches the window, whatever the file holds
        out["instructor_override"] = {"active": ov.get("active", False) is True,
                                      "reason": ov["reason"][:200] if isinstance(ov.get("reason"), str) else "",
                                      "set_at": ov["set_at"] if isinstance(ov.get("set_at"), str) else ""}
        if any(k in ov and not isinstance(ov[k], str) for k in ("reason", "set_at")):
            out["dropped"] += 1
    elif ov is not None:
        out["dropped"] += 1
    return out


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(float(v)) else None


def previous_lab(lab: str) -> Optional[str]:
    i = COURSE_ORDER.index(lab) if lab in COURSE_ORDER else -1
    return COURSE_ORDER[i - 1] if i > 0 else None


# ---------------------------------------------------------------------------------------------- the quiz
def pass_pct_of(pack: Dict[str, Any]) -> int:
    return int((pack.get("quiz") or {}).get("pass_pct", 70))


def _slot(q: Dict[str, Any]) -> str:
    return q.get("slot") or q["id"]


def quiz_slots(quiz: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """{slot: its variants (questions) in pack order}, slots in order of first appearance."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for q in (quiz or {}).get("questions") or []:
        out.setdefault(_slot(q), []).append(q)
    return out


def _digest(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def option_order(q: Dict[str, Any], student_key: str, lab: str, n: int) -> List[int]:
    """The canonical option positions of ``q`` in the order they are shown for attempt number ``n`` (counting from 0).

    A comparison of two setups (metric_relation) swaps only its two setup options; "About the same" stays last. Every other
    question shuffles fully. The shuffle is seeded from (student, lab, attempt, question), so it is the same every time the
    page is drawn. Answers are always stored and scored in the pack's own positions; this is only a view."""
    pos = list(range(len(q["options"])))
    rng = random.Random(_digest(f"{student_key}|{lab}|{n}|{q['id']}"))
    if (q.get("derive") or {}).get("kind") == "metric_relation":
        head = pos[:2]
        rng.shuffle(head)
        return head + pos[2:]
    rng.shuffle(pos)
    return pos


def _served_of(attempt: Dict[str, Any]) -> List[str]:
    sv = attempt.get("served")
    return list(sv) if isinstance(sv, list) else list((attempt.get("answers") or {}).keys())


def draw_quiz(quiz: Dict[str, Any], student_key: str, past_attempts: List[Dict[str, Any]],
              lab: str = "") -> List[Tuple[str, List[int]]]:
    """The questions the next attempt serves: [(question id, option display order)], one per slot, in slot order.

    ``past_attempts`` are this student's submitted attempts for this lab, oldest first, of any quiz version. In a slot with
    more than one variant the variant served in the most recent attempt is left out, and among the rest the one served least
    often so far is taken; a tie is broken by sha256(student|lab|n|slot), n being the number of past attempts. The draw
    depends only on (student, lab, n, past attempts), so leaving the page and coming back shows the same questions."""
    slots = quiz_slots(quiz)
    qslot = {q["id"]: s for s, vs in slots.items() for q in vs}
    served = [[x for x in _served_of(a) if x in qslot] for a in past_attempts]
    n = len(past_attempts)
    count: Dict[str, int] = {}
    for sv in served:
        for qid in sv:
            count[qid] = count.get(qid, 0) + 1
    last = set(served[-1]) if served else set()
    out: List[Tuple[str, List[int]]] = []
    for slot, vs in slots.items():
        cand = vs
        if len(vs) > 1:
            cand = [q for q in vs if q["id"] not in last] or vs
            low = min(count.get(q["id"], 0) for q in cand)
            cand = [q for q in cand if count.get(q["id"], 0) == low]
        pick = cand[_digest(f"{student_key}|{lab}|{n}|{slot}") % len(cand)] if len(cand) > 1 else cand[0]
        out.append((pick["id"], option_order(pick, student_key, lab, n)))
    return out


def lab_attempts(index: Dict[str, Any], lab: str) -> List[Dict[str, Any]]:
    """This lab's stored quiz attempts, oldest first (as the record keeps them)."""
    return [a for a in clean_index(index).get("quiz_attempts", []) if a.get("lab") == lab]


def score_attempt(pack: Dict[str, Any], answers: Any, served: Any = None) -> Dict[str, Any]:
    """Score ``answers`` ({question id: chosen option position, in the pack's own positions}) against the pack's answer key.

    ``served`` lists the question ids the attempt was shown; None means the ids in ``answers`` (an attempt from before
    slots). The attempt is valid only when ``served`` holds exactly one existing question of every slot of this pack and
    ``answers`` has exactly those keys; any other shape returns ``valid`` False and is never counted or passed.
    Returns {valid, correct, total, pct, passed, wrong}: ``total`` is the number of slots and ``wrong`` lists the served
    ids answered wrongly. The pass test is done in whole numbers (7 of 10 is exactly 70 %), never with a rounded percentage."""
    quiz = pack.get("quiz") or {}
    slots = quiz_slots(quiz)
    by_id = {q["id"]: q for vs in slots.values() for q in vs}
    qslot = {q["id"]: s for s, vs in slots.items() for q in vs}
    answers = answers if isinstance(answers, dict) else {}
    if served is None:
        served = list(answers)
    total = len(slots)
    shaped = (isinstance(served, list) and all(isinstance(x, str) and x in by_id for x in served)
              and sorted(qslot[x] for x in served) == sorted(slots) and set(answers) == set(served))
    if not shaped:
        return {"valid": False, "correct": 0, "total": total, "pct": 0.0, "passed": False, "wrong": []}
    wrong = [x for x in served if not (_is_int(answers.get(x)) and answers[x] == by_id[x]["answer"])]
    correct = total - len(wrong)
    pct = 100.0 * correct / total if total else 0.0
    passed = bool(total) and correct * 100 >= pass_pct_of(pack) * total
    return {"valid": True, "correct": correct, "total": total, "pct": pct, "passed": passed, "wrong": wrong}


def attempt_score(pack: Dict[str, Any], attempt: Dict[str, Any]) -> Dict[str, Any]:
    """``score_attempt`` for one stored attempt (re-scored from its answers and served list, never from its stored score)."""
    return score_attempt(pack, attempt.get("answers"), attempt.get("served"))


def quiz_status(pack: Optional[Dict[str, Any]], index: Dict[str, Any]) -> Dict[str, Any]:
    """{attempts, best_pct, passed, pass_at}: every valid attempt of this lab re-scored from its stored answers."""
    index = clean_index(index)
    out: Dict[str, Any] = {"attempts": 0, "best_pct": None, "passed": False, "pass_at": None}
    if not pack or not pack.get("quiz"):
        return out
    for at in index.get("quiz_attempts", []):
        if at.get("lab") != pack.get("lab") or at.get("current") is False:
            continue                                     # another lab, or from before a reset (kept in the record only)
        sc = attempt_score(pack, at)
        if not sc["valid"]:
            continue                                     # a forged or damaged shape is not an attempt
        out["attempts"] += 1
        if out["best_pct"] is None or sc["pct"] > out["best_pct"]:
            out["best_pct"] = sc["pct"]
        if sc["passed"] and out["pass_at"] is None:
            out["passed"], out["pass_at"] = True, at["at"]
    return out


def award_valid(award: Dict[str, Any], index: Dict[str, Any], packs: Packs) -> Tuple[bool, str]:
    index = clean_index(index)
    ev = award.get("evidence")
    if isinstance(ev, dict) and ev.get("kind") == "migrated_v2":
        return True, "ok"                                # checked under the old rules once, when the record was migrated
    if not (isinstance(ev, dict) and ev.get("kind") == "quiz" and isinstance(ev.get("attempt_at"), str)):
        return False, "it does not name a passing quiz attempt"
    pack = packs.get(award.get("lab"))
    if not pack or not pack.get("quiz"):
        return False, "this lab has no quiz to check it against"
    for at in index.get("quiz_attempts", []):
        if at.get("lab") == award.get("lab") and at["at"] == ev["attempt_at"] and attempt_score(pack, at)["passed"]:
            return True, "ok"
    return False, "its quiz attempt is missing from this record or no longer passes"


def has_valid_award(lab: str, index: Dict[str, Any], packs: Packs) -> bool:
    index = clean_index(index)
    return any(a.get("lab") == lab and award_valid(a, index, packs)[0] for a in index.get("lab_awards", []))


def invalid_awards(index: Dict[str, Any], packs: Packs) -> List[Tuple[str, str]]:
    index = clean_index(index)
    out = []
    for a in index.get("lab_awards", []):
        ok, why = award_valid(a, index, packs)
        if not ok:
            out.append((str(a.get("lab")), why))
    return out


def is_unlocked(lab: str, index: Dict[str, Any], packs: Packs) -> bool:
    index = clean_index(index)
    if lab not in COURSE_ORDER:
        return False
    if lab == COURSE_ORDER[0] or (index.get("instructor_override") or {}).get("active"):
        return True
    return has_valid_award(previous_lab(lab), index, packs)


def _award_valid_v2(award: Dict[str, Any], index: Dict[str, Any], results: Optional[Results] = None) -> Tuple[bool, str]:
    """The record-version-2 rule for an award (guided tasks A and B plus a correct checkpoint per experiment). Kept only
    so the migration to version 3 can tell which old awards were valid; nothing else calls it."""
    index = clean_index(index)
    lab = award.get("lab")
    ev = award.get("evidence")
    if not isinstance(ev, list) or not ev or len(ev) % 2:
        return False, "it lists no evidence runs"
    runs = {r.get("run_id"): r for r in index.get("runs", [])}
    cps = index.get("checkpoints", [])
    for i in range(0, len(ev), 2):
        a, b = runs.get(ev[i]), runs.get(ev[i + 1])
        if (not a or not b or a.get("legacy") or b.get("legacy") or a.get("lab") != lab or b.get("lab") != lab
                or a.get("task") != "A" or b.get("task") != "B" or a.get("experiment") != b.get("experiment")):
            return False, "its evidence runs are missing from this record"
        if not any(c.get("correct") is True and c.get("lab") == lab and c.get("runs") == [ev[i], ev[i + 1]] for c in cps):
            return False, "its checkpoint answers are missing from this record"
        if results is not None:
            for r in (a, b):
                res = results(r)
                if not res or (res.get("identity") or {}).get("job_id") != r.get("run_id"):
                    return False, "a saved result it relies on is missing or damaged"
    return True, "ok"


# ---------------------------------------------------------------------------------------------- simulation answers
def field_span(result: Dict[str, Any], want: Dict[str, Any], frame: Any = None,
               byte_id: Any = None) -> Optional[bytes]:
    """The stored bytes of field (layer, field) in a frame of the result with the wanted protocol and role.

    With ``frame``/``byte_id`` given, that exact frame must be such a frame and point at those bytes. Returns None when the
    frame, its bytes or the field are missing or inconsistent (no answer)."""
    net = result.get("network") or {}
    frames, store = net.get("frames") or [], net.get("byte_store") or []
    cands = [f for f in frames if isinstance(f, dict) and f.get("role") == want["role"] and f.get("protocol") == want["protocol"]]
    if frame is not None:
        cands = [f for f in cands if f.get("id") == frame and f.get("byte_id") == byte_id]
    for fr in cands:
        b = fr.get("byte_id")
        if not (isinstance(b, int) and not isinstance(b, bool) and 0 <= b < len(store)):
            continue
        entry = store[b]
        try:
            data = bytes.fromhex(entry.get("hex", ""))
        except (TypeError, ValueError):
            continue
        for f in entry.get("fields", []):
            if (isinstance(f, list) and len(f) == 5 and f[0] == want["layer"] and f[1] == want["field"]
                    and isinstance(f[3], int) and isinstance(f[4], int) and f[4] > 0 and f[3] + f[4] <= len(data)):
                return data[f[3]:f[3] + f[4]]
    return None


def show_number(v: float, unit: Optional[str]) -> str:
    """A number as the quiz explanation shows it: kWh to 1 decimal (2 below 10), Hz to 2, % to 1, key bits per sifted bit
    to 3, frames whole. The comparison itself always uses the raw values."""
    unit = unit or ""
    if unit == "kWh":
        return f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"
    if unit == "Hz":
        return f"{v:.2f}"
    if unit == "%":
        return f"{v:.1f}"
    if unit.startswith("key bits"):
        return f"{v:.3f}"
    if unit == "frames":
        return f"{int(round(v))}"
    return f"{v:.6g}"


def derive_answer(question: Dict[str, Any], results: List[Dict[str, Any]]) -> Tuple[Optional[int], str]:
    """(correct option position, evidence text) for a simulation question, from the engine results of the setups it names
    (in the order of ``setups``). Used when the pack is built and by the self-test; the window never needs it. None when
    it cannot be computed (a content error)."""
    dv = question["derive"]
    opts = question["options"]
    if dv["kind"] == "metric_relation":
        a = _num((results[0].get("metrics") or {}).get(dv["metric"]))
        b = _num((results[1].get("metrics") or {}).get(dv["metric"]))
        if a is None or b is None:
            return None, f"the metric {dv['metric']} is missing from a result"
        tol = max(dv.get("abs_tol", 0.0), dv.get("rel_tol", 0.0) * max(abs(a), abs(b), 1.0))
        unit = f" {dv['unit']}" if dv.get("unit") else ""
        evidence = f"Setup A: {show_number(a, dv.get('unit'))}{unit}; setup B: {show_number(b, dv.get('unit'))}{unit}."
        if abs(a - b) <= tol:
            return 2, evidence
        bigger = 0 if a > b else 1
        if dv.get("direction", "higher") == "lower":
            bigger = 1 - bigger
        return bigger, evidence
    if dv["kind"] == "frame_fact":
        span = field_span(results[0], dv)                # read from the stored bytes, never from a caption
        if span is None:
            return None, f"no {dv['role']} frame with a {dv['field']} field in the stored bytes"
        value = "0x" + span.hex()
        if value in opts:
            return opts.index(value), f"The {dv['role']} frame's {dv['field']} byte is {value}."
        return None, f"the byte value {value} matches no option"
    if dv["kind"] == "argmin_metric":
        vals = [_num((results[0].get("metrics") or {}).get(m)) for m in dv["metrics"]]
        if len(vals) != len(opts) or any(v is None for v in vals):
            return None, "a metric is missing from the result or the options do not match the metrics"
        low = min(vals)
        if vals.count(low) > 1:
            return None, "two options tie for the lowest value"
        unit = f" {dv['unit']}" if dv.get("unit") else ""
        evidence = "; ".join(f"{m.split('_')[0]} {show_number(v, dv.get('unit'))}{unit}" for m, v in zip(dv["metrics"], vals))
        return vals.index(low), f"Setup {question.get('setup_ref', {}).get('setup', 'B')}: {evidence}."
    return None, "unknown derive kind"


# ---------------------------------------------------------------------------------------------- status and text
def setup_by_id(ex: Dict[str, Any], sid: str) -> Optional[Dict[str, Any]]:
    for t in (ex.get("activity") or {}).get("setups", []):
        if t.get("id") == sid:
            return t
    return None


def experiment_status(ex: Dict[str, Any], index: Dict[str, Any]) -> Dict[str, Any]:
    """{runs: n}: how many runs of this experiment the student has submitted to their record."""
    index = clean_index(index)
    n = sum(1 for r in index.get("runs", []) if r.get("experiment") == ex["id"] and r.get("lab") == ex.get("_lab"))
    return {"runs": n}


def lab_status(pack: Dict[str, Any], index: Dict[str, Any], packs: Optional[Packs] = None) -> Dict[str, Any]:
    """{ready, experiments: {id: {runs}}, quiz: {attempts, best_pct, passed, pass_at}, awarded}."""
    index = clean_index(index)
    ready = [e for e in pack["experiments"] if e.get("status") == "ready"]
    return {"ready": len(ready), "experiments": {e["id"]: experiment_status(e, index) for e in ready},
            "quiz": quiz_status(pack, index),
            "awarded": has_valid_award(pack["lab"], index, packs if packs is not None else {pack["lab"]: pack})}


def lock_text(lab: str, packs: Packs) -> str:
    prev = previous_lab(lab)
    if prev is None or prev not in packs:
        return "This lab is locked."
    return f"Pass the Lab {COURSE_ORDER.index(prev) + 1} quiz ({pass_pct_of(packs[prev])} %) to open this lab."


__all__ = ["COURSE_ORDER", "CURRICULUM_ID", "clean_index", "is_unlocked", "award_valid", "has_valid_award", "invalid_awards",
           "previous_lab", "pass_pct_of", "quiz_slots", "option_order", "draw_quiz", "lab_attempts", "score_attempt", "attempt_score",
           "quiz_status", "field_span", "derive_answer", "show_number", "setup_by_id",
           "experiment_status", "lab_status", "lock_text"]
