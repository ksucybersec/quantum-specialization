"""The course policy: which labs, stages and quizzes a student may use. Pure functions, no Qt, no files.

One evaluator serves the window, the command line and the self-tests. Its inputs are the selected lab, the verified
``gated.GatedState`` of the active student (None when the record cannot be verified), the approved packs
(``assessment.approved_packs``) and, for an instructor's preview, ``preview=True``. Every function returns a ``Decision``
with a reason and an access basis: ``normal``, ``student_override`` or ``instructor_preview``. Anything unknown, missing or
malformed is refused (fail closed). Lab 1 has no course prerequisite, so entering it never depends on the record; saving
credit still does.

The sequence of stages is the ready experiments of a pack in pack order (Lab 3 leaves out the planned 3.5; Lab 4 runs
4.1, 4.2, 4.3, 4.6, 4.7). A stage opens when every earlier ready stage has a valid explicit submission; the quiz opens
when every ready stage has one; Lab N opens when Lab N-1 has a valid quiz completion.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Tuple

from cps_window import assessment, course

BASIS_NORMAL, BASIS_OVERRIDE, BASIS_PREVIEW = "normal", "student_override", "instructor_preview"


@dataclasses.dataclass(frozen=True)
class LabSpec:
    lab: str                          # the pack id and the selector
    name: str
    prereqs: Tuple[str, ...]          # labs whose valid quiz completion is needed to enter


# Labs 1 to 5: each opens when the one before it has a valid quiz completion. The Capstone opens when Labs 1, 2, 3 and 4
# all have one; Lab 5 is not a prerequisite of it, and the Capstone never creates Lab 5 credit.
LABS: Dict[str, LabSpec] = {
    "lab1": LabSpec("lab1", "Lab 1", ()),
    "lab2": LabSpec("lab2", "Lab 2", ("lab1",)),
    "lab3": LabSpec("lab3", "Lab 3", ("lab2",)),
    "lab4": LabSpec("lab4", "Lab 4", ("lab3",)),
    "lab5": LabSpec("lab5", "Lab 5", ("lab4",)),
    "capstone": LabSpec("capstone", "Capstone", ("lab1", "lab2", "lab3", "lab4")),
}
STUDENT_LABS = tuple(LABS)


def downstream(lab: str) -> Tuple[str, ...]:
    """The labs, in course order, that depend on ``lab`` (directly or through another lab) and so start over with it in an
    instructor reset. Lab 5 and the Capstone do not depend on each other; a reset of either touches only itself."""
    def needs(x: str, seen: Tuple[str, ...] = ()) -> bool:
        return any(p == lab or (p not in seen and needs(p, seen + (x,))) for p in LABS[x].prereqs)
    return tuple(x for x in LABS if x != lab and lab in LABS and needs(x))


@dataclasses.dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str = ""
    basis: str = BASIS_NORMAL

    def __bool__(self) -> bool:
        return self.allowed


def _deny(reason: str) -> Decision:
    return Decision(False, reason)


def _lab_gen(state: Any, lab: str) -> int:
    return state.lab_gen.get(lab, 0) if state is not None else 0


# ---------------------------------------------------------------------------------------------- evidence checks
def stage_record(state: Any, lab: str, stage: str, packs: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The valid explicit-submission record of this stage, or None. Valid means: this student, this lab generation, and
    the approved stage and sequence digests of the pack now in use."""
    pack = packs.get(lab)
    if state is None or pack is None:
        return None
    want = assessment.stage_chain(pack).get(stage)
    if want is None:
        return None
    for rec in reversed(state.stages):
        if (rec.get("lab") == lab and rec.get("stage") == stage and rec.get("student") == state.student
                and rec.get("lab_gen") == _lab_gen(state, lab)
                and (rec.get("stage_digest"), rec.get("sequence_digest")) == want):
            return rec
    return None


def _record_ok(state: Any, rec: Dict[str, Any], lab: str, stage: str, packs: Dict[str, Dict[str, Any]]) -> bool:
    """True when this very submission record is valid now: this student, lab and stage, the lab's current generation, and
    the approved stage and sequence digests of the pack now in use."""
    pack = packs.get(lab)
    want = assessment.stage_chain(pack).get(stage) if pack is not None else None
    return (want is not None and rec.get("lab") == lab and rec.get("stage") == stage and rec.get("student") == state.student
            and rec.get("lab_gen") == _lab_gen(state, lab)
            and (rec.get("stage_digest"), rec.get("sequence_digest")) == want)


def valid_stage(state: Any, lab: str, stage: str, packs: Dict[str, Dict[str, Any]]) -> bool:
    return stage_record(state, lab, stage, packs) is not None


def missing_stages(state: Any, lab: str, packs: Dict[str, Dict[str, Any]]) -> List[str]:
    """The ready stages of the lab, in order, that have no valid submission."""
    return [s for s in assessment.ready_stages(packs.get(lab)) if not valid_stage(state, lab, s, packs)]


def valid_completion(state: Any, lab: str, packs: Dict[str, Dict[str, Any]]) -> bool:
    """True when the lab has a quiz completion that still checks out: its attempt, re-scored from the stored answers
    against the approved key, passes; it names the approved quiz digest; every ready stage it relies on is still a valid
    submission; and it belongs to this student and the lab's current generation."""
    pack = packs.get(lab)
    if state is None or pack is None or not pack.get("quiz"):
        return False
    qd = assessment.quiz_digest(pack["quiz"])
    ready = assessment.ready_stages(pack)
    for c in reversed(state.completions):
        if (c.get("lab") != lab or c.get("student") != state.student or c.get("lab_gen") != _lab_gen(state, lab)
                or c.get("quiz_digest") != qd or c.get("curriculum_id") != course.CURRICULUM_ID):
            continue
        att = next((a for a in state.attempts if a.get("id") == c.get("attempt_id") and a.get("lab") == lab
                    and a.get("student") == state.student and a.get("quiz_digest") == qd), None)
        if att is None:
            continue
        sc = course.score_attempt(pack, att.get("answers"), att.get("served"))
        if not (sc["valid"] and sc["passed"]):
            continue
        refs = c.get("stage_refs")
        by_id = {r.get("id"): r for r in state.stages}
        if not isinstance(refs, list) or len(refs) != len(ready):
            continue
        if all(rid in by_id and _record_ok(state, by_id[rid], lab, s, packs) for rid, s in zip(refs, ready)):
            return True
    return False


def override_active(state: Any, lab: str) -> bool:
    """True when an instructor exception opens this lab for this student: the latest admission/relock record of the lab's
    current generation is an admission. A relock record ends the exception; a reset moves the generation on, so an
    exception from before the reset no longer counts. Earned credit is never touched."""
    if state is None:
        return False
    latest = None
    for o in state.overrides:
        if (o.get("lab") == lab and o.get("student") == state.student and o.get("lab_gen") == _lab_gen(state, lab)
                and o.get("type") in ("admission", "relock")):
            latest = o.get("type")
    return latest == "admission"


# ---------------------------------------------------------------------------------------------- the five decisions
def can_enter_lab(lab: str, state: Any, packs: Dict[str, Dict[str, Any]], preview: bool = False) -> Decision:
    spec = LABS.get(lab)
    if spec is None:
        return _deny("This lab is not part of the student course.")
    if packs.get(lab) is None:
        return _deny("This lab's lesson content is not approved for credit, so the lab cannot be used. "
                     "Re-install the course pack.")
    if preview:
        return Decision(True, "Instructor preview: nothing is recorded as credit.", BASIS_PREVIEW)
    if not spec.prereqs:
        return Decision(True)
    if state is None:
        return _deny("Your record could not be verified, so this lab stays closed. See the message about your record.")
    if all(valid_completion(state, p, packs) for p in spec.prereqs):
        return Decision(True)
    if override_active(state, lab):
        return Decision(True, "Opened by an instructor exception; earlier quizzes are not passed.", BASIS_OVERRIDE)
    if len(spec.prereqs) > 1:
        todo = [LABS[p].name for p in spec.prereqs if not valid_completion(state, p, packs)]
        return _deny(f"Pass the quiz of every lab it builds on to open {spec.name}. Still to pass: " + ", ".join(todo)
                     + ". Open each with its launcher, finish its experiments and pass its quiz first.")
    prev = spec.prereqs[-1]
    pct = course.pass_pct_of(packs[prev]) if prev in packs else 70
    return _deny(f"Pass the {LABS[prev].name} quiz ({pct} %) to open {spec.name}. Open {LABS[prev].name} with its "
                 "launcher, finish its experiments and pass its quiz first.")


def can_run_stage(lab: str, stage: str, state: Any, packs: Dict[str, Dict[str, Any]], preview: bool = False) -> Decision:
    d = can_enter_lab(lab, state, packs, preview)
    if not d:
        return d
    ready = assessment.ready_stages(packs.get(lab))
    if stage not in ready:
        return _deny(f"{stage} is not a ready experiment of this lab.")
    if preview:
        return d
    for s in ready[:ready.index(stage)]:
        if not valid_stage(state, lab, s, packs):
            return _deny(f"Run experiment {s} and submit it to your record first; experiment {stage} opens after that.")
    return d


def can_submit_stage(lab: str, stage: str, state: Any, packs: Dict[str, Dict[str, Any]], preview: bool = False) -> Decision:
    if preview:
        return _deny("An instructor preview records nothing.")
    d = can_run_stage(lab, stage, state, packs)
    if not d:
        return d
    if state is None:
        return _deny("Your record could not be verified, so a submission cannot be saved.")
    return d


def can_take_quiz(lab: str, state: Any, packs: Dict[str, Dict[str, Any]], preview: bool = False) -> Decision:
    d = can_enter_lab(lab, state, packs, preview)
    if not d:
        return d
    if not (packs.get(lab) or {}).get("quiz"):
        return _deny("This lab has no quiz.")
    if preview:
        return d
    if state is None:
        return _deny("Your record could not be verified, so a quiz result cannot be saved.")
    missing = missing_stages(state, lab, packs)
    if missing:
        return _deny("Submit every experiment of this lab to your record before the quiz. Still to submit: "
                     + ", ".join(missing) + ".")
    return d


__all__ = ["LABS", "STUDENT_LABS", "downstream", "LabSpec", "Decision", "BASIS_NORMAL", "BASIS_OVERRIDE", "BASIS_PREVIEW", "stage_record",
           "valid_stage", "missing_stages", "override_active", "valid_completion", "can_enter_lab", "can_run_stage", "can_submit_stage",
           "can_take_quiz"]
