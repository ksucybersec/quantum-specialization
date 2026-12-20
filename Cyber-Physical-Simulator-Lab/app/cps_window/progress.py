"""Student work is saved in the user's own data folder, never in the installed pack. No Qt here.

Record version 3 (since 2026-10-11). ``progress.json`` is a small index; each saved run's full engine result lives in its
own file under ``runs/``. Saving writes the result file first, then replaces the index atomically and keeps the previous
index as ``progress.json.prev``, so a crash can leave at most an orphaned result file, never a half-written record or a
false completion. The index holds:

* ``runs``: run number, stable ``run_id`` (the engine's job id), lab, experiment, the submitted parameters and seed, the
  student's notes for that experiment, an optional frame-inspection record, timestamps, and the result file. (Runs from
  record version 2 also keep their old guided task, prediction and explanation; they decide nothing now.);
* ``quiz_attempts``: every attempt at a lab's end-of-lab quiz: the answers given (question id to option position in the
  pack's own order), ``served`` (the question ids this attempt was shown, one per slot of the pack) and ``order`` (for each
  served question, the pack positions in the order its options were displayed), the score and pass that were shown, and the
  time. The course code re-scores the answers against the pack's answer key and never trusts the stored score or pass; an
  attempt whose served list is not exactly one question per slot is not counted. ``served`` and ``order`` were added in
  content 3.1.0 as optional fields, so RECORD_VERSION stays 3: an attempt without them (from before question slots) is read
  as having served the questions it answered;
* ``checkpoints``: the old per-experiment checkpoint answers, kept as history only;
* ``lab_awards``: a durable record that a lab's quiz was passed (it opens the next lab). Its evidence names the passing
  attempt, which is re-scored every time, or says ``migrated_v2`` for a lab that was complete under the old rules;
* ``instructor_override``: comes only from records made by an earlier version; no command or window sets it. It marks
  nothing complete.

Older files are migrated without loss. Before anything is rewritten, the old file is copied to ``progress-v1-backup.json``
or ``progress-v2-backup.json``, which later saves never touch. Version-1 runs are kept and numbered as before but marked
``legacy``. Version-2 runs and checkpoints are kept as history; a version-2 award that was valid under the old rules becomes
a ``migrated_v2`` award and stays valid, an invalid one is dropped; the prediction and explanation of each run are merged
into that run's notes text, so nothing a student wrote is lost.

Read-only tools, in a terminal::

    python -m cps_window.progress status [--student ID]
    python -m cps_window.progress students

--student ID picks a student's record in the data folder; --data-dir PATH names the lab's data folder. Without --student,
``status`` reads the data folder itself only when it already holds a progress.json from before sign-in; otherwise it
refuses and changes nothing. This is a classroom record, not a credential: anyone who can edit files on the computer can
edit it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

RECORD_VERSION = 3
_RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def data_dir() -> str:
    override = os.environ.get("CPS_LAB_DATA") or os.environ.get("QUAM_LAB_DATA")   # CPS_LAB_DATA wins, as in the launchers
    if override:
        base = override
    elif sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Application Support", "QuAM Lab")
    elif os.name == "nt":
        base = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "QuAM Lab")
    else:
        base = os.path.join(os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share")), "quam-lab")
    os.makedirs(base, exist_ok=True)
    return base


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _now_us() -> str:
    """A time that tells two attempts in the same second apart (an award names its attempt by this)."""
    t = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)) + f".{int((t % 1) * 1e6):06d}"


def merge_notes(prediction: Any, explanation: Any) -> str:
    """The old prediction, then the old explanation, separated by a blank line (an empty one is left out)."""
    parts = [str(x).strip() for x in (prediction, explanation) if isinstance(x, str) and x.strip()]
    return "\n\n".join(parts)


def migrated_notes(index: Dict[str, Any], lab: str, experiment: str) -> str:
    """The old prediction and explanation (merged) of the latest run of this experiment that came from an older record,
    or an empty text; the window puts it in an empty notebook so nothing the student wrote is lost."""
    for r in reversed(index.get("runs", [])):
        if isinstance(r, dict) and r.get("lab") == lab and r.get("experiment") == experiment:
            text = merge_notes(r.get("prediction"), r.get("explanation"))
            if text:
                return text
    return ""


def _empty() -> Dict[str, Any]:
    return {"record_version": RECORD_VERSION, "runs": [], "checkpoints": [], "lab_awards": [], "quiz_attempts": [],
            "instructor_override": {"active": False}}


def _atomic_write(path: str, obj: Any) -> None:
    d = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(obj, fh, indent=1, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _valid_index(data: Any) -> bool:
    return (isinstance(data, dict) and data.get("record_version") == RECORD_VERSION
            and all(isinstance(data.get(k), list) for k in ("runs", "checkpoints", "lab_awards", "quiz_attempts"))
            and isinstance(data.get("instructor_override"), dict))


class ProgressStore:
    def __init__(self, directory: Optional[str] = None):
        self.dir = directory or data_dir()
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "progress.json")
        self.runs_dir = os.path.join(self.dir, "runs")
        self.problems: List[str] = []               # shown in Help > Course progress

    # ------------------------------------------------------------------ reading
    def load(self) -> Dict[str, Any]:
        """The current index (migrating version 1 or 2 on first read). Falls back to the previous copy if damaged."""
        for candidate in (self.path, self.path + ".prev"):
            try:
                with open(candidate) as fh:
                    data = json.load(fh)
            except (OSError, ValueError, RecursionError):   # RecursionError: a file of 100000 "["
                continue
            if _valid_index(data):
                return data
            if isinstance(data, dict) and data.get("record_version") == 1 and isinstance(data.get("runs"), list):
                return self._migrate_v1(data, candidate)
            if (isinstance(data, dict) and data.get("record_version") == 2
                    and all(isinstance(data.get(k), list) for k in ("runs", "checkpoints", "lab_awards"))
                    and isinstance(data.get("instructor_override"), dict)):
                return self._migrate_v2(data, candidate)
        return _empty()

    def _backup(self, source: str, name: str) -> None:
        backup = os.path.join(self.dir, name)
        if not os.path.exists(backup):                  # an immutable copy, written before anything else changes
            with open(source, "rb") as fh:
                raw = fh.read()
            fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".tmp-", suffix=".bak")
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, backup)

    def _migrate_v1(self, old: Dict[str, Any], source: str) -> Dict[str, Any]:
        """Keep every old run and its number; move each result to its own file; mark them legacy (no task credit)."""
        self._backup(source, "progress-v1-backup.json")
        os.makedirs(self.runs_dir, exist_ok=True)
        new = _empty()
        for r in old["runs"]:
            n = int(r.get("n", len(new["runs"]) + 1))
            rid = f"legacy-{n}"
            rel = os.path.join("runs", rid + ".json")
            _atomic_write(os.path.join(self.dir, rel), r.get("result") or {})
            notes = r.get("notes") or {}
            new["runs"].append({"n": n, "run_id": rid, "lab": r.get("lab"), "experiment": r.get("experiment"),
                                "task": None, "activity_version": None, "legacy": True,
                                "saved_at": r.get("saved_at"), "prediction": notes.get("prediction", ""),
                                "explanation": notes.get("explanation", ""),
                                "notes": merge_notes(notes.get("prediction"), notes.get("explanation")),
                                "params": notes.get("parameters"),
                                "seed": notes.get("seed"), "inspect": None, "committed_at": None,
                                "submitted_at": None, "result_file": rel})
        if source == self.path:                     # keep the version-1 file recoverable as .prev
            with open(self.path, "rb") as fh:
                raw = fh.read()
            with open(self.path + ".prev", "wb") as fh:
                fh.write(raw)
        _atomic_write(self.path, new)
        return new

    def _migrate_v2(self, old: Dict[str, Any], source: str) -> Dict[str, Any]:
        """Version 2 to 3: keep runs and checkpoints as history, merge each run's prediction and explanation into its
        notes, turn an award that was valid under the old rules into a ``migrated_v2`` award, and drop the others."""
        from cps_window import course
        self._backup(source, "progress-v2-backup.json")
        view = course.clean_index(old)
        new = _empty()
        new["instructor_override"] = old["instructor_override"]
        for r in old["runs"]:
            if not isinstance(r, dict):
                new["runs"].append(r)
                continue
            r = dict(r)
            if not isinstance(r.get("notes"), str):
                r["notes"] = merge_notes(r.get("prediction"), r.get("explanation"))
            new["runs"].append(r)
        new["checkpoints"] = list(old["checkpoints"])
        for a in old["lab_awards"]:
            if not isinstance(a, dict):
                continue
            ok, why = course._award_valid_v2(a, view, self.result)
            if ok:
                new["lab_awards"].append({"lab": a.get("lab"), "curriculum_id": a.get("curriculum_id", course.CURRICULUM_ID),
                                          "curriculum_version": a.get("curriculum_version", ""),
                                          "evidence": {"kind": "migrated_v2"}, "awarded_at": a.get("awarded_at", _now())})
            else:
                self.problems.append(f"The old completion record for {a.get('lab')} was not carried over because {why}. "
                                     "Pass that lab's quiz to open the next lab.")
        if source == self.path:                     # keep the version-2 file recoverable as .prev
            with open(self.path, "rb") as fh:
                raw = fh.read()
            with open(self.path + ".prev", "wb") as fh:
                fh.write(raw)
        _atomic_write(self.path, new)
        return new

    def result(self, run: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The saved engine result for an index entry, or None if its file is missing or damaged (no credit then)."""
        rel = run.get("result_file")
        if not isinstance(rel, str) or os.path.isabs(rel) or ".." in rel.split(os.sep):
            return None
        try:
            with open(os.path.join(self.dir, rel)) as fh:
                data = json.load(fh)
        except (OSError, ValueError, RecursionError):     # RecursionError: a file of 100000 "["
            return None
        return data if isinstance(data, dict) else None

    # ------------------------------------------------------------------ writing
    def _write(self, data: Dict[str, Any]) -> None:
        if os.path.exists(self.path):
            with open(self.path, "rb") as fh:
                raw = fh.read()
            prev = self.path + ".prev"
            fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".tmp-", suffix=".prev")
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
            os.replace(tmp, prev)
        _atomic_write(self.path, data)

    def add_run(self, lab: str, experiment: str, result_envelope: Dict[str, Any], notes: Dict[str, Any],
                *, task: Optional[str] = None, activity_version: Optional[int] = None,
                committed_at: Optional[str] = None, submitted_at: Optional[str] = None,
                inspect: Optional[Dict[str, Any]] = None) -> int:
        """Save one finished run. The result file is written first, then the index. Returns the run number."""
        rid = str((result_envelope.get("identity") or {}).get("job_id") or f"local-{int(time.time() * 1000)}")
        if not _RUN_ID.match(rid):
            raise ValueError("unusable run id")
        data = self.load()
        if any(isinstance(r, dict) and r.get("run_id") == rid for r in data["runs"]):
            raise ValueError("this run is already saved")
        os.makedirs(self.runs_dir, exist_ok=True)
        rel = os.path.join("runs", rid + ".json")
        _atomic_write(os.path.join(self.dir, rel), result_envelope)
        n = max([r["n"] for r in data["runs"] if isinstance(r, dict) and isinstance(r.get("n"), int)
                 and not isinstance(r.get("n"), bool)] + [0]) + 1
        data["runs"].append({"n": n, "run_id": rid, "lab": lab, "experiment": experiment, "task": task,
                             "activity_version": activity_version, "legacy": False, "saved_at": _now(),
                             "notes": str(notes.get("notes", "")),
                             "params": notes.get("parameters"), "seed": notes.get("seed"), "inspect": inspect,
                             "committed_at": committed_at, "submitted_at": submitted_at, "result_file": rel})
        self._write(data)
        return n

    def add_quiz_attempt(self, lab: str, quiz_version: int, answers: Dict[str, int], score_pct: float,
                         passed: bool, served: Optional[List[str]] = None,
                         order: Optional[Dict[str, List[int]]] = None) -> str:
        """Keep one attempt at a lab's quiz. The score and pass are stored for reading only; the course code re-scores the
        answers every time. ``served`` (question ids shown) and ``order`` (display order of each question's options, as
        pack positions) are kept when given. Returns the attempt's time, which a passing award names as its evidence."""
        data = self.load()
        at = _now_us()
        rec = {"lab": lab, "quiz_version": quiz_version, "answers": {str(k): int(v) for k, v in answers.items()}}
        if served is not None:
            rec["served"] = [str(x) for x in served]
        if order is not None:
            rec["order"] = {str(k): [int(i) for i in v] for k, v in order.items()}
        rec.update({"score_pct": round(float(score_pct), 1), "passed": bool(passed), "at": at})
        data["quiz_attempts"].append(rec)
        self._write(data)
        return at

    def award_lab(self, lab: str, curriculum_id: str, curriculum_version: str, evidence: Dict[str, Any],
                  replace_invalid: bool = False) -> bool:
        """Record a completed lab once. Returns True if this call created the award.

        ``replace_invalid`` (set by the window only after it has checked that the existing award for this lab fails
        validation and the quiz is passed again) swaps the broken record for the new one."""
        data = self.load()
        if any(isinstance(a, dict) and a.get("lab") == lab for a in data["lab_awards"]):
            if not replace_invalid:
                return False
            data["lab_awards"] = [a for a in data["lab_awards"] if not (isinstance(a, dict) and a.get("lab") == lab)]
        data["lab_awards"].append({"lab": lab, "curriculum_id": curriculum_id, "curriculum_version": curriculum_version,
                                   "evidence": dict(evidence), "awarded_at": _now()})
        self._write(data)
        return True

    def set_override(self, active: bool, reason: str = "") -> None:
        data = self.load()
        data["instructor_override"] = {"active": bool(active), "reason": reason[:200], "set_at": _now()}
        self._write(data)

    def override_active(self) -> bool:
        return (self.load()["instructor_override"] or {}).get("active") is True


# ---------------------------------------------------------------------------------------------- command line
def grant_instructor_access(directory: str, reason: str) -> None:
    """Open every lab in one record folder. With revoke_instructor_access, self-test fixtures; no command or window
    calls them."""
    ProgressStore(directory).set_override(True, reason)


def revoke_instructor_access(directory: str) -> None:
    """Close them again. A self-test fixture, like grant_instructor_access; no command or window calls them."""
    ProgressStore(directory).set_override(False, "locked again")


def _record_dir(data_dir_arg: Optional[str], student: Optional[str]) -> Optional[str]:
    """The record folder a command acts on, or None after printing why there is none."""
    from cps_window import students
    root = data_dir_arg or data_dir()
    if student is not None:
        try:
            sid = students.normalize_id(student)
        except ValueError as e:
            print(f"Not changed. {e}")
            return None
        for known_id, _name, folder in students.known_students(root):
            if known_id == sid:
                return folder
        print(f"No record for student ID {sid} in {root}. Known students: "
              + (", ".join(k for k, _n, _f in students.known_students(root)) or "none"))
        return None
    if os.path.exists(os.path.join(root, "progress.json")):      # only an older record that already exists
        return root
    known = students.known_students(root)
    if known:
        print("Choose a student with --student ID. Known students: " + ", ".join(k for k, _n, _f in known))
    else:
        print(f"Not changed. No student was given and there is no record from before sign-in in {root}. "
              "Give a student ID.")
    return None


def _approved_packs(root: str) -> Dict[str, Dict[str, Any]]:
    from cps_window import assessment, policy
    from cps_window.content import load_packs
    packs, problems = load_packs(root)
    builtin, _p = load_packs(None)
    try:
        approved, _why = assessment.approved_packs(packs, builtin, assessment.load_manifest(), policy.STUDENT_LABS)
    except ValueError:
        return {}
    return approved


def _read_state(root: str, sid: str, folder: str) -> tuple:
    """The verified state without creating anything (a missing key means no gated record yet, or an untrusted one)."""
    from cps_window import gated
    store = gated.GatedStore(folder, root, sid)
    if not os.path.exists(gated.key_path(root)):
        if os.path.exists(store.path):
            return None, "The signing key is missing, so the record cannot be verified."
        return gated.GatedState(sid, ""), ""
    return store.try_read()


def _print_status(root: str, folder: str, store: "ProgressStore") -> int:
    """Print the record. Credit comes from the verified gated-v1 state (never from legacy progress.json); a record that
    cannot be verified shows no credit and says why. The older access override is the legacy file's flag."""
    from cps_window import course, gated, policy, students
    sid = next((k for k, _n, f in students.known_students(root) if f == folder), "")
    packs = _approved_packs(root)
    state, why = _read_state(root, sid, folder)
    d = course.clean_index(store.load())
    ov = d["instructor_override"]
    print(f"Record: {store.path}")
    print(f"Older access override: {'on' if ov.get('active') else 'off'}")
    if state is None:
        print(f"Credit record: cannot be verified, so no credit is shown. {why}")
    view = gated.index_view(state, packs)
    print(f"Saved runs: {len(view['runs'])}")
    for lab in policy.STUDENT_LABS:
        pack = packs.get(lab)
        mine = [q for q in view["quiz_attempts"] if q.get("lab") == lab]
        if pack is None:
            if mine:
                print(f"{lab} quiz: {len(mine)} attempt(s) (the lab pack is not installed, so they cannot be scored)")
            continue
        qs = course.quiz_status(pack, view)
        best = "no attempts yet" if qs["best_pct"] is None else f"best {qs['best_pct']:.0f} %"
        done = state is not None and policy.valid_completion(state, lab, packs)
        print(f"{lab} quiz: {qs['attempts']} attempt(s), {best}, {'PASSED' if qs['passed'] else 'not passed'} "
              f"(pass mark {course.pass_pct_of(pack)} %); lab completion: {'verified' if done else 'none'}")
    print("Labs with a completion record: " + (", ".join(a_["lab"] for a_ in view["lab_awards"]) or "none"))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cps_window.progress",
                                 description="Read-only tools for a student's local lab record.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("status", help="print saved runs, quiz attempts, awards and any older access override")
    st.add_argument("--data-dir"); st.add_argument("--student")
    ls = sub.add_parser("students", help="list the students with a record in the data folder")
    ls.add_argument("--data-dir")
    a = ap.parse_args(argv)
    if a.cmd == "students":
        from cps_window import students
        known = students.known_students(a.data_dir or data_dir())
        for sid, name, folder in known:
            print(f"{sid}\t{name}\t{folder}")
        if not known:
            print("No student records yet.")
        return 0
    folder = _record_dir(a.data_dir, a.student)
    if folder is None:
        return 2
    store = ProgressStore(folder)
    return _print_status(a.data_dir or data_dir(), folder, store)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
