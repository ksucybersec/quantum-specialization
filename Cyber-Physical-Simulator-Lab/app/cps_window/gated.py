"""The authenticated local store for course credit (``gated-v1``). No Qt here.

Only this store grants course credit. Each student folder holds ``gated-v1/state.json`` plus ``gated-v1/results/`` (one
immutable file per submitted run); the data folder holds one random 32-byte key and its ID in ``gated-v1/root-key.json``
(created 0600, never replaced). Everything is HMAC-SHA256 over canonical, versioned JSON with a separate domain for the
state, a stage submission, a quiz attempt, a quiz completion and an instructor override. Each record names its student
and the key ID, and the whole state (generation, lab generations and every record) is authenticated again as one envelope.
Reading refuses duplicate JSON keys, wrong types, an unknown schema, a bad MAC, another student's file, another key's
file, and a stage submission whose result file is missing or changed. A refusal is an error here (``GatedError``), never a
partial answer: the policy then sees no record and grants nothing.

Writing: the immutable result file first, then one atomic replace of ``state.json``, under a per-student lock with the state
read again inside the lock. A crash can leave an orphaned result file, which grants nothing. There is no ``.prev`` fallback:
an older signed state is never silently accepted. The legacy ``progress.json`` and its siblings grant nothing; they stay as
history. A quiz attempt and the completion it earns are written in one state replace.

Trust limit: this is a local classroom record. The key sits on the same computer, so anyone who can read it (or edit the
Python code) can forge credit, restore an old copy of the whole data folder, or type another student's ID at sign-in.
It stops accidental skipping and simple edits or copies between students and roots; it is not independent proof.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import threading
import time
import uuid
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from cps_window import assessment, capture_model, course, policy

SCHEMA_STATE = "gated-state-v1"
SCHEMA_KEY = "gated-root-key-v1"
GATED_DIR = "gated-v1"
KEY_FILE = "root-key.json"
STATE_FILE = "state.json"
RESULTS_DIR = "results"
DOMAINS = ("state", "stage", "attempt", "completion", "override")
_RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_HEX = re.compile(r"^[0-9a-f]+$")
_MAC = re.compile(r"^[0-9a-f]{64}\Z")
LOCK_WAIT_S = 10.0
CAPTURE_EVIDENCE = "capture_pair_v1"                  # the credit_evidence kind of a stage that needs a blind A/B pair
CAPTURE_RATES = (0.0, 8.0)                            # zero cover for run A, heavy cover (rate 8) for run B
_RUN_KEYS = {"run_id", "seed", "params", "worksheet", "worksheet_sha256", "result"}


class GatedError(Exception):
    """The record or key cannot be trusted or written. ``kind`` is one of: key_missing, key_corrupt, state_corrupt,
    wrong_owner, wrong_key, evidence_missing, policy, write_failed, lock, draw_mismatch, bad_input."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind, self.message = kind, message


RECOVERY = ("No credit was granted or removed. Ask your instructor for help; you can requalify by passing the quiz "
            "again. Do not delete files in the 'gated-v1' folders.")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# ---------------------------------------------------------------------------------------------- canonical JSON and MACs
def canonical(obj: Any) -> bytes:
    return assessment.canonical(obj)


def mac_of(key: bytes, domain: str, obj: Any) -> str:
    if domain not in DOMAINS:
        raise ValueError("unknown MAC domain")
    msg = b"gated-v1\0" + domain.encode("ascii") + b"\0" + canonical(obj)
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _no_const(name: str) -> Any:
    raise ValueError(f"{name} is not allowed")


def parse_strict(raw: bytes) -> Any:
    """JSON with duplicate keys and NaN/Infinity refused."""
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup, parse_constant=_no_const)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _str_list(v: Any) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


def _order_ok(v: Any) -> bool:
    return isinstance(v, dict) and all(isinstance(k, str) and isinstance(x, list) and all(_is_int(i) for i in x)
                                       for k, x in v.items())


def _answers_ok(v: Any) -> bool:
    return isinstance(v, dict) and all(isinstance(k, str) and _is_int(x) for k, x in v.items())


_STR, _INT, _BOOL = (lambda v: isinstance(v, str)), _is_int, (lambda v: isinstance(v, bool))
_COMMON = {"id": _STR, "lab": _STR, "student": _STR, "lab_gen": _INT, "key_id": _STR, "mac": _STR}
FIELDS: Dict[str, Dict[str, Callable[[Any], bool]]] = {
    "stage": {**_COMMON, "stage": _STR, "run_id": _STR, "result_file": _STR, "result_sha256": _STR, "stage_digest": _STR,
              "sequence_digest": _STR, "submitted_at": _STR},
    "attempt": {**_COMMON, "quiz_digest": _STR, "quiz_version": _INT, "answers": _answers_ok, "served": _str_list,
                "order": _order_ok, "score_pct": _is_num, "passed": _BOOL, "at": _STR},
    "completion": {**_COMMON, "attempt_id": _STR, "quiz_digest": _STR, "stage_refs": _str_list, "curriculum_id": _STR,
                   "completed_at": _STR},
    "override": {**_COMMON, "type": _STR, "reason": _STR, "issued_at": _STR},
}
LISTS = {"stages": "stage", "attempts": "attempt", "completions": "completion", "overrides": "override"}


def check_capture_pair(ev: Any, lesson_id: str, student: Optional[str] = None) -> Dict[str, Any]:
    """Validate the finished blind A/B pair of Lab 4.7 as the store would receive it: {reflection, runs: {A, B}}, each run
    {run_id, seed, params, worksheet, worksheet_sha256, result}. Returns the clean evidence object that is stored; raises
    GatedError("bad_input") on anything malformed, mis-set, altered or internally inconsistent. Pure: no files.

    Trust model: this is a local application with no server, so the evidence is checked for consistency and binding, not
    against a secret the student cannot reach. Each frozen worksheet names its student and its run id inside the hashed
    text, the engine result's identity must carry the same run id, seed and parameters, and the store refuses any run id,
    seed or capture content it has seen before. A determined person who rewrites every one of those consistently can still
    forge a pair, including rewriting the frozen answers after the reveal and recomputing their hashes; stopping that needs a server-side or engine-signed result, which this design does not have."""
    def bad(why: str) -> GatedError:
        return GatedError("bad_input", f"The blind capture evidence is not valid: {why}.")
    cm = capture_model
    if not (isinstance(ev, dict) and set(ev) == {"reflection", "runs", "student"}):
        raise bad("it has an unexpected layout")
    if not isinstance(ev["student"], str) or (student is not None and ev["student"] != student):
        raise bad("it was made by a different student")
    refl = ev["reflection"]
    if not isinstance(refl, str) or refl != refl.strip() or not cm.MIN_REFLECTION <= len(refl) <= cm.MAX_REFLECTION:
        raise bad("the reflection is missing or its length is not allowed")
    runs = ev["runs"]
    if not (isinstance(runs, dict) and set(runs) == set(cm.LABELS)):
        raise bad("it needs run A and run B")
    seen: Dict[str, Any] = {}
    pubs: Dict[str, Any] = {}
    for label in cm.LABELS:
        run = runs[label]
        if not (isinstance(run, dict) and set(run) == _RUN_KEYS):
            raise bad(f"run {label} has an unexpected layout")
        rid, seed, params, ws, wsha, result = (run[k] for k in ("run_id", "seed", "params", "worksheet", "worksheet_sha256", "result"))
        if not (isinstance(rid, str) and _RUN_ID.match(rid) and _is_int(seed) and isinstance(params, dict)
                and isinstance(ws, str) and isinstance(wsha, str) and isinstance(result, dict)):
            raise bad(f"run {label} has wrong field types")
        ident = result.get("identity")
        if not (isinstance(ident, dict) and ident.get("job_id") == rid and ident.get("seed") == seed and seed >= 0
                and ident.get("experiment_id") == cm.EXPERIMENT and ident.get("lesson_id") == lesson_id):
            raise bad(f"run {label}'s result is not the run that was recorded")
        try:
            pub, _private = cm.project(result)
        except cm.CaptureError as exc:
            raise bad(f"run {label}'s capture failed its checks ({exc})") from None
        if pub.run_id != rid:
            raise bad(f"run {label}'s capture belongs to another run")
        want_rate = CAPTURE_RATES[cm.LABELS.index(label)]
        if params.get("mode") != "investigation" or not _is_num(params.get("cover_rate_per_s")) \
                or float(params["cover_rate_per_s"]) != want_rate or pub.cover_rate_per_s != want_rate:
            raise bad(f"run {label} must use cover rate {want_rate:g}")
        if (params.get("scope"), params.get("tap_candidate"), params.get("n_events")) != (pub.scope, pub.tap_candidate, pub.n_events):
            raise bad(f"run {label}'s settings are not those of its capture")
        for key in ("params", "requested_params"):           # what the engine says it was asked and ran, not only our copy
            got = ident.get(key)
            if not (isinstance(got, dict) and got.get("mode") == "investigation" and _is_num(got.get("cover_rate_per_s"))
                    and float(got["cover_rate_per_s"]) == want_rate
                    and (got.get("scope"), got.get("tap_candidate"), got.get("n_events")) == (pub.scope, pub.tap_candidate, pub.n_events)):
                raise bad(f"run {label}'s engine identity does not show cover rate {want_rate:g} and these settings")
        if hashlib.sha256(ws.encode("utf-8")).hexdigest() != wsha:
            raise bad(f"run {label}'s worksheet was changed")
        try:
            sheet = parse_strict(ws.encode("utf-8"))
        except (ValueError, UnicodeError, RecursionError):
            raise bad(f"run {label}'s worksheet cannot be read") from None
        if not (isinstance(sheet, dict) and set(sheet) == {"label", "run_id", "student", "answers"} and sheet["label"] == label
                and sheet["run_id"] == rid and sheet["student"] == ev["student"] and isinstance(sheet["answers"], dict)):
            raise bad(f"run {label}'s worksheet is not for this run and student")
        if json.dumps(sheet, sort_keys=True, separators=(",", ":")) != ws:
            raise bad(f"run {label}'s worksheet is not in its frozen form")
        ids = {r[0] for r in pub.rows}
        if sorted(sheet["answers"]) != sorted(e[0] for e in pub.events):
            raise bad(f"run {label}'s worksheet does not answer every event")
        for eid, a in sheet["answers"].items():
            reason = a.get("reason") if isinstance(a, dict) else None
            if not (isinstance(a, dict) and set(a) == {"sender", "confidence", "reason"}
                    and a["sender"] in cm.CANDIDATES + (cm.ABSTAIN,) and a["confidence"] in cm.CONFIDENCES
                    and isinstance(reason, str) and reason == reason.strip() and 0 < len(reason) <= cm.MAX_REASON
                    and all(c in ids for c in cm._CITE.findall(reason))):
                raise bad(f"run {label}'s answer for {eid} is not valid")
        pubs[label] = pub
        seen[label] = (rid, seed)
    a, b = pubs["A"], pubs["B"]
    if (a.scope, a.tap_candidate, a.n_events) != (b.scope, b.tap_candidate, b.n_events):
        raise bad("runs A and B must keep the same scope, tap and event count")
    if seen["A"][0] == seen["B"][0] or seen["A"][1] == seen["B"][1]:
        raise bad("runs A and B must be two different runs with different seeds")
    return {"schema": CAPTURE_EVIDENCE, "student": ev["student"], "reflection": refl, "runs": {k: dict(runs[k]) for k in cm.LABELS}}


def _capture_fingerprint(result: Dict[str, Any]) -> str:
    """A hash of what a capture is (its rows and its true senders), without its ids or seed, so a relabeled copy of an
    earlier capture is recognised. Raises on a result that does not project."""
    pub, private = capture_model.project(result)
    body = {"rows": [[r[1], r[2], r[3], r[4], r[5]] for r in pub.rows],
            "truth": [[x["event_id"], x["true_sender"]] for x in private["reveal_events"]]}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclasses.dataclass
class GatedState:
    student: str
    key_id: str
    generation: int = 0
    lab_gen: Dict[str, int] = dataclasses.field(default_factory=dict)
    stages: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    attempts: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    completions: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    overrides: List[Dict[str, Any]] = dataclasses.field(default_factory=list)

    def payload(self) -> Dict[str, Any]:
        return {"lab_gen": self.lab_gen, "stages": self.stages, "attempts": self.attempts,
                "completions": self.completions, "overrides": self.overrides}


# ---------------------------------------------------------------------------------------------- files and locks
def _atomic_write(path: str, data: bytes, mode: int = 0o600) -> None:
    """Replace ``path`` with ``data`` atomically (temp file, fsync, rename). Tests patch this to inject failures."""
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        with contextlib.suppress(OSError):
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _write_new(path: str, data: bytes) -> None:
    """Write an immutable file. An existing file with the same bytes is fine; different bytes are an error."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        with open(path, "rb") as fh:
            if fh.read() != data:
                raise GatedError("evidence_missing", f"a different result file already exists at {path}") from None
        return
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise


_LOCKS: Dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


@contextlib.contextmanager
def file_lock(path: str, wait_s: float = LOCK_WAIT_S) -> Iterator[None]:
    """An exclusive lock on ``path`` across threads and processes (flock on POSIX, msvcrt on Windows)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _LOCKS_GUARD:
        tl = _LOCKS.setdefault(os.path.abspath(path), threading.RLock())
    if not tl.acquire(timeout=wait_s):
        raise GatedError("lock", "the record is busy; try again in a moment")
    fh = open(path, "a+b")
    try:
        deadline = time.monotonic() + wait_s
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise GatedError("lock", "the record is busy; try again in a moment") from None
                time.sleep(0.02)
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()
        tl.release()


# ---------------------------------------------------------------------------------------------- the per-root key
def key_path(root: str) -> str:
    return os.path.join(root, GATED_DIR, KEY_FILE)


def _any_state_under(root: str) -> bool:
    """True when some student folder (or the older top-level record) of this data folder already holds a gated state."""
    cands = [os.path.join(root, GATED_DIR, STATE_FILE), os.path.join(root, "instructor", GATED_DIR, STATE_FILE)]
    base = os.path.join(root, "students")
    if os.path.isdir(base):
        cands += [os.path.join(base, n, GATED_DIR, STATE_FILE) for n in os.listdir(base)]
    return any(os.path.exists(c) for c in cands)


def load_key(root: str, create: bool = True) -> Tuple[str, bytes]:
    """(key ID, key) of this data folder. Creates it only when no gated record exists yet; a missing key next to existing
    records is an error (a new key would orphan or forge them), and so is a damaged key file."""
    path = key_path(root)
    if not os.path.exists(path):
        if _any_state_under(root):
            raise GatedError("key_missing", "The signing key of this data folder is missing, but credit records exist. "
                             "The records cannot be verified and nothing was regenerated. " + RECOVERY)
        if not create:
            raise GatedError("key_missing", "This data folder has no signing key yet.")
        with file_lock(os.path.join(root, GATED_DIR, ".keylock")):
            if not os.path.exists(path):
                body = canonical({"schema": SCHEMA_KEY, "key_id": secrets.token_hex(8), "key": secrets.token_hex(32),
                                  "created_at": _now()})
                try:
                    _atomic_write(path, body, 0o600)
                except OSError as e:
                    raise GatedError("write_failed", f"the signing key could not be created: {e}") from None
    try:
        with open(path, "rb") as fh:
            data = parse_strict(fh.read())
        ok = (isinstance(data, dict) and set(data) == {"schema", "key_id", "key", "created_at"}
              and data["schema"] == SCHEMA_KEY and isinstance(data["key_id"], str) and len(data["key_id"]) == 16
              and _HEX.match(data["key_id"]) and isinstance(data["key"], str) and len(data["key"]) == 64
              and _HEX.match(data["key"]) and isinstance(data["created_at"], str))
        if not ok:
            raise ValueError("unexpected content")
    except (OSError, ValueError, RecursionError, UnicodeDecodeError) as e:
        raise GatedError("key_corrupt", f"The signing key file of this data folder is damaged ({e}). "
                         "Credit cannot be verified or saved. " + RECOVERY) from None
    return data["key_id"], bytes.fromhex(data["key"])


# ---------------------------------------------------------------------------------------------- the store
class GatedStore:
    """One student's authenticated credit record. ``record_dir`` is the student's folder (``Session.record_dir``)."""

    def __init__(self, record_dir: str, root: str, student: str):
        self.record_dir, self.root, self.student = record_dir, root, student
        self.dir = os.path.join(record_dir, GATED_DIR)
        self.path = os.path.join(self.dir, STATE_FILE)
        self.results_dir = os.path.join(self.dir, RESULTS_DIR)
        self.lock_path = os.path.join(self.dir, ".lock")

    # ---- reading
    def read(self) -> GatedState:
        """The verified state (an empty one when the student has none yet). Raises GatedError on anything untrusted."""
        key_id, key = load_key(self.root, create=True)
        try:
            with open(self.path, "rb") as fh:
                raw = fh.read()
        except FileNotFoundError:
            return GatedState(self.student, key_id)
        except OSError as e:
            raise GatedError("state_corrupt", f"The credit record could not be read ({e}). " + RECOVERY) from None
        return self._verify(raw, key_id, key)

    def try_read(self) -> Tuple[Optional[GatedState], str]:
        """(state, "") or (None, why). The policy treats None as an unverified record."""
        try:
            return self.read(), ""
        except GatedError as e:
            return None, e.message
        except OSError as e:
            return None, f"The credit record could not be read ({e})."

    def _bad(self, kind: str, why: str) -> GatedError:
        return GatedError(kind, f"The credit record failed its check ({why}). " + RECOVERY)

    def _verify(self, raw: bytes, key_id: str, key: bytes) -> GatedState:
        try:
            env = parse_strict(raw)
        except (ValueError, RecursionError, UnicodeDecodeError) as e:
            raise self._bad("state_corrupt", f"not valid JSON: {e}") from None
        if not isinstance(env, dict) or set(env) != {"schema", "key_id", "student", "generation", "payload", "mac"}:
            raise self._bad("state_corrupt", "unexpected layout")
        if env["schema"] != SCHEMA_STATE:
            raise self._bad("state_corrupt", f"unknown schema {env['schema']!r}")
        if not (isinstance(env["key_id"], str) and isinstance(env["student"], str) and _is_int(env["generation"])
                and env["generation"] >= 0 and isinstance(env["payload"], dict) and isinstance(env["mac"], str)):
            raise self._bad("state_corrupt", "wrong field types")
        if env["student"] != self.student:
            raise self._bad("wrong_owner", "it belongs to another student")
        if env["key_id"] != key_id:
            raise self._bad("wrong_key", "it was signed with another key")
        body = {k: env[k] for k in ("schema", "key_id", "student", "generation", "payload")}
        if not (_MAC.match(env["mac"]) and hmac.compare_digest(env["mac"], mac_of(key, "state", body))):
            raise self._bad("state_corrupt", "the authentication code does not match")
        pl = env["payload"]
        if set(pl) != {"lab_gen", "stages", "attempts", "completions", "overrides"}:
            raise self._bad("state_corrupt", "unexpected payload layout")
        lg = pl["lab_gen"]
        if not (isinstance(lg, dict) and all(isinstance(k, str) and _is_int(v) and v >= 0 for k, v in lg.items())):
            raise self._bad("state_corrupt", "wrong lab generation types")
        state = GatedState(self.student, key_id, env["generation"], dict(lg))
        ids = set()
        for listname, kind in LISTS.items():
            recs = pl[listname]
            if not isinstance(recs, list):
                raise self._bad("state_corrupt", f"{listname} is not a list")
            for r in recs:
                self._check_record(kind, r, key_id, key)
                if r["id"] in ids:
                    raise self._bad("state_corrupt", "a record ID repeats")
                ids.add(r["id"])
            getattr(state, listname).extend(recs)
        for r in state.stages:                                  # the evidence each submission names must exist unchanged
            self._check_result_file(r)
        return state

    def _check_record(self, kind: str, r: Any, key_id: str, key: bytes) -> None:
        spec = FIELDS[kind]
        if not isinstance(r, dict) or set(r) != set(spec):
            raise self._bad("state_corrupt", f"a {kind} record has an unexpected layout")
        for name, ok in spec.items():
            if not ok(r[name]):
                raise self._bad("state_corrupt", f"a {kind} record has a wrong type for {name}")
        if r["student"] != self.student:
            raise self._bad("wrong_owner", f"a {kind} record belongs to another student")
        if r["key_id"] != key_id:
            raise self._bad("wrong_key", f"a {kind} record was signed with another key")
        body = {k: v for k, v in r.items() if k != "mac"}
        if not (_MAC.match(r["mac"]) and hmac.compare_digest(r["mac"], mac_of(key, kind, body))):
            raise self._bad("state_corrupt", f"a {kind} record's authentication code does not match")

    def _check_result_file(self, rec: Dict[str, Any]) -> None:
        rel = rec["result_file"]
        if os.path.isabs(rel) or ".." in rel.replace("\\", "/").split("/") or not rel.startswith(RESULTS_DIR + "/"):
            raise self._bad("evidence_missing", "a result file path is unusable")
        try:
            with open(os.path.join(self.dir, rel), "rb") as fh:
                got = hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            raise self._bad("evidence_missing", f"result file {rel} is missing") from None
        if got != rec["result_sha256"]:
            raise self._bad("evidence_missing", f"result file {rel} was changed")

    # ---- writing
    def _write_state(self, state: GatedState, key_id: str, key: bytes) -> None:
        state.generation += 1
        body = {"schema": SCHEMA_STATE, "key_id": key_id, "student": self.student, "generation": state.generation,
                "payload": state.payload()}
        env = dict(body, mac=mac_of(key, "state", body))
        try:
            _atomic_write(self.path, json.dumps(env, sort_keys=True, indent=1, allow_nan=False).encode("utf-8"))
        except OSError as e:
            raise GatedError("write_failed", f"The record could not be saved ({e}). Nothing was changed.") from None

    def _sign(self, kind: str, key_id: str, key: bytes, fields: Dict[str, Any]) -> Dict[str, Any]:
        rec = {"id": uuid.uuid4().hex, "student": self.student, "key_id": key_id, **fields}
        rec["mac"] = mac_of(key, kind, rec)
        return rec

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[Tuple[GatedState, str, bytes]]:
        """Lock, then read the verified state again inside the lock."""
        key_id, key = load_key(self.root, create=True)
        try:
            with file_lock(self.lock_path):
                yield self.read(), key_id, key
        except OSError as e:
            raise GatedError("write_failed", f"The record could not be updated ({e}). Nothing was changed.") from None

    def submit_stage(self, lab: str, stage: str, result: Dict[str, Any], packs: Dict[str, Dict[str, Any]],
                     binding: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], bool]:
        """Record an explicit submission of a finished run as the milestone of ``stage``. Returns (record, created).

        Inside the lock and on the fresh state it re-checks the policy, that the result is a finished run of this
        stage's approved engine operation, and writes the immutable result file before the state. A stage that already
        has a valid submission is left as it is (created False): resubmitting earns nothing extra.

        ``binding`` says which run this is: {student, lab, stage, lab_gen, state, job_id, seed, preset, params}, taken by
        the window when the run was sent. The result must be a finished (state done) run of exactly this stage's approved
        definition for this student and the lab's current generation. The submission time is taken here, now, never from
        the caller."""
        ident = result.get("identity") if isinstance(result, dict) else None
        run_id = ident.get("job_id") if isinstance(ident, dict) else None
        if not isinstance(run_id, str) or not _RUN_ID.match(run_id):
            raise GatedError("bad_input", "The result has no usable run ID.")
        ex = next((e for e in (packs.get(lab) or {}).get("experiments", []) if e.get("id") == stage), None)
        if ex is None or ex.get("status") != "ready":
            raise GatedError("policy", f"{stage} is not a ready experiment of {lab}.")
        if (ident.get("experiment_id"), ident.get("lesson_id")) != (ex["engine_experiment"], ex["lesson_id"]):
            raise GatedError("bad_input", "The result is not a run of this experiment.")
        b = binding if isinstance(binding, dict) else {}
        if b.get("student") != self.student:
            raise GatedError("bad_input", "This run does not belong to the signed-in student.")
        if (b.get("lab"), b.get("stage")) != (lab, stage):
            raise GatedError("bad_input", "This run was not made for this lab and experiment.")
        if b.get("state") != "done":
            raise GatedError("bad_input", "Only a finished run can be submitted (this one was cancelled or did not finish).")
        if b.get("job_id") != run_id:
            raise GatedError("bad_input", "The result is not from the run that was started.")
        if ex.get("credit_evidence"):
            raise GatedError("policy", f"Experiment {stage} is credited only from a finished blind capture pair "
                                       "(runs A and B and the reflection), not from a single run.")
        names = {p.get("name") for p in ex.get("params", [])}
        req = ident.get("requested_params")
        if not (isinstance(req, dict) and isinstance(b.get("params"), dict) and req == b["params"] and set(req) <= names):
            raise GatedError("bad_input", "The result's parameters are not those of the run or of this experiment.")
        if (ident.get("preset_version"), ident.get("seed")) != (b.get("preset"), b.get("seed")) or \
                str(b.get("preset")) != str(ex.get("preset_version", "1")) or not _is_int(b.get("seed")):
            raise GatedError("bad_input", "The result's preset or seed is not that of the run.")
        try:
            data = json.dumps(result, sort_keys=True, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError):
            raise GatedError("bad_input", "The result cannot be stored.") from None
        with self._transaction() as (state, key_id, key):
            d = policy.can_submit_stage(lab, stage, state, packs)
            if not d:
                raise GatedError("policy", d.reason)
            if b.get("lab_gen") != state.lab_gen.get(lab, 0):
                raise GatedError("policy", "This run is from before your record for this lab was reset, so it cannot be submitted.")
            have = policy.stage_record(state, lab, stage, packs)
            if have is not None:
                return have, False
            rel = f"{RESULTS_DIR}/{run_id}.json"
            try:
                _write_new(os.path.join(self.dir, rel), data)
            except OSError as e:
                raise GatedError("write_failed", f"The result could not be saved ({e}). Nothing was changed.") from None
            dig, seq = assessment.stage_chain(packs[lab])[stage]
            rec = self._sign("stage", key_id, key, {
                "lab": lab, "stage": stage, "run_id": run_id, "result_file": rel,
                "result_sha256": hashlib.sha256(data).hexdigest(), "stage_digest": dig, "sequence_digest": seq,
                "submitted_at": _now(), "lab_gen": state.lab_gen.get(lab, 0)})
            state.stages.append(rec)
            self._write_state(state, key_id, key)
            return rec, True

    def submit_capture_pair(self, lab: str, stage: str, evidence: Dict[str, Any], packs: Dict[str, Dict[str, Any]],
                            binding: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], bool]:
        """Record the finished blind A/B pair of a stage whose pack asks for ``credit_evidence`` as that stage's one
        milestone. Returns (record, created). ``binding`` is {student, lab, stage, lab_gen} taken by the window. Inside the
        lock it re-checks the policy and generation, validates the evidence (``check_capture_pair``), refuses a pair that
        shares a run or seed with any earlier stored pair or stage, writes the immutable evidence file, then the state.
        A stage that already has a valid submission is left as it is (created False)."""
        ex = next((e for e in (packs.get(lab) or {}).get("experiments", []) if e.get("id") == stage), None)
        if ex is None or ex.get("status") != "ready":
            raise GatedError("policy", f"{stage} is not a ready experiment of {lab}.")
        if ex.get("credit_evidence") != CAPTURE_EVIDENCE:
            raise GatedError("policy", f"Experiment {stage} is not credited from a blind capture pair.")
        b = binding if isinstance(binding, dict) else {}
        if b.get("student") != self.student:
            raise GatedError("bad_input", "This pair does not belong to the signed-in student.")
        if (b.get("lab"), b.get("stage")) != (lab, stage):
            raise GatedError("bad_input", "This pair was not made for this lab and experiment.")
        clean = check_capture_pair(evidence, ex["lesson_id"], self.student)
        try:
            data = json.dumps(clean, sort_keys=True, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError):
            raise GatedError("bad_input", "The blind capture evidence cannot be stored.") from None
        ra, rb = clean["runs"]["A"], clean["runs"]["B"]
        with self._transaction() as (state, key_id, key):
            d = policy.can_submit_stage(lab, stage, state, packs)
            if not d:
                raise GatedError("policy", d.reason)
            if b.get("lab_gen") != state.lab_gen.get(lab, 0):
                raise GatedError("policy", "This pair is from before your record for this lab was reset, so it cannot be submitted.")
            have = policy.stage_record(state, lab, stage, packs)
            if have is not None:
                return have, False
            rel = f"{RESULTS_DIR}/capture-{ra['run_id']}-{rb['run_id']}.json"
            used_runs = {r["run_id"] for r in state.stages}
            used_seeds = set()
            used_content = set()
            rdir = os.path.join(self.dir, RESULTS_DIR)
            for name in (sorted(os.listdir(rdir)) if os.path.isdir(rdir) else []):
                if not name.startswith("capture-") or name == os.path.basename(rel):   # the same pair left by a failed state write may retry
                    continue
                try:
                    with open(os.path.join(rdir, name), "rb") as fh:
                        old = parse_strict(fh.read())
                    for x in old["runs"].values():
                        used_runs.add(x["run_id"]); used_seeds.add(x["seed"])
                        used_content.add(_capture_fingerprint(x["result"]))
                except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
                    raise GatedError("evidence_missing", f"stored capture evidence {name} cannot be read, so a new pair cannot be checked against it.") from None
            if {_capture_fingerprint(ra["result"]), _capture_fingerprint(rb["result"])} & used_content:
                raise GatedError("policy", "These captures were already used under other run ids. Run a new pair.")
            if {ra["run_id"], rb["run_id"]} & used_runs or {ra["seed"], rb["seed"]} & used_seeds:
                raise GatedError("policy", "This pair, or one of its runs, was already used. Run a new pair.")
            try:
                _write_new(os.path.join(self.dir, rel), data)
            except OSError as e:
                raise GatedError("write_failed", f"The evidence could not be saved ({e}). Nothing was changed.") from None
            dig, seq = assessment.stage_chain(packs[lab])[stage]
            rec = self._sign("stage", key_id, key, {
                "lab": lab, "stage": stage, "run_id": rb["run_id"], "result_file": rel,
                "result_sha256": hashlib.sha256(data).hexdigest(), "stage_digest": dig, "sequence_digest": seq,
                "submitted_at": _now(), "lab_gen": state.lab_gen.get(lab, 0)})
            state.stages.append(rec)
            self._write_state(state, key_id, key)
            return rec, True

    def instructor_action(self, action: str, lab: str, reason: str, downstream: Tuple[str, ...] = ()) -> Dict[str, Any]:
        """An instructor's change to this student's record, in one locked state replace: ``unlock`` (admission-only
        exception for ``lab``; no quiz pass), ``relock`` (ends that exception, keeps earned credit) or ``reset`` (moves the
        generation of ``lab`` and the ``downstream`` labs on, so their stage, quiz and exception records stop counting;
        every record stays as history and upstream labs are untouched). The action is also written as an authenticated
        override record. Returns that record. Authentication of the instructor is the caller's job."""
        kind = {"unlock": "admission", "relock": "relock", "reset": "reset"}.get(action)
        spec = policy.LABS.get(lab)
        if kind is None or spec is None or not isinstance(reason, str) or not reason.strip() or len(reason) > 300:
            raise GatedError("bad_input", "Not changed. The action, lab or reason is not usable.")
        if action == "unlock" and not spec.prereqs:
            raise GatedError("bad_input", f"Not changed. {spec.name} has no prerequisite, so it is always open.")
        if any(d not in policy.LABS for d in downstream):
            raise GatedError("bad_input", "Not changed. Unknown downstream lab.")
        if action == "reset" and tuple(downstream) != policy.downstream(lab):
            raise GatedError("bad_input", "Not changed. A reset covers the selected lab and exactly the labs that depend on it.")
        if action != "reset" and downstream:
            raise GatedError("bad_input", "Not changed. Only a reset takes downstream labs.")
        if action == "relock":
            # refuse before anything is created: no key, lock file or state is written when there is nothing to remove
            if not (os.path.exists(key_path(self.root)) and os.path.exists(self.path)):
                raise GatedError("policy", f"Not changed. {spec.name} has no exception to remove.")
            cur, _why = self.try_read()
            if cur is not None and not policy.override_active(cur, lab):
                raise GatedError("policy", f"Not changed. {spec.name} has no exception to remove.")
        with self._transaction() as (state, key_id, key):
            if action == "unlock" and policy.override_active(state, lab):
                raise GatedError("policy", f"Not changed. {spec.name} is already open by an exception.")
            if action == "relock" and not policy.override_active(state, lab):
                raise GatedError("policy", f"Not changed. {spec.name} has no exception to remove.")
            if action == "reset":
                for lb in (lab, *downstream):
                    state.lab_gen[lb] = state.lab_gen.get(lb, 0) + 1
            rec = self._sign("override", key_id, key, {
                "lab": lab, "lab_gen": state.lab_gen.get(lab, 0), "type": kind, "reason": reason.strip(),
                "issued_at": _now()})
            state.overrides.append(rec)
            self._write_state(state, key_id, key)
            return rec

    def expected_draw(self, lab: str, packs: Dict[str, Dict[str, Any]]) -> List[Tuple[str, List[int]]]:
        """The draw the next attempt at this lab's quiz serves, from this student's verified attempts."""
        state = self.read()
        return self._draw(state, lab, packs)

    def _draw(self, state: GatedState, lab: str, packs: Dict[str, Dict[str, Any]]) -> List[Tuple[str, List[int]]]:
        quiz = (packs.get(lab) or {}).get("quiz")
        if not quiz:
            return []
        return course.draw_quiz(quiz, self.student, [a for a in state.attempts if a["lab"] == lab], lab)

    def record_quiz(self, lab: str, answers: Dict[str, int], served: Optional[List[str]],
                    order: Optional[Dict[str, List[int]]], packs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Score and record one quiz attempt; on a pass with no valid completion yet, record the completion in the same
        state replace. ``served``/``order`` must equal the actual current draw (or be None, meaning that draw).
        Returns {score, attempt_id, completed}."""
        pack = packs.get(lab)
        if pack is None or not pack.get("quiz"):
            raise GatedError("policy", "This lab has no approved quiz.")
        if not _answers_ok(answers) or (served is not None and not _str_list(served)) or \
                (order is not None and not _order_ok(order)):
            raise GatedError("bad_input", "The quiz answers are not in the expected form.")
        with self._transaction() as (state, key_id, key):
            d = policy.can_take_quiz(lab, state, packs)
            if not d:
                raise GatedError("policy", d.reason)
            drawn = self._draw(state, lab, packs)
            want_served, want_order = [q for q, _ in drawn], {q: o for q, o in drawn}
            if (served is not None and list(served) != want_served) or (order is not None and order != want_order):
                raise GatedError("draw_mismatch", "These answers do not belong to the questions drawn for this attempt.")
            sc = course.score_attempt(pack, answers, want_served)
            if not sc["valid"]:
                raise GatedError("bad_input", "The answers do not match the questions drawn for this attempt.")
            qd = assessment.quiz_digest(pack["quiz"])
            att = self._sign("attempt", key_id, key, {
                "lab": lab, "quiz_digest": qd, "quiz_version": int(pack["quiz"]["version"]),
                "answers": {str(k): int(v) for k, v in answers.items()}, "served": want_served, "order": want_order,
                "score_pct": round(float(sc["pct"]), 1), "passed": bool(sc["passed"]), "at": _now(),
                "lab_gen": state.lab_gen.get(lab, 0)})
            state.attempts.append(att)
            completed = False
            if sc["passed"] and not policy.valid_completion(state, lab, packs):
                refs = [policy.stage_record(state, lab, s, packs)["id"] for s in assessment.ready_stages(pack)]
                state.completions.append(self._sign("completion", key_id, key, {
                    "lab": lab, "attempt_id": att["id"], "quiz_digest": qd, "stage_refs": refs,
                    "curriculum_id": course.CURRICULUM_ID, "completed_at": _now(), "lab_gen": state.lab_gen.get(lab, 0)}))
                completed = True
            self._write_state(state, key_id, key)
            return {"score": sc, "attempt_id": att["id"], "completed": completed}


# ---------------------------------------------------------------------------------------------- a legacy-shaped view
def _attempt_current(state: GatedState, a: Dict[str, Any], packs: Dict[str, Dict[str, Any]]) -> bool:
    """True when the attempt belongs to the lab's current generation and the approved quiz now in use. An older attempt
    stays in the history (and the export) but no longer counts toward what the window shows as the record."""
    pack = packs.get(a.get("lab"))
    return (pack is not None and bool(pack.get("quiz")) and a.get("lab_gen", 0) == state.lab_gen.get(a.get("lab"), 0)
            and a.get("quiz_digest") == assessment.quiz_digest(pack["quiz"]))


def index_view(state: Optional[GatedState], packs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """A progress-index-shaped view of a verified state, so the display code in ``course`` keeps working. It is built
    from the gated state only: legacy files never reach it, and an invalid completion produces no award."""
    out: Dict[str, Any] = {"_clean": True, "runs": [], "checkpoints": [], "lab_awards": [], "quiz_attempts": [],
                           "dropped": 0, "instructor_override": {"active": False}}
    if state is None:
        return out
    open_labs = [lb for lb in policy.STUDENT_LABS if policy.override_active(state, lb)]
    if open_labs:                                           # a student exception: the window must say so
        out["instructor_override"] = {"active": True, "reason": "instructor exception", "set_at": "",
                                      "exception": True, "labs": open_labs}
    for i, r in enumerate(state.stages, 1):
        out["runs"].append({"run_id": r["run_id"], "lab": r["lab"], "experiment": r["stage"], "task": None, "n": i,
                            "legacy": False, "submitted_at": r["submitted_at"], "committed_at": None, "notes": "",
                            "result_file": None})
    for a in state.attempts:
        out["quiz_attempts"].append({"lab": a["lab"], "at": a["id"], "answers": a["answers"], "served": a["served"],
                                     "order": a["order"], "quiz_version": a["quiz_version"], "passed": a["passed"],
                                     "score_pct": a["score_pct"], "lab_gen": a.get("lab_gen", 0),
                                     "quiz_digest": a.get("quiz_digest"), "current": _attempt_current(state, a, packs)})
    for lab in policy.STUDENT_LABS:
        if policy.valid_completion(state, lab, packs):
            c = next(c for c in reversed(state.completions) if c["lab"] == lab and policy.valid_completion(
                dataclasses.replace(state, completions=[c]), lab, packs))
            out["lab_awards"].append({"lab": lab, "curriculum_id": c["curriculum_id"], "curriculum_version": "",
                                      "evidence": {"kind": "quiz", "attempt_at": c["attempt_id"]},
                                      "awarded_at": c["completed_at"]})
    return out


__all__ = ["GatedError", "GatedState", "GatedStore", "load_key", "key_path", "index_view", "file_lock", "mac_of",
           "canonical", "parse_strict", "RECOVERY"]
