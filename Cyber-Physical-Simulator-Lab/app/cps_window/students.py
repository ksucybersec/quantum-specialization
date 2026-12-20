"""Who is using the lab: a student (a name and a student ID). No Qt in this module.

Each student ID has its own record folder under the data folder, so classmates on one computer never share a record:

    <data folder>/ settings.json        appearance and text size (this computer, not per student)
                   signin.json          the last student who signed in (prefilled next time)
                   content/             updated lesson packs, shared by everyone
                   students/<id>-<hash>/ student.json  progress.json  runs/  history.jsonl  history/
                   instructor/          a folder left by an earlier version; not used
                   progress.json ...    an older record (before sign-in existed), if any; a student can claim it

The student ID decides the folder; the name is stored and shown. Name sign-in is identification, not authentication:
anyone at the computer can type another student's ID. The record files stay on this computer.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import tempfile
import time
import unicodedata
from typing import Any, Dict, Optional, Tuple

STUDENT_FILE = "student.json"
SIGNIN_FILE = "signin.json"
STUDENTS_DIR = "students"
INSTRUCTOR_DIR = "instructor"
MAX_NAME = 60
MAX_ID = 32
_ID_OK = re.compile(r"^[a-z0-9._-]{1,32}$")


@dataclasses.dataclass(frozen=True)
class Session:
    role: str                       # "student" or "instructor"
    name: str                       # shown in the window
    student_id: Optional[str]       # normalized student ID; None for the instructor
    record_dir: str                 # where this person's record and run history live
    data_root: str                  # the data folder (settings, shared content packs)

    @property
    def label(self) -> str:
        return f"{self.name} (instructor)" if self.role == "instructor" else f"{self.name} ({self.student_id})"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def normalize_name(raw: str) -> str:
    """The name as stored and shown: NFC, no control or invisible characters, single spaces. Raises ValueError."""
    text = unicodedata.normalize("NFC", str(raw or ""))
    text = "".join(ch for ch in text if unicodedata.category(ch) not in ("Cc", "Cf") or ch in " \t\n")
    text = " ".join(text.split())
    if not text:
        raise ValueError("Type your name.")
    if len(text) > MAX_NAME:
        raise ValueError(f"A name can have at most {MAX_NAME} characters.")
    return text


def normalize_id(raw: str) -> str:
    """The student ID as used for the record folder: lower case, letters, digits, '.', '_' and '-'. Raises ValueError."""
    text = unicodedata.normalize("NFKC", str(raw or "")).strip().casefold()
    if not text:
        raise ValueError("Type your student ID.")
    if len(text) > MAX_ID:
        raise ValueError(f"A student ID can have at most {MAX_ID} characters.")
    if not _ID_OK.match(text) or text.strip(".") == "":
        raise ValueError("A student ID can use only letters, digits, '.', '_' and '-'.")
    return text


def folder_for(root: str, sid: str) -> str:
    """The record folder of a normalized student ID, always inside <root>/students/."""
    digest = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:12]
    base = os.path.abspath(os.path.join(root, STUDENTS_DIR))
    path = os.path.abspath(os.path.join(base, f"{sid}-{digest}"))
    if os.path.commonpath([path, base]) != base:
        raise ValueError("unusable student ID")
    return path


def _atomic_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError, RecursionError):     # RecursionError: a file of 100000 "["
        return None
    return data if isinstance(data, dict) else None


def _student_file(folder: str) -> Optional[Dict[str, Any]]:
    data = _read_json(os.path.join(folder, STUDENT_FILE))
    if not data or not isinstance(data.get("id"), str) or not isinstance(data.get("name"), str):
        return None
    return data


def legacy_record(root: str) -> Optional[Dict[str, Any]]:
    """An older record at the top of the data folder that no student has claimed yet: a short summary, else None."""
    path = os.path.join(root, "progress.json")
    if not os.path.exists(path) or os.path.exists(os.path.join(root, STUDENT_FILE)):
        return None
    data = _read_json(path) or {}
    runs = [r for r in data.get("runs", []) if isinstance(r, dict)] if isinstance(data.get("runs"), list) else []
    last = max((str(r.get("saved_at", "")) for r in runs), default="")
    return {"runs": len(runs), "last": last[:10]}


def resolve_folder(root: str, sid: str) -> str:
    """The record folder a normalized student ID signs in to: the older record this student claimed, else the canonical
    ``students/<id>-<hash>`` folder. Sign-in and the command line both use this, so they always agree."""
    claimed = _student_file(root)
    if claimed and claimed["id"] == sid:
        return root
    return folder_for(root, sid)


def lookup(root: str, raw_id: str, raw_name: str) -> Tuple[str, str, str, Optional[str]]:
    """Resolve a sign-in without writing anything.

    Returns (student ID, name, record folder, status). status is "new" (no record yet), "same" (a record with this
    name), or the stored name when a record exists under another name (the dialog asks whether that is the same person).
    """
    sid, name = normalize_id(raw_id), normalize_name(raw_name)
    folder = resolve_folder(root, sid)                      # the older claimed record, else the canonical folder
    existing = _student_file(folder) if os.path.isdir(folder) else None
    if existing is None:
        status = "new" if not os.path.exists(os.path.join(folder, "progress.json")) else "same"
        return sid, name, folder, status
    if existing["id"] != sid:
        raise ValueError("This record folder belongs to a different student ID; ask your instructor.")
    status = "same" if existing["name"].casefold() == name.casefold() else existing["name"]
    return sid, existing["name"] if status == "same" else name, folder, status


def sign_in_student(root: str, raw_id: str, raw_name: str, *, claim_legacy: bool = False,
                    rename: bool = False) -> Session:
    """Create or open a student's record folder. claim_legacy makes the older top-level record this student's.
    rename stores the newly typed name for an existing ID."""
    sid, name, folder, status = lookup(root, raw_id, raw_name)
    if claim_legacy and legacy_record(root) is not None and folder != root:
        folder = root
        existing = None
    else:
        existing = _student_file(folder)
    if existing is None or rename:
        _atomic_json(os.path.join(folder, STUDENT_FILE),
                     {"version": 1, "id": sid, "name": name,
                      "created_at": (existing or {}).get("created_at", _now())})
    else:
        name = existing["name"]
    remember(root, sid, name)
    return Session("student", name, sid, folder, root)


def remember(root: str, sid: str, name: str) -> None:
    try:
        _atomic_json(os.path.join(root, SIGNIN_FILE), {"version": 1, "last_id": sid, "last_name": name})
    except OSError:
        pass                                                # remembering is a convenience only


def forget(root: str) -> None:
    try:
        os.unlink(os.path.join(root, SIGNIN_FILE))
    except OSError:
        pass


def last_student(root: str) -> Tuple[str, str]:
    data = _read_json(os.path.join(root, SIGNIN_FILE)) or {}
    sid, name = data.get("last_id"), data.get("last_name")
    try:
        return normalize_id(sid), normalize_name(name)
    except (ValueError, TypeError):
        return "", ""


def known_students(root: str) -> list:
    """Every student record in the data folder: (ID, name, folder). For the command line."""
    out = []
    claimed = _student_file(root)
    if claimed:
        out.append((claimed["id"], claimed["name"], root))
    base = os.path.join(root, STUDENTS_DIR)
    if os.path.isdir(base):
        for entry in sorted(os.listdir(base)):
            info = _student_file(os.path.join(base, entry))
            if info:
                out.append((info["id"], info["name"], os.path.join(base, entry)))
    return out
