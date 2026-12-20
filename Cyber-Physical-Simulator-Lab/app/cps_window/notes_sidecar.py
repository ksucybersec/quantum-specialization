"""A student's experiment notes, kept in one small file beside (never inside) their signed record. No Qt here.

``notes.json`` sits in the student's own folder. It is not part of the authenticated record: nothing in it is signed,
hashed or counted toward credit, so reading or writing it can never change a record, a digest or a gate. A damaged or
foreign file is ignored (the notes start empty) and never raises.
"""
from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, Tuple

NOTES_FILE = "notes.json"
VERSION = 1
MAX_CHARS = 20000                      # per note: a notebook box, not a document store


def _path(folder: str) -> str:
    return os.path.join(folder, NOTES_FILE)


def load(folder: str, student: str = "") -> Dict[Tuple[str, str], str]:
    """The saved notes as {(lab, stage): text}. Anything unreadable or belonging to another student gives {}."""
    try:
        with open(_path(folder), encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError, RecursionError):
        return {}
    if not isinstance(data, dict) or data.get("version") != VERSION or str(data.get("student", "")) != str(student or ""):
        return {}
    out: Dict[Tuple[str, str], str] = {}
    rows = data.get("notes")
    for lab, stages in (rows.items() if isinstance(rows, dict) else []):
        for stage, text in (stages.items() if isinstance(stages, dict) else []):
            if isinstance(text, str) and text.strip():
                out[(str(lab), str(stage))] = text[:MAX_CHARS]
    return out


def save(folder: str, student: str, notes: Dict[Any, str]) -> bool:
    """Write the given notes atomically, merged into what is already on disk: only the keys passed in change (an empty text
    removes that one note); every other saved note, such as those of earlier labs, stays. Returns False (and writes
    nothing) when the folder cannot be written."""
    merged = load(folder, student)
    for key, text in notes.items():
        if isinstance(key, tuple) and len(key) == 2 and isinstance(text, str):
            k = (str(key[0]), str(key[1]))
            if text.strip():
                merged[k] = text[:MAX_CHARS]
            else:
                merged.pop(k, None)
    rows: Dict[str, Dict[str, str]] = {}
    for (lab, stage), text in merged.items():
        rows.setdefault(lab, {})[stage] = text
    path = _path(folder)
    if not rows and not os.path.exists(path):
        return True
    try:
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"version": VERSION, "student": str(student or ""), "notes": rows}, fh, indent=1, ensure_ascii=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
    except OSError:
        return False
    return True
