"""Run history: every finished run is recorded on this computer automatically, whether or not it is submitted.

The history is separate from the graded record (progress.json and runs/): submitting a run for credit still goes
through ProgressStore.add_run, and the course rules never read the history. Layout inside a record folder:

    history.jsonl              one JSON line per finished run (newest last)
    history/<run id>.json.gz   the run's full result, compact JSON, gzip

The result file is written first, then the line, so a line never points at a missing file it just named. Unparsable
lines (a torn last line after a crash, a hand edit) and lines whose result_bytes is not a
number of 0 or more are skipped and counted. When the history grows past its caps, the
oldest result files are deleted and their lines keep the summary with result_file set to null. No Qt in this module.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

HISTORY_VERSION = 1
MAX_FILES = 400                          # result files kept
MAX_LINES = 2000                         # index lines kept
MAX_BYTES = 100 * 1024 * 1024            # result bytes kept (compressed)
SLACK = 50                               # prune only when this many files over the cap, then down to the cap
PREDICTION_CHARS = 4000
SUMMARY_CHARS = 200
_RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
KINDS = ("explore", "task", "auto")      # "task" is read only, so older history files still load; nothing writes it now


def _bytes_of(value: Any) -> Optional[int]:
    """A result_bytes value as a whole number of bytes, or None when it cannot be one: only a non-bool int, or a finite
    float, that is 0 or more. 1e999, -1, [1], "abc", null and true are all unusable (their line is then damaged)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return int(value) if value >= 0 else None


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class History:
    def __init__(self, directory: str):
        self.dir = directory
        self.index = os.path.join(directory, "history.jsonl")
        self.files = os.path.join(directory, "history")

    # ------------------------------------------------------------------ writing
    def record(self, *, run_id: str, lab: str, experiment: str, kind: str, task: Optional[str],
               activity_version: Optional[int], params: Dict[str, Any], seed: Any, prediction: str,
               committed_at: Optional[str], submitted_at: Optional[str], duration_s: Any, summary: str,
               result: Dict[str, Any], prune: bool = True) -> Dict[str, Any]:
        """Record one finished run. Raises OSError or ValueError if it cannot; the caller only reports that.
        ``prune=False`` leaves the pruning to the caller, so a pruning failure can be told apart from a write failure."""
        if not isinstance(run_id, str) or not _RUN_ID.match(run_id):
            raise ValueError("unusable run id")
        if kind not in KINDS:
            raise ValueError(f"unknown run kind {kind!r}")
        os.makedirs(self.files, exist_ok=True)
        rel = f"history/{run_id}.json.gz"
        payload = gzip.compress(json.dumps(result, separators=(",", ":"), sort_keys=True).encode("utf-8"), 6, mtime=0)
        fd, tmp = tempfile.mkstemp(dir=self.files, prefix=".tmp-", suffix=".gz")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, os.path.join(self.dir, rel))
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        line = {"v": HISTORY_VERSION, "run_id": run_id, "finished_at": _now(), "lab": lab, "experiment": experiment,
                "kind": kind, "task": task, "activity_version": activity_version, "params": params, "seed": seed,
                "prediction": str(prediction or "")[:PREDICTION_CHARS], "committed_at": committed_at,
                "submitted_at": submitted_at, "duration_s": duration_s, "summary": str(summary or "")[:SUMMARY_CHARS],
                "result_file": rel, "result_bytes": len(payload)}
        self._append(json.dumps(line, separators=(",", ":"), sort_keys=True))
        if prune:
            self.prune()
        return line

    def _append(self, text: str) -> None:
        lead = b""
        if os.path.exists(self.index) and os.path.getsize(self.index) > 0:
            with open(self.index, "rb") as fh:
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) != b"\n":
                    lead = b"\n"                      # a torn last line is never glued to this one
        with open(self.index, "ab") as fh:
            fh.write(lead + text.encode("utf-8") + b"\n")
            fh.flush()
            os.fsync(fh.fileno())

    # ------------------------------------------------------------------ reading
    def read(self) -> Tuple[List[Dict[str, Any]], int]:
        """All readable lines, oldest first, and the number of damaged lines skipped."""
        if not os.path.exists(self.index):
            return [], 0
        good, bad = [], 0
        with open(self.index, "rb") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    item = json.loads(raw.decode("utf-8"))
                except (ValueError, UnicodeDecodeError, RecursionError):   # RecursionError: a line of 100000 "["
                    bad += 1
                    continue
                if (isinstance(item, dict) and item.get("kind") in KINDS and isinstance(item.get("run_id"), str)
                        and _RUN_ID.match(item["run_id"]) and _bytes_of(item.get("result_bytes", 0)) is not None):
                    good.append(item)
                else:
                    bad += 1
        return good, bad

    def load_result(self, item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        rel = item.get("result_file")
        if not isinstance(rel, str) or rel != f"history/{item.get('run_id')}.json.gz":
            return None
        try:
            with gzip.open(os.path.join(self.dir, rel), "rb") as fh:
                data = json.loads(fh.read().decode("utf-8"))
        except (OSError, ValueError, EOFError, RecursionError):
            return None
        return data if isinstance(data, dict) else None

    # ------------------------------------------------------------------ pruning
    def prune(self, max_files: Optional[int] = None, max_lines: Optional[int] = None,
              max_bytes: Optional[int] = None, slack: int = SLACK) -> int:
        """Keep the history within its caps. Only files under history/ are ever deleted. Returns files removed."""
        max_files = MAX_FILES if max_files is None else max_files
        max_lines = MAX_LINES if max_lines is None else max_lines
        max_bytes = MAX_BYTES if max_bytes is None else max_bytes
        items, _bad = self.read()
        with_files = [it for it in items if isinstance(it.get("result_file"), str) and it["result_file"]]
        total = sum(_bytes_of(it.get("result_bytes", 0)) or 0 for it in with_files)
        if len(with_files) <= max_files + slack and total <= max_bytes and len(items) <= max_lines + slack:
            return 0
        removed = 0
        while with_files and (len(with_files) > max_files or total > max_bytes):
            it = with_files.pop(0)
            path = os.path.join(self.dir, it["result_file"])
            try:
                inside = os.path.commonpath([os.path.abspath(path), os.path.abspath(self.files)]) == os.path.abspath(self.files)
            except ValueError:                                  # for example another drive on Windows: not inside
                inside = False
            if inside:
                try:
                    os.unlink(path)
                except (FileNotFoundError, ValueError):         # ValueError: a forged name with a null character
                    pass
            total -= _bytes_of(it.get("result_bytes", 0)) or 0
            it["result_file"] = None
            removed += 1
        items = items[-max_lines:]
        fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".tmp-", suffix=".jsonl")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it, separators=(",", ":"), sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.index)
        return removed
