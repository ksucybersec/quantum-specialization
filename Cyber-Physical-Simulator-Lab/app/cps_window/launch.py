"""Which lab a launch opens, which data folder it uses, and the one-window-per-folder lock. No Qt here.

The launchers (``run_lab1`` to ``run_lab5`` and ``run_capstone``) each pass one fixed selector, ``--lab labN`` or ``--lab capstone``, to the
shared runner, which passes it on to ``python -m cps_window``. A bare ``python -m cps_window`` (and a bare shared runner)
opens Lab 1. The selector is read here, before Qt sees any argument; an unknown, repeated, conflicting or unsupported
selector is an error and the program exits with a nonzero status without opening a window. The data folder is, in order,
``--data-dir``, ``CPS_LAB_DATA``, ``QUAM_LAB_DATA``, then the platform default.
"""
from __future__ import annotations

import contextlib
import dataclasses
import os
import shutil
import subprocess
from typing import Any, Dict, List, Optional

from cps_window import gated, policy

DEFAULT_LAB = "lab1"
GUI_LOCK = "gui.lock"


class LaunchError(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class Selection:
    lab: str
    data_dir: Optional[str] = None


def parse_args(argv: List[str]) -> Selection:
    """Read ``--lab labN`` and ``--data-dir PATH`` (each at most once). Anything else raises LaunchError."""
    lab: Optional[str] = None
    data_dir: Optional[str] = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        name, eq, val = arg.partition("=")
        if name not in ("--lab", "--data-dir"):
            raise LaunchError(f"Unknown option {arg!r}. Use --lab lab1..lab5 or capstone and optionally --data-dir PATH.")
        if not eq:
            i += 1
            if i >= len(argv):
                raise LaunchError(f"{name} needs a value.")
            val = argv[i]
        if name == "--lab":
            if lab is not None:
                raise LaunchError("--lab was given more than once; a launcher opens exactly one lab.")
            if val not in policy.LABS:
                raise LaunchError(f"{val!r} is not a lab this window can open. Choose one of: "
                                  + ", ".join(policy.STUDENT_LABS) + ".")
            lab = val
        else:
            if data_dir is not None:
                raise LaunchError("--data-dir was given more than once.")
            if not val:
                raise LaunchError("--data-dir needs a folder.")
            data_dir = val
        i += 1
    return Selection(lab or DEFAULT_LAB, data_dir)


def resolve_root(cli_dir: Optional[str] = None, environ: Optional[Dict[str, str]] = None) -> str:
    """--data-dir, then CPS_LAB_DATA, then QUAM_LAB_DATA, then the platform default (``progress.data_dir``)."""
    from cps_window import progress
    env = os.environ if environ is None else environ
    for cand in (cli_dir, env.get("CPS_LAB_DATA"), env.get("QUAM_LAB_DATA")):
        if cand:
            os.makedirs(cand, exist_ok=True)
            return os.path.abspath(cand)
    if environ is not None:
        saved = {k: os.environ.pop(k, None) for k in ("CPS_LAB_DATA", "QUAM_LAB_DATA")}
        try:
            return progress.data_dir()
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v
    return progress.data_dir()


class GuiBusy(Exception):
    pass


@contextlib.contextmanager
def gui_lock(root: str):
    """One lab window per data folder: the window owns the shared engine. Raises GuiBusy if another one holds it."""
    path = os.path.join(root, gated.GATED_DIR, GUI_LOCK)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, "a+b")
    try:
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise GuiBusy("Another lab window is already open on this computer's lab data. Close it first (one lab "
                          "window at a time shares the lab engine).") from None
        yield
    finally:
        fh.close()                                            # closing releases the lock


def docker_preflight() -> Optional[str]:
    """None when Docker answers, else the message to show. Runs only after admission, never for a locked lab."""
    if shutil.which("docker") is None:
        return "Docker is not installed. Install Docker Desktop (docker.com), open it once, then open the lab again."
    try:
        r = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        r = None
    if r is None or r.returncode != 0:
        return ("Docker is installed but not running. Open Docker Desktop, wait until it says it is running, then "
                "retry.")
    return None


__all__ = ["Selection", "LaunchError", "GuiBusy", "DEFAULT_LAB", "parse_args", "resolve_root", "gui_lock",
           "docker_preflight"]
