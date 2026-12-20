"""Starts and stops the lab engine for the window. No Qt here.

Normal (student) mode drives Docker through the pack's ``quam_edu_launcher.py``.
Developer mode (``QUAM_DESKTOP_ENGINE=inprocess``) runs the same service in this process, so the
window can be exercised and screenshotted without Docker. It is never the student path.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import secrets
import threading
from typing import Any, Callable, Dict, List, Optional

from cps_window.client import EngineClient, EngineError

Progress = Callable[[str], None]


class EngineStartError(Exception):
    """A message a student can act on (not a traceback)."""


def _pack_dir(here: Optional[str] = None) -> str:
    """Where quam_edu_launcher.py lives: QUAM_EDU_PACK, else beside the app, else the repo checkout, else the delivered
    folder's engine/. A candidate counts only if it holds the launcher; among those, one with SHA256SUMS (a course pack)
    wins over one without, so a launch from the source tree still finds the checked pack in engine/."""
    env = os.environ.get("QUAM_EDU_PACK")
    if env and os.path.exists(os.path.join(env, "quam_edu_launcher.py")):
        return env
    here = here or os.path.dirname(os.path.abspath(__file__))   # <folder>/app/cps_window or <repo>/window/src/cps_window
    found: List[str] = []
    for cand in (os.path.join(here, "..", ".."),
                 os.path.join(here, "..", "..", "..", "packaging", "edu"),
                 os.path.join(here, "..", "..", "engine"),             # <folder>/engine, from <folder>/app/cps_window
                 os.path.join(here, "..", "..", "..", "..", "engine")):   # <folder>/engine, from <folder>/source/window/src/cps_window
        cand = os.path.abspath(cand)
        if cand not in found and os.path.exists(os.path.join(cand, "quam_edu_launcher.py")):
            found.append(cand)
    for cand in found:
        if os.path.exists(os.path.join(cand, "SHA256SUMS")):
            return cand
    if found:
        return found[0]
    raise EngineStartError("Cannot find the lab engine launcher next to the app. "
                           "Re-install the course pack.")


def _load_launcher():
    path = os.path.join(_pack_dir(), "quam_edu_launcher.py")
    spec = importlib.util.spec_from_file_location("quam_edu_launcher", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IDENTITY_FIELDS = ("source_digest", "digest_scheme", "education_source_sha256", "research_commit",
                   "research_content_sha256")
_HEX = set("0123456789abcdef")


def _hex(value: Any, n: int) -> bool:
    return isinstance(value, str) and len(value) == n and set(value) <= _HEX


def identity_problems(h: Dict[str, Any]) -> List[str]:
    """Check an engine's scheme-2 identity (health or result). The same rule as cps_engine.identity, restated here
    because the student window ships without the engine's code. An engine without ``digest_scheme`` (2.1.0 and
    older) only has a ``source_digest``."""
    if "digest_scheme" not in h:
        return [] if _hex(h.get("source_digest"), 64) else ["the engine reports no code digest"]
    p: List[str] = []
    if type(h.get("digest_scheme")) is not int or h.get("digest_scheme") != 2:
        p.append(f"unknown digest scheme {h.get('digest_scheme')!r}")
    for key, n in (("source_digest", 64), ("education_source_sha256", 64), ("research_commit", 40),
                   ("research_content_sha256", 64)):
        if not _hex(h.get(key), n):
            p.append(f"{key} is missing or malformed")
    if not p:
        text = ("cps-lab-source-digest-scheme-2\n"
                f"education_source_sha256={h['education_source_sha256']}\n"
                f"research_commit={h['research_commit']}\n"
                "research_prefix=quam_v2/quam/\n"
                f"research_content_sha256={h['research_content_sha256']}\n")
        if hashlib.sha256(text.encode()).hexdigest() != h["source_digest"]:
            p.append("source_digest does not combine the engine's education and research identity")
    return p


def identity_of(h: Dict[str, Any]) -> Dict[str, Any]:
    return {k: h[k] for k in IDENTITY_FIELDS if k in h}


def same_identity(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Equal field by field AND type by type (in Python 2.0 == 2 and True == 1; an identity must not match that way)."""
    return set(a) == set(b) and all(type(a[k]) is type(b[k]) and a[k] == b[k] for k in a)


class EngineManager:
    def __init__(self, profile: str = "core"):
        self.profile = profile
        self.mode = "inprocess" if os.environ.get("QUAM_DESKTOP_ENGINE") == "inprocess" else "docker"
        self.client: Optional[EngineClient] = None
        self.info: Dict[str, Any] = {}
        self._server = None
        self._launcher = None

    def start(self, progress: Progress = lambda m: None) -> EngineClient:
        if self.mode == "inprocess":
            return self._start_inprocess(progress)
        try:
            self._launcher = L = _load_launcher()
            L.say = progress
            info = L.start(self.profile)
        except SystemExit as e:  # the launcher reports problems as student-readable text
            raise EngineStartError(str(e) or "The lab engine could not start.") from None
        except Exception as e:  # noqa: BLE001
            raise EngineStartError(f"The lab engine could not start ({type(e).__name__}: {e}).") from None
        self.info = info
        self.client = EngineClient(info["base_url"], info["token"])
        return self.client

    def _start_inprocess(self, progress: Progress) -> EngineClient:
        from cps_engine.service import make_server
        progress("Starting the developer engine (in-process)...")
        token = secrets.token_urlsafe(16)
        self._server = make_server("127.0.0.1", 0, token)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{self._server.server_address[1]}"
        self.client = EngineClient(base, token)
        h = self.client.health()
        self.info = {"base_url": base, "token": token, "engine_version": h["engine_version"],
                     "schema_version": h["schema_version"], **identity_of(h)}
        return self.client

    def stop(self) -> None:
        try:
            if self.mode == "inprocess":
                if self._server is not None:
                    self._server.shutdown()
                    self._server.server_close()
            elif self._launcher is not None:
                self._launcher.stop()
        finally:
            self.client = None
            self._server = None

    def check_handshake(self) -> None:
        """Refuse an engine this window cannot talk to."""
        try:
            h = self.client.health()
        except EngineError as e:
            raise EngineStartError(e.message) from None
        if h.get("schema_version") != 1:
            raise EngineStartError(f"The lab engine speaks version {h.get('schema_version')}, but this "
                                   "window needs version 1. Re-install the matching course pack.")
        bad = identity_problems(h)
        if bad:
            raise EngineStartError("The lab engine cannot say which code it runs (" + "; ".join(bad) + "). "
                                   "Re-install the course pack.")
        known = identity_of(self.info)
        if known and not same_identity(known, identity_of(h)):
            raise EngineStartError("The lab engine that answered is not the one that was started. "
                                   "Close the window and open it again.")
        self.info.update(identity_of(h))
