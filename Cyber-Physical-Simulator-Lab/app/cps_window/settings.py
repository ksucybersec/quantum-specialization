"""The window's own preferences (appearance, colors and text size) for this computer, kept apart from every record.
No Qt here.

``settings.json`` holds ``{"version": 2, "appearance": "light" | "dark", "colors": "standard" | "distinct",
"text_pt": 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24}`` and, only when the student chose it, ``"reduce_motion": true`` (the 3.3
Stepper then shows each step at once; absent means false and the key is then never written). A version-1 file (no text size) still loads, with 14 pt, and is
not rewritten until a choice changes. A missing, unreadable or damaged file, or an unknown value, falls back to the
defaults (light, standard, 14 pt), so preferences can never stop the window from opening; a future version is not
guessed at. Saving writes all three choices atomically; if it cannot be written, the live choice stays and the caller
is told that it will not be remembered. Deleting the file resets every choice. An older window (2.1.x) reading a
version-2 file falls back to its defaults.
"""
from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, Optional, Tuple

SETTINGS_VERSION = 2
FILE_NAME = "settings.json"
APPEARANCES = ("light", "dark")
COLOR_SETS = ("standard", "distinct")
TEXT_SIZES = (10, 12, 14, 16, 18, 20, 22, 24)
DEFAULTS: Dict[str, Any] = {"appearance": "light", "colors": "standard", "text_pt": 14}
_ALLOWED = {"appearance": APPEARANCES, "colors": COLOR_SETS}


class Settings:
    def __init__(self, directory: str):
        self.dir = directory
        self.path = os.path.join(directory, FILE_NAME)

    def load(self) -> Tuple[Dict[str, Any], bool]:
        """(preferences, damaged). ``damaged`` is True when a file existed but something in it had to be ignored."""
        prefs = dict(DEFAULTS)
        if not os.path.exists(self.path):
            return prefs, False
        try:
            with open(self.path, encoding="utf-8") as fh:
                raw = json.load(fh)
        except (OSError, ValueError, UnicodeDecodeError, RecursionError):   # RecursionError: 100000 "["
            return prefs, True
        ver = raw.get("version") if isinstance(raw, dict) else None
        if type(ver) is not int or ver not in (1, 2):  # True and 1.0 equal 1 in Python; they are not version 1
            return prefs, True                        # another (for example a future) format: never guess its fields
        damaged = False
        for key, allowed in _ALLOWED.items():
            v = raw.get(key)
            if isinstance(v, str) and v in allowed:
                prefs[key] = v
            elif key in raw:
                damaged = True
        if ver == 2 and "reduce_motion" in raw:
            if raw["reduce_motion"] is True:
                prefs["reduce_motion"] = True         # only a real true; the key is absent when off
            elif raw["reduce_motion"] is not False:
                damaged = True
        if ver == 2 and "text_pt" in raw:
            v = raw["text_pt"]
            if type(v) is int and v in TEXT_SIZES:    # not True, 14.0 or "14"
                prefs["text_pt"] = v
            else:
                damaged = True
        return prefs, damaged

    def save(self, prefs: Dict[str, Any]) -> Optional[str]:
        """Write all three choices; None on success, else a short reason. Unknown values are refused, not written."""
        out: Dict[str, Any] = {"version": SETTINGS_VERSION}
        for key, allowed in _ALLOWED.items():
            v = prefs.get(key, DEFAULTS[key])
            if v not in allowed:
                return f"unknown {key} {v!r}"
            out[key] = v
        pt = prefs.get("text_pt", DEFAULTS["text_pt"])
        if type(pt) is not int or pt not in TEXT_SIZES:
            return f"unknown text size {pt!r}"
        out["text_pt"] = pt
        rm = prefs.get("reduce_motion", False)
        if type(rm) is not bool:
            return f"unknown reduce motion {rm!r}"
        if rm:
            out["reduce_motion"] = True
        tmp = None
        try:
            os.makedirs(self.dir, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".tmp-", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
            tmp = None
            return None
        except OSError as e:
            return str(e) or e.__class__.__name__
        finally:
            if tmp and os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass


__all__ = ["SETTINGS_VERSION", "FILE_NAME", "APPEARANCES", "COLOR_SETS", "TEXT_SIZES", "DEFAULTS", "Settings"]
