"""Blocking client for the education engine's loopback JSON API. Standard library only."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional

SCHEMA_VERSION = 1
MAX_RESPONSE_BYTES = 4 * 1024 * 1024        # the engine never sends a larger body; anything bigger is refused unread


class EngineError(Exception):
    """The engine refused or failed a request; ``code`` is its stable reason."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class EngineClient:
    def __init__(self, base_url: str, token: str, timeout: float = 10.0):
        self.base_url, self.token, self.timeout = base_url.rstrip("/"), token, timeout

    def _call(self, method: str, path: str, body: Optional[dict] = None) -> Dict[str, Any]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base_url + path, data=data, method=method)
        req.add_header("Authorization", "Bearer " + self.token)
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = r.read(MAX_RESPONSE_BYTES + 1)
            if len(data) > MAX_RESPONSE_BYTES:
                raise EngineError("result_too_large", "the lab engine sent more data than this window accepts")
            return json.loads(data)
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read())["error"]
            except Exception:  # noqa: BLE001
                err = {"code": "http_error", "message": f"engine answered HTTP {e.code}"}
            raise EngineError(err.get("code", "http_error"), err.get("message", "")) from None
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise EngineError("unreachable", f"cannot reach the lab engine ({e})") from None

    def health(self) -> Dict[str, Any]:
        return self._call("GET", "/v1/health")

    def capabilities(self) -> Dict[str, Any]:
        return self._call("GET", "/v1/capabilities")

    def submit(self, lesson_id: str, experiment_id: str, params: Dict[str, Any], seed: int,
               preset_version: str = "1") -> str:
        out = self._call("POST", "/v1/jobs", {
            "schema_version": SCHEMA_VERSION, "lesson_id": lesson_id,
            "experiment_id": experiment_id, "preset_version": preset_version,
            "params": params, "seed": seed, "mode": "live"})
        return out["job_id"]

    def status(self, job_id: str) -> Dict[str, Any]:
        return self._call("GET", f"/v1/jobs/{job_id}")

    def cancel(self, job_id: str) -> Dict[str, Any]:
        return self._call("DELETE", f"/v1/jobs/{job_id}")

    def run(self, lesson_id: str, experiment_id: str, params: Dict[str, Any], seed: int,
            should_cancel: Callable[[], bool] = lambda: False, poll_s: float = 0.1,
            max_s: float = 130.0) -> Dict[str, Any]:
        """Submit and wait. Returns the final job view; a cancelled job has no result."""
        job_id = self.submit(lesson_id, experiment_id, params, seed)
        end = time.time() + max_s
        view: Dict[str, Any] = {}
        while time.time() < end:
            if should_cancel():
                view = self.cancel(job_id)
                break
            view = self.status(job_id)
            if view["state"] != "running":
                break
            time.sleep(poll_s)
        else:
            view = self.cancel(job_id)
        view["submitted_job_id"] = job_id            # the window binds the result to the job it actually sent
        return view
