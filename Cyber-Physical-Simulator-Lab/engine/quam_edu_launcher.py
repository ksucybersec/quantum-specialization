#!/usr/bin/env python3
"""QuAM education lab: host-side engine launcher. Python standard library only.

    python3 quam_edu_launcher.py start     import the engine archive if needed, start it
    python3 quam_edu_launcher.py status
    python3 quam_edu_launcher.py stop
    python3 quam_edu_launcher.py selftest  start, run one experiment, stop

Safety: the engine is published only on 127.0.0.1, with a random per-session token.
This tool touches only containers labeled quam-edu=1 and never other Docker workloads.
Docker is called with argument lists (never through a shell).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

say = print  # progress sink; the desktop app replaces this with a UI callback
LABEL = "quam-edu=1"
NAME = "quam-edu-engine"
HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(os.path.expanduser("~"), ".quam-edu", "session.json")


def sh(args, check=True, timeout=600):
    return subprocess.run(args, check=check, capture_output=True, text=True, timeout=timeout)


def arch() -> str:
    m = platform.machine().lower()
    return "arm64" if m in ("arm64", "aarch64") else "amd64"


def docker_endpoint() -> str:
    """The endpoint the docker CLI will really use (DOCKER_HOST overrides the context)."""
    env = os.environ.get("DOCKER_HOST", "").strip()
    if env:
        return env
    r = sh(["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], check=False)
    return r.stdout.strip()


def endpoint_is_local(ep: str) -> bool:
    """unix sockets are local. A Windows named pipe is local only if its server part is '.'
    (npipe:////./pipe/docker_engine); npipe://host/pipe/... reaches another computer."""
    if ep.startswith("unix://"):
        return True
    if ep.startswith("npipe://"):
        parts = ep[len("npipe://"):].replace("\\", "/").strip("/").split("/")
        return len(parts) >= 3 and parts[0] == "." and parts[1].lower() == "pipe"
    return False


def need_docker() -> None:
    try:
        sh(["docker", "--version"], timeout=20)
    except FileNotFoundError:
        raise SystemExit("Docker is not installed. Install Docker Desktop first (see INSTALL.md next to this file, or docs/02-installation.md in the course folder).")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        raise SystemExit("The docker command did not respond. Reinstall or restart Docker Desktop.")
    # Decide where docker points BEFORE sending it anything.
    ep = docker_endpoint()
    if not endpoint_is_local(ep):
        raise SystemExit(f"Docker is pointed at a non-local endpoint ({ep or 'unknown'}). This lab "
                         "only runs on your own computer's Docker, not a remote one.")
    try:
        sh(["docker", "version", "--format", "{{.Server.Version}}"], timeout=20)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        raise SystemExit("Docker is installed but not running. Open Docker Desktop, wait until it "
                         "says it is running, then try again.")


def is_distributed_pack() -> bool:
    """True when SHA256SUMS exists: this is a course pack, so only files in its verified inventory may be used."""
    return os.path.exists(os.path.join(HERE, "SHA256SUMS"))


def inventory() -> set:
    sums = os.path.join(HERE, "SHA256SUMS")
    names = set()
    if os.path.exists(sums):
        for line in open(sums):
            if line.strip():
                names.add(line.strip().partition("  ")[2].lstrip("*").lstrip("./"))
    return names


def assert_in_inventory(archive: str) -> None:
    """In a course pack the archive, its checksum and its manifest must sit directly in the pack and be listed in SHA256SUMS."""
    if not is_distributed_pack():
        return
    stem = os.path.basename(archive)[:-len(".tar.gz")]
    need = {os.path.basename(archive), os.path.basename(archive) + ".sha256", f"manifest-{stem}.json"}
    inv = inventory()
    if os.path.dirname(os.path.abspath(archive)) != os.path.abspath(HERE) or not need <= inv:
        raise SystemExit("The engine archive is not part of this course pack's verified file list. Re-download the pack.")


def find_archive(profile: str = "core") -> str:
    name = "quam-edu" if profile == "core" else "quam-edu-full"
    pat = f"{name}-[0-9]*-{arch()}.tar.gz"
    if is_distributed_pack():                         # a course pack: never look outside the verified folder
        hits = sorted(glob.glob(os.path.join(HERE, pat)))
    else:                                             # developer checkout
        hits = sorted(glob.glob(os.path.join(HERE, "dist", pat))) or sorted(glob.glob(os.path.join(HERE, pat)))
    if not hits:
        raise SystemExit(f"No engine archive for {arch()} found next to this launcher. "
                         "Re-download the course pack for your computer type.")
    return hits[-1]


def verify_archive(path: str, man: dict) -> None:
    sha = path + ".sha256"
    if not os.path.exists(sha):
        raise SystemExit("Missing checksum file next to the archive; re-download the course pack.")
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    want = open(sha).read().split()[0]
    if h.hexdigest() != want or h.hexdigest() != man["archive_sha256"]:
        raise SystemExit("The engine archive is damaged (checksum mismatch). Re-download it.")


SCHEMA_VERSION = 1


def verify_pack() -> list:
    """Check every file in this pack against SHA256SUMS. Returns a list of problems (empty = intact).

    Detects accidental or deliberate edits, deletions and extra files in the pack folder. It cannot
    stop someone who rewrites SHA256SUMS too; the signed desktop app closes that gap (see IT_NOTES.md)."""
    import hashlib
    sums = os.path.join(HERE, "SHA256SUMS")
    if not os.path.exists(sums) and os.environ.get("QUAM_EDU_DEV") == "1":
        return []  # developer checkout, not a distributed pack
    if not os.path.exists(sums):
        return ["SHA256SUMS is missing (this does not look like an intact course pack)"]
    problems, listed = [], set()
    for line in open(sums):
        if not line.strip():
            continue
        digest, _, name = line.strip().partition("  ")
        name = name.lstrip("*").lstrip("./")
        listed.add(name)
        path = os.path.join(HERE, name)
        if not os.path.exists(path):
            problems.append(f"missing: {name}")
            continue
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            problems.append(f"changed: {name}")
    for f in os.listdir(HERE):
        if f not in listed and f not in ("SHA256SUMS", "__pycache__") and not f.startswith("."):
            problems.append(f"unexpected extra file: {f}")       # includes a stray dist/ folder in a course pack
    return problems


def pack_files() -> list:
    return [os.path.join(HERE, f) for f in os.listdir(HERE)
            if os.path.isfile(os.path.join(HERE, f))]


def set_pack_readonly(readonly: bool) -> int:
    """Make the pack's files read-only (or writable again). Returns how many were changed."""
    import stat
    n = 0
    for path in pack_files():
        mode = os.stat(path).st_mode
        new = mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH) if readonly else mode | stat.S_IWUSR
        if new != mode:
            os.chmod(path, new)
            n += 1
    return n


def load_manifest(archive: str) -> dict:
    stem = os.path.basename(archive)[:-len(".tar.gz")]
    path = os.path.join(os.path.dirname(archive), f"manifest-{stem}.json")
    if not os.path.exists(path):
        raise SystemExit("Missing manifest file next to the archive; re-download the course pack.")
    m = json.load(open(path))
    missing = [key for key in MANIFEST_KEYS if key not in m]
    if missing:
        raise SystemExit(f"Manifest is incomplete (missing {missing[0]}); re-download the course pack.")
    if m["arch"] != arch():
        raise SystemExit(f"This archive is for {m['arch']} but your computer is {arch()}.")
    bad = manifest_problems(m)
    if bad:
        raise SystemExit("The manifest is not valid (" + "; ".join(bad) + "); re-download the course pack.")
    return m


MANIFEST_KEYS = ("engine_version", "arch", "image_id", "source_digest", "profile", "archive_sha256")


def manifest_problems(m: dict, want_arch: str = None) -> list:
    """The manifest contract, shared with tools/assemble_advisor.py: required keys, their shapes, and (digest
    scheme 2) a consistent engine identity. ``want_arch`` checks the architecture too."""
    if not isinstance(m, dict):
        return ["the manifest is not a JSON object"]
    p = [f"missing {k}" for k in MANIFEST_KEYS if k not in m]
    if p:
        return p
    hexd = set("0123456789abcdef")
    iid = m["image_id"]
    if not (isinstance(iid, str) and iid.startswith("sha256:") and len(iid) == 71 and set(iid[7:]) <= hexd):
        p.append("image_id is not a sha256 image id")
    ash = m["archive_sha256"]
    if not (isinstance(ash, str) and len(ash) == 64 and set(ash) <= hexd):
        p.append("archive_sha256 is not a sha256")
    if m["arch"] not in ("arm64", "amd64") or (want_arch is not None and m["arch"] != want_arch):
        p.append(f"architecture {m['arch']!r} is not {want_arch or 'arm64 or amd64'}")
    if m["profile"] not in ("core", "full"):
        p.append(f"unknown profile {m['profile']!r}")
    if not isinstance(m["engine_version"], str) or not m["engine_version"]:
        p.append("engine_version is missing")
    return p + identity_problems(m)


def health_problems(h: dict, man: dict) -> list:
    """What the running engine reports must match its manifest. For digest scheme 2 the reported identity is first
    validated on its own (so 2.0 or true never pass for the integer 2), then compared field by field, types included."""
    p = []
    if h.get("source_digest") != man["source_digest"]:
        p.append("engine source digest differs from the manifest")
    if "digest_scheme" in man:
        reported = {k: h[k] for k in IDENTITY_FIELDS if k in h}
        if "digest_scheme" not in reported:
            p.append("the engine reports no digest_scheme")
        p += [f"reported identity: {x}" for x in identity_problems(reported)]
        for key in IDENTITY_FIELDS:
            if type(h.get(key)) is not type(man[key]) or h.get(key) != man[key]:
                p.append(f"engine {key} differs from the manifest")
    return p


IDENTITY_FIELDS = ("source_digest", "digest_scheme", "education_source_sha256", "research_commit",
                   "research_content_sha256")


def identity_problems(m: dict) -> list:
    """Digest scheme 2 (engine 2.1.1 and later): five identity fields that must agree with each other. A manifest
    without ``digest_scheme`` (engine 2.1.0 and older) keeps the older checks only. The rule is the same as
    cps_engine.identity, restated because the launcher runs with the standard library alone."""
    if "digest_scheme" not in m:
        return []
    hexd = set("0123456789abcdef")
    ok = lambda v, n: isinstance(v, str) and len(v) == n and set(v) <= hexd  # noqa: E731
    p = []
    if type(m.get("digest_scheme")) is not int or m.get("digest_scheme") != 2:
        p.append(f"unknown digest scheme {m.get('digest_scheme')!r}")
    for key, n in (("source_digest", 64), ("education_source_sha256", 64), ("research_commit", 40),
                   ("research_content_sha256", 64)):
        if not ok(m.get(key), n):
            p.append(f"{key} is missing or malformed")
    if not p:
        import hashlib
        text = ("cps-lab-source-digest-scheme-2\n"
                f"education_source_sha256={m['education_source_sha256']}\n"
                f"research_commit={m['research_commit']}\n"
                "research_prefix=quam_v2/quam/\n"
                f"research_content_sha256={m['research_content_sha256']}\n")
        if hashlib.sha256(text.encode()).hexdigest() != m["source_digest"]:
            p.append("source_digest does not combine the four identity fields")
    return p


def image_tag_for(path: str) -> str:
    stem = os.path.basename(path)[:-len(".tar.gz")]  # quam-edu[-full]-2.1.0-arm64
    name, ver, arch_ = stem.rsplit("-", 2)
    return f"{name}:{ver}-{arch_}"


def image_matches(tag: str, man: dict) -> bool:
    r = sh(["docker", "image", "inspect", tag, "--format", "{{.Id}} {{.Architecture}}"], check=False)
    if r.returncode != 0:
        return False
    img_id, _, img_arch = r.stdout.strip().partition(" ")
    want_arch = "arm64" if man["arch"] == "arm64" else "amd64"
    return img_id == man["image_id"] and img_arch == want_arch


def ensure_image(path: str, man: dict) -> str:
    tag = image_tag_for(path)
    verify_archive(path, man)  # always: a tag name alone proves nothing
    if image_matches(tag, man):
        return tag
    if sh(["docker", "image", "inspect", tag], check=False).returncode == 0:
        say("An image with the lab's name but different contents was found; replacing it.")
        sh(["docker", "rmi", "-f", tag], check=False)
    say(f"Importing {os.path.basename(path)} (one time, a minute or two)...")
    sh(["docker", "load", "-i", path], timeout=1800)
    if not image_matches(tag, man):
        raise SystemExit("The imported engine does not match its manifest (wrong image id or "
                         "architecture). Re-download the course pack.")
    return tag


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(method, url, token=None, body=None, timeout=10):
    req = urllib.request.Request(url, method=method,
                                 data=json.dumps(body).encode() if body is not None else None)
    if token:
        req.add_header("Authorization", "Bearer " + token)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def stop() -> None:
    ids = sh(["docker", "ps", "-aq", "--filter", f"label={LABEL}"]).stdout.split()
    if ids:
        sh(["docker", "rm", "-f", *ids])
    if os.path.exists(STATE):
        os.remove(STATE)


def start(profile: str = "core") -> dict:
    say("Checking Docker...")
    need_docker()
    say("Checking the course pack...")
    bad = verify_pack()
    if bad:
        raise SystemExit("This course pack has been changed or is incomplete:\n  " + "\n  ".join(bad[:10])
                         + "\nRe-download the pack (or run: python3 quam_edu_launcher.py verify).")
    archive = find_archive(profile)
    assert_in_inventory(archive)
    man = load_manifest(archive)
    say("Checking the lab engine image...")
    tag = ensure_image(archive, man)
    stop()  # only our labeled containers
    say("Starting the lab engine...")
    token, port = secrets.token_urlsafe(24), free_port()
    sh(["docker", "run", "-d", "--name", NAME, "--label", LABEL, "--user", "10001:10001",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m", "--restart", "no",
        "-p", f"127.0.0.1:{port}:8765", "-e", f"QUAM_EDU_TOKEN={token}", "-e", f"QUAM_EDU_IMAGE_ID={man['image_id']}",
        "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--memory", "1g", "--pids-limit", "256", tag])
    base = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            s, h = http("GET", base + "/v1/health", timeout=2)
            if s == 200:
                break
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(0.5)
    else:
        logs = sh(["docker", "logs", NAME], check=False).stdout[-500:]
        stop()
        raise SystemExit("The engine did not start in 30 seconds.\n" + logs)
    problems = []
    running = sh(["docker", "inspect", NAME, "--format",
                  "{{.Image}} {{.HostConfig.ReadonlyRootfs}} {{len .Mounts}}"], check=False).stdout.split()
    if running[:1] != [man["image_id"]]:
        problems.append("the running container is not the verified image")
    if running[1:2] != ["true"]:
        problems.append("the container filesystem is not read-only")
    if running[2:3] != ["0"]:
        problems.append("the container has unexpected mounted folders")
    if h.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema {h.get('schema_version')} (need {SCHEMA_VERSION})")
    if h.get("engine_version") != man["engine_version"]:
        problems.append(f"engine {h.get('engine_version')} (manifest {man['engine_version']})")
    problems += health_problems(h, man)
    if (h.get("image") or {}).get("image_id") != man["image_id"]:
        problems.append("engine reports a different image id")
    if (h.get("image") or {}).get("profile") != man["profile"]:
        problems.append("engine reports a different profile")
    if problems:
        stop()
        raise SystemExit("The running engine does not match this course pack: " + "; ".join(problems))
    info = {"base_url": base, "token": token, "engine_version": h["engine_version"],
            "schema_version": h["schema_version"], **{k: h[k] for k in IDENTITY_FIELDS if k in h}}
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    fd = os.open(STATE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(info, fh)
    return info


def load_state() -> dict:
    if not os.path.exists(STATE):
        raise SystemExit("The engine is not running. Run: python3 quam_edu_launcher.py start")
    return json.load(open(STATE))


def selftest(profile: str = "core") -> None:
    info = start(profile)
    try:
        body = {"schema_version": 1, "lesson_id": "trial", "experiment_id": "lab.qkd.qber_scan",
                "preset_version": "1", "params": {"protocol": "bb84", "qbers": [0.0, 0.05, 0.1]},
                "seed": 7, "mode": "live"}
        s, j = http("POST", info["base_url"] + "/v1/jobs", info["token"], body)
        assert s == 202, (s, j)
        for _ in range(100):
            _, v = http("GET", f"{info['base_url']}/v1/jobs/{j['job_id']}", info["token"])
            if v["state"] != "running":
                break
            time.sleep(0.1)
        assert v["state"] == "done", v
        rows = v["result"]["data"]["rows"]
        print("ok: engine", info["engine_version"], "answered; secret fraction at 5% QBER =",
              round(rows[1]["secret_fraction"], 4))
        assert 0.38 < rows[1]["secret_fraction"] < 0.39
    finally:
        stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["start", "status", "stop", "selftest", "verify", "lock", "unlock"])
    ap.add_argument("--profile", choices=["core", "full"], default="core",
                    help="core = small analytic engine; full = also the power solver")
    a = ap.parse_args()
    if a.cmd == "start":
        info = start(a.profile)
        print(f"Engine {info['engine_version']} running at {info['base_url']} (local only).")
    elif a.cmd == "verify":
        bad = verify_pack()
        print("Pack is intact." if not bad else "PROBLEMS FOUND:\n  " + "\n  ".join(bad))
        raise SystemExit(0 if not bad else 1)
    elif a.cmd == "lock":
        print(f"Made {set_pack_readonly(True)} file(s) read-only. Student work is saved elsewhere.")
    elif a.cmd == "unlock":
        print(f"Made {set_pack_readonly(False)} file(s) writable again.")
    elif a.cmd == "status":
        need_docker()
        st = load_state()
        s, h = http("GET", st["base_url"] + "/v1/health")
        print("running" if s == 200 else "not healthy", h)
    elif a.cmd == "stop":
        need_docker()
        stop()
        print("Engine stopped.")
    else:
        need_docker()
        selftest(a.profile)


if __name__ == "__main__":
    main()
