"""The approved assessment manifest: which lab content may issue course credit. Pure Python, no Qt.

Credit rests on what a stage asks the engine to run and what a quiz asks and accepts as correct. Wording around them can
change without touching credit, so the digests below cover only the assessment-relevant fields: for a stage, its id,
status, engine lesson and operation, preset, seed, feature needs, every parameter's name, type, range, default and choices,
its setups A and B, and the kind of evidence its credit needs (``credit_evidence``, when it has one); for a quiz, its version, pass mark and every question's id, slot, kind, experiment, prompt,
options, answer key, setup references and derivation. Titles, summaries, hints, units, option labels, explanations and
inspection hints are display only and are left out. A pack from the user's content folder is never authoritative just
because its content_version is higher: it issues credit only when its digests equal the shipped manifest's, otherwise the
shipped pack of that lab is used (see ``approved_packs``).

``assessment_manifest.json`` (next to this file) is generated from the shipped packs by
``python -m cps_window.assessment build`` and is checked by ``_selftest_gated``.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

MANIFEST_SCHEMA = "assessment-manifest-v1"
MANIFEST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assessment_manifest.json")

_PARAM_KEYS = ("name", "type", "min", "max", "default", "choices", "choices_from")
_QUESTION_KEYS = ("id", "slot", "kind", "experiment", "prompt", "options", "answer", "setups", "setup_ref", "derive")


def canonical(obj: Any) -> bytes:
    """Canonical JSON bytes: sorted keys, no spaces, ASCII, no NaN."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def digest_of(obj: Any) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def ready_stages(pack: Optional[Dict[str, Any]]) -> List[str]:
    """The ready experiment ids of a pack in pack order (the stage sequence; a planned experiment is not a stage)."""
    return [e["id"] for e in (pack or {}).get("experiments", []) if e.get("status") == "ready"]


def stage_projection(ex: Dict[str, Any]) -> Dict[str, Any]:
    setups = [{"id": s.get("id"), "setup": s.get("setup")} for s in (ex.get("activity") or {}).get("setups", [])]
    out = {"id": ex.get("id"), "status": ex.get("status"), "lesson_id": ex.get("lesson_id"),
            "engine_experiment": ex.get("engine_experiment"), "preset_version": ex.get("preset_version", "1"),
            "seed": ex.get("seed"), "requires_engine_features": ex.get("requires_engine_features", []),
            "requires_window_features": ex.get("requires_window_features", []),
            "params": [{k: p[k] for k in _PARAM_KEYS if k in p} for p in ex.get("params", [])], "setups": setups}
    if "credit_evidence" in ex:                    # a stage that needs worksheet evidence: the requirement is part of its digest
        out["credit_evidence"] = ex["credit_evidence"]
    return out


def stage_digest(ex: Dict[str, Any]) -> str:
    return digest_of(stage_projection(ex))


def quiz_projection(quiz: Dict[str, Any]) -> Dict[str, Any]:
    return {"version": quiz.get("version"), "pass_pct": quiz.get("pass_pct"),
            "questions": [{k: q[k] for k in _QUESTION_KEYS if k in q} for q in quiz.get("questions", [])]}


def quiz_digest(quiz: Dict[str, Any]) -> str:
    return digest_of(quiz_projection(quiz))


def stage_chain(pack: Dict[str, Any]) -> Dict[str, Tuple[str, str]]:
    """{stage id: (stage digest, sequence digest)} for the ready stages in pack order. The sequence digest of a stage
    covers it and every earlier ready stage, so a change to an earlier stage also changes every later one."""
    out: Dict[str, Tuple[str, str]] = {}
    chain: List[List[str]] = []
    for ex in pack.get("experiments", []):
        if ex.get("status") != "ready":
            continue
        d = stage_digest(ex)
        chain.append([ex["id"], d])
        out[ex["id"]] = (d, digest_of({"lab": pack.get("lab"), "chain": chain}))
    return out


def pack_entry(pack: Dict[str, Any]) -> Dict[str, Any]:
    chain = stage_chain(pack)
    quiz = pack.get("quiz")
    return {"content_version": pack.get("content_version"),
            "stages": [{"id": sid, "digest": d, "sequence": s} for sid, (d, s) in chain.items()],
            "quiz": {"digest": quiz_digest(quiz), "pass_pct": quiz.get("pass_pct"), "version": quiz.get("version")}
            if quiz else None}


def build_manifest(packs: Dict[str, Dict[str, Any]], labs: Tuple[str, ...]) -> Dict[str, Any]:
    return {"schema": MANIFEST_SCHEMA, "labs": {lab: pack_entry(packs[lab]) for lab in labs}}


def load_manifest(path: Optional[str] = None) -> Dict[str, Any]:
    """The shipped manifest. Raises ValueError when it is missing or malformed (the caller then issues no credit)."""
    try:
        with open(path or MANIFEST_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError, RecursionError) as e:
        raise ValueError(f"the assessment manifest could not be read ({e})") from None
    if not (isinstance(data, dict) and data.get("schema") == MANIFEST_SCHEMA and isinstance(data.get("labs"), dict)):
        raise ValueError("the assessment manifest is not in the expected format")
    return data


def pack_matches(pack: Dict[str, Any], manifest: Dict[str, Any]) -> Tuple[bool, str]:
    """True when the pack's stage sequence and quiz digests equal the manifest's entry for its lab."""
    want = (manifest.get("labs") or {}).get(pack.get("lab"))
    if not isinstance(want, dict):
        return False, "this lab is not in the approved assessment manifest"
    have = pack_entry(pack)
    if have["stages"] != want.get("stages"):
        return False, "its experiments differ from the approved ones"
    if (have["quiz"] or {}).get("digest") != (want.get("quiz") or {}).get("digest"):
        return False, "its quiz differs from the approved one"
    return True, "ok"


def approved_packs(packs: Dict[str, Dict[str, Any]], builtin: Dict[str, Dict[str, Any]], manifest: Dict[str, Any],
                   labs: Tuple[str, ...]) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """The packs that may issue credit, one per lab of ``labs``, and the reasons for any that were replaced or refused.

    A loaded pack that matches the manifest is used. Otherwise the shipped (built-in) pack is used when it matches. If
    neither matches the lab is left out: it issues no credit and cannot be entered (fail closed)."""
    out: Dict[str, Dict[str, Any]] = {}
    problems: List[str] = []
    for lab in labs:
        pack = packs.get(lab)
        if pack is not None:
            ok, why = pack_matches(pack, manifest)
            if ok:
                out[lab] = pack
                continue
            problems.append(f"{lab}: the loaded lesson pack cannot issue credit because {why}")
        alt = builtin.get(lab)
        if alt is not None and alt is not pack:
            ok, why = pack_matches(alt, manifest)
            if ok:
                out[lab] = alt
                problems.append(f"{lab}: the shipped lesson pack is used for credit")
                continue
            problems.append(f"{lab}: the shipped lesson pack does not match the manifest either ({why})")
        elif pack is None:
            problems.append(f"{lab}: no lesson pack is installed")
    return out, problems


def main(argv: Optional[List[str]] = None) -> int:
    """``build`` writes the manifest from the shipped packs; ``check`` compares them with the file."""
    from cps_window.content import load_packs
    from cps_window.policy import STUDENT_LABS
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0] not in ("build", "check"):
        print("usage: python -m cps_window.assessment build|check")
        return 2
    packs, problems = load_packs(None)
    if problems:
        print("\n".join(problems))
        return 1
    fresh = build_manifest(packs, STUDENT_LABS)
    if argv[0] == "build":
        with open(MANIFEST_FILE, "w", encoding="utf-8") as fh:
            json.dump(fresh, fh, indent=1, sort_keys=True)
            fh.write("\n")
        print(f"wrote {MANIFEST_FILE}")
        return 0
    same = load_manifest() == fresh
    print("manifest matches the shipped packs" if same else "manifest DIFFERS from the shipped packs")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
