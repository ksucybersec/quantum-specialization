"""Lesson packs: each lab is a versioned JSON file, not hard-coded screens. No Qt here.

Packs live in two places. The built-in ones ship with the app (``cps_window/content``). Updated
or new ones can be dropped into ``<data folder>/content`` and a higher ``content_version`` wins, so
new experiments and corrected wording roll out as updates without reinstalling the app or the engine.
A pack that is broken is skipped with a reason (shown in Help > Content), never a crash. Pack schema 3 carries each
lab's end-of-lab quiz (theory and simulation questions with their answer key, grouped in slots of 1 to 3 variants that share an experiment; an
attempt is served one variant per slot); older schemas are refused.
Graphics: a pack names image files (``background.image``) that live in ``assets/`` next to it.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

PACK_SCHEMAS = (3,)                         # 3: optional setups A/B per experiment, an end-of-lab quiz, sliders, feature needs
PACK_SCHEMA = 3
PARAM_TYPES = {"number", "int", "choice"}
CURRICULUM_ID = "edu-lab-v1"
WINDOW_FEATURES = ("network_canvas_v1", "network_topology_v2", "network_topology_v3", "qkd_canvas_v1", "security_visual_v1",
                   "capture_v1")
MAX_TEXT = {"label": 120, "prompt": 600, "hint": 400, "option": 120, "qoption": 160, "explanation": 400}
QUIZ_QUESTIONS = (8, 12)                    # fewest and most question slots in a lab's quiz (one question is served per slot)
QUIZ_VARIANTS = 3                           # most variants (alternative questions) one slot may hold
QUIZ_MIN_THEORY = 3


class PackError(ValueError):
    pass


def _ver(v: str) -> Tuple[int, ...]:
    try:
        return tuple(int(x) for x in str(v).split("."))
    except ValueError:
        raise PackError(f"bad content_version {v!r} (use 1.2.3)") from None


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _text(obj: Dict[str, Any], key: str, where: str, required: bool = True) -> None:
    if key not in obj:
        if required:
            raise PackError(f"{where}: missing '{key}'")
        return
    if not isinstance(obj[key], str):
        raise PackError(f"{where}: '{key}' must be text")


def _validate_param(prm: Any, where: str) -> None:
    if not isinstance(prm, dict):
        raise PackError(f"{where}: every parameter must be an object")
    _text(prm, "name", where)
    _text(prm, "label", where, required=False)
    _text(prm, "unit", where, required=False)
    _bounded(prm, "help", f"{where}, parameter {prm['name']}", "hint", required=False)   # the tooltip sentence
    w = f"{where}, parameter {prm['name']}"
    if prm.get("type") not in PARAM_TYPES:
        raise PackError(f"{w}: type must be one of {sorted(PARAM_TYPES)}")
    if "default" not in prm:
        raise PackError(f"{w}: missing 'default'")
    if prm["type"] == "choice":
        if not isinstance(prm["default"], str):
            raise PackError(f"{w}: a choice default must be text")
        if "choices_from" in prm and not (isinstance(prm["choices_from"], str) and prm["choices_from"]):
            raise PackError(f"{w}: choices_from must be the name of an engine list (text)")
        if "choices" in prm:
            if not isinstance(prm["choices"], list) or not prm["choices"] or not all(isinstance(c, str) for c in prm["choices"]):
                raise PackError(f"{w}: choices must be a non-empty list of text")
            if prm["default"] not in prm["choices"]:
                raise PackError(f"{w}: default is not one of the choices")
        elif not isinstance(prm.get("choices_from"), str):
            raise PackError(f"{w}: a choice needs 'choices' or 'choices_from'")
        if "choice_labels" in prm:                       # what the student reads for each value; the value is what is sent
            lab = prm["choice_labels"]
            if not isinstance(lab, dict) or not all(isinstance(k, str) and isinstance(v, str) and 0 < len(v) <= 40
                                                    for k, v in lab.items()):
                raise PackError(f"{w}: choice_labels must map a value to a short text")
        return
    check = _is_int if prm["type"] == "int" else _is_num
    for key in ("min", "max", "default"):
        if not check(prm.get(key)):
            raise PackError(f"{w}: '{key}' must be {'a whole number' if prm['type'] == 'int' else 'a number'}")
    if not prm["min"] < prm["max"]:
        raise PackError(f"{w}: min must be less than max")
    if not prm["min"] <= prm["default"] <= prm["max"]:
        raise PackError(f"{w}: default is outside [min, max]")
    if "step" in prm and not (check(prm["step"]) and prm["step"] > 0):
        raise PackError(f"{w}: step must be a positive number")
    if "decimals" in prm and not (_is_int(prm["decimals"]) and 0 <= prm["decimals"] <= 6):
        raise PackError(f"{w}: decimals must be a whole number from 0 to 6")
    if "ui_control" in prm:
        if prm["ui_control"] != "slider":
            raise PackError(f"{w}: ui_control must be 'slider'")
        tick = prm.get("tick")
        if not (check(tick) and tick > 0 and (prm["max"] - prm["min"]) / tick <= 10000):
            raise PackError(f"{w}: a slider needs a positive 'tick' giving at most 10000 positions")


def _bounded(obj: Dict[str, Any], key: str, where: str, kind: str, required: bool = True) -> None:
    _text(obj, key, where, required)
    if key in obj and not 0 < len(obj[key]) <= MAX_TEXT[kind]:
        raise PackError(f"{where}: '{key}' must be 1..{MAX_TEXT[kind]} characters")


def _check_value(prm: Dict[str, Any], v: Any, where: str) -> None:
    if prm["type"] == "choice":
        if not isinstance(v, str) or ("choices" in prm and v not in prm["choices"]):
            raise PackError(f"{where}: {prm['name']}={v!r} is not one of its choices")
        return
    ok = _is_int(v) if prm["type"] == "int" else _is_num(v)
    if not ok or not prm["min"] <= v <= prm["max"]:
        raise PackError(f"{where}: {prm['name']}={v!r} is outside [{prm['min']}, {prm['max']}]")


def _validate_activity(ex: Dict[str, Any], where: str) -> None:
    """The optional setups of one experiment: two presets, A and B (Lab 2.3 also has C and D), that the student may load
    (nothing to submit)."""
    act = ex.get("activity")
    if not isinstance(act, dict) or not _is_int(act.get("version")) or act["version"] < 1:
        raise PackError(f"{where}: activity needs a whole-number version")
    setups = act.get("setups")
    if not isinstance(setups, list) or [t.get("id") if isinstance(t, dict) else None for t in setups] not in (
            ["A", "B"], ["A", "B", "C", "D"]):
        raise PackError(f"{where}: activity needs exactly two setups, A then B (or A to D)")
    params = {p["name"]: p for p in ex["params"]}
    seen = []
    for t in setups:
        tw = f"{where}, setup {t['id']}"
        _bounded(t, "label", tw, "label")
        st = t.get("setup")
        if not isinstance(st, dict) or not isinstance(st.get("params"), dict) or not _is_int(st.get("seed")):
            raise PackError(f"{tw}: setup needs params and a whole-number seed")
        optional = ({"failure_timing", "failure_time_ms", "source_device", "destination_device"} if
                    ex.get("engine_experiment") in ("lab.net.paths", "lab.net.burst") and
                    "network_topology_v3" in ex.get("requires_engine_features", []) else set())
        given = set(st["params"])
        if not given <= set(params) or not set(params) - given <= optional:
            raise PackError(f"{tw}: setup must give every parameter exactly once")
        for name, v in st["params"].items():
            _check_value(params[name], v, tw)
        if not 0 <= st["seed"] < 2 ** 31:
            raise PackError(f"{tw}: seed out of range")
        seen.append((st["params"], st["seed"]))
        if "inspect" in t:                               # only a hint text: which frame field to look at
            ins = t["inspect"]
            if not isinstance(ins, dict) or not all(isinstance(ins.get(k), str) and 0 < len(ins[k]) <= 64
                                                    for k in ("protocol", "role", "layer", "field")):
                raise PackError(f"{tw}: inspect needs protocol, role, layer and field")
            _bounded(ins, "look_for", tw, "hint", required=False)     # optional 'what to look for' text, display only
    if any(seen[i] == seen[j] for i in range(len(seen)) for j in range(i)):
        raise PackError(f"{where}: setups A and B must differ" if len(seen) == 2 else f"{where}: every setup must differ")
    if "exercise" in act:                                # an open exercise (display only, nothing is graded)
        _bounded(act, "exercise", where, "hint")


def _setup_refs(q: Dict[str, Any], where: str) -> List[Dict[str, Any]]:
    """The setups a simulation question names: ``setup_ref`` (one) or ``setups`` (a list of one or two)."""
    if ("setup_ref" in q) == ("setups" in q):
        raise PackError(f"{where}: a simulation question needs exactly one of 'setup_ref' and 'setups'")
    refs = [q["setup_ref"]] if "setup_ref" in q else q["setups"]
    if not isinstance(refs, list) or not 1 <= len(refs) <= 2 or not all(isinstance(r, dict) for r in refs):
        raise PackError(f"{where}: setups must be a list of one or two references")
    return refs


def _validate_derive(q: Dict[str, Any], refs: List[Dict[str, Any]], where: str) -> None:
    """How the answer was computed at build time (the shipped answer is checked against a live run by the self-test)."""
    dv = q.get("derive")
    if not isinstance(dv, dict):
        raise PackError(f"{where}: a simulation question needs 'derive'")
    opts = q["options"]
    if dv.get("kind") == "metric_relation":
        if len(refs) != 2 or len(opts) != 3:
            raise PackError(f"{where}: comparing two setups needs two setup references and three options (A, B, same)")
        _bounded(dv, "metric", where, "label")
        _bounded(dv, "unit", where, "label", required=False)
        if dv.get("direction", "higher") not in ("higher", "lower"):
            raise PackError(f"{where}: direction must be 'higher' or 'lower'")
        for k in ("abs_tol", "rel_tol"):
            if not (_is_num(dv.get(k, 0)) and dv.get(k, 0) >= 0):
                raise PackError(f"{where}: {k} must be a number >= 0")
    elif dv.get("kind") == "frame_fact":
        if len(refs) != 1:
            raise PackError(f"{where}: a frame question names one setup")
        for k in ("protocol", "role", "layer", "field"):
            _bounded(dv, k, where, "label")
        if not all(re.fullmatch(r"0x(?:[0-9a-f]{2}){1,8}", o) for o in opts):
            raise PackError(f"{where}: options must be byte values written like 0x81 (lowercase hex)")
    elif dv.get("kind") == "argmin_metric":
        if len(refs) != 1:
            raise PackError(f"{where}: a lowest-metric question names one setup")
        ms = dv.get("metrics")
        if not isinstance(ms, list) or not ms or not all(isinstance(m, str) and 0 < len(m) <= 64 for m in ms):
            raise PackError(f"{where}: derive.metrics must be a list of metric names")
        if len(ms) != len(opts):
            raise PackError(f"{where}: there must be one metric for each option")
        _bounded(dv, "unit", where, "label", required=False)
    else:
        raise PackError(f"{where}: derive.kind must be 'metric_relation', 'argmin_metric' or 'frame_fact'")


def _validate_quiz(d: Dict[str, Any], ready: Dict[str, Dict[str, Any]]) -> None:
    quiz = d.get("quiz")
    if not isinstance(quiz, dict) or not _is_int(quiz.get("version")) or quiz["version"] < 1:
        raise PackError("a schema-3 pack needs a quiz with a whole-number version")
    pp = quiz.get("pass_pct")
    if not _is_int(pp) or not 1 <= pp <= 100:
        raise PackError("quiz.pass_pct must be a whole number from 1 to 100")
    qs = quiz.get("questions")
    lo, hi = QUIZ_QUESTIONS
    if not isinstance(qs, list) or not lo <= len(qs) <= hi * QUIZ_VARIANTS:
        raise PackError(f"a quiz needs {lo} to {hi} question slots (up to {QUIZ_VARIANTS} questions each)")
    ids, covered = set(), set()
    slots: Dict[str, List[Dict[str, Any]]] = {}          # slot -> its variants, in order of appearance
    for q in qs:
        if not isinstance(q, dict):
            raise PackError("every quiz question must be an object")
        _text(q, "id", "quiz question")
        where = f"quiz question {q['id']}"
        if not q["id"] or q["id"] in ids:
            raise PackError(f"{where}: ids must be unique and not empty")
        ids.add(q["id"])
        _text(q, "slot", where)
        if not 0 < len(q["slot"]) <= 64:
            raise PackError(f"{where}: slot must be 1..64 characters")
        slots.setdefault(q["slot"], []).append(q)
        if q.get("kind") not in ("theory", "simulation"):
            raise PackError(f"{where}: kind must be 'theory' or 'simulation'")
        _bounded(q, "prompt", where, "prompt")
        _bounded(q, "explanation", where, "explanation")
        opts = q.get("options")
        if not isinstance(opts, list) or len(opts) not in (3, 4) or not all(isinstance(o, str) for o in opts):
            raise PackError(f"{where}: options must be a list of 3 or 4 texts")
        if not all(0 < len(o) <= MAX_TEXT["qoption"] for o in opts):
            raise PackError(f"{where}: every option must be 1..{MAX_TEXT['qoption']} characters")
        if len(set(opts)) != len(opts):
            raise PackError(f"{where}: options must all differ")
        if not _is_int(q.get("answer")) or not 0 <= q["answer"] < len(opts):
            raise PackError(f"{where}: answer must be the position of one of the options")
        if "experiment" in q and q["experiment"] not in ready:
            raise PackError(f"{where}: experiment {q['experiment']!r} is not a ready experiment of this lab")
        if q["kind"] == "theory":
            continue
        refs = _setup_refs(q, where)
        for r in refs:
            if r.get("experiment") not in ready or r.get("setup") not in [
                    t["id"] for t in (ready.get(r.get("experiment"), {}).get("activity") or {}).get("setups", [])]:
                raise PackError(f"{where}: it names a setup that does not exist ({r!r})")
            if "experiment" in q and r["experiment"] != q["experiment"]:
                raise PackError(f"{where}: its setups must belong to its own experiment {q['experiment']!r}")
            covered.add(r["experiment"])
        _validate_derive(q, refs, where)
    if not lo <= len(slots) <= hi:
        raise PackError(f"a quiz needs {lo} to {hi} question slots (up to {QUIZ_VARIANTS} questions each)")
    for slot, vs in slots.items():
        if len(vs) > QUIZ_VARIANTS:
            raise PackError(f"quiz slot {slot}: at most {QUIZ_VARIANTS} questions per slot")
        if len({v.get("experiment") for v in vs}) > 1:
            raise PackError(f"quiz slot {slot}: every question of a slot must share its experiment")
    # a slot can mix kinds (a simulation variant and a theory variant); only a slot whose variants are all theory is
    # certain to serve a theory question, so only those count toward the minimum
    theory = sum(1 for vs in slots.values() if all(v["kind"] == "theory" for v in vs))
    if theory < QUIZ_MIN_THEORY:
        raise PackError(f"a quiz needs at least {QUIZ_MIN_THEORY} theory questions")
    if covered != set(ready):
        raise PackError("every ready experiment needs a simulation question; missing "
                        + ", ".join(sorted(set(ready) - covered)))


def validate_pack(d: Dict[str, Any]) -> Dict[str, Any]:
    """Check every field the window reads, so a pack that passes cannot crash the window later."""
    if not isinstance(d, dict):
        raise PackError("pack must be a JSON object")
    if d.get("pack_schema") not in PACK_SCHEMAS:
        old = " It is an older lesson pack (before the end-of-lab quiz); ask for the updated pack." \
            if d.get("pack_schema") in (1, 2) else ""
        raise PackError(f"unsupported pack_schema {d.get('pack_schema')!r} (this window reads {list(PACK_SCHEMAS)}).{old}")
    if d.get("curriculum_id") != CURRICULUM_ID:
        raise PackError(f"curriculum_id must be {CURRICULUM_ID!r}")
    for key in ("lab", "title", "content_version", "order", "intro", "experiments"):
        if key not in d:
            raise PackError(f"missing field '{key}'")
    for key in ("lab", "title", "intro", "content_version"):
        _text(d, key, "pack")
    _ver(d["content_version"])
    if not _is_int(d["order"]):
        raise PackError("field 'order' must be a whole number")
    if not isinstance(d["experiments"], list):
        raise PackError("experiments must be a list")
    if "background" in d:
        bg = d["background"]
        if not isinstance(bg, dict):
            raise PackError("background must be an object")
        img = bg.get("image")
        if img is not None and (not isinstance(img, str) or not img or "/" in img or "\\" in img or img.startswith(".")):
            raise PackError("background.image must be a plain file name inside the pack's assets folder, or null")
        _text(bg, "caption", "background", required=False)
    seen = set()
    ready: Dict[str, Dict[str, Any]] = {}
    for ex in d["experiments"]:
        if not isinstance(ex, dict):
            raise PackError("every experiment must be an object")
        for key in ("id", "title", "status"):
            _text(ex, key, "experiment")
        where = f"experiment {ex['id']}"
        if ex["id"] in seen:
            raise PackError(f"duplicate experiment id {ex['id']}")
        seen.add(ex["id"])
        if ex["status"] == "planned":
            continue
        if ex["status"] != "ready":
            raise PackError(f"{where}: status must be 'ready' or 'planned'")
        for key in ("engine_experiment", "lesson_id", "question", "summary"):
            _text(ex, key, where)
        if "summary_endpoints" in ex:                    # optional: said instead of the summary when From and To were chosen
            _text(ex, "summary_endpoints", where)
        if "summary_no_frame" in ex:                     # optional: said instead of the summary when a run sent no frame
            _text(ex, "summary_no_frame", where)
        if "summary_alt" in ex:                          # optional: said instead of the summary when the result has a named metric
            alt = ex["summary_alt"]
            if not isinstance(alt, dict) or set(alt) != {"requires", "text"}:
                raise PackError(f"{where}: summary_alt needs exactly 'requires' (a metric name) and 'text'")
            _text(alt, "requires", f"{where}, summary_alt")
            _text(alt, "text", f"{where}, summary_alt")
        if not isinstance(ex.get("params"), list):
            raise PackError(f"{where}: params must be a list")
        names = set()
        for prm in ex["params"]:
            _validate_param(prm, where)
            if prm["name"] in names:
                raise PackError(f"{where}: duplicate parameter {prm['name']}")
            names.add(prm["name"])
        if "seed" in ex:
            sd = ex["seed"]
            if not isinstance(sd, dict) or not _is_int(sd.get("default", 0)) or not 0 <= sd.get("default", 0) < 2 ** 31:
                raise PackError(f"{where}: seed must be an object with a whole-number default")
            if "editable" in sd and not isinstance(sd["editable"], bool):
                raise PackError(f"{where}: seed.editable must be true or false")
        if ex.get("preset_version", "1") != "1":
            raise PackError(f"{where}: preset_version must be '1'")
        for key in ("requires_engine_features", "requires_window_features"):
            if key in ex and not (isinstance(ex[key], list) and all(isinstance(x, str) and x for x in ex[key])):
                raise PackError(f"{where}: {key} must be a list of names")
        if "credit_evidence" in ex and ex["credit_evidence"] != "capture_pair_v1":
            raise PackError(f"{where}: credit_evidence must be capture_pair_v1")
        if "activity" not in ex:
            raise PackError(f"{where}: a ready experiment needs its setups A and B")
        _validate_activity(ex, where)
        ready[ex["id"]] = ex
    if ready:
        _validate_quiz(d, ready)
    return d


def content_dirs(user_dir: Optional[str] = None) -> List[str]:
    dirs = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "content")]
    if user_dir:
        dirs.append(os.path.join(user_dir, "content"))
    return dirs


def load_packs(user_dir: Optional[str] = None) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Return ({lab_id: pack}, [problems]). Higher content_version wins per lab."""
    packs: Dict[str, Dict[str, Any]] = {}
    problems: List[str] = []
    for base in content_dirs(user_dir):
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(base, name)
            try:
                with open(path, encoding="utf-8") as fh:
                    pack = validate_pack(json.load(fh))
            except (OSError, ValueError, TypeError, AttributeError, KeyError, RecursionError) as e:  # PackError is a ValueError
                problems.append(f"{path}: {e}")
                continue
            pack["_dir"] = base
            for ex in pack["experiments"]:
                ex["_lab"] = pack["lab"]
            have = packs.get(pack["lab"])
            if have is None or _ver(pack["content_version"]) > _ver(have["content_version"]):
                packs[pack["lab"]] = pack
    return packs, problems


def missing_engine_features(pack: Dict[str, Any], capabilities: Dict[str, Any]) -> Dict[str, str]:
    """{experiment_id: reason} for ready experiments the connected engine cannot run."""
    out: Dict[str, str] = {}
    def names(v: Any) -> set:                            # malformed capability lists block, they never crash
        return {x for x in v if isinstance(x, str)} if isinstance(v, list) else set()
    have = names(capabilities.get("experiments"))
    lessons = capabilities.get("lessons") if isinstance(capabilities.get("lessons"), dict) else {}
    feats = names(capabilities.get("features"))
    for ex in pack["experiments"]:
        if ex["status"] != "ready":
            continue
        lesson = lessons.get(ex["lesson_id"]) if isinstance(lessons.get(ex["lesson_id"]), dict) else {}
        if ex["engine_experiment"] not in have:
            out[ex["id"]] = "needs a newer lab engine (re-install the course pack)"
        elif ex["engine_experiment"] not in names(lesson.get("experiments")):
            out[ex["id"]] = "the engine does not list this experiment in this lesson"
        elif ex.get("preset_version", "1") not in names(lesson.get("presets")):
            out[ex["id"]] = "the engine does not offer this experiment's preset"
        elif not set(ex.get("requires_engine_features", [])) <= feats:
            missing = set(ex["requires_engine_features"]) - feats
            out[ex["id"]] = ("This topology needs a newer lab engine." if "network_topology_v3" in missing else
                             "needs a newer lab engine with " + ", ".join(sorted(missing)))
        elif (ex["engine_experiment"] == "lab.net.paths" and
              any(p.get("name") in ("topology", "traffic_set", "failed_cable", "failed_device") for p in ex.get("params", []))
              and "network_topology_v2" not in feats):
            out[ex["id"]] = "needs a newer lab engine with network_topology_v2"
        elif not set(ex.get("requires_window_features", [])) <= set(WINDOW_FEATURES):
            out[ex["id"]] = "needs a newer lab window (re-install the course pack)"
    return out
