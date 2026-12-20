"""Lab 4 Simulation view, data side (no Qt): checks the engine's ``security_visual`` block (schema 1) against the run's
own result and turns it into plain-language frames. Nothing is simulated or invented here: every number, name and
outcome in a frame is a value of the result in hand, and a block that is missing, of another version, or whose facts do
not equal the result is refused, so the Figure and Table keep showing the run exactly as before.

``build_model`` dispatches strictly on the engine experiment id and the block's schema version.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from cps_window.network import V2_EDGES

SCHEMA = 1
FEATURE = "security_visual_v1"
NOTE = "Network layout only; this model still uses logical links"
EXPERIMENTS = {"lab.sec.forged_command": "4.1", "lab.sec.authorization": "4.2", "lab.sec.flood": "4.3",
               "lab.sec.qan": "4.6", "lab.sec.anonymity": "4.7"}
LARGE_ONLY = ("4.6", "4.7")                      # Q4: only the Larger network in Hierarchical or Meshed backbone
LARGE_PRESETS = ("hierarchy", "meshed_backbone")
PRESETS = tuple(V2_EDGES)
MAX_ARMS, MAX_STEPS, MAX_TEXT = 8, 200, 200

DEVICE_NAMES = {"control": "Control centre", "switch": "Switch", "s1": "Switch 1", "s2": "Switch 2", "s3": "Switch 3",
                "s4": "Switch 4", "s5": "Switch 5", "s6": "Switch 6", "core": "Core switch",
                "gw1": "Substation gateway 1", "gw2": "Substation gateway 2", "rtu": "RTU", "relay": "Protection relay",
                "rtu2": "RTU 2", "relay2": "Protection relay 2"}
SWITCH_IDS = ("switch", "s1", "s2", "s3", "s4", "s5", "s6", "core")
SHORT_NAMES = dict(DEVICE_NAMES, gw1="Gateway 1", gw2="Gateway 2")      # for long cable labels
SCOPE_NAMES = {"global": "Whole network", "node_tap": "One device tapped", "edge_tap": "One link tapped"}
SCOPE_HELP = {"global": "sees every message on every logical link",
              "node_tap": "sees only the messages of one device",
              "edge_tap": "sees only the messages on one logical link"}
STAGE_TEXT = {"I distribute": "Stage 1: share the entangled states",
              "II hold": "Stage 2: every party holds one qubit of each state",
              "III rotate": "Stage 3: rotate (the notifier may add a half turn)",
              "IV measure": "Stage 4: measure and compare the parity"}
REASON_TEXT = {"policy_allow": "the check let it through", "qds_verification_failed": "its quantum digital signature did not verify",
               "repeated_command": "the same command had already been seen"}


class SecurityBlockError(ValueError):
    pass


def site_choices(preset: str) -> List[str]:
    """Attacker sites of a network, as the engine accepts them: its switches, then its cables (a:b)."""
    ids = {n for e in V2_EDGES[preset] for n in e}
    return [n for n in SWITCH_IDS if n in ids] + [":".join(e) for e in V2_EDGES[preset]]


def site_label(site: str) -> str:
    """The student's words for a switch or cable id."""
    if ":" in site:
        a, b = site.split(":")
        return f"Cable: {SHORT_NAMES.get(a, a)} to {SHORT_NAMES.get(b, b)}"
    return DEVICE_NAMES.get(site, site)


def _a(word: str) -> str:
    return ("an " if word[:1] in "aeiou" else "a ") + word


def _ids_to_names(text: str) -> str:
    return re.sub(r"mg\d", lambda m: mg_name(m.group(0)), text)


def mg_name(mg: str) -> str:
    m = re.fullmatch(r"mg(\d)", mg)
    return f"Microgrid {m.group(1)}" if m else mg


def _fail(msg: str) -> None:
    raise SecurityBlockError(msg)


def _int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def _str(v: Any, n: int = MAX_TEXT) -> bool:
    return isinstance(v, str) and 0 < len(v) <= n


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if _num(a) and _num(b):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    return type(a) is type(b) and a == b


# ---------------------------------------------------------------- the block itself
def _check_head(blk: Any, exp: str) -> Tuple[str, str, Dict[str, str], Dict[str, Any]]:
    if not isinstance(blk, dict):
        _fail("the visual block is not an object")
    if not _int(blk.get("schema_version")) or blk["schema_version"] != SCHEMA:
        _fail(f"visual schema {blk.get('schema_version')!r} is not supported (this window reads {SCHEMA})")
    want = next(k for k, v in EXPERIMENTS.items() if v == exp)
    if blk.get("experiment_id") != want:
        _fail("the visual block belongs to another experiment")
    if blk.get("model_scope") not in ("aggregate", "logical"):
        _fail("unknown model scope")
    if blk.get("network_note") != NOTE:
        _fail("the layout note is missing")
    preset, traffic = blk.get("topology_preset"), blk.get("traffic_set")
    if preset not in PRESETS or traffic not in ("common_endpoints", "expanded_hierarchy"):
        _fail("unknown network")
    if traffic == "expanded_hierarchy" and preset not in LARGE_PRESETS:
        _fail("the larger network is only in Hierarchical and Meshed backbone")
    if exp in LARGE_ONLY and (preset not in LARGE_PRESETS or traffic != "expanded_hierarchy"):
        _fail("this experiment needs the Larger network in Hierarchical or Meshed backbone")
    ids = {n for e in V2_EDGES[preset] for n in e}
    sm = blk.get("site_map")
    if not isinstance(sm, dict) or not sm or len(sm) > 8:
        _fail("the site map is missing")
    for k, v in sm.items():
        if not (isinstance(k, str) and re.fullmatch(r"mg\d", k)) or v not in ids or v in SWITCH_IDS:
            _fail("a microgrid sits at a site that is not an end device of this network")
    if exp in LARGE_ONLY and len(set(sm.values())) != len(sm):
        _fail("two parties share one site")
    pl = blk.get("placement")
    if not isinstance(pl, dict) or pl.get("causal") is not False or pl.get("kind") not in ("switch", "cable") \
            or pl.get("id") not in site_choices(preset) or (pl["kind"] == "cable") != (":" in pl["id"]):
        _fail("the attacker placement is not a switch or cable of this network")
    arms = blk.get("arms")
    if not isinstance(arms, list) or not 1 <= len(arms) <= MAX_ARMS:
        _fail("the arms are missing")
    return preset, traffic, sm, pl


def _check_arm(arm: Any, kinds: Tuple[str, ...], sm: Dict[str, str]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if not isinstance(arm, dict) or not _str(arm.get("id"), 40) or not _str(arm.get("label"), 80):
        _fail("an arm is malformed")
    steps = arm.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        _fail("an arm has no steps or too many")
    for i, s in enumerate(steps):
        if not isinstance(s, dict) or s.get("ordinal") != i or s.get("kind") not in kinds or not _str(s.get("source_ref"), 120):
            _fail("steps are out of order or of an unknown kind")
        if "facts" in s and not isinstance(s["facts"], dict):
            _fail("a step has malformed facts")
    return arm, steps


def _check_message_facts(f: Dict[str, Any], sm: Dict[str, str]) -> None:
    if f.get("kind") != "message_check" or not _num(f.get("time_s")) or not _int(f.get("message_id")) \
            or not isinstance(f.get("is_attack"), bool) or f.get("decision") not in ("allow", "block") \
            or not _str(f.get("reason"), 60) or f.get("source") not in sm or f.get("target") not in sm:
        _fail("a message check record is malformed")


def _check_intent_facts(f: Dict[str, Any], sm: Dict[str, str]) -> None:
    if f.get("kind") != "active_shed_intent" or not _num(f.get("time_s")) or not isinstance(f.get("intents"), dict):
        _fail("a shed record is malformed")
    for mg, v in f["intents"].items():
        if mg not in sm or not isinstance(v, dict) or not _int(v.get("message_id")) or not _num(v.get("forced_shed_frac")) \
                or not 0 <= v["forced_shed_frac"] <= 1:
            _fail("a shed record is malformed")


def _check_sample(arm: Dict[str, Any], steps: List[Dict[str, Any]], key: str, kinds_in_sample: Tuple[str, ...]) -> Dict[str, Any]:
    """The sample behind an arm's recorded steps: every event step must be the sample's record, in order."""
    sample = arm.get("sample")
    ev = [s for s in steps if s["kind"] in kinds_in_sample]
    if sample is None:
        if ev:
            _fail("recorded steps without their sample")
        return {}
    if not isinstance(sample, dict) or not isinstance(sample.get(key), list) or not _int(sample.get("total")) \
            or not _int(sample.get("cap")) or not 1 <= sample["cap"] <= 1000:
        _fail("a sample is malformed")
    if len(sample[key]) != len(ev) or not len(ev) <= sample["total"] or len(ev) > sample["cap"]:
        _fail("a sample does not match its steps")
    for s, rec in zip(ev, sample[key]):
        if s.get("facts") != rec:
            _fail("a recorded step differs from its sample record")
    return sample


# ---------------------------------------------------------------- frames
def _frame(title: str, lines: Optional[List[str]] = None, **kw: Any) -> Dict[str, Any]:
    out = {"title": title, "lines": lines or [], "arrows": [], "badges": {}, "gates": [], "focus": [], "attack": False,
           "detail": []}
    out.update(kw)
    return out


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "-"
    if _int(v):
        return f"{v:,}"
    return f"{v:.{nd}f}".rstrip("0").rstrip(".") if nd else f"{v:.0f}"


def _pct(v: Any) -> str:
    return "-" if v is None else f"{v:.1f}".rstrip("0").rstrip(".") + "%"


def _where(sm: Dict[str, str], mg: str) -> str:
    return f"{mg_name(mg)} (at the {DEVICE_NAMES[sm[mg]]})"


def _check_gate(f: Dict[str, Any]) -> Tuple[str, str, str]:
    """(name, outcome word, tone) of one recorded message check: tone says whether it was the right call."""
    allow = f["decision"] == "allow"
    right = allow != f["is_attack"]
    return "Message check", "ACCEPTED" if allow else "BLOCKED", "ok" if right else "bad"


def _message_frame(f: Dict[str, Any], sm: Dict[str, str], who: str, with_shed_gate: bool,
                   shed_ids: Dict[int, float], acts_on: str = "") -> Dict[str, Any]:
    gate = _check_gate(f)
    kind = who if f["is_attack"] else "real command"
    reason = REASON_TEXT.get(f["reason"], f["reason"].replace("_", " "))
    lines = [f"At {_fmt(f['time_s'], 1)} s {_a(kind)} went from {_where(sm, f['source'])} to {_where(sm, f['target'])}.",
             f"Message check: {gate[1]} ({reason})."]
    right = "right" if gate[2] == "ok" else "wrong"
    lines.append(f"This was the {right} call for {_a(kind)}.")
    fr = _frame(f"{kind[0].upper() + kind[1:]}: {gate[1].lower()} at {_fmt(f['time_s'], 1)} s", lines,
                arrows=[(sm[f["source"]], sm[f["target"]], "attack" if f["is_attack"] else "real", kind)],
                focus=[sm[f["source"]], sm[f["target"]]], attack=f["is_attack"],
                badges={sm[f["target"]]: [("Message check", "info")]},
                gates=[gate])
    if with_shed_gate:
        if f["decision"] == "block":
            fr["gates"].append(("Shed authorization", "NOT REACHED", "none"))
            fr["lines"].append("Shed authorization: not reached, the message check already stopped it.")
        elif f["message_id"] in shed_ids:
            tone = "bad" if f["is_attack"] else "ok"
            fr["gates"].append(("Shed authorization", "SHED ACCEPTED", tone))
            fr["lines"].append("Shed authorization: a shed request from this command is on record as accepted.")
            fr["badges"].setdefault(sm[f["target"]], []).append(("Shed accepted", tone))
        else:
            fr["gates"].append(("Shed authorization", "NO SHED ON RECORD", "info"))
            fr["lines"].append("Shed authorization: no accepted shed request for this command is on record in the shown sample.")
            if acts_on == "the shed itself":
                fr["lines"].append("In this arm the defense acts on the shed itself, not only on the message.")
    return fr


def _intent_frame(f: Dict[str, Any], sm: Dict[str, str], with_gate: bool) -> Dict[str, Any]:
    parts = [f"{mg_name(mg)}: message {v['message_id']}, forced shed fraction {_fmt(v['forced_shed_frac'], 3)}"
             for mg, v in f["intents"].items()]
    lines = [f"At {_fmt(f['time_s'], 1)} s the controller held an accepted forced-shed request: " + "; ".join(parts) + ".",
             "This is the simulated request on record, not a measured breaker position."]
    fr = _frame(f"Accepted shed request on record at {_fmt(f['time_s'], 1)} s", lines,
                focus=[sm[mg] for mg in f["intents"]], badges={sm[mg]: [("Controller: shed accepted", "warn")] for mg in f["intents"]})
    if with_gate:
        fr["gates"] = [("Shed authorization", "SHED ACCEPTED", "bad")]
    return fr


def _sample_line(sample: Dict[str, Any], what: str) -> str:
    n, total = len(sample.get("events", sample.get("observations", []))), sample.get("total", 0)
    if n < total:
        return f"Showing {n} of {total} recorded {what}, a sample of this arm."
    return f"All {total} recorded {what} are shown."


# ---------------------------------------------------------------- per experiment
def _arm_numbers_41(d: Dict[str, Any]) -> List[str]:
    out = [f"Energy not served: {_fmt(d['eens'])} kWh (critical loads: {_fmt(d['eens_crit'])} kWh)",
           f"Real commands: {d['n_legit']}, admitted {_pct(d['true_allow'])}"]
    out.append(f"Forged commands: {d['n_attack']}, admitted {_pct(d['false_allow'])}" if d["n_attack"] else
               "Forged commands: none in this arm")
    return out


def _arm_numbers_42(d: Dict[str, Any]) -> List[str]:
    out = _arm_numbers_41(d)
    if "acts_on" in d:
        out.append(f"The defense acts on: {d['acts_on']}. Harm stopped: {d['harm_stopped']}")
    return out


def _arm_numbers_43(d: Dict[str, Any]) -> List[str]:
    return [f"Control setpoints issued: {d['issued']:,}, on time: {d['on_time']:,} ({_pct(d['ontime_pct'])})",
            f"Control setpoints missed: {_pct(d['missed_pct'])}; control in fallback: {_pct(d['fallback_pct'])}",
            f"Control quality: {_fmt(d['ctrl_quality'])}",
            f"Energy not served: {_fmt(d['eens'])} kWh (critical loads: {_fmt(d['eens_crit'])} kWh)"]


def _summary_frame(label: str, numbers: List[str], extra: Optional[List[str]] = None) -> Dict[str, Any]:
    return _frame(f"Result of this arm: {label}", numbers + (extra or []))


def _model_attack(exp: str, blk: Dict[str, Any], res: Dict[str, Any], sm: Dict[str, str]) -> List[Dict[str, Any]]:
    data = res.get("data")
    if not isinstance(data, dict):
        _fail("the result has no data")
    if exp == "4.1":
        recs = data.get("arms")
        labels_facts = [(a.get("label"), {k: a[k] for k in ("eens", "eens_crit", "n_legit", "true_allow", "false_block",
                                                              "n_attack", "false_allow") if k in a}) for a in recs or []]
        numbers = _arm_numbers_41
        refs = [f"/data/arms/{i}" for i in range(len(labels_facts))]
    elif exp == "4.2":
        h, recs = data.get("healthy"), data.get("arms")
        if not isinstance(h, dict) or not isinstance(recs, list):
            _fail("the result has no arms")
        allr = [h] + recs
        labels_facts = [(a.get("label"), dict(a)) for a in allr]
        numbers = _arm_numbers_42
        refs = ["/data/healthy"] + [f"/data/arms/{i}" for i in range(len(recs))]
    else:
        recs, rows = data.get("results"), (res.get("table") or {}).get("rows")
        if not isinstance(recs, list) or not isinstance(rows, list) or len(rows) != len(recs):
            _fail("the result has no arms")
        labels_facts = [(rows[i][0], dict(a)) for i, a in enumerate(recs)]
        numbers = _arm_numbers_43
        refs = [f"/data/results/{i}" for i in range(len(recs))]
    arms = blk["arms"]
    if not labels_facts or len(arms) != len(labels_facts):
        _fail("the arms do not match the result")
    out: List[Dict[str, Any]] = []
    for i, (arm, (label, facts)) in enumerate(zip(arms, labels_facts)):
        kinds = ("setpoint_cumulative", "summary") if exp == "4.3" else ("message_check", "active_shed_intent", "summary")
        arm, steps = _check_arm(arm, kinds, sm)
        if arm["label"] != label or not isinstance(label, str):
            _fail("an arm label differs from the result")
        last = steps[-1]
        if last["kind"] != "summary" or last["source_ref"] != refs[i] or not _same(last.get("facts"), facts):
            _fail("an arm's numbers differ from the result")
        if any(s["kind"] == "summary" for s in steps[:-1]):
            _fail("an arm has a stray summary")
        for s in steps[:-1]:
            if s["source_ref"] != f"/security_visual/arms/{i}/sample/events/{s['ordinal']}":
                _fail("a step does not point at its sample")
        sample = _check_sample(arm, steps, "events", ("message_check", "active_shed_intent", "setpoint_cumulative"))
        for s in steps[:-1]:
            f = s["facts"]
            if s["kind"] == "message_check":
                _check_message_facts(f, sm)
            elif s["kind"] == "active_shed_intent":
                _check_intent_facts(f, sm)
            else:
                c = f.get("counts")
                if f.get("kind") != "setpoint_cumulative" or not _num(f.get("time_s")) or not isinstance(c, dict) or set(c) != {
                        "setpoints_issued", "setpoints_on_time", "setpoints_late", "setpoints_dropped"} or not all(
                        _int(v) and v >= 0 for v in c.values()):
                    _fail("a setpoint record is malformed")
        who = "forged command" if exp == "4.1" else "attacker's command"
        shed_ids = {v["message_id"]: v["forced_shed_frac"] for s in steps[:-1] if s["kind"] == "active_shed_intent"
                    for v in s["facts"]["intents"].values()}
        frames: List[Dict[str, Any]] = []
        for s in steps[:-1]:
            f = s["facts"]
            if s["kind"] == "message_check":
                frames.append(_message_frame(f, sm, who, exp == "4.2", shed_ids, str(facts.get("acts_on", ""))))
            elif s["kind"] == "active_shed_intent":
                frames.append(_intent_frame(f, sm, exp == "4.2"))
            else:
                c = f["counts"]
                fr = _frame(f"Control setpoints so far, at {_fmt(f['time_s'], 1)} s", [
                    f"Counted from the start of the run up to {_fmt(f['time_s'], 1)} s (cumulative):",
                    f"issued {c['setpoints_issued']:,}, on time {c['setpoints_on_time']:,}, late {c['setpoints_late']:,}, "
                    f"dropped {c['setpoints_dropped']:,}.",
                    "There is no per-packet queue in this model, so no queue or delay is drawn."])
                frames.append(fr)
        flood = exp == "4.3" and i > 0
        for fr in frames:
            fr["attack"] = fr["attack"] or flood
        if flood:
            for fr in frames:
                fr["detail"].append(f"Flood traffic: {label}.")
        frames.append(_summary_frame(str(label), numbers(facts)))
        note = _sample_line(sample, "message checks" if exp != "4.3" else "readings of the setpoint counters") if sample else \
            "This arm has no recorded steps to replay; its result is shown."
        out.append({"label": label, "frames": frames, "numbers": numbers(facts), "sample_note": note,
                    "flood": flood})
    return out


def _model_qan(blk: Dict[str, Any], res: Dict[str, Any], sm: Dict[str, str]) -> List[Dict[str, Any]]:
    tr, table = res.get("trace"), res.get("table")
    if not isinstance(tr, dict) or not isinstance(tr.get("roles"), dict) or not isinstance(tr.get("stages"), list) \
            or not isinstance(table, dict) or not isinstance(table.get("rows"), list):
        _fail("the protocol trace is missing")
    roles = tr["roles"]
    parties = roles.get("parties")
    if not isinstance(parties, list) or not 3 <= len(parties) <= 5 or set(parties) != set(sm) or \
            roles.get("notifier") not in parties or roles.get("receiver") not in parties:
        _fail("the parties do not match the site map")
    stages = tr["stages"]
    names = [s.get("stage") if isinstance(s, dict) else None for s in stages]
    if names != list(STAGE_TEXT) or [a.get("label") if isinstance(a, dict) else None for a in blk["arms"]] != names:
        _fail("the stages do not match")
    for i, arm in enumerate(blk["arms"]):
        a, steps = _check_arm(arm, ("recorded_stage",), sm)
        if len(steps) != 1 or steps[0]["source_ref"] != f"/trace/stages/{i}" or steps[0].get("stage") != names[i]:
            _fail("a stage step does not point at the trace")
    rot, mea = stages[2].get("rounds"), stages[3].get("rounds")
    if not isinstance(rot, list) or not isinstance(mea, list) or not rot or len(rot) != len(mea) or len(rot) != len(table["rows"]):
        _fail("the rounds do not match")
    notifier, receiver = roles["notifier"], roles["receiver"]
    n = len(parties)
    frames: List[Dict[str, Any]] = []
    badges0 = {sm[notifier]: [("Notifier", "warn")], sm[receiver]: [("Receiver", "info")]}
    allsites = [sm[p] for p in parties]
    creators = stages[0].get("creators")
    if not isinstance(creators, list) or len(creators) != n:
        _fail("the creators are missing")
    frames.append(_frame(STAGE_TEXT["I distribute"], [
        f"Each of the {n} parties prepares {n} entangled states and gives one qubit of each to every party.",
        "Each state also gets angle shares that add up to a full turn; only the party that made the state knows them.",
        f"Teaching view: {mg_name(notifier)} is the notifier and {mg_name(receiver)} is the receiver."],
        badges=badges0, focus=allsites))
    hold = stages[1].get("parties")
    if not isinstance(hold, list) or len(hold) != n:
        _fail("the held qubits are missing")
    frames.append(_frame(STAGE_TEXT["II hold"], [
        f"Every party now holds {len(hold[0].get('holds', []))} qubits, one from each of the {len(hold[0].get('holds', []))} states, and waits.",
        "Nothing is sent yet."], badges=badges0, focus=allsites))
    for r, (a, b) in enumerate(zip(rot, mea), 1):
        if not isinstance(a, dict) or not isinstance(b, dict) or a.get("round") != r or b.get("round") != r \
                or a.get("kick") not in ("yes", "no") or not isinstance(a.get("rotations"), list) \
                or len(a["rotations"]) != n or not _int(b.get("parity")) or b["parity"] not in (0, 1):
            _fail("a round is malformed")
        kicked = a["kick"] == "yes"
        deltas = {x.get("party"): x.get("delta_deg") for x in a["rotations"] if isinstance(x, dict)}
        if set(deltas) != set(parties) or any(not _num(v) for v in deltas.values()) or \
                (deltas[notifier] == 180.0) != kicked or any(v != 0.0 for p, v in deltas.items() if p != notifier):
            _fail("the kick does not match the rotations")
        row = table["rows"][r - 1]
        if not isinstance(row, list) or len(row) != 5 or row[0] != r or row[1] != a["kick"] or row[2] != b["parity"]:
            _fail("the table does not match the trace")
        notified = row[3]
        if notified not in ("yes", "no"):
            _fail("the table does not match the trace")
        badges = {sm[notifier]: [("Notifier: half turn (180 degrees)" if kicked else "Notifier: no kick", "warn")],
                  sm[receiver]: [("Receiver", "info")]}
        rl = [f"{mg_name(x['party'])}: share {_fmt(x['share_deg'], 1)} degrees, extra turn {_fmt(x['delta_deg'], 1)} degrees, "
              f"turns by {_fmt(x['rotation_deg'], 1)} degrees" for x in a["rotations"]]
        frames.append(_frame(f"Round {r}, stage 3: rotate", [
            f"Every party turns its qubit by its share. This round the notifier "
            f"{'added a half turn (180 degrees)' if kicked else 'added nothing (no kick)'}."], detail=rl,
            badges=badges, focus=allsites, attack=kicked))
        why = "" if notified == "yes" else \
            " (a kick happened but the receiver missed it)" if kicked else " (no kick this round, so nothing to notify)"
        bad = f"Receiver notified: {notified}{why}. False notifications so far in this run: {row[4]}."
        frames.append(_frame(f"Round {r}, stage 4: measure and compare the parity", [
            f"Everyone measures. The parity on the state meant for {mg_name(receiver)} is {b['parity']}.",
            bad], detail=[_ids_to_names(f"Route used: {b.get('route', '')}").strip()], focus=allsites,
            badges={sm[notifier]: [("Notifier", "warn")],
                    sm[receiver]: [("Receiver notified" if notified == "yes" else "Receiver not notified", "ok" if notified == "yes" else "info")]}))
    ob = (tr.get("views") or {}).get("outside_observer") if isinstance(tr.get("views"), dict) else None
    note = ob.get("note") if isinstance(ob, dict) and isinstance(ob.get("note"), str) else ""
    frames[-1]["detail"].append("Outside observer: " + (note[0].upper() + note[1:] if note else "sees only message counts."))
    if any(r[1] == "yes" and r[3] == "yes" for r in table["rows"]):
        frames[-1]["lines"].append("The receiver can tell which creator's state flipped, so the sender is hidden from "
                                   "everyone except the receiver.")
    else:
        frames[-1]["lines"].append(
            "The notifier did not kick in this run, so the receiver was not notified. Raise the chance of a kick or "
            "the number of rounds to see the protocol work." if not any(r[1] == "yes" for r in table["rows"]) else
            "The notifier kicked in this run but the receiver was not notified. Raise the chance of a kick or the "
            "number of rounds to see a notification.")
    return [{"label": "Protocol steps", "frames": frames, "numbers": [], "sample_note": "", "flood": False,
             "teaching": True}]


def _model_anonymity(blk: Dict[str, Any], res: Dict[str, Any], sm: Dict[str, str]) -> List[Dict[str, Any]]:
    data, met = res.get("data"), res.get("metrics")
    rows = data.get("rows") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not isinstance(met, dict) or not _num(met.get("cover_rate_per_s")):
        _fail("the result has no rows")
    if set(sm) != {"mg0", "mg1", "mg2", "mg3", "mg4"}:
        _fail("the parties do not match")
    mine = [r for r in rows if isinstance(r, dict) and _same(r.get("cover_rate_per_s"), met["cover_rate_per_s"])]
    arms = blk["arms"]
    if len(arms) != len(mine) or [a.get("id") for a in arms] != [r.get("scope") for r in mine] or \
            any(r["scope"] not in SCOPE_NAMES for r in mine):
        _fail("the scopes do not match the result")
    out = []
    for i, (arm, row) in enumerate(zip(arms, mine)):
        arm, steps = _check_arm(arm, ("summary", "observed_emission", "observed_inference"), sm)
        ridx = rows.index(row)
        if steps[0]["kind"] != "summary" or steps[0]["source_ref"] != f"/data/rows/{ridx}" or not _same(steps[0].get("facts"), row):
            _fail("a scope's numbers differ from the result")
        sample = arm.get("sample")
        if not isinstance(sample, dict) or not isinstance(sample.get("observations"), list) \
                or not isinstance(sample.get("inferences"), list) or not _int(sample.get("total_observations")) \
                or not _int(sample.get("total_inferences")):
            _fail("a sample is malformed")
        em = [s for s in steps if s["kind"] == "observed_emission"]
        inf = [s for s in steps if s["kind"] == "observed_inference"]
        if [s["facts"] for s in em] != sample["observations"] or [s["facts"] for s in inf] != sample["inferences"] \
                or len(steps) != 1 + len(em) + len(inf) or len(em) > sample["total_observations"] \
                or len(inf) > sample["total_inferences"] or len(em) > 100 or len(inf) > 100:
            _fail("a sample does not match its steps")
        if any(s["kind"] != "observed_emission" for s in steps[1:1 + len(em)]):
            _fail("steps are out of order")
        for s in em:
            f = s["facts"]
            if not (_int(f.get("message_id")) and _num(f.get("time_ms")) and f.get("source") in sm and f.get("target") in sm
                    and _int(f.get("size_bytes"))):
                _fail("an emission record is malformed")
        for s in inf:
            f = s["facts"]
            post = f.get("posterior")
            if not (_str(f.get("event_id"), 40) and _num(f.get("time_s")) and isinstance(f.get("abstained"), bool)
                    and (f.get("guess") is None or f.get("guess") in sm) and isinstance(post, dict) and post
                    and all(k in sm and _num(v) and 0 <= v <= 1 for k, v in post.items()) and abs(sum(post.values()) - 1) < 1e-5
                    and _num(f.get("entropy_bits")) and _int(f.get("n_observed"))):
                _fail("an inference record is malformed")
        scope = row["scope"]
        senders = [m for m in sorted(sm) if m != "mg0"]
        sample_n, total = len(em), sample["total_observations"]
        chance = f" (chance with four senders: {_pct(met['chance_pct'])})" if _num(met.get("chance_pct")) else ""
        full = [f"Full run: {_fmt(row['real_messages'])} real and {_fmt(row['cover_messages'])} cover messages in all.",
                f"Observer's top guess was right {_pct(row['top1_accuracy_pct'])} of the time {chance}.",
                f"Uncertainty about the sender: {_fmt(row['entropy_bits'], 3)} bits (2 bits means a coin toss among four).",
                f"Abstained: {_pct(row['abstain_pct'])}."]
        frames = [_frame(f"Full-run total for: {SCOPE_NAMES[scope]}", full + [
            f"This observer {SCOPE_HELP[scope]}.", "These numbers cover the whole run, not just the sample shown next."],
            focus=[sm[m] for m in senders], badges={sm["mg0"]: [("Receiver", "info")]})]
        for s in em:
            f = s["facts"]
            frames.append(_frame(f"Sample: a message seen from {mg_name(f['source'])}", [
                f"Sample message {f['message_id']} at {_fmt(f['time_ms'] / 1000.0, 3)} s: from {_where(sm, f['source'])} "
                f"to {_where(sm, f['target'])}, {f['size_bytes']} bytes.",
                "The sample does not show whether a message is real or cover traffic, and neither does the observer."],
                arrows=[(sm[f["source"]], sm[f["target"]], "real", "message")], focus=[sm[f["source"]], sm["mg0"]],
                badges={sm["mg0"]: [("Receiver", "info")]}))
        for s in inf:
            f = s["facts"]
            guess = "abstained (no guess)" if f["abstained"] or f["guess"] is None else mg_name(f["guess"])
            post = ", ".join(f"{mg_name(k)} {_pct(v * 100)}" for k, v in sorted(f["posterior"].items()))
            frames.append(_frame(f"Sample: the observer's guess for event {f['event_id']}", [
                f"At {_fmt(f['time_s'], 1)} s, after seeing {f['n_observed']} messages, the observer guessed: {guess}.",
                f"Its belief about the sender: {post}.",
                f"Uncertainty: {_fmt(f['entropy_bits'], 3)} bits."],
                badges={sm["mg0"]: [("Receiver", "info")]} if f["guess"] is None else
                {sm["mg0"]: [("Receiver", "info")], sm[f["guess"]]: [("Observer's guess", "warn")]},
                focus=[sm[m] for m in senders]))
        note = (f"Showing {sample_n} of {_fmt(total)} observed messages and {len(inf)} of {_fmt(sample['total_inferences'])} "
                f"guesses (a sample). The full-run total is in the first step.")
        out.append({"label": SCOPE_NAMES[scope], "frames": frames, "numbers": full, "sample_note": note, "flood": False,
                    "scope": scope})
    return out


def build_model(engine_experiment: str, result: Any) -> Dict[str, Any]:
    """The Lab 4 scene of a result, or SecurityBlockError. A result with no block, or an experiment that is not one of
    the five, is the caller's concern (it simply has no Simulation)."""
    exp = EXPERIMENTS.get(engine_experiment)
    if exp is None:
        raise SecurityBlockError("not a Lab 4 experiment")
    if not isinstance(result, dict) or "security_visual" not in result:
        raise SecurityBlockError("the result carries no visual block")
    blk = result["security_visual"]
    preset, traffic, sm, pl = _check_head(blk, exp)
    if exp in ("4.1", "4.2", "4.3"):
        arms = _model_attack(exp, blk, result, sm)
    elif exp == "4.6":
        arms = _model_qan(blk, result, sm)
    else:
        arms = _model_anonymity(blk, result, sm)
    return {"exp": exp, "preset": preset, "traffic": traffic, "sites": dict(sm), "placement": dict(pl), "note": NOTE,
            "arms": arms, "scope": blk["model_scope"],
            "who": "Attacker" if exp != "4.6" else "Notifier"}
