"""Lab 5 picture, data side (no Qt): checks the result of one of the four ``lab.coord.*`` operations against itself and turns
it into plain-language frames. Nothing is simulated or invented here: every number, name and outcome in a frame is a value
of the result in hand. The result has no time series and no event timeline, so a frame is one arm or one sweep step (a
recorded total), never one second of a run.

A result whose ``data`` disagrees with its own table, figure or metrics, or that is missing a field, is refused with
``CoordBlockError``, so the Figure and Table keep showing the run exactly as before. See council/lab/L5-VISUAL-DESIGN.md.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

SCHEMA = 1
NOTE = ("Teaching model drawn from this run's recorded totals; it is not a second-by-second recording and it does not "
        "change the result")
EXPERIMENTS = {"lab.coord.setpoints": "5.1", "lab.coord.reserve": "5.2", "lab.coord.demand_vs_command": "5.3",
               "lab.coord.breaker_sis": "5.4"}
CLASS_WORDS = {"MMS": "control (MMS)", "DNP3": "bulk (DNP3)", "C37_118": "telemetry (C37.118)"}
STATE_WORDS = {"fresh": "Fresh setpoint", "holding": "Holding last good setpoint (about 2 s)",
               "fallback": "Fell back to local droop"}
MAX_ROWS = 40
PACKETS = 10                                              # marks drawn on the link; they stand for all issued setpoints


class CoordBlockError(ValueError):
    """The result cannot be drawn: a field is missing, of the wrong kind, or disagrees with the result's own table."""


def _fail(msg: str) -> None:
    raise CoordBlockError(msg)


def _isnum(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def _isint(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _eq(a: Any, b: Any) -> bool:
    if _isnum(a) and _isnum(b):
        return abs(float(a) - float(b)) < 1e-9
    return a == b


def _need(d: Any, keys: Tuple[str, ...], what: str, nums: Tuple[str, ...] = ()) -> Dict[str, Any]:
    if not isinstance(d, dict):
        _fail(f"{what} is not an object")
    for k in keys:
        if k not in d:
            _fail(f"{what} has no {k}")
    for k in nums:
        if not _isnum(d[k]):
            _fail(f"{what}: {k} is not a number")
    return d


def _same_rows(rows: Any, want: List[List[Any]], what: str) -> None:
    if not isinstance(rows, list) or len(rows) != len(want):
        _fail(f"{what}: the table has a different number of rows")
    for i, (got, w) in enumerate(zip(rows, want)):
        if not isinstance(got, list) or len(got) < len(w) or not all(_eq(a, b) for a, b in zip(got, w)):
            _fail(f"{what}: table row {i + 1} differs from the data")


def _yn(v: Any) -> str:
    return "yes" if v else "no"


def _cell(v: Any) -> Any:
    return "-" if v is None else v


def _fmt(v: Any, nd: int = 3) -> str:
    return f"{float(v):.{nd}f}".rstrip("0").rstrip(".") if _isnum(v) else "not recorded"


def _frame(title: str, lines: List[str], scene: Dict[str, Any], detail: Optional[List[str]] = None) -> Dict[str, Any]:
    return {"title": title, "lines": lines, "detail": detail or [], "scene": scene, "arrows": [], "badges": {}, "gates": [],
            "focus": [], "attack": scene.get("attack", False)}


def _head(result: Any) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    if not isinstance(result, dict):
        _fail("the result is not an object")
    for k in ("data", "table", "figure", "metrics"):
        if not isinstance(result.get(k), dict):
            _fail(f"the result has no {k} object")
    t = result["table"]
    if not isinstance(t.get("rows"), list) or not 0 < len(t["rows"]) <= MAX_ROWS:
        _fail("the table has no rows, or too many")
    return result["data"], t, result["figure"], result["metrics"]


# ---------------------------------------------------------------- 5.1
def _model_setpoints(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    data, table, fig, met = _head(result)
    sweep = data.get("sweep")
    if not isinstance(sweep, list) or not 0 < len(sweep) <= MAX_ROWS:
        _fail("5.1: no sweep")
    nk = ("intensity", "link_load", "issued", "on_time", "late", "dropped", "missed_pct", "fallback_ticks", "fallback_pct",
          "eens", "eens_crit")
    arms = list(sweep) + [data.get("comparison")]
    for a in arms:
        _need(a, nk + ("class",), "5.1 step", nk)
        if a["class"] not in CLASS_WORDS:
            _fail("5.1: unknown traffic class")
        if min(a["issued"], a["on_time"], a["late"], a["dropped"], a["fallback_ticks"]) < 0 or a["link_load"] < 0:
            _fail("5.1: a negative count")
        if a["on_time"] + a["dropped"] > a["issued"] or a["late"] > a["issued"]:
            _fail("5.1: more setpoints than were issued")
        want = round(100.0 * a["dropped"] / a["issued"], 1) if a["issued"] else 0.0
        if not _eq(a["missed_pct"], want):
            _fail("5.1: the missed percentage is not dropped over issued")
    if data.get("steps") != [a["intensity"] for a in sweep]:
        _fail("5.1: the steps do not match the sweep")
    rows = table["rows"]
    if len(rows) != len(arms):
        _fail("5.1: the table has a different number of rows")
    for r, a in zip(rows, arms):
        got = r[1:9] if isinstance(r, list) and len(r) >= 9 else None
        want = [a["intensity"], round(a["link_load"], 2), a["issued"], a["on_time"], a["dropped"], a["missed_pct"],
                a["fallback_ticks"], a["fallback_pct"]]
        if got is None or not all(_eq(x, y) for x, y in zip(got, want)):
            _fail("5.1: a table row differs from the data")
    ser = fig.get("series")
    if (not isinstance(ser, list) or len(ser) < 2 or [round(x, 6) for x in ser[0].get("y", [])] != [a["missed_pct"] for a in sweep]
            or ser[1].get("y") != [a["fallback_pct"] for a in sweep]):
        _fail("5.1: the figure does not match the data")
    last, comp = sweep[-1], arms[-1]
    if not (_eq(met.get("dropped_max"), last["dropped"]) and _eq(met.get("link_load_max"), round(last["link_load"], 2))
            and _eq(met.get("comparison_fallback_pct"), comp["fallback_pct"])):
        _fail("5.1: the metrics do not match the data")
    flood = met.get("flood_class")
    if flood not in CLASS_WORDS.values() or CLASS_WORDS[last["class"]] != flood:
        _fail("5.1: the flood class does not match")

    def frame(a: Dict[str, Any], i: int, n: int, comparison: bool) -> Dict[str, Any]:
        state = "fallback" if a["fallback_ticks"] > 0 else "holding" if a["dropped"] > 0 else "fresh"
        cls = CLASS_WORDS[a["class"]]
        crossed = min(PACKETS, max(1 if a["dropped"] else 0, round(PACKETS * a["dropped"] / a["issued"]))) if a["issued"] else 0
        title = (f"Comparison: {a['intensity']} messages per tick of {cls} traffic" if comparison else
                 f"{cls.capitalize()} flood at {a['intensity']} messages per tick")
        lines = [f"Busiest link load {a['link_load']:.2f}" + (" (above 1: the link is full)" if a["link_load"] > 1 else " (room left)") + ".",
                 f"{a['issued']:,} setpoints issued: {a['on_time']:,} on time, {a['late']:,} late, {a['dropped']:,} dropped "
                 f"({a['missed_pct']}%).",
                 f"Generators: {STATE_WORDS[state].lower()}. Local fallback: {a['fallback_pct']}% of microgrid-ticks "
                 f"({a['fallback_ticks']:,} ticks)."]
        det = [f"Energy not served in the critical load: {_fmt(a['eens_crit'], 6)} kWh (all load: {_fmt(a['eens'], 6)} kWh)."]
        if state != "fresh":
            det.append("A setpoint that does not arrive on time is dropped; the generator holds the last good setpoint for about 2 s "
                       "and falls back to local droop control only if no fresh one arrives in that time.")
        scene = {"kind": "setpoints", "intensity": a["intensity"], "cls": cls, "link_load": a["link_load"], "state": state,
                 "packets": PACKETS, "crossed": crossed, "issued": a["issued"], "on_time": a["on_time"], "late": a["late"],
                 "dropped": a["dropped"], "missed_pct": a["missed_pct"], "fallback_pct": a["fallback_pct"],
                 "fallback_ticks": a["fallback_ticks"], "eens_crit": a["eens_crit"], "attack": state != "fresh",
                 "flood": a["intensity"] > 0}
        return _frame(title, lines, scene, det)

    swp = [frame(a, i, len(sweep), False) for i, a in enumerate(sweep)]
    nums = [f"Flood sizes: {', '.join(str(a['intensity']) for a in sweep)} messages per tick",
            f"First step with link load above 1: {_cell(met.get('first_link_over_1'))}",
            f"First step with a local fallback: {_cell(met.get('first_fallback'))}"]
    return [{"label": f"Sweep: {flood} flood", "frames": swp, "numbers": nums, "sample_note": ""},
            {"label": f"Comparison: {CLASS_WORDS[comp['class']]} flood", "frames": [frame(comp, 0, 1, True)],
             "numbers": [f"Same size ({comp['intensity']} messages per tick), another traffic class."], "sample_note": ""}]


# ---------------------------------------------------------------- 5.2
def _seam_of(data: Dict[str, Any], met: Dict[str, Any]) -> Dict[str, Any]:
    seam = _need(data.get("seam"), ("base", "ufls_off"), "5.2 seam")
    for k in ("base", "ufls_off"):
        _need(seam[k], ("nadir", "eens", "stage"), f"5.2 seam {k}", ("nadir", "eens", "stage"))
    if not (_eq(met.get("seam_nadir_base"), seam["base"]["nadir"]) and _eq(met.get("seam_nadir_ufls_off"), seam["ufls_off"]["nadir"])):
        _fail("5.2: the island-run metrics do not match the data")
    return {"nadir_on": seam["base"]["nadir"], "nadir_off": seam["ufls_off"]["nadir"], "stage": int(seam["base"]["stage"])}


def _model_reserve(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    data, table, fig, met = _head(result)
    seam = _seam_of(data, met)
    panel = met.get("panel")
    if panel == "battery energy":
        arms = data.get("arms")
        if not isinstance(arms, list) or not 0 < len(arms) <= MAX_ROWS:
            _fail("5.2: no battery arms")
        for a in arms:
            _need(a, ("battery_kwh", "max_kw", "eens", "eens_crit", "peak_kw", "empty_min", "final_kwh"), "5.2 battery arm",
                  ("battery_kwh", "max_kw", "eens", "eens_crit", "peak_kw", "final_kwh"))
            if a["empty_min"] is not None and not _isnum(a["empty_min"]):
                _fail("5.2: empty_min is not a number")
            if a["battery_kwh"] < 0 or a["final_kwh"] < 0 or a["final_kwh"] > a["battery_kwh"] + 1e-6 or a["peak_kw"] > a["max_kw"] + 1e-6:
                _fail("5.2: a battery value is out of range")
        _same_rows(table["rows"], [[a["battery_kwh"], a["max_kw"], round(a["eens"], 3), round(a["eens_crit"], 3), a["peak_kw"],
                                    _cell(a["empty_min"]), a["final_kwh"]] for a in arms], "5.2")
        ser = fig.get("series")
        if not isinstance(ser, list) or not ser or ser[0].get("y") != [round(a["eens"], 3) for a in arms]:
            _fail("5.2: the figure does not match the data")
        _need(met, ("drop_pct", "shortfall_kw"), "5.2 metrics", ("drop_pct", "shortfall_kw"))
        if not _eq(met.get("eens_no_battery"), arms[0]["eens"]):
            _fail("5.2: the metrics do not match the data")
        axis = (min(seam["nadir_on"], seam["nadir_off"]) - 0.3, 60.2)
        frames = []
        for a in arms:
            cap = a["battery_kwh"]
            if cap <= 0:
                what = "No battery."
            elif a["empty_min"] is None:
                what = f"The battery was never emptied; {_fmt(a['final_kwh'])} kWh were left at the end of the hour."
            else:
                what = f"The battery emptied at minute {_fmt(a['empty_min'], 1)} of the hour."
            lines = [f"Generation falls {_fmt(met['drop_pct'], 1)}% at minute 5 (a shortfall of {_fmt(met['shortfall_kw'], 1)} kW). {what}",
                     f"Energy not served: {_fmt(a['eens'])} kWh (critical load {_fmt(a['eens_crit'])} kWh). Peak battery power "
                     f"{_fmt(a['peak_kw'], 1)} kW of {_fmt(a['max_kw'], 1)} kW.",
                     "The frequency strip is a different model and is not joined to the battery."]
            scene = {"kind": "battery", "cap": cap, "max_kw": a["max_kw"], "left": a["final_kwh"], "empty_min": a["empty_min"],
                     "peak_kw": a["peak_kw"], "eens": a["eens"], "eens_crit": a["eens_crit"], "drop_pct": met["drop_pct"],
                     "shortfall_kw": met["shortfall_kw"], "seam": seam, "axis": axis, "attack": False}
            frames.append(_frame(f"Battery of {_fmt(cap, 1)} kWh, limited to {_fmt(a['max_kw'], 1)} kW", lines, scene))
        return [{"label": "Battery energy panel", "frames": frames,
                 "numbers": [f"Battery sizes: {', '.join(_fmt(a['battery_kwh'], 1) for a in arms)} kWh"], "sample_note": ""}]
    if panel == "frequency protection":
        on, off = data.get("on"), data.get("off")
        if not isinstance(on, list) or not isinstance(off, list) or not 0 < len(on) <= MAX_ROWS or len(on) != len(off):
            _fail("5.2: shedding on and off do not pair up")
        for a, b in zip(on, off):
            for x in (a, b):
                _need(x, ("loss_pct", "nadir", "stage", "collapsed"), "5.2 frequency arm", ("loss_pct", "nadir", "stage"))
                if not isinstance(x["collapsed"], bool) or x["stage"] < 0:
                    _fail("5.2: a frequency value is out of range")
            if a["loss_pct"] != b["loss_pct"]:
                _fail("5.2: shedding on and off are at different losses")
        _same_rows(table["rows"], [[a["loss_pct"], a["nadir"], a["stage"], _yn(a["collapsed"]), b["nadir"], _yn(b["collapsed"])]
                                   for a, b in zip(on, off)], "5.2")
        ser = fig.get("series")
        if (not isinstance(ser, list) or len(ser) < 2 or ser[0].get("y") != [a["nadir"] for a in on]
                or ser[1].get("y") != [b["nadir"] for b in off]):
            _fail("5.2: the figure does not match the data")
        if not (_eq(met.get("nadir_on_max"), on[-1]["nadir"]) and _eq(met.get("nadir_off_max"), off[-1]["nadir"])):
            _fail("5.2: the metrics do not match the data")
        axis = (min(x["nadir"] for x in on + off) - 0.3, 60.2)
        frames = []
        for a, b in zip(on, off):
            lines = [f"Generation lost: {a['loss_pct']}% of the load at 5 s.",
                     f"Load shedding on: lowest {_fmt(a['nadir'])} Hz, {a['stage']} shedding stage(s) used, "
                     f"{'island collapsed' if a['collapsed'] else 'island held'}.",
                     f"Load shedding off: lowest {_fmt(b['nadir'])} Hz, {'island collapsed' if b['collapsed'] else 'island held'}.",
                     "The battery is a different model and is not part of this panel."]
            scene = {"kind": "freq", "loss_pct": a["loss_pct"], "on": {k: a[k] for k in ("nadir", "stage", "collapsed")},
                     "off": {k: b[k] for k in ("nadir", "stage", "collapsed")}, "axis": axis, "attack": False}
            frames.append(_frame(f"{a['loss_pct']}% of the generation lost", lines, scene))
        return [{"label": "Frequency protection panel", "frames": frames,
                 "numbers": [f"Generation lost: {', '.join(str(a['loss_pct']) for a in on)}%"], "sample_note": ""}]
    _fail("5.2: unknown panel")
    return []


# ---------------------------------------------------------------- 5.3
D_LABELS = ["Baseline (island only)", "Demand attack", "Forged breaker command", "Forged command, authenticated", "Both attacks",
            "Both attacks, commands authenticated", "Demand attack, hardened + QDS armed"]


def _model_demand_command(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    data, table, fig, met = _head(result)
    arms = data.get("arms")
    if not isinstance(arms, list) or [a.get("label") if isinstance(a, dict) else None for a in arms] != D_LABELS:
        _fail("5.3: the arms are not the seven expected")
    for a in arms:
        _need(a, ("nadir", "final", "collapsed", "stage", "breaker_ticks", "rejected", "demand_ticks"), "5.3 arm", ("nadir", "final", "stage"))
        if not isinstance(a["collapsed"], bool) or a["nadir"] > 60.5 or a["nadir"] < 40.0:
            _fail("5.3: an arm value is out of range")
    _same_rows(table["rows"], [[a["label"], a["nadir"], a["final"], _yn(a["collapsed"]), a["stage"], _cell(a["breaker_ticks"]),
                                _cell(a["rejected"]), _cell(a["demand_ticks"])] for a in arms], "5.3")
    if fig.get("values") != [round(60.0 - a["nadir"], 3) for a in arms]:
        _fail("5.3: the figure does not match the data")
    if not (_eq(met.get("nadir_base"), arms[0]["nadir"]) and _eq(met.get("nadir_demand"), arms[1]["nadir"])
            and _eq(met.get("nadir_command"), arms[2]["nadir"]) and _eq(met.get("nadir_both_auth"), arms[5]["nadir"])):
        _fail("5.3: the metrics do not match the data")
    base = arms[0]
    dip_max = max(60.0 - a["nadir"] for a in arms)

    def side(i: int, who: List[str], auth: bool = False, defended: bool = False) -> Dict[str, Any]:
        a = arms[i]
        return {"title": a["label"], "who": who, "auth": auth, "defended": defended, "nadir": a["nadir"], "final": a["final"],
                "collapsed": a["collapsed"], "stage": a["stage"], "rejected": a["rejected"], "breaker_ticks": a["breaker_ticks"],
                "demand_ticks": a["demand_ticks"]}

    def words(s: Dict[str, Any]) -> str:
        out = (f"{s['title']}: lowest {_fmt(s['nadir'])} Hz (dip {_fmt(60.0 - s['nadir'])} Hz), final {_fmt(s['final'])} Hz, "
               f"{'island collapsed' if s['collapsed'] else 'island held'}")
        if s["rejected"]:
            out += f", {s['rejected']} forged commands rejected"
        return out + "."

    plan = [("Baseline: the island disturbance alone", [side(0, [])]),
            ("Each attack alone: demand versus forged command", [side(1, ["demand"]), side(2, ["command"])]),
            ("Authentication: the forged command is rejected, the demand attack is not", [side(1, ["demand"]), side(3, ["command"], auth=True)]),
            ("Both attacks together, then with the commands authenticated", [side(4, ["demand", "command"]), side(5, ["demand", "command"], auth=True)]),
            ("Demand attack with the hardened defence and QDS armed", [side(1, ["demand"]), side(6, ["demand"], defended=True)])]
    frames = []
    for title, sides in plan:
        lines = [words(s) for s in sides] + [f"Baseline dip for comparison: {_fmt(60.0 - base['nadir'])} Hz."]
        det = []
        if any(s["defended"] for s in sides) and arms[6]["nadir"] == arms[1]["nadir"] and arms[6]["final"] == arms[1]["final"]:
            det.append("The armed options change nothing against the demand attack in this run.")
        frames.append(_frame(title, lines, {"kind": "demand_command", "sides": sides, "base_nadir": base["nadir"], "dip_max": dip_max,
                                              "attack": any(s["who"] for s in sides)}, det))
    return [{"label": "Demand attack versus forged command", "frames": frames,
             "numbers": [f"Attack size: {_fmt(met.get('size_pct'), 1)}% of 540 kW ({met.get('mode')})"], "sample_note": ""}]


# ---------------------------------------------------------------- 5.4
S_LABELS = ["No attack, no SIS", "No attack, SIS", "Breaker command, no SIS", "Breaker command, SIS", "Breaker command, SIS, TRITON",
            "Breaker command, TRITON, authenticated SIS"]


def _model_breaker_sis(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    data, table, fig, met = _head(result)
    arms = data.get("arms")
    if not isinstance(arms, list) or [a.get("label") if isinstance(a, dict) else None for a in arms] != S_LABELS:
        _fail("5.4: the arms are not the six expected")
    for a in arms:
        _need(a, ("nadir", "collapsed", "breaker_ticks", "sis_enabled", "sis_tripped", "shed_ticks", "accepted", "reprogram_rejected",
                  "injected", "eens", "operates", "gen_loss_kw"), "5.4 arm", ("nadir", "eens"))
        if not isinstance(a["collapsed"], bool) or a["nadir"] > 60.5 or a["nadir"] < 40.0:
            _fail("5.4: an arm value is out of range")
        for k in ("sis_enabled", "sis_tripped"):
            if a[k] is not None and not isinstance(a[k], bool):
                _fail(f"5.4: {k} is not yes or no")
        for k in ("breaker_ticks", "shed_ticks", "accepted", "reprogram_rejected", "injected"):
            if a[k] is not None and (not _isint(a[k]) or a[k] < 0):
                _fail(f"5.4: {k} is not a count")
    _same_rows(table["rows"], [[a["label"], a["nadir"], _yn(a["collapsed"]), "-" if a["sis_tripped"] is None else _yn(a["sis_tripped"]),
                                _cell(a["shed_ticks"]), _cell(a["accepted"]), _cell(a["reprogram_rejected"]), _cell(a["injected"]),
                                _cell(a["breaker_ticks"]), round(a["eens"], 6)] for a in arms], "5.4")
    if fig.get("values") != [round(60.0 - a["nadir"], 3) for a in arms]:
        _fail("5.4: the figure does not match the data")
    if not (_eq(met.get("nadir_bare"), arms[2]["nadir"]) and _eq(met.get("nadir_triton"), arms[4]["nadir"])
            and met.get("collapsed_bare") == _yn(arms[2]["collapsed"]) and met.get("collapsed_authenticated") == _yn(arms[5]["collapsed"])):
        _fail("5.4: the metrics do not match the data")
    frames = []
    for a in arms:
        attack = a["breaker_ticks"] is not None
        triton = bool(a["injected"])
        if a["sis_enabled"] is None:
            sis = "none"
        elif a["sis_enabled"] is False:
            sis = "off"
        else:
            sis = "tripped" if a["sis_tripped"] else "armed"
        lines = []
        lines.append(f"Forged breaker command: {a['operates']} operate messages, breaker open for {a['breaker_ticks']} ticks "
                     f"({_fmt(a['gen_loss_kw'], 1)} kW of generation tripped)." if attack else "No forged breaker command in this arm.")
        lines.append({"none": "No safety system (SIS) in this arm.",
                      "tripped": f"SIS tripped and shed load for {a['shed_ticks']} ticks.",
                      "armed": "SIS present but it did not trip.",
                      "off": f"TRITON reprogrammed the SIS ({a['accepted']} reprograms accepted): it no longer trips ({a['shed_ticks']} shed ticks)."}[sis]
                     + (f" {a['reprogram_rejected']} TRITON reprogram attempts were rejected." if triton and a["reprogram_rejected"] else ""))
        lines.append(f"Microgrid: {'island collapsed' if a['collapsed'] else 'island held'} (lowest {_fmt(a['nadir'])} Hz). "
                     "Every arm starts with an island at 5 s.")
        det = []
        if sis == "tripped" and attack:
            det.append("The SIS trips on the island disturbance itself, about 2 s after islanding and before the forged command arrives; "
                       "it does not react to the command.")
        scene = {"kind": "breaker_sis", "attack": attack, "triton": triton, "breaker_ticks": a["breaker_ticks"], "sis": sis,
                 "shed_ticks": a["shed_ticks"], "accepted": a["accepted"], "rejected": a["reprogram_rejected"],
                 "collapsed": a["collapsed"], "nadir": a["nadir"], "gen_loss_kw": a["gen_loss_kw"], "operates": a["operates"]}
        frames.append(_frame(a["label"], lines, scene, det))
    return [{"label": "Forged breaker command against the safety system", "frames": frames,
             "numbers": [f"Generation tripped: {_fmt(met.get('gen_loss_kw'), 1)} kW ({_fmt(met.get('gen_loss_pct'), 1)}%)"], "sample_note": ""}]


_BUILDERS = {"lab.coord.setpoints": _model_setpoints, "lab.coord.reserve": _model_reserve,
             "lab.coord.demand_vs_command": _model_demand_command, "lab.coord.breaker_sis": _model_breaker_sis}


def build_model(engine_experiment: str, result: Any) -> Dict[str, Any]:
    """The Lab 5 picture model of a real result, or CoordBlockError. Dispatches strictly on the engine experiment id."""
    if engine_experiment not in _BUILDERS:
        _fail("not a Lab 5 experiment")
    if not isinstance(result, dict):
        _fail("the result is not an object")
    try:
        arms = _BUILDERS[engine_experiment](result)
    except CoordBlockError:
        raise
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, ZeroDivisionError) as e:
        raise CoordBlockError(f"the result could not be read: {type(e).__name__}") from e
    if not arms or not all(a["frames"] for a in arms):
        _fail("no frames")
    exp = EXPERIMENTS[engine_experiment]
    return {"exp": exp, "engine": engine_experiment, "schema": SCHEMA, "note": NOTE, "arms": arms}


__all__ = ["CoordBlockError", "build_model", "EXPERIMENTS", "NOTE", "STATE_WORDS", "PACKETS"]
