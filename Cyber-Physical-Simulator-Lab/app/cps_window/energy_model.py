"""Recorded Lab 1 power and frequency series prepared for the Energy replay.

The model chooses plotted samples. It never interpolates or runs a physical model.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List


class EnergyModelError(ValueError):
    """A result cannot support the requested replay."""


DAY_OPS = {"lab.power.solar_day", "lab.power.wind_day", "lab.power.mix_day"}
FREQUENCY_OP = "lab.power.freq_event"


def _number(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise EnergyModelError(f"{name} is missing or is not a finite number")
    return value


def _series(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    figure = result.get("figure")
    if not isinstance(figure, dict) or not isinstance(figure.get("series"), list):
        raise EnergyModelError("the figure has no recorded series")
    valid = []
    for raw in figure["series"]:
        if not isinstance(raw, dict) or not isinstance(raw.get("label"), str):
            raise EnergyModelError("a figure series has no label")
        x, y = raw.get("x"), raw.get("y")
        if not isinstance(x, list) or not isinstance(y, list) or not x or len(x) != len(y):
            raise EnergyModelError(f"the {raw['label']} series is missing samples")
        for i, (time, value) in enumerate(zip(x, y)):
            _number(time, f"{raw['label']} x[{i}]")
            _number(value, f"{raw['label']} y[{i}]")
        if any(x[i] <= x[i - 1] for i in range(1, len(x))):
            raise EnergyModelError(f"the {raw['label']} series has unordered times")
        valid.append(raw)
    return valid


def _same_x(a: Dict[str, Any], b: Dict[str, Any]) -> None:
    if a["x"] != b["x"]:
        raise EnergyModelError(f"the {a['label']} and {b['label']} series have different sample times")


def _day(experiment_id: str, series: List[Dict[str, Any]]) -> Dict[str, Any]:
    arms = []
    if experiment_id == "lab.power.mix_day":
        by_label = {s["label"]: s for s in series}
        sources = [(name, label, by_label[label]) for name, label in
                   (("Solar", "solar"), ("Wind", "wind"), ("SMR", "nuclear (SMR)")) if label in by_label]
        if not sources:
            raise EnergyModelError("the figure has no solar, wind, or SMR power series")
        reference = sources[0][2]
        total = by_label.get("total supply")
        load = by_label.get("demand")
        for _, _, source in sources:
            _same_x(reference, source)
        for other in (total, load):
            if other is not None:
                _same_x(reference, other)
        frames = []
        for i, hour in enumerate(reference["x"]):
            frames.append({"x": hour, "sources": [{"name": name, "label": label, "kw": source["y"][i]}
                                                    for name, label, source in sources],
                           "total_kw": total["y"][i] if total is not None else None,
                           "load_kw": load["y"][i] if load is not None else None})
        arms.append({"label": "Supply mix", "frames": frames})
    else:
        kind = "Solar" if experiment_id == "lab.power.solar_day" else "Wind"
        choices = [s for s in series if s["label"] != "clear-sky limit"]
        if not choices:
            raise EnergyModelError(f"the figure has no {kind.lower()} output series")
        for source in choices:
            frames = [{"x": hour, "sources": [{"name": kind, "label": source["label"], "kw": source["y"][i]}],
                       "total_kw": None, "load_kw": None} for i, hour in enumerate(source["x"])]
            arms.append({"label": source["label"], "frames": frames})
    for arm in arms:
        finish_day_arm(arm)
    return {"mode": "day", "experiment_id": experiment_id, "arms": arms}


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def finish_day_arm(arm: Dict[str, Any]) -> None:
    """Add the derived numbers: each frame's supply (sum of the source kW values) and the day's peak supply."""
    for frame in arm["frames"]:
        frame["supply_kw"] = sum(s["kw"] for s in frame["sources"])
    arm["peak_supply_kw"] = max(f["supply_kw"] for f in arm["frames"])


def scale_kw(arm: Dict[str, Any]) -> float:
    """The largest plotted kW in a day arm (sources, total supply, load), at least 1 kW; bars and pictures scale to it."""
    frames = arm["frames"]
    top = max((s["kw"] for f in frames for s in f["sources"]), default=0.0)
    for key in ("total_kw", "load_kw"):
        top = max([top] + [f[key] for f in frames if f[key] is not None])
    return max(1.0, top)


def graphics_params(arm: Dict[str, Any], index: int, mode: str = "day") -> Dict[str, Any]:
    """Unit-interval (0 to 1) picture parameters and rotation angles for one playhead position, from series values only."""
    frames = arm["frames"]
    if mode != "day":
        initial = arm["initial_hz"] or 1.0
        angle = 0.0
        for frame in frames[:index + 1]:
            angle += 30.0 * frame["frequency_hz"] / initial   # one step of spin per sample, scaled by recorded Hz
        return {"rotor_deg": angle % 360.0}
    top = scale_kw(arm)
    frame = frames[index]
    peak = arm["peak_supply_kw"]
    params: Dict[str, Any] = {
        "sources": {s["name"]: _clamp01(s["kw"] / top) for s in frame["sources"]},
        "supply": _clamp01(frame["supply_kw"] / peak) if peak > 0 else 0.0,
        "supply_scale": _clamp01(frame["supply_kw"] / top),
        "load": _clamp01(frame["load_kw"] / top) if frame["load_kw"] is not None else None,
    }
    angle = 0.0   # the turbine turns a little each sample, faster when the recorded wind kW is higher
    for earlier in frames[:index + 1]:
        for s in earlier["sources"]:
            if s["name"] == "Wind":
                angle += 40.0 * _clamp01(s["kw"] / top)
    params["wind_deg"] = angle % 360.0
    return params


def _frequency(result: Dict[str, Any], series: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(series) < 2:
        raise EnergyModelError("the figure needs chosen-hour and 02:00 frequency series")
    data = result.get("data")
    if not isinstance(data, dict):
        raise EnergyModelError("the frequency outcome data is missing")
    markers = result["figure"].get("markers", [])
    if not isinstance(markers, list):
        markers = []
    event_s = next((m["x"] for m in markers if isinstance(m, dict) and isinstance(m.get("label"), str)
                    and m["label"].startswith("event at ")
                    and type(m.get("x")) in (int, float) and math.isfinite(m["x"])), None)
    arms = []
    for key, source in zip(("chosen", "night"), series[:2]):
        stats = data.get(key)
        if not isinstance(stats, dict):
            raise EnergyModelError(f"the {key} frequency outcome is missing")
        nadir = _number(stats.get("freq_nadir_hz"), f"data.{key}.freq_nadir_hz")
        rocof = _number(stats.get("freq_rocof_05s_hz_s"), f"data.{key}.freq_rocof_05s_hz_s")
        stage = stats.get("ufls_stage")
        if type(stage) is not int or stage < 0:
            raise EnergyModelError(f"data.{key}.ufls_stage is missing")
        for flag in ("island_collapsed", "der_tripped"):
            if type(stats.get(flag)) is not bool:
                raise EnergyModelError(f"data.{key}.{flag} is missing")
        frames = [{"x": t, "frequency_hz": source["y"][i]} for i, t in enumerate(source["x"])]
        arms.append({"label": source["label"], "frames": frames, "initial_hz": source["y"][0],
                     "nadir_hz": nadir, "rocof_hz_s": rocof, "ufls_stage": stage,
                     "island_collapsed": stats["island_collapsed"], "der_tripped": stats["der_tripped"],
                     "event_s": event_s})
    return {"mode": "frequency", "experiment_id": FREQUENCY_OP, "arms": arms}


def build_model(experiment_id: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """Return replay arms from an engine result, or explain why it cannot be replayed."""
    if experiment_id not in DAY_OPS and experiment_id != FREQUENCY_OP:
        raise EnergyModelError("Energy replay is unavailable for this experiment")
    if not isinstance(result, dict):
        raise EnergyModelError("the result is missing")
    series = _series(result)
    if experiment_id in DAY_OPS:
        return _day(experiment_id, series)
    return _frequency(result, series)


__all__ = ["EnergyModelError", "build_model", "graphics_params", "scale_kw", "DAY_OPS", "FREQUENCY_OP"]
