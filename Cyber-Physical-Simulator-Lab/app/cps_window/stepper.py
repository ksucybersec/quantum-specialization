"""Step-by-step view of a QKD run: what happened to each of the first pulses, one at a time.

Driven by recorded trace, metrics and data (no new randomness or physics): stepping back, scrubbing and replaying
show the same story. Every visual cue has selectable words in the inspector. The Table tab holds the same rows,
and its selection follows the current recorded pulse.
"""
from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import QEvent, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QKeySequence, QPainter, QPen, QShortcut
from cps_window import qkd_art
from cps_window.qkd_scene import SIFT_LABELS, eve_in_run, scene_for
from cps_window.theme import BAND_ALPHA, DEFAULT, Theme
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QLayout, QPushButton, QSizePolicy, QSlider, QTabWidget, QTextEdit,
    QVBoxLayout, QWidget,
)


class VisualBlockError(ValueError):
    pass


VISUAL_MAX_BYTES = 32768


class _VisualSchema:
    """Window-owned copies of schema constants, with no engine dependency."""
    PROTOCOLS = ("bb84", "six_state", "b92", "sarg04", "e91", "cow")
    TRACE_WINDOW = 60
    RAW_BITS_KEPT = 4096
    NAMES = {"Z": ("0", "1"), "X": ("+", "-"), "Y": ("+i", "-i")}
    SARG04_BIT = {"X": 0, "Z": 1}
    E91_ALICE = (0, 45, 90)
    E91_BOB = (45, 90, 135)
    E91_KEY_PAIRS = {(1, 0), (2, 1)}
    E91_CHSH_PAIRS = {(0, 0): 1, (0, 2): -1, (2, 0): 1, (2, 2): 1}
    E91_MIN_PER_TERM = 5
    CHSH_CLASSICAL = 2.0
    COW_MIN_MONITOR = 20
    COW_VISIBILITY_MIN = 0.90
    ESTIMATE_BASIS = {
        "bb84": "BB84 finite-key formula (research helper): the protocol it was written for.",
        "six_state": "BB84 formula applied to six-state: conservative (six-state admits a slightly better bound).",
        "e91": "BB84-equivalent formula (entanglement-based BBM92 argument); the Bell test here is only a pass/fail gate.",
        "b92": "ILLUSTRATIVE PROXY: the BB84 formula is not a proven bound for B92.",
        "sarg04": "ILLUSTRATIVE PROXY: the BB84 formula is not a proven bound for SARG04.",
        "cow": "ILLUSTRATIVE PROXY: COW security needs more than the data-line error rate; the visibility check is only a pass/fail gate.",
    }

    @classmethod
    def bname(cls, basis):
        return {"Z": "Z (+)", "X": "X (x)", "Y": "Y (o)"}[basis]

    @classmethod
    def state_name(cls, basis, bit):
        return "|" + cls.NAMES[basis][bit] + ">"

    @staticmethod
    def b92_decode(basis, result):
        return None if result != 1 else 1 if basis == "Z" else 0

    @staticmethod
    def sarg04_decode(x, z, basis, result):
        return (1 if result != x else None) if basis == "X" else (0 if result != z else None)

    @staticmethod
    def _deg(value):
        return f"{value} deg"

    @staticmethod
    def _pm(value):
        return "+" if value == 1 else "-"


def validate_legacy(trace: Any) -> None:
    """Bound legacy input before any Stepper widget indexes it."""
    def integer(x, lo, hi):
        return type(x) is int and lo <= x <= hi

    if type(trace) is not dict or trace.get("protocol") not in _VisualSchema.PROTOCOLS:
        raise VisualBlockError("invalid legacy protocol")
    if (not integer(trace.get("version"), 1, 1) or not integer(trace.get("window"), 60, 60)
            or any(type(trace.get(k)) is not str or len(trace[k]) > 2048 for k in ("protocol_name", "status"))):
        raise VisualBlockError("invalid legacy header")
    n, shown, entries = trace.get("total_pulses"), trace.get("shown"), trace.get("entries")
    if not (integer(n, 1, 100000) and integer(shown, 1, 60) and shown == min(60, n)
            and type(entries) is list and len(entries) == shown):
        raise VisualBlockError("invalid legacy entry count")
    for i, entry in enumerate(entries, 1):
        if (type(entry) is not dict or not integer(entry.get("i"), i, i)
                or type(entry.get("kind")) is not str or entry["kind"] not in KINDS
                or any(type(entry.get(k)) is not str or len(entry[k]) > 2048
                       for k in ("alice", "eve", "bob", "outcome"))):
            raise VisualBlockError(f"invalid legacy pulse {i}")
    c = trace.get("counts")
    if (type(c) is not dict or any(not integer(c.get(k), 0, 100000)
                                   for k in ("sent", "detected", "sifted", "sample", "errors", "raw_key"))
            or c["sent"] != n or not c["sent"] >= c["detected"] >= c["sifted"] >= c["sample"]
            or c["raw_key"] != c["sifted"] - c["sample"] or c["errors"] > c["sample"]):
        raise VisualBlockError("invalid legacy counts")

def _validate_visual_result(out: Dict[str, Any]) -> None:
    """Check schema 1 and its legacy/table/result consistency independently."""
    def need(ok: bool, why: str) -> None:
        if not ok:
            raise VisualBlockError(why)

    def integer(x: Any, lo: int, hi: int) -> bool:
        return type(x) is int and lo <= x <= hi

    def bit(x: Any) -> bool:
        return integer(x, 0, 1)

    def spin(x: Any) -> bool:
        return type(x) is int and x in (-1, 1)

    def same_typed(actual: Any, expected: Any) -> bool:
        if type(actual) is not type(expected):
            return False
        if type(expected) is list:
            return len(actual) == len(expected) and all(same_typed(a, b) for a, b in zip(actual, expected))
        if type(expected) is dict:
            return actual.keys() == expected.keys() and all(same_typed(actual[k], v) for k, v in expected.items())
        return actual == expected

    sim = _VisualSchema
    trace = out["trace"]
    visual = trace["visual"]
    protocol = trace["protocol"]
    counts = trace["counts"]
    need(protocol in sim.PROTOCOLS and integer(trace["version"], 1, 1)
         and integer(trace["window"], sim.TRACE_WINDOW, sim.TRACE_WINDOW),
         "protocol or trace version")
    need(type(visual) is dict and set(visual) == {"schema_version", "entries", "checks"}
         and type(visual["schema_version"]) is int and visual["schema_version"] == 1, "root schema")
    size = len(json.dumps(visual, ensure_ascii=True, allow_nan=False).encode("utf-8"))
    need(size <= VISUAL_MAX_BYTES, "visual byte cap")
    need(type(visual["entries"]) is list and type(trace["entries"]) is list
         and integer(trace["total_pulses"], 1, 100000)
         and integer(trace["shown"], 0, sim.TRACE_WINDOW)
         and trace["shown"] == min(sim.TRACE_WINDOW, trace["total_pulses"])
         and len(visual["entries"]) == len(trace["entries"]) == trace["shown"]
         and len(out["table"]["rows"]) == trace["shown"] and all(type(row) is list and len(row) == len(out["table"]["columns"]) for row in out["table"]["rows"]), "entry or table length")
    need(all(integer(counts[k], 0, 100000) for k in ("sent", "detected", "sifted", "sample", "errors", "raw_key", "secret_bits"))
         and type(counts["estimated_bits_before_abort"]) in (int, float)
         and math.isfinite(counts["estimated_bits_before_abort"])
         and -100000 <= counts["estimated_bits_before_abort"] <= 100000
         and counts["sent"] == trace["total_pulses"] and counts["sent"] >= counts["detected"] >= counts["sifted"] >= counts["sample"]
         and counts["raw_key"] == counts["sifted"] - counts["sample"] and counts["errors"] <= counts["sample"], "counts")
    need(same_typed(out["data"]["counts"], counts) and all(same_typed(out["metrics"][k], counts[k]) for k in
         ("sent", "detected", "sifted", "sample", "errors", "raw_key", "secret_bits"))
         and type(out["figure"]["values"]) is list and len(out["figure"]["values"]) == 7
         and same_typed(out["figure"]["values"][6], counts["secret_bits"])
         and trace["outcome"] == out["metrics"]["outcome"]
         and trace["outcome"] in ("key", "no_secret_key", "aborted")
         and trace["status"] == out["metrics"]["status_text"]
         and out["metrics"]["aborted"] in ("yes", "no")
         and all(type(out["metrics"][k]) in (int, float) and math.isfinite(out["metrics"][k])
                 and 0 <= out["metrics"][k] <= 100 for k in ("qber_obs_pct", "qber_ub_pct")), "result totals/outcome")
    need(type(visual["checks"]) is dict and set(visual["checks"]) == {"bell", "coherence"}, "check keys")
    common = {"i", "detected", "eve_action", "noise_flipped", "sift_reason"}
    pm = {"alice_bit", "alice_basis", "alice_state", "bob_basis", "bob_result_before_noise",
          "bob_result", "eve_basis", "eve_result", "eve_resend_state"}
    family = ({"bb84": pm, "six_state": pm, "b92": pm | {"bob_inferred_bit"},
               "sarg04": pm | {"sarg_pair", "bob_inferred_bit"},
               "e91": {"alice_setting", "bob_setting", "alice_spin", "bob_spin_before_noise", "bob_spin", "eve_axis_deg", "eve_spin"},
               "cow": {"decoy", "time_bins", "alice_bit", "bob_route", "bob_result_before_noise", "bob_result", "monitor_port"}})[protocol]
    sample = out["data"]["sample_indices"]
    need(type(sample) is list and len(sample) <= 200 and all(integer(x, 0, counts["sifted"] - 1) for x in sample)
         and sample == sorted(set(sample)), "sample export")
    sampled = set(sample)
    raw_a, raw_b = out["data"]["alice_raw_bits"], out["data"]["bob_raw_bits"]
    need(type(raw_a) is str and type(raw_b) is str and len(raw_a) == len(raw_b) == min(counts["raw_key"], sim.RAW_BITS_KEPT)
         and set(raw_a + raw_b) <= {"0", "1"}
         and type(out["data"]["raw_truncated"]) is bool
         and out["data"]["raw_truncated"] == (counts["raw_key"] > sim.RAW_BITS_KEPT), "raw prefix")
    prefix = {"detected": 0, "sifted": 0, "sample": 0}
    prefix_bell = {k: [0, 0] for k in sim.E91_CHSH_PAIRS}
    prefix_monitor = prefix_dark = 0
    previous_si = -1
    for i, (v, old, row) in enumerate(zip(visual["entries"], trace["entries"], out["table"]["rows"])):
        need(type(v) is dict and set(v) == common | family and integer(v["i"], 1, sim.TRACE_WINDOW)
             and same_typed(old["i"], i + 1) and same_typed(row[0], i + 1) and v["i"] == i + 1
             and type(v["detected"]) is bool
             and type(v["eve_action"]) is str and type(v["sift_reason"]) is str, "entry shape/index")
        det = v["detected"]
        action = v["eve_action"]
        tapped = action != "none"
        need(action in ({"none", "time_measure_resend"} if protocol == "cow" else {"none", "intercept_resend"}), "action")
        # Keep the nullable noise rule separate from the action check.
        need(bool(old["eve"]) == tapped and (old["kind"] == "lost") == (not det), "legacy detection/Eve")
        prefix["detected"] += int(det)
        expected_kind = None
        key_a = key_b = None
        if protocol in ("bb84", "six_state", "b92", "sarg04"):
            bases = {"Z", "X", "Y"} if protocol == "six_state" else {"Z", "X"}
            need(bit(v["alice_bit"]) and type(v["alice_basis"]) is str and v["alice_basis"] in bases
                 and type(v["bob_basis"]) is str and v["bob_basis"] in bases, "prepare/basis")
            if protocol == "b92":
                need((v["alice_basis"], v["alice_state"]) == (("Z", "0") if v["alice_bit"] == 0 else ("X", "+")), "B92 state")
            elif protocol == "sarg04":
                pair = v["sarg_pair"]
                need(type(pair) is dict and set(pair) == {"x_sign", "z_sign"} and bit(pair["x_sign"]) and bit(pair["z_sign"])
                     and v["alice_basis"] in {"X", "Z"} and v["alice_bit"] == sim.SARG04_BIT[v["alice_basis"]]
                     and v["alice_state"] == sim.NAMES[v["alice_basis"]][pair["x_sign"] if v["alice_basis"] == "X" else pair["z_sign"]], "SARG pair")
            else:
                need(v["alice_state"] == sim.NAMES[v["alice_basis"]][v["alice_bit"]], "Alice state")
            need((v["eve_basis"] is None and v["eve_result"] is None and v["eve_resend_state"] is None) if not tapped else
                 (type(v["eve_basis"]) is str and v["eve_basis"] in bases and bit(v["eve_result"])
                  and v["eve_resend_state"] == sim.NAMES[v["eve_basis"]][v["eve_result"]]), "Eve measurement")
            need((v["bob_result_before_noise"] is None and v["bob_result"] is None and v["noise_flipped"] is None) if not det else
                 (bit(v["bob_result_before_noise"]) and bit(v["bob_result"])
                  and type(v["noise_flipped"]) is bool
                  and v["noise_flipped"] == (v["bob_result_before_noise"] != v["bob_result"])), "Bob measurement/noise")
            if det:
                if protocol in ("bb84", "six_state"):
                    reason = "bases_match" if v["alice_basis"] == v["bob_basis"] else "bases_differ"
                    key_b = v["bob_result"] if reason == "bases_match" else None
                elif protocol == "b92":
                    inferred = sim.b92_decode(v["bob_basis"], v["bob_result"])
                    reason = "b92_conclusive" if inferred is not None else "b92_inconclusive"
                    key_b = inferred
                else:
                    pair = v["sarg_pair"]
                    inferred = sim.sarg04_decode(pair["x_sign"], pair["z_sign"], v["bob_basis"], v["bob_result"])
                    reason = "sarg_conclusive" if inferred is not None else "sarg_inconclusive"
                    key_b = inferred
                expected_kind = ("key", "sampled") if key_b is not None else (("discarded",) if protocol in ("bb84", "six_state") else ("inconclusive",))
                key_a = v["alice_bit"] if key_b is not None else None
            else:
                reason, expected_kind = "lost", ("lost",)
            if protocol in ("b92", "sarg04"):
                inferred_bit = v["bob_inferred_bit"]
                need((inferred_bit is None or bit(inferred_bit)) and inferred_bit == key_b, "inference")
            if protocol in ("bb84", "six_state"):
                need(same_typed(row[1:], [v["alice_bit"], v["alice_basis"], "yes" if tapped else "no", v["bob_basis"],
                                    v["bob_result"] if det else "-", "yes" if det else "no",
                                    "yes" if det and reason == "bases_match" else "no" if det else "-",
                                    "yes" if key_b is not None else "no"]), "table measurement")
            elif protocol == "b92":
                need(same_typed(row[1:], [v["alice_bit"], "|" + v["alice_state"] + ">", "yes" if tapped else "no",
                                    v["bob_basis"], v["bob_result"] if det else "-", "yes" if det else "no",
                                    "yes" if key_b is not None else "no" if det else "-",
                                    key_b if key_b is not None else "-"]), "table measurement")
            else:
                pair = v["sarg_pair"]
                label = "|" + sim.NAMES[v["alice_basis"]][pair["x_sign"] if v["alice_basis"] == "X" else pair["z_sign"]] + ">"
                pair_label = sim.state_name("X", pair["x_sign"]) + " / " + sim.state_name("Z", pair["z_sign"])
                need(same_typed(row[1:], [label, v["alice_bit"], pair_label, "yes" if tapped else "no", v["bob_basis"],
                                    v["bob_result"] if det else "-", "yes" if det else "no",
                                    "yes" if key_b is not None else "no" if det else "-",
                                    key_b if key_b is not None else "-"]), "table measurement")
            eve_text = (f"measures in {sim.bname(v['eve_basis'])}, gets {v['eve_result']}, "
                        f"resends {sim.state_name(v['eve_basis'], v['eve_result'])}") if tapped else ""
            bob_text = (f"measures in {sim.bname(v['bob_basis'])}, result {v['bob_result']}"
                        + (" (detector noise flipped it)" if v["noise_flipped"] else "")) if det else "nothing arrives"
            need(old["eve"] == eve_text and old["bob"] == bob_text, "legacy Eve/Bob measurement")
        elif protocol == "e91":
            a, b = v["alice_setting"], v["bob_setting"]
            need(integer(a, 0, 2) and integer(b, 0, 2), "E91 setting")
            need((v["alice_spin"] is None and v["bob_spin_before_noise"] is None and v["bob_spin"] is None and v["noise_flipped"] is None) if not det else
                 (spin(v["alice_spin"]) and spin(v["bob_spin_before_noise"]) and spin(v["bob_spin"])
                  and type(v["noise_flipped"]) is bool and v["noise_flipped"] == (v["bob_spin_before_noise"] != v["bob_spin"])), "E91 spins/noise")
            need((v["eve_axis_deg"] is None and v["eve_spin"] is None) if not (tapped and det) else
                 (type(v["eve_axis_deg"]) is int and v["eve_axis_deg"] in (0, 90) and spin(v["eve_spin"])), "E91 Eve")
            reason = ("lost" if not det else "e91_key" if (a, b) in sim.E91_KEY_PAIRS else
                      "e91_bell" if (a, b) in sim.E91_CHSH_PAIRS else "e91_discard")
            expected_kind = {"lost": ("lost",), "e91_key": ("key", "sampled"),
                             "e91_bell": ("bell",), "e91_discard": ("discarded",)}[reason]
            if reason == "e91_key":
                key_a = 0 if v["alice_spin"] == 1 else 1
                key_b = 0 if v["bob_spin"] == -1 else 1
            elif reason == "e91_bell":
                prefix_bell[(a, b)][0] += 1
                prefix_bell[(a, b)][1] += v["alice_spin"] * v["bob_spin"]
            need(same_typed(row[1:], [sim._deg(sim.E91_ALICE[a]), sim._deg(sim.E91_BOB[b]), "yes" if tapped else "no",
                                sim._pm(v["alice_spin"]) if det else "-", sim._pm(v["bob_spin"]) if det else "-",
                                "yes" if det else "no", "-" if not det else
                                "key" if reason == "e91_key" else "Bell test" if reason == "e91_bell" else "discarded"]), "E91 table")
            eve_text = (f"measures Bob's photon at {v['eve_axis_deg']} deg, gets {sim._pm(v['eve_spin'])}, resends it"
                        if tapped and det else "intercepts Bob's photon" if tapped else "")
            bob_text = (f"axis {sim._deg(sim.E91_BOB[b])}, result {sim._pm(v['bob_spin'])}"
                        + (" (detector noise flipped it)" if v["noise_flipped"] else "") if det else
                        f"axis {sim._deg(sim.E91_BOB[b])}, nothing arrives")
            need(old["eve"] == eve_text and old["bob"] == bob_text, "E91 legacy measurement")
        else:
            need(type(v["decoy"]) is bool and type(v["time_bins"]) is str and v["time_bins"] in {"early", "late", "both"}
                 and (v["alice_bit"] is None if v["decoy"] else bit(v["alice_bit"]))
                 and (v["time_bins"], v["alice_bit"]) == (("both", None) if v["decoy"] else
                     (("early", 0) if v["alice_bit"] == 0 else ("late", 1))), "COW preparation")
            route = v["bob_route"]
            need(route is None if not det else type(route) is str and route in {"data", "monitor"}, "COW route")
            reason = ("lost" if not det else "cow_data_decoy" if route == "data" and v["decoy"] else
                      "cow_data" if route == "data" else "cow_monitor_decoy" if v["decoy"] else "cow_monitor_data")
            expected_kind = {"lost": ("lost",), "cow_data_decoy": ("decoy",), "cow_data": ("key", "sampled"),
                             "cow_monitor_decoy": ("monitor",), "cow_monitor_data": ("discarded",)}[reason]
            data_bit = reason == "cow_data"
            need((bit(v["bob_result_before_noise"]) and bit(v["bob_result"])
                  and v["bob_result_before_noise"] == v["alice_bit"]
                  and type(v["noise_flipped"]) is bool
                  and v["noise_flipped"] == (v["bob_result_before_noise"] != v["bob_result"])) if data_bit else
                 (v["bob_result_before_noise"] is None and v["bob_result"] is None and v["noise_flipped"] is None), "COW data/noise")
            need(v["monitor_port"] in {"bright", "dark"} if reason == "cow_monitor_decoy" else v["monitor_port"] is None, "COW monitor port")
            if data_bit:
                key_a, key_b = v["alice_bit"], v["bob_result"]
            if reason == "cow_monitor_decoy":
                prefix_monitor += 1
                prefix_dark += int(v["monitor_port"] == "dark")
            label = "both bins (decoy)" if v["decoy"] else ("early bin" if v["alice_bit"] == 0 else "late bin")
            seen = "-" if not det else "data line" if route == "data" else "monitor"
            result = ("early" if v["bob_result"] == 0 else "late") if data_bit else (
                ("dark port" if v["monitor_port"] == "dark" else "bright port") if reason == "cow_monitor_decoy" else "-")
            use = {"lost": "lost", "cow_data_decoy": "discarded (decoy)", "cow_data": "key",
                   "cow_monitor_decoy": "coherence check", "cow_monitor_data": "discarded"}[reason]
            need(same_typed(row[1:], [label, "yes" if tapped else "no", seen, result, use]), "COW table")
            eve_text = "measures the arrival time and resends one pulse (phase coherence is lost)" if tapped else ""
            bob_text = ("nothing arrives" if reason == "lost" else "data line: a decoy" if reason == "cow_data_decoy" else
                        f"data line: arrival {'early' if v['bob_result'] == 0 else 'late'}, so bit {v['bob_result']}"
                        + (" (detector noise flipped it)" if v["noise_flipped"] else "") if data_bit else
                        f"monitor line: {'dark port clicked (coherence broken)' if v['monitor_port'] == 'dark' else 'bright port (coherence intact)'}"
                        if reason == "cow_monitor_decoy" else "monitor line: not a decoy")
            need(old["eve"] == eve_text and old["bob"] == bob_text, "COW legacy route/measurement")
        need(v["sift_reason"] == reason and old["kind"] in expected_kind, "sift reason/kind")
        si = old["sift_index"]
        if key_b is None:
            need(si is None and old["alice_key_bit"] is None and old["bob_key_bit"] is None
                 and old["retained_index"] is None, "non-key legacy bits")
        else:
            need(integer(si, 0, counts["sifted"] - 1) and si == prefix["sifted"] and si > previous_si
                 and same_typed(old["alice_key_bit"], key_a) and same_typed(old["bob_key_bit"], key_b), "sifted legacy bits")
            previous_si = si
            prefix["sifted"] += 1
            if old["kind"] == "sampled":
                prefix["sample"] += 1
                need(si in sampled and old["retained_index"] is None, "sampled position")
            else:
                ri = old["retained_index"]
                need(si not in sampled and integer(ri, 0, counts["raw_key"] - 1)
                     and ri == si - bisect.bisect_left(sample, si), "retained position")
                if ri < len(raw_a):
                    need(raw_a[ri] == str(key_a) and raw_b[ri] == str(key_b), "raw bit prefix")
    need(prefix["detected"] <= counts["detected"] and prefix["sifted"] <= counts["sifted"]
         and prefix["sample"] <= counts["sample"], "prefix counts")
    bell, coherence = visual["checks"]["bell"], visual["checks"]["coherence"]
    if protocol == "e91":
        need(coherence is None and type(bell) is dict and set(bell) == {"terms", "status"}
             and type(bell["terms"]) is list and len(bell["terms"]) == 4, "Bell shape")
        chsh = 0.0
        pairs = 0
        for term, ((a, b), sign) in zip(bell["terms"], sim.E91_CHSH_PAIRS.items()):
            need(type(term) is dict and set(term) == {"setting", "count", "product_sum"}
                 and same_typed(term["setting"], [a, b]) and integer(term["count"], 0, 100000)
                 and integer(term["product_sum"], -term["count"], term["count"])
                 and (term["count"] - term["product_sum"]) % 2 == 0, "Bell term")
            count = term["count"]
            pc, ps = prefix_bell[(a, b)]
            need(count >= pc and abs(term["product_sum"] - ps) <= count - pc
                 and (count - pc - (term["product_sum"] - ps)) % 2 == 0, "Bell prefix")
            pairs += count
            chsh += sign * (term["product_sum"] / count if count else 0.0)
        chsh = abs(chsh) if pairs else 0.0
        status = "insufficient" if any(t["count"] < sim.E91_MIN_PER_TERM for t in bell["terms"]) else "pass" if chsh > sim.CHSH_CLASSICAL else "fail"
        need(type(out["metrics"]["chsh"]) in (int, float) and math.isfinite(out["metrics"]["chsh"])
             and math.isclose(chsh, out["metrics"]["chsh"], rel_tol=1e-12, abs_tol=1e-12)
             and bell["status"] == status
             and (status == "pass" or out["metrics"]["aborted"] == "yes"), "Bell aggregate")
    else:
        need(bell is None, "unexpected Bell check")
    if protocol == "cow":
        need(type(coherence) is dict and set(coherence) == {"monitored_decoys", "dark_clicks", "status"}
             and integer(coherence["monitored_decoys"], 0, 100000)
             and integer(coherence["dark_clicks"], 0, coherence["monitored_decoys"]), "coherence shape")
        monitored, clicks = coherence["monitored_decoys"], coherence["dark_clicks"]
        need(monitored >= prefix_monitor and clicks >= prefix_dark
             and clicks - prefix_dark <= monitored - prefix_monitor, "coherence prefix")
        visibility = max(0.0, min(1.0, 1.0 - 2.0 * clicks / monitored)) if monitored else None
        status = "insufficient" if monitored < sim.COW_MIN_MONITOR else "pass" if visibility >= sim.COW_VISIBILITY_MIN else "fail"
        metric = out["metrics"]["visibility_pct"]
        need(((visibility is None and metric is None)
             or (type(metric) in (int, float) and math.isfinite(metric) and math.isclose(100 * visibility, metric, rel_tol=1e-12, abs_tol=1e-12)))
             and coherence["status"] == status
             and (status == "pass" or out["metrics"]["aborted"] == "yes"), "coherence aggregate")
    else:
        need(coherence is None, "unexpected coherence check")


def validate_visual_result(out: Dict[str, Any]) -> None:
    """Reject the whole optional block on any malformed or inconsistent field."""
    try:
        _validate_visual_result(out)
    except VisualBlockError:
        raise
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, AttributeError) as exc:
        raise VisualBlockError("malformed visual or result field") from exc


# kind -> (letter, plain label); colors come from the window's theme (theme.pulse_colors)
KINDS: Dict[str, tuple] = {
    "key": ("K", "becomes key"),
    "sampled": ("S", "disclosed in the error check"),
    "discarded": ("D", "discarded"),
    "inconclusive": ("I", "inconclusive"),
    "lost": ("L", "lost"),
    "bell": ("B", "Bell test"),
    "monitor": ("M", "coherence check"),
    "decoy": ("d", "decoy"),
    "sifted": ("K", "kept"),
}
SPEEDS = {"0.5x": 1600, "1x": 800, "2x": 400, "4x": 200}
STAGES = ("quantum", "sifting", "disclosure", "summary")
BEATS = ("prepare", "channel/Eve", "Bob")


@dataclass(frozen=True)
class ReplayState:
    stage: str = "quantum"
    pulse: int = 0
    beat: int = 0


def replay_next(state: ReplayState, count: int) -> ReplayState:
    """Advance a recorded replay by one beat, without reading a widget or a clock."""
    if state.stage == "summary":
        return state
    if state.stage == "quantum" and state.beat < 2:
        return ReplayState("quantum", state.pulse, state.beat + 1)
    if state.pulse + 1 < count:
        return ReplayState(state.stage, state.pulse + 1, 0)
    next_stage = STAGES[STAGES.index(state.stage) + 1]
    return ReplayState(next_stage, state.pulse if next_stage == "summary" else 0, 0)


def _shown(value: Any) -> str:
    return "not measured" if value is None else str(value)


def replay_words(trace: Dict[str, Any], visual: Dict[str, Any], state: ReplayState,
                 metrics: Dict[str, Any], data: Dict[str, Any]) -> tuple[str, str, str, tuple[str, str, str]]:
    """Pure words for the canvas, narrative and copyable details at a replay state."""
    n = len(visual["entries"])
    p = min(state.pulse, n - 1)
    v = visual["entries"][p]
    old = trace["entries"][p]
    protocol = trace["protocol"]
    heading = f"Pulse {p + 1} of {n}. {state.stage.title()}."
    source = protocol == "e91"
    if source:
        alice = f"Alice setting {(_VisualSchema.E91_ALICE[v['alice_setting']])} deg"
        middle = "central pair source"
        bob = f"Bob setting {_VisualSchema.E91_BOB[v['bob_setting']]} deg"
    elif protocol == "cow":
        alice = f"Alice sends {v['time_bins']} time bins" + (" (decoy)" if v["decoy"] else f"; bit {v['alice_bit']}")
        middle = "channel"
        bob = "Bob"
    else:
        alice = f"Alice sends |{v['alice_state']}> in {v['alice_basis']}; bit {v['alice_bit']}"
        middle = "channel"
        bob = "Bob"
    action = v["eve_action"]
    eve = ("Eve does not act" if action == "none" else
           "Eve measures arrival time and resends" if protocol == "cow" else
           "Eve interception choice recorded" if source else
           f"Eve measures in {v['eve_basis']}, gets {v['eve_result']}, resends |{v['eve_resend_state']}>")
    if state.stage == "quantum":
        beat = BEATS[state.beat]
        if beat == "prepare":
            words = alice + ". Bob's result is not shown yet."
            detail = f"Preparation: {alice}.\nChannel and Bob have not been replayed."
            nodes = (alice, middle, "Bob: pending")
            narrative = f"{heading} Prepare: {words}"
        elif beat == "channel/Eve":
            words = f"{alice}. {eve}. Travel is a schematic animation with no measured time or optical path."
            detail = f"Preparation: {alice}.\nChannel: {eve}.\nBob has not been replayed."
            nodes = (alice, eve, "Bob: pending")
            narrative = f"{heading} Channel/Eve: {eve}. Travel is schematic; no measured time or optical path."
        else:
            if source:
                detected = (f"{bob}; Alice spin {_shown(v['alice_spin'])}; Bob spin {_shown(v['bob_spin'])}"
                            if v["detected"] else f"{bob}; pair lost; no arm assigned; spins not measured")
                bob_node = (f"setting {_VisualSchema.E91_BOB[v['bob_setting']]} deg; "
                            + (f"spin {_shown(v['bob_spin'])}" if v["detected"] else "pair lost"))
                noise = f"Bob before noise {_shown(v['bob_spin_before_noise'])}; detector flip {_shown(v['noise_flipped'])}"
                if action != "none":
                    eve += f"; axis {_shown(v['eve_axis_deg'])} deg; spin {_shown(v['eve_spin'])}"
            elif protocol == "cow":
                detected = (f"route {_shown(v['bob_route'])}; result {_shown(v['bob_result'])}; "
                            f"monitor port {_shown(v['monitor_port'])}" if v["detected"] else
                            "pulse lost; route and result not measured")
                noise = f"Bob before noise {_shown(v['bob_result_before_noise'])}; detector flip {_shown(v['noise_flipped'])}"
            else:
                detected = (f"basis {v['bob_basis']}; result {v['bob_result']}" if v["detected"] else
                            f"basis {v['bob_basis']}; pulse lost; result not measured")
                noise = f"Bob before noise {_shown(v['bob_result_before_noise'])}; detector flip {_shown(v['noise_flipped'])}"
            bob_intro = "" if source else "Bob: "
            detail = f"Preparation: {alice}.\nChannel: {eve}.\n{bob_intro}{detected}.\n{noise}."
            nodes = (alice, eve, bob_node if source else detected)
            narrative = f"{heading} {bob_intro}{detected}. {noise}."
    elif state.stage == "sifting":
        reason = v["sift_reason"]
        extra = ""
        brief_extra = ""
        if protocol == "sarg04" and v["detected"]:
            pair = v["sarg_pair"]
            extra = f" Announced pair: |{_VisualSchema.NAMES['X'][pair['x_sign']]}> / |{_VisualSchema.NAMES['Z'][pair['z_sign']]}>."
            if reason == "sarg_conclusive":
                sign = pair["x_sign"] if v["bob_basis"] == "X" else pair["z_sign"]
                extra += f" Bob's result excludes |{_VisualSchema.NAMES[v['bob_basis']][sign]}>."
                brief_extra = (f" Pair |{_VisualSchema.NAMES['X'][pair['x_sign']]}>/"
                               f"|{_VisualSchema.NAMES['Z'][pair['z_sign']]}>; excludes "
                               f"|{_VisualSchema.NAMES[v['bob_basis']][sign]}>.")
            else:
                extra += " Bob's result excludes neither pair member."
                brief_extra = " Pair announced; no member excluded."
        if protocol == "b92" and v["detected"]:
            extra = (f" Bob result 1 in {v['bob_basis']} excludes "
                     f"{'|0>' if v['bob_basis'] == 'Z' else '|+>'}; inferred bit {v['bob_inferred_bit']}."
                     if v["bob_result"] == 1 else " Bob result 0 excludes no state; inference is not measured.")
            brief_extra = (f" Excludes {'|0>' if v['bob_basis'] == 'Z' else '|+>'}; infers {v['bob_inferred_bit']}."
                           if v["bob_result"] == 1 else " No state excluded.")
        if source:
            extra = " This setting contributes to the full-run Bell test." if reason == "e91_bell" else extra
            brief_extra = " Bell test observation." if reason == "e91_bell" else brief_extra
        if protocol == "cow" and reason == "cow_monitor_decoy":
            extra = (" This dark click contributes to aggregate visibility; one click alone does not establish Eve."
                     if v["monitor_port"] == "dark" else
                     " This bright-port observation contributes to the aggregate visibility check.")
            brief_extra = " Monitor observation for aggregate visibility."
        provisional = " Kept provisionally; public sample follows." if old["sift_index"] is not None else ""
        brief_provisional = " Provisionally kept." if old["sift_index"] is not None else ""
        boundary = (" The unshown pulses also completed before the public discussion. "
                    "This replay shows only the recorded prefix." if p == 0 else "")
        reason_word = SIFT_LABELS[reason][:1].upper() + SIFT_LABELS[reason][1:]     # the heading already names the stage
        narrative = f"{heading} {reason_word}.{brief_extra}{brief_provisional}{boundary}"
        if source:
            setting_detail = f"\n{alice}; {bob}."
        elif protocol in ("bb84", "six_state", "b92", "sarg04"):
            setting_detail = f"\nAlice and Bob basis: {v['alice_basis']} / {v['bob_basis']}."
        else:
            setting_detail = ""
        detail = f"{heading} {reason_word}.{extra}{provisional}{boundary}{setting_detail}"
        nodes = (alice, SIFT_LABELS[reason], bob)
    elif state.stage == "disclosure":
        if old["kind"] == "sampled":
            decision = f"Public sample: Alice {old['alice_key_bit']}, Bob {old['bob_key_bit']}; " + ("match" if old["alice_key_bit"] == old["bob_key_bit"] else "DIFFER")
        elif old["kind"] == "key":
            decision = f"Retained raw bit #{old['retained_index'] + 1} (recorded prefix)."
        else:
            decision = "No sample decision for this pulse."
        narrative = f"{heading} {decision}"
        detail = narrative + "\nRetained raw strings are simulator inspection of private, uncorrected bits, not a public transcript or distilled secret."
        nodes = (alice, "public sample", decision)
    else:
        c = trace["counts"]
        sample = c["sample"]
        qber = (f"{c['errors']} sample errors / {sample} sampled bits; observed QBER {metrics['qber_obs_pct']:.2f}%"
                if sample else "no sample, QBER unavailable")
        check = visual["checks"]["bell" if source else "coherence"] if source or protocol == "cow" else None
        adequacy = ""
        if check is not None:
            visibility_word = ("not measured" if metrics["visibility_pct"] is None else
                               f"{metrics['visibility_pct']:.2f}%") if protocol == "cow" else ""
            adequacy = (f" Bell test |S| {metrics['chsh']:.2f}, {check['status']} from "
                        f"{sum(t['count'] for t in check['terms'])} pairs."
                        if source else f" Simplified decoy-only visibility {visibility_word}: "
                        f"{check['status']} from {check['monitored_decoys']} monitored decoys.")
        proxy = (" Illustrative proxy estimate, not a final key." if protocol in ("b92", "sarg04", "cow") else
                 " Estimated secret bits are a formula output, not a final key.")
        narrative = (f"Summary: {c['sent']} sent; {c['sifted']} sifted; {sample} sampled; "
                     f"{c['raw_key']} raw; {c['secret_bits']} estimated. {qber}. "
                     f"Table row {p + 1} remains selected.")
        full = (narrative + f"\nQBER upper bound {metrics['qber_ub_pct']:.2f}%. Status: {trace['status']}."
                + adequacy + proxy)
        detail = (full + "\nEstimate basis: " + _VisualSchema.ESTIMATE_BASIS[protocol] +
                  "\nRaw strings can disagree; error correction and privacy amplification were not run. "
                  "An error alone does not prove Eve acted.")
        nodes = ("whole run", "checks", "summary")
    return narrative, detail, heading, nodes


class QkdCanvas(QWidget):
    """The protocol picture: Alice, Bob and (when the run has one) Eve as drawn characters, the photon on the fibre with
    the polarisation the trace recorded, filters, and the sifting cards and trays. Everything is drawn from
    ``qkd_scene.scene_for`` (recorded facts only); text details carry every value shown here.

    Motion is a short interpolation between the previous and the current recorded pose, run by ``anim_timer`` and then
    stopped. With Reduce motion the pose is drawn at once and a labelled arrow says what moved. A canvas that was never
    given a run (the bare widget) keeps the older three-box schematic."""
    MOVE_MS = 450
    FRAME_MS = 16

    def __init__(self):
        super().__init__()
        self.theme = DEFAULT
        self.protocol = ""
        self.nodes = ("Alice", "channel", "Bob")
        self.state = ReplayState()
        self.last_nodes: List[QRect] = []
        self.scene = None
        self.run: Optional[tuple] = None                  # (trace, visual, metrics) of the shown run
        self.eve = False
        self.reduce_motion = False
        self.compact = False
        self.progress = 1.0
        self.move_ms = self.MOVE_MS
        self.record: Optional[qkd_art.Record] = None      # what the last paint drew, for the tests
        self._needs: Dict[tuple, Dict[str, float]] = {}
        self.anim_timer = QTimer(self)
        self.anim_timer.setInterval(self.FRAME_MS)
        self.anim_timer.timeout.connect(self._frame)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("QKD schematic canvas")
        self.setMinimumHeight(105)
        self.setMaximumHeight(152)

    # ---- the run and the scene
    def set_run(self, trace: Optional[Dict[str, Any]], visual: Optional[Dict[str, Any]], metrics: Dict[str, Any]) -> None:
        self.finish_motion()
        self.scene = None
        self._needs.clear()
        if trace is None or visual is None:
            self.run = None
            return
        self.run = (trace, visual, metrics)
        self.eve = eve_in_run(visual, metrics)
        self.setMinimumHeight(0)                           # the picture sizes itself for the run (heightForWidth)
        self.setMaximumHeight(16777215)
        sp = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        sp.setHeightForWidth(True)
        self.setSizePolicy(sp)
        self.updateGeometry()

    def show_state(self, state: ReplayState) -> None:
        if self.run is None:
            return
        trace, visual, metrics = self.run
        self.set_scene(scene_for(trace, visual, state, metrics))

    @staticmethod
    def moves(scene) -> bool:
        return (any(ph.from_s is not None and ph.from_s != ph.s for ph in scene.photons)
                or scene.card is not None or (scene.key_bar is not None and scene.key_bar.fraction > 0))

    def set_scene(self, scene) -> None:
        self.scene = scene
        if self.reduce_motion or not self.moves(scene):
            self.progress = 1.0
            self.anim_timer.stop()
        else:
            self.progress = 0.0
            self.anim_timer.start()
        self.update()

    def _frame(self) -> None:
        self.progress = min(1.0, self.progress + self.FRAME_MS / max(1, self.move_ms))
        if self.progress >= 1.0:
            self.anim_timer.stop()
        self.update()

    def finish_motion(self) -> None:
        """Settle every pose now (the final one), as Reduce motion does."""
        self.anim_timer.stop()
        self.progress = 1.0
        self.update()

    def set_reduce_motion(self, on: bool) -> None:
        self.reduce_motion = bool(on)
        self._needs.clear()
        if on:
            self.finish_motion()
        self.updateGeometry()
        self.update()

    def set_compact(self, on: bool) -> None:
        if self.compact != bool(on):
            self.compact = bool(on)
            self._needs.clear()
            self.updateGeometry()
            self.update()

    # ---- size: one height for the whole run, so stepping never moves the controls below
    def _geo(self, width: int) -> qkd_art.Geo:
        trace, visual, metrics = self.run
        key = (width, self.font().toString(), self.compact, self.reduce_motion)
        if key not in self._needs:
            self._needs[key] = qkd_art.run_needs(trace, visual, metrics, self.font(), width, self.compact, self.reduce_motion)
        return qkd_art.compute_geo(width, self.font(), self.compact, self.eve, trace["protocol"], self._needs[key])

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return self.run is not None

    def heightForWidth(self, w: int) -> int:  # noqa: N802
        if self.run is None:
            return super().heightForWidth(w)
        return self._geo(max(120, w - 2)).h + 2

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        if self.run is None:
            return super().minimumSizeHint()
        return QSize(120, self.heightForWidth(max(560, self.width())))   # a typical page width: the layout asks again for the real one

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSizeHint() if self.run is not None else super().sizeHint()

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        if self.run is not None and ev.oldSize().width() != ev.size().width():
            self.updateGeometry()

    def changeEvent(self, ev):  # noqa: N802
        super().changeEvent(ev)
        if ev.type() == QEvent.FontChange:
            self._needs.clear()
            if self.run is not None:
                self.updateGeometry()

    # ---- painting
    def paintEvent(self, _ev):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(self.theme.base))
        p.setPen(QPen(QColor(self.theme.border), 1))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        if self.hasFocus():
            p.setPen(QPen(QColor(self.theme.focus), 2))
            p.drawRect(self.rect().adjusted(2, 2, -3, -3))
        if self.run is not None and self.scene is not None:
            self._paint_scene(p)
        else:
            self._paint_legacy(p)

    def _paint_scene(self, p: QPainter) -> None:
        geo = self._geo(max(120, self.width() - 2))
        p.save()
        p.translate(1, 1)
        p.setClipRect(QRectF(0, 0, geo.w, max(0, self.height() - 2)))
        self.record = qkd_art.paint_scene(p, geo, self.scene, self.theme, self.font(), self.progress, self.reduce_motion, None)
        p.restore()
        bust = geo.A
        self.last_nodes = [
            QRect(int(geo.alice_cx - geo.lw / 2) + 1, int(geo.fibre_y - bust / 2) + 1, int(geo.lw), int(bust / 2 + geo.label_h + 2)),
            QRect(int(geo.centre_rect.left()) + 1, int(geo.centre_rect.top()) + 1, int(geo.centre_rect.width()), int(geo.centre_rect.height())),
            QRect(int(geo.bob_cx - geo.lw / 2) + 1, int(geo.fibre_y - bust / 2) + 1, int(geo.lw), int(bust / 2 + geo.label_h + 2)),
        ]

    def _paint_legacy(self, p: QPainter) -> None:
        w, h = self.width(), self.height()
        gap = 8
        box_w = max(1, (w - 4 * gap) // 3)
        fm = QFontMetrics(self.font())
        y = fm.height() + 2
        labels = ("Alice", "Pair source" if self.protocol == "e91" else "Channel / Eve", "Bob")
        self.last_nodes = []
        for i, (title, words) in enumerate(zip(labels, self.nodes)):
            x = gap + i * (box_w + gap)
            rect = QRect(x, y, box_w, max(30, h - y - 4))
            self.last_nodes.append(rect)
            p.setPen(QPen(QColor(self.theme.eve if i == 1 and "Eve" in words else self.theme.current_outline), 1))
            p.setBrush(QColor(self.theme.alt_base))
            p.drawRoundedRect(rect, 5, 5)
            p.setPen(QColor(self.theme.text))
            p.drawText(QRect(x + 4, y + 2, box_w - 8, fm.height()), Qt.AlignCenter, title)
            short = fm.elidedText(words, Qt.ElideRight, box_w - 10)
            p.drawText(QRect(x + 5, y + fm.height() + 3, box_w - 10, fm.height()), Qt.AlignCenter, short)
        p.setPen(QPen(QColor(self.theme.current_outline), 2))
        line_y = y + max(30, h - y - 4) - 8
        for i in (0, 1):
            left = self.last_nodes[i].right() + 1
            right = self.last_nodes[i + 1].left() - 1
            p.drawLine(left, line_y, right, line_y)
        if self.state.stage == "quantum":
            box = self.last_nodes[self.state.beat]
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(self.theme.focus))
            p.drawEllipse(QRectF(box.left() - 6, line_y - 4, 8, 8))
        p.setPen(QColor(self.theme.text))
        p.drawText(QRect(8, 3, w - 16, fm.height() + 4), Qt.AlignCenter,
                   "Schematic travel; no measured time or optical path")


class PulseStrip(QWidget):
    """One small box per traced pulse; the current one is outlined. Click a box to jump to it."""

    MAX_ROWS = 3

    def __init__(self, on_pick: Callable[[int], None]):
        super().__init__()
        self.entries: List[Dict[str, Any]] = []
        self.current = 0
        self.on_pick = on_pick
        self.rows = 1
        self.theme: Theme = DEFAULT
        self.visual_mode = False
        self.visual_entries: List[Dict[str, Any]] = []
        self.stage = "quantum"
        self.page = 0
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName("Pulse strip")
        self._fit()

    def set_entries(self, entries: List[Dict[str, Any]]) -> None:
        if self.visual_mode and self.visual_entries and len(entries) != len(self.visual_entries):
            self.visual_mode = False                 # a standalone legacy palette fixture
        self.entries = entries
        self._fit()
        self.update()

    def _rows_for(self, width: int) -> int:
        """Fewest rows that give every box room for its letter at the current font (at most MAX_ROWS)."""
        if self.visual_mode:
            return 1
        fm = QFontMetrics(self.font())
        letters = {KINDS.get(e.get("kind"), ("?",))[0] for e in self.entries} or {k[0] for k in KINDS.values()}
        need = max(fm.horizontalAdvance(ch) for ch in letters) + 6    # the letters this run actually shows
        n = len(self.entries)
        for rows in range(1, self.MAX_ROWS + 1):
            if (width - 8) / max(1, -(-n // rows)) >= need:
                return rows
        return self.MAX_ROWS

    @property
    def page_size(self) -> int:
        """Pulses per page in visual mode, from the strip's current width and font (never a stored, stale number)."""
        fm = QFontMetrics(self.font())
        return max(1, min(60, (max(1, self.width()) - 8) // max(22, fm.horizontalAdvance("M") + 12)))

    def _page(self) -> int:
        """The page being shown, kept inside the run after a resize or a font change."""
        return max(0, min(self.page, (len(self.entries) - 1) // self.page_size)) if self.visual_mode else 0

    def _visible_range(self) -> tuple:
        if not self.visual_mode:
            return 0, len(self.entries)
        first = self._page() * self.page_size
        return first, min(len(self.entries), first + self.page_size)

    def _fit(self) -> None:
        fm = QFontMetrics(self.font())
        self.rows = self._rows_for(self.width())
        h = (fm.height() + 12 if self.visual_mode else
             self.rows * (fm.height() + 12) + fm.height() + 14)
        self.setMinimumHeight(h)
        self.setMaximumHeight(h)

    def changeEvent(self, ev):  # noqa: N802
        super().changeEvent(ev)
        self._fit()

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        if self.visual_mode:
            self._fit()
            self.page = self.current // self.page_size
            self.update()
            return
        if self._rows_for(self.width()) != self.rows:
            self._fit()

    def _box(self, i: int) -> QRectF:
        fh = QFontMetrics(self.font()).height()
        if self.visual_mode:
            col = i - self._page() * self.page_size
            w = max(QFontMetrics(self.font()).horizontalAdvance("M") + 6.0, (self.width() - 8) / self.page_size)
            return QRectF(4 + col * w, 4, w - 2, fh + 4)      # the strip is fh + 12 tall: room for the 3 px current outline
        per_row = max(1, -(-len(self.entries) // self.rows))
        w = max(8.0, (self.width() - 8) / per_row)
        row, col = divmod(i, per_row)
        return QRectF(4 + col * w, 6 + row * (fh + 12), w - 2, fh + 8)

    def mousePressEvent(self, ev):  # noqa: N802
        first, last = self._visible_range()
        for i in range(first, last):
            if self._box(i).contains(ev.position()):
                self.on_pick(i)
                return

    def paintEvent(self, _ev):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        text = self.palette().windowText().color()
        first, last = self._visible_range()
        for i in range(first, last):
            e = self.entries[i]
            kind = e["kind"]
            if self.visual_mode and self.stage == "quantum":
                kind = "unknown"
            elif self.visual_mode and self.stage == "sifting":
                reason = self.visual_entries[i]["sift_reason"]
                kind = "sifted" if reason in {"bases_match", "b92_conclusive", "sarg_conclusive", "e91_key", "cow_data"} else {
                    "lost": "lost", "e91_bell": "bell", "cow_monitor_decoy": "monitor", "cow_data_decoy": "decoy",
                    "b92_inconclusive": "inconclusive", "sarg_inconclusive": "inconclusive"}.get(reason, "discarded")
            letter = "P" if kind == "sifted" and self.visual_mode and self.stage == "sifting" else KINDS.get(kind, ("?",))[0]
            fill, ink = self.theme.pulse_colors("unknown" if kind == "sifted" and self.visual_mode and self.stage == "sifting" else kind)
            r = self._box(i)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(fill))
            p.drawRoundedRect(r, 3, 3)
            p.setPen(QColor(ink))
            p.drawText(r, Qt.AlignCenter, letter)
            if i == self.current:
                p.setPen(QPen(QColor(self.theme.current_outline), 3))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(r.adjusted(-2, -2, 2, 2), 4, 4)
        if self.entries and not self.visual_mode:
            fm = QFontMetrics(p.font())
            p.setPen(text)
            p.drawText(QRectF(4, self.rows * (fm.height() + 12) + 4, self.width() - 8, fm.height() + 4),
                       Qt.AlignLeft | Qt.AlignVCenter, f"pulse {self.entries[self.current]['i']}")


class LaneView(QWidget):
    """Alice | channel (and Eve) | Bob for the current pulse, with the outcome underneath.

    The view is sized once per run, for the longest words among all of that run's pulses (titles included, wrapped
    the way Qt draws them), so stepping through pulses never moves the controls below it and no pulse's words are cut
    off however narrow the window is."""

    GAP, TOP, BAND_GAP, BOTTOM = 18.0, 8.0, 10.0, 6.0     # around the boxes and the band
    FLAGS = int(Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap)

    def __init__(self):
        super().__init__()
        self.entry: Optional[Dict[str, Any]] = None
        self.entries: List[Dict[str, Any]] = []            # the whole run: the size is the largest any of them needs
        self.protocol = ""
        self.theme: Theme = DEFAULT
        self._needs: Dict[int, tuple] = {}                 # width -> (boxes, band) for the run
        self.last_boxes: List[QRectF] = []                 # what the last paint used, for the layout tests
        self.last_band: Optional[QRectF] = None
        sp = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        sp.setHeightForWidth(True)
        self.setSizePolicy(sp)
        self.setAccessibleName("Pulse lanes")

    def set_run(self, entries: List[Dict[str, Any]], protocol: str) -> None:
        """A new run: measure its pulses (lazily, per width) and ask the layout once."""
        self.entries, self.protocol = list(entries), protocol
        self._needs.clear()
        self.updateGeometry()
        self.update()

    def show_entry(self, entry: Optional[Dict[str, Any]]) -> None:
        """Show another pulse of the same run. The size was set for the whole run, so nothing else moves."""
        self.entry = entry
        self.update()

    def titles_of(self, e: Dict[str, Any]):
        if self.protocol == "e91":
            return (("Alice", e["alice"]), ("Pair source" + (" and Eve" if e["eve"] else ""),
                    e["eve"] or "sends one photon of an entangled pair to each side"), ("Bob", e["bob"]))
        return (("Alice", e["alice"]), ("Channel" + (" and Eve" if e["eve"] else ""), e["eve"] or "passes untouched"),
                ("Bob", e["bob"]))

    def _titles(self):
        return self.titles_of(self.entry)

    def _wrapped(self, font, text: str, width: float) -> int:
        return QFontMetrics(font).boundingRect(QRect(0, 0, max(1, int(width)), 100000), self.FLAGS, text).height()

    def _bold(self):
        f = QFont(self.font()); f.setBold(True)
        return f

    def need_of(self, e: Dict[str, Any], w: float):
        """(boxes, band) one pulse needs at width ``w``: each box a wrapped bold title and its wrapped words, the band
        its wrapped bold title and the wrapped outcome, with the paddings the painter uses."""
        font, bold = self.font(), self._bold()
        bw = (w - 4 * self.GAP) / 3
        box = max(self._wrapped(bold, t, bw - 16) + self._wrapped(font, b, bw - 16) + 16 for t, b in self.titles_of(e))
        letter, label = KINDS.get(e["kind"], ("?", e["kind"]))
        bandw = w - 2 * self.GAP - 20
        band = self._wrapped(bold, f"[{letter}] {label}", bandw) + self._wrapped(font, e["outcome"], bandw) + 14
        return float(box), float(band)

    def needs(self, w: float):
        """(boxes, band) for the whole run at width ``w``: the most any of its pulses needs."""
        key = int(w)
        if key not in self._needs:
            run = self.entries or ([self.entry] if self.entry else [])
            sizes = [self.need_of(e, w) for e in run]
            self._needs[key] = (max((b for b, _ in sizes), default=0.0), max((d for _, d in sizes), default=0.0))
        return self._needs[key]

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, w: int) -> int:  # noqa: N802
        box, band = self.needs(w)
        floor = max(190, int(QFontMetrics(self.font()).height() * 8.7))    # the usual look: boxes, then a band
        return max(floor, int(self.TOP + box + self.BAND_GAP + band + self.BOTTOM + 0.999))

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(super().minimumSizeHint().width(), self.heightForWidth(max(1, self.width())))

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        if ev.oldSize().width() != ev.size().width():
            self.updateGeometry()                          # a new width can wrap the words differently

    def changeEvent(self, ev):  # noqa: N802
        super().changeEvent(ev)
        if ev.type() == QEvent.FontChange:                 # other glyph sizes: measure the run again
            self._needs.clear()
            self.updateGeometry()

    def paintEvent(self, _ev):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        pal = self.palette()
        text, base = pal.windowText().color(), pal.base().color()
        p.fillRect(self.rect(), base)
        p.setPen(QPen(QColor(self.theme.border), 1)); p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5))          # the panel's thin border
        if not self.entry:
            p.setPen(text)
            p.drawText(self.rect(), Qt.AlignCenter, "Run 'Run a QKD protocol' to step through its pulses.")
            return
        e = self.entry
        font, bold = p.font(), QFont(p.font()); bold.setBold(True)
        w, h = self.width(), self.height()
        gap, top = self.GAP, self.TOP
        need_box, need_band = self.needs(w)
        # boxes take 55% of the height when there is room, never less than the run's words need, and always leave the
        # band below room for all of its words; the same for every pulse of the run
        box_h = max(need_box, min(h * 0.55, h - top - self.BAND_GAP - self.BOTTOM - need_band))
        bw = (w - 4 * gap) / 3
        self.last_boxes = []
        for k, (title, body) in enumerate(self._titles()):
            x = gap + k * (bw + gap)
            r = QRectF(x, top, bw, box_h)
            self.last_boxes.append(r)
            eve_box = k == 1 and bool(e["eve"])
            p.setPen(QPen(QColor(self.theme.eve) if eve_box else text, 2 if eve_box else 1.2))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r, 6, 6)
            th = self._wrapped(bold, title, bw - 16)
            p.setFont(bold)
            p.drawText(r.adjusted(8, 6, -8, 0), self.FLAGS, title)
            p.setFont(font)
            p.setPen(text)
            p.drawText(r.adjusted(8, th + 10, -8, -6), self.FLAGS, body)
            if k < 2:
                ay = top + box_h / 2
                p.setPen(QPen(text, 2))
                p.drawLine(int(x + bw + 2), int(ay), int(x + bw + gap - 4), int(ay))
                p.drawLine(int(x + bw + gap - 4), int(ay), int(x + bw + gap - 10), int(ay - 5))
                p.drawLine(int(x + bw + gap - 4), int(ay), int(x + bw + gap - 10), int(ay + 5))
        letter, label = KINDS.get(e["kind"], ("?", e["kind"]))
        band = QRectF(gap, top + box_h + self.BAND_GAP, w - 2 * gap, h - box_h - top - self.BAND_GAP - self.BOTTOM)
        self.last_band = band
        p.setPen(Qt.NoPen)
        c = QColor(self.theme.pulse_colors(e["kind"])[0]); c.setAlpha(BAND_ALPHA)
        p.setBrush(c)
        p.drawRoundedRect(band, 6, 6)
        p.setPen(text)
        head = f"[{letter}] {label}"
        hh = self._wrapped(bold, head, band.width() - 20)
        p.setFont(bold)
        p.drawText(band.adjusted(10, 6, -10, 0), self.FLAGS, head)
        p.setFont(font)
        p.drawText(band.adjusted(10, hh + 10, -10, -4), self.FLAGS, e["outcome"])


class SteadyLabel(QLabel):
    """A word-wrapped label that keeps the height of the longest of its candidate texts (all of a run's pulse
    sentences), so the controls below it stay put while the text changes from pulse to pulse. Each candidate is
    measured by a hidden twin label set up the same way (font, wrapping, text interaction), so the height comes from
    exactly the layout this label uses: a selectable label is laid out by a text document, not by plain font metrics."""

    def __init__(self):
        super().__init__("")
        self.setWordWrap(True)
        self._twin = QLabel()
        self._twin.setWordWrap(True)
        self._candidates: List[str] = []
        self._heights: Dict[int, int] = {}

    def setTextInteractionFlags(self, flags) -> None:  # noqa: N802
        super().setTextInteractionFlags(flags)
        self._twin.setTextInteractionFlags(flags)
        self._heights.clear()

    def set_candidates(self, texts) -> None:
        self._candidates = list(texts)
        self._heights.clear()
        self.updateGeometry()

    def heightForWidth(self, w: int) -> int:  # noqa: N802
        own = super().heightForWidth(w)
        if w not in self._heights:
            self._twin.setFont(self.font())
            hs = []
            for t in self._candidates:
                self._twin.setText(t)
                hs.append(self._twin.heightForWidth(w))
            self._heights[w] = max(hs, default=0)
        return max(own, self._heights[w])

    def remeasure(self) -> None:
        self._heights.clear()
        self.updateGeometry()

    def changeEvent(self, ev):  # noqa: N802
        super().changeEvent(ev)
        if ev.type() == QEvent.FontChange:
            self.remeasure()


class WrapRow(QHBoxLayout):
    """A horizontal row that is exactly a QHBoxLayout while all of its widgets fit side by side at their minimum
    widths, and otherwise breaks onto further lines instead of making the page wider than the window (a narrow
    window, a large text size or a high display scale). Nothing is hidden: every widget keeps its text. The first
    widget with a stretch factor takes the spare width of its own line."""

    def _live(self):
        return [(i, self.itemAt(i)) for i in range(self.count())
                if self.itemAt(i).widget() is not None and not self.itemAt(i).isEmpty()]

    def _inner(self, width: int) -> int:
        m = self.contentsMargins()
        return max(0, width - m.left() - m.right())

    def _fits(self, width: int) -> bool:
        live = self._live()
        need = sum(it.minimumSize().width() for _, it in live) + max(0, len(live) - 1) * max(0, self.spacing())
        return need <= self._inner(width)

    def _lines(self, width: int):
        """Greedy lines of (index, item) at minimum widths for an inner width."""
        sp, room = max(0, self.spacing()), self._inner(width)
        lines, cur, used = [], [], 0
        for entry in self._live():
            w = entry[1].minimumSize().width()
            if self.stretch(entry[0]) > 0:               # the stretch item (a wrapping title) is placed at its natural
                w = max(w, min(entry[1].sizeHint().width(), room))   # width, not squeezed to its minimum beside others
            if cur and used + sp + w > room:
                lines.append(cur)
                cur, used = [], 0
            used += (sp if cur else 0) + w
            cur.append(entry)
        if cur:
            lines.append(cur)
        return lines

    def _line_height(self, line, widths) -> int:
        h = 0
        for (_, it), w in zip(line, widths):
            ih = it.heightForWidth(w) if it.hasHeightForWidth() else it.sizeHint().height()
            h = max(h, ih)
        return h

    def _widths(self, line, room: int):
        """Minimum widths, then the spare width to the stretch item of the line, else toward each widget's hint."""
        sp = max(0, self.spacing())
        widths = [it.minimumSize().width() for _, it in line]
        for k, (i, it) in enumerate(line):
            if self.stretch(i) > 0:
                widths[k] = max(widths[k], min(it.sizeHint().width(), room))
        spare = room - sum(widths) - sp * (len(line) - 1)
        grow = [k for k, (i, _) in enumerate(line) if self.stretch(i) > 0]
        if grow and spare > 0:
            widths[grow[0]] += spare
        else:
            for k, (_, it) in enumerate(line):
                add = min(max(0, spare), max(0, it.sizeHint().width() - widths[k]))
                widths[k] += add
                spare -= add
        return widths

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, w: int) -> int:  # noqa: N802
        m = self.contentsMargins()
        extra = m.top() + m.bottom()
        if self._fits(w):
            if QHBoxLayout.hasHeightForWidth(self):
                return QHBoxLayout.heightForWidth(self, w)
            return max([it.sizeHint().height() for _, it in self._live()] or [0]) + extra
        room, sp = self._inner(w), max(0, self.spacing())
        lines = self._lines(w)
        return sum(self._line_height(ln, self._widths(ln, room)) for ln in lines) + sp * (len(lines) - 1) + extra

    def minimumHeightForWidth(self, w: int) -> int:  # noqa: N802
        return self.heightForWidth(w)          # QBoxLayout's own answer ignores the lines this row breaks into

    def minimumSize(self) -> QSize:  # noqa: N802
        base = QHBoxLayout.minimumSize(self)
        m = self.contentsMargins()
        narrowest = max([it.minimumSize().width() for _, it in self._live()] or [0]) + m.left() + m.right()
        return QSize(narrowest, base.height())

    def setGeometry(self, rect) -> None:  # noqa: N802
        if self._fits(rect.width()):
            QHBoxLayout.setGeometry(self, rect)
            return
        QLayout.setGeometry(self, rect)
        m = self.contentsMargins()
        room, sp = self._inner(rect.width()), max(0, self.spacing())
        y = rect.y() + m.top()
        for line in self._lines(rect.width()):
            widths = self._widths(line, room)
            x = rect.x() + m.left()
            for (_, it), w in zip(line, widths):
                it.setGeometry(QRect(x, y, w, self._line_height(line, widths)))
                x += w + sp
            y += self._line_height(line, widths) + sp


class StepperPanel(QWidget):
    def __init__(self, on_index: Optional[Callable[[int], None]] = None,
                 on_reduce_motion: Optional[Callable[[bool], None]] = None):
        super().__init__()
        self.trace: Optional[Dict[str, Any]] = None
        self.visual: Optional[Dict[str, Any]] = None
        self._focused_layout = False
        self._controls_joined = False
        self.metrics: Dict[str, Any] = {}
        self.data: Dict[str, Any] = {}
        self.state = ReplayState()
        self.visual_notice = ""
        self._raw_page = 0
        self.index = 0
        self.on_index = on_index or (lambda i: None)
        self.on_reduce_motion = on_reduce_motion or (lambda on: None)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)               # tight margins: the page must fit a laptop window
        lay.setSpacing(3)
        self.header = QLabel("No run yet.")
        self.header.setWordWrap(True)
        header_row = WrapRow()
        header_row.addWidget(self.header, 1)
        self.restore_panels_btn = QPushButton("Restore panels")
        self.restore_panels_btn.setAccessibleName("Restore panels hidden for Focus Stepper")
        self.restore_panels_btn.hide()
        header_row.addWidget(self.restore_panels_btn)       # in the header row: its own row cost a button's height
        stage_row = header_row
        self.stage_label = QLabel("Stage")
        stage_row.addWidget(self.stage_label)
        self.stage_select = QComboBox()
        self.stage_select.addItems([s.title() for s in STAGES])
        self.stage_select.setAccessibleName("Replay stage")
        self.stage_select.currentIndexChanged.connect(self._stage_chosen)
        stage_row.addWidget(self.stage_select)
        lay.addLayout(stage_row)
        self.strip = PulseStrip(self.go)
        lay.addWidget(self.strip)
        page_row = stage_row
        self.prev_page = QPushButton("<")
        self.next_page = QPushButton(">")
        self.prev_page.setAccessibleName("Previous pulse page")
        self.next_page.setAccessibleName("Next pulse page")
        self.page_label = QLabel("")
        self.page_label.setAccessibleName("Pulse strip page")
        self.prev_page.clicked.connect(lambda: self._page(-1))
        self.next_page.clicked.connect(lambda: self._page(1))
        page_row.addWidget(self.prev_page)
        page_row.addWidget(self.page_label)
        page_row.addWidget(self.next_page)
        self.lanes = LaneView()
        lay.addWidget(self.lanes, 1)
        self.canvas = QkdCanvas()
        lay.addWidget(self.canvas)
        self.narrative = SteadyLabel()                    # as tall as the run's longest sentence: buttons stay put
        self.narrative.setAccessibleName("Current pulse, in words")
        self.narrative.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.narrative)

        row = WrapRow()
        self.first_btn = QPushButton("|< First")
        self.back_btn = QPushButton("< Back")
        self.play_btn = QPushButton("Play")
        self.next_btn = QPushButton("Next >")
        self.last_btn = QPushButton("Last >|")
        for b, fn in ((self.first_btn, lambda: self.go(0)), (self.back_btn, lambda: self.step(-1)), (self.play_btn, self.toggle_play),
                      (self.next_btn, lambda: self.step(1)), (self.last_btn, lambda: self.go(len(self._entries()) - 1))):
            b.clicked.connect(fn)
            row.addWidget(b)
        self.reduce_check = QCheckBox("Reduce motion")
        self.reduce_check.setAccessibleName("Reduce motion")
        self.reduce_check.setAccessibleDescription("Show each step at once, with a labelled arrow for what moved, instead of animating it")
        self.reduce_check.toggled.connect(self._reduce_toggled)
        self.scrub = QSlider(Qt.Horizontal)
        self.scrub.setAccessibleName("Scrub through pulses")
        self.scrub.valueChanged.connect(self.go)
        scrub_row = QHBoxLayout()
        self.scrub_label = QLabel("Scrub")
        scrub_row.addWidget(self.scrub_label)
        scrub_row.addWidget(self.scrub, 1)
        lay.addLayout(scrub_row)
        row.addStretch(1)
        self.speed = QComboBox()
        self.speed.addItems(list(SPEEDS))
        self.speed.setCurrentText("1x")
        self.speed.setAccessibleName("Playback speed")
        self.speed.currentTextChanged.connect(lambda _t: self.timer.setInterval(SPEEDS[self.speed.currentText()]))
        self.speed_label = QLabel("Speed")
        scrub_row.addWidget(self.speed_label)             # beside the scrub bar, so the button row stays narrow
        scrub_row.addWidget(self.speed)
        scrub_row.addWidget(self.reduce_check)            # on the second row: the button row sets the page's minimum width
        lay.addLayout(row)
        self.button_row = row
        self.scrub_row = scrub_row
        legend = "  ".join(f"[{v[0]}] {v[1]}" for k, v in KINDS.items() if k != "sifted")
        lg = QLabel("Key: " + legend)
        lg.setWordWrap(True)
        lay.addWidget(lg)
        self.legend = lg
        self.inspector = QTabWidget()
        self.inspector.setAccessibleName("QKD inspector")
        self.details = QTextEdit(); self.details.setReadOnly(True)
        self.details.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.details.setAccessibleName("Pulse details, selectable text")
        self.inspector.addTab(self.details, "Pulse details")
        key_page = QWidget(); key_lay = QVBoxLayout(key_page); key_lay.setContentsMargins(2, 2, 2, 2)
        raw_row = QHBoxLayout()
        self.raw_back = QPushButton("Previous bits")
        self.raw_next = QPushButton("Next bits")
        self.raw_page_label = QLabel("")
        self.raw_back.clicked.connect(lambda: self._raw_move(-1))
        self.raw_next.clicked.connect(lambda: self._raw_move(1))
        raw_row.addWidget(self.raw_back); raw_row.addWidget(self.raw_page_label, 1, Qt.AlignCenter); raw_row.addWidget(self.raw_next)
        key_lay.addLayout(raw_row)
        self.key_text = QTextEdit(); self.key_text.setReadOnly(True)
        self.key_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.key_text.setAccessibleName("Key and checks, selectable private raw preview")
        key_lay.addWidget(self.key_text, 1)
        self.inspector.addTab(key_page, "Key and checks")
        self.inspector.setMinimumHeight(52)
        self.inspector.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        lay.addWidget(self.inspector, 1)
        # Scope replay keys to its painted surfaces so text readers and controls keep their own keys.
        self.replay_shortcuts = []
        for target in (self.canvas, self.strip, self.lanes):
            for key, fn in ((Qt.Key_Right, lambda: self.step(1)), (Qt.Key_Left, lambda: self.step(-1)),
                            (Qt.Key_Home, lambda: self.go(0)), (Qt.Key_End, lambda: self.go(len(self._entries()) - 1)),
                            (QKeySequence("Ctrl+Home"), lambda: self._manual_state(ReplayState())),
                            (QKeySequence("Ctrl+End"), lambda: self._manual_state(ReplayState("summary", self.index))),
                            (Qt.Key_Space, self.toggle_play)):
                shortcut = QShortcut(QKeySequence(key), target, activated=fn)
                shortcut.setContext(Qt.WidgetShortcut)
                self.replay_shortcuts.append(shortcut)
        self.strip.setFocusPolicy(Qt.StrongFocus)
        self.lanes.setFocusPolicy(Qt.StrongFocus)
        for widget in (self.stage_label, self.stage_select, self.prev_page, self.page_label, self.next_page,
                       self.canvas, self.inspector):
            widget.hide()
        self._set_enabled(False)

    # ---- data
    def _entries(self) -> List[Dict[str, Any]]:
        return (self.trace or {}).get("entries") or []

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        if self.visual is not None:
            QTimer.singleShot(0, self._refresh_page_indicator)

    def _refresh_page_indicator(self) -> None:
        if self.visual is None:
            return
        count = len(self.visual["entries"])
        self.strip.page = self.index // self.strip.page_size
        pages = (count + self.strip.page_size - 1) // self.strip.page_size
        self.page_label.setText(f"Page {self.strip.page + 1}/{pages}")
        self.page_label.setAccessibleDescription(f"Pulses {self.strip.page * self.strip.page_size + 1} to "
                                                 f"{min(count, (self.strip.page + 1) * self.strip.page_size)} of {count}")
        self.prev_page.setEnabled(self.strip.page > 0)
        self.next_page.setEnabled((self.strip.page + 1) * self.strip.page_size < count)
        self.strip.update()

    def set_trace(self, trace: Dict[str, Any], result: Optional[Dict[str, Any]] = None) -> None:
        self.pause()
        validate_legacy(trace)
        self.trace = trace
        self.visual = None
        self.metrics = (result or {}).get("metrics") or {}
        self.data = (result or {}).get("data") or {}
        if "visual" not in trace:
            self.visual_notice = "Visual replay unavailable: no visual block."
        elif result is None:
            self.visual_notice = "Visual replay unavailable: result context missing."
        else:
            try:
                validate_visual_result(result)
                self.visual = trace["visual"]
                self.visual_notice = ""
            except VisualBlockError as exc:
                self.visual_notice = f"Visual replay unavailable: {exc}."
        visual_on = self.visual is not None
        self.layout().setSpacing(1 if visual_on else 3)
        self.strip.visual_mode = visual_on
        self.strip.visual_entries = self.visual["entries"] if visual_on else []
        ents = self._entries()
        self.strip.set_entries(ents)
        self.lanes.set_run(ents, trace.get("protocol", ""))
        self.narrative.set_candidates(self._visual_sentences() if visual_on else (self.describe(e, len(ents)) for e in ents))
        c = trace.get("counts") or {}
        if visual_on:
            self.header.setText(f"{trace.get('protocol_name', '')}: first {len(ents)} of {trace.get('total_pulses')} pulses replayed")
        else:
            self.header.setText(self.visual_notice + ("\n" if self.visual_notice else "") +
                                f"{trace.get('protocol_name', '')}: showing pulses 1 to {len(ents)} of {trace.get('total_pulses', len(ents))} sent. "
                                f"Whole run: {c.get('sifted', '?')} kept after sifting, {c.get('sample', '?')} disclosed, "
                                f"{c.get('raw_key', '?')} raw key bits. Outcome: {trace.get('status', '')}")
        self.stage_label.setVisible(visual_on)
        self.stage_select.setVisible(visual_on)
        for widget in (self.prev_page, self.page_label, self.next_page):
            widget.setVisible(visual_on)
        self.canvas.set_run(trace if visual_on else None, self.visual, self.metrics)
        self.canvas.setVisible(visual_on)
        self.canvas.protocol = trace.get("protocol", "") if visual_on else ""
        self.inspector.setVisible(visual_on)
        self.lanes.setVisible(not visual_on)
        self.legend.setVisible(not visual_on)
        if visual_on:
            self.strip._fit()
            self.stage_select.blockSignals(True); self.stage_select.setCurrentIndex(0); self.stage_select.blockSignals(False)
            self._raw_page = 0
        self.scrub.blockSignals(True)
        self.scrub.setRange(0, max(0, len(ents) - 1))
        self.scrub.blockSignals(False)
        self._set_enabled(bool(ents))
        self.state = ReplayState()
        self.go(0)

    def set_theme(self, theme: Theme) -> None:
        """New colors only; the trace, the current pulse and playback are untouched."""
        self.strip.theme = theme
        self.lanes.theme = theme
        self.canvas.theme = theme
        self.play_btn.setStyleSheet(theme.primary_css(py=3))
        self.strip.update(); self.lanes.update(); self.canvas.update()

    def set_focus_layout(self, focused: bool) -> None:
        self._focused_layout = focused
        if focused != self._controls_joined:
            controls = (self.scrub_label, self.scrub, self.speed_label, self.speed, self.reduce_check)
            if focused:
                for widget in controls:
                    self.scrub_row.removeWidget(widget)
                self.button_row.takeAt(self.button_row.count() - 1)    # the trailing stretch, dropped by index
                for widget in controls:
                    self.button_row.addWidget(widget, 1 if widget is self.scrub else 0)
            else:
                for widget in controls:
                    self.button_row.removeWidget(widget)
                self.button_row.addStretch(1)                          # a fresh stretch each time, never a removed item
                for widget in controls:
                    self.scrub_row.addWidget(widget, 1 if widget is self.scrub else 0)
            self._controls_joined = focused
        self.canvas.set_compact(focused)
        if self.canvas.run is None:                            # no run: the older schematic keeps its own limits
            need = 3 * QFontMetrics(self.canvas.font()).height() + 11
            height = max(80 if focused else 105, need)
            self.canvas.setMinimumHeight(height)
            self.canvas.setMaximumHeight(height if focused else max(152, height))
        self.updateGeometry()

    def retype(self) -> None:
        """The text size changed: the pulse strip's box height and the lane view's measured sizes are recomputed (the
        trace, the current pulse and playback are untouched)."""
        self.strip._fit()
        self.lanes._needs.clear()
        self.lanes.updateGeometry()
        self.narrative.remeasure()
        self.set_focus_layout(self._focused_layout)
        QTimer.singleShot(0, self._refresh_page_indicator)
        self.strip.update(); self.lanes.update()
        self.canvas._needs.clear()
        self.canvas.updateGeometry()
        self.canvas.update()

    def clear(self) -> None:
        self.pause()
        self.trace = None
        self.visual = None
        self.metrics = {}
        self.data = {}
        self.state = ReplayState()
        self.visual_notice = ""
        self.layout().setSpacing(3)
        self.canvas.set_run(None, None, {})
        self.strip.set_entries([])
        self.lanes.set_run([], "")
        self.lanes.show_entry(None)
        self.header.setText("No run yet.")
        self.narrative.set_candidates([])
        self.narrative.setText("")
        self._set_enabled(False)
        for widget in (self.stage_label, self.stage_select, self.prev_page, self.page_label, self.next_page,
                       self.canvas, self.inspector):
            widget.hide()
        self.lanes.show(); self.legend.show()
        self.strip.update(); self.lanes.update()

    def _set_enabled(self, on: bool) -> None:
        for w in (self.first_btn, self.back_btn, self.play_btn, self.next_btn, self.last_btn, self.scrub, self.speed):
            w.setEnabled(on)

    # ---- navigation (pure reads of the trace)
    def go(self, i: int) -> None:
        ents = self._entries()
        if not ents:
            return
        if self.visual is not None and self.state.stage == "summary":
            return
        i = max(0, min(len(ents) - 1, int(i)))
        if self.visual is not None:
            self.pause()
            self._set_state(ReplayState(self.state.stage, i, 0))
            return
        self.index = i
        e = ents[i]
        self.strip.current = i
        self.lanes.show_entry(e)
        if self.scrub.value() != i:
            self.scrub.blockSignals(True); self.scrub.setValue(i); self.scrub.blockSignals(False)
        self.narrative.setText(self.describe(e, len(ents)))
        self.strip.update(); self.lanes.update()
        self.on_index(i)

    @staticmethod
    def describe(e: Dict[str, Any], n: int) -> str:
        parts = [f"Pulse {e['i']} of {n}.", f"Alice {e['alice']}."]
        parts.append(f"Eve {e['eve']}." if e["eve"] else "No eavesdropper on this pulse.")
        parts.append(f"Bob {e['bob']}.")
        parts.append(f"Result: {e['outcome']}.")
        return " ".join(parts)

    def _visual_sentences(self) -> List[str]:
        """Every sentence the storybook can show for this run (each beat, stage and pulse), so the label keeps the height
        of the longest and the controls below it stay put while stepping, however narrow the page is."""
        out = []
        for p in range(len(self.visual["entries"])):
            for stage, beats in (("quantum", 3), ("sifting", 1), ("disclosure", 1)):
                for beat in range(beats):
                    out.append(replay_words(self.trace, self.visual, ReplayState(stage, p, beat), self.metrics, self.data)[0])
        out.append(replay_words(self.trace, self.visual, ReplayState("summary", 0), self.metrics, self.data)[0])
        return out

    def step(self, d: int) -> None:
        self.go(self.index + d)

    def _set_state(self, state: ReplayState) -> None:
        if self.visual is None or self.trace is None:
            return
        count = len(self.visual["entries"])
        state = ReplayState(state.stage, max(0, min(count - 1, state.pulse)), state.beat if state.stage == "quantum" else 0)
        self.state = state
        self.index = state.pulse
        self.lanes.show_entry(self._entries()[state.pulse])
        self.strip.current = state.pulse
        self.strip.stage = state.stage
        self.strip.page = state.pulse // self.strip.page_size
        if self.scrub.value() != state.pulse:
            self.scrub.blockSignals(True); self.scrub.setValue(state.pulse); self.scrub.blockSignals(False)
        self.stage_select.blockSignals(True); self.stage_select.setCurrentIndex(STAGES.index(state.stage)); self.stage_select.blockSignals(False)
        narrative, detail, _heading, nodes = replay_words(self.trace, self.visual, state, self.metrics, self.data)
        self.narrative.setText(narrative)
        self.narrative.setAccessibleDescription(narrative)
        self.details.setPlainText(detail)
        self.canvas.nodes = nodes
        self.canvas.state = state
        self.canvas.move_ms = (min(QkdCanvas.MOVE_MS, int(SPEEDS[self.speed.currentText()] * 0.7))
                               if self.timer.isActive() else QkdCanvas.MOVE_MS)
        self.canvas.show_state(state)
        self.canvas.setAccessibleDescription(detail)
        self._refresh_page_indicator()
        self.strip.setAccessibleDescription(f"{state.stage.title()} pulses, page {self.strip.page + 1}. "
                                            "P means provisionally kept; final sample decisions appear in disclosure.")
        self._refresh_key_text()
        self.strip.update(); self.canvas.update()
        if state.stage != "summary":
            self.on_index(state.pulse)

    def _stage_chosen(self, index: int) -> None:
        if self.visual is not None and index >= 0:
            self._manual_state(ReplayState(STAGES[index], self.index))

    def _manual_state(self, state: ReplayState) -> None:
        self.pause()
        self._set_state(state)

    def _page(self, direction: int) -> None:
        if self.visual is not None:
            self.go((self.index // self.strip.page_size + direction) * self.strip.page_size)

    def _raw_move(self, direction: int) -> None:
        self._raw_page = max(0, self._raw_page + direction)
        self._refresh_key_text()

    def _refresh_key_text(self) -> None:
        if self.visual is None or self.trace is None:
            return
        if self.state.stage in ("quantum", "sifting"):
            self.key_text.setPlainText("Key and checks appear after public disclosure. "
                                      "Sifting decisions are provisional until the sample is chosen.")
            self.raw_back.setEnabled(False); self.raw_next.setEnabled(False)
            self.raw_page_label.setText("Raw preview pending")
            return
        if self.state.stage == "disclosure":
            entries = self.trace["entries"][:self.state.pulse + 1]
            retained = [e for e in entries if e["kind"] == "key"]
            self.key_text.setPlainText("Recorded prefix of private, uncorrected retained bits:\n" +
                                       "\n".join(f"#{e['retained_index'] + 1}: Alice {e['alice_key_bit']}, Bob {e['bob_key_bit']}"
                                                 for e in retained) +
                                       "\nFull-run preview appears at Summary.")
            self.raw_back.setEnabled(False); self.raw_next.setEnabled(False)
            self.raw_page_label.setText("Recorded prefix")
            return
        a = self.data["alice_raw_bits"]
        b = self.data["bob_raw_bits"]
        pages = max(1, (len(a) + 127) // 128)
        self._raw_page = min(self._raw_page, pages - 1)
        start = self._raw_page * 128
        stop = min(len(a), start + 128)
        self.raw_page_label.setText(f"Raw preview {self._raw_page + 1} of {pages}")
        self.raw_back.setEnabled(self._raw_page > 0)
        self.raw_next.setEnabled(self._raw_page + 1 < pages)
        checked = self.visual["checks"]["bell" if self.trace["protocol"] == "e91" else "coherence"]
        check_line = ""
        if checked:
            visibility_word = ("not measured" if self.metrics["visibility_pct"] is None else
                               f"{self.metrics['visibility_pct']:.2f}%") if self.trace["protocol"] == "cow" else ""
            check_line = (f"Bell test |S| {self.metrics['chsh']:.2f}: {checked['status']}; " +
                          ", ".join(f"{t['setting']}: {t['count']} pairs, product sum {t['product_sum']}"
                                    for t in checked["terms"])
                          if self.trace["protocol"] == "e91" else
                          f"Simplified decoy-only visibility check: {checked['status']}; "
                          f"{checked['dark_clicks']} dark clicks / {checked['monitored_decoys']} monitored decoys; "
                          f"visibility {visibility_word}")
        self.key_text.setPlainText("Simulator inspection of private, uncorrected raw strings. Not a public transcript or distilled secret.\n"
                                   f"Full raw length: {self.trace['counts']['raw_key']}; preview: {len(a)} bits; "
                                   f"truncated: {'yes' if self.data['raw_truncated'] else 'no'}.\n"
                                   f"Bits {start + 1} to {stop if stop else 0}:\nAlice {a[start:stop]}\nBob   {b[start:stop]}\n"
                                   + check_line)

    def _reduce_toggled(self, on: bool) -> None:
        self.canvas.set_reduce_motion(on)
        self.on_reduce_motion(bool(on))

    def set_reduce_motion(self, on: bool) -> None:
        """Apply a saved preference without telling the owner again."""
        self.reduce_check.blockSignals(True)
        self.reduce_check.setChecked(bool(on))
        self.reduce_check.blockSignals(False)
        self.canvas.set_reduce_motion(bool(on))

    def finish_motion(self) -> None:
        self.canvas.finish_motion()

    def toggle_play(self) -> None:
        if self.timer.isActive():
            self.pause()
        elif self._entries():
            if self.visual is not None:
                if self.state.stage == "summary":
                    self._set_state(ReplayState())
                self.timer.start(SPEEDS[self.speed.currentText()])
                self.play_btn.setText("Pause")
                return
            if self.index >= len(self._entries()) - 1:
                self.go(0)
            self.timer.start(SPEEDS[self.speed.currentText()])
            self.play_btn.setText("Pause")

    def pause(self) -> None:
        self.timer.stop()
        self.play_btn.setText("Play")

    def _tick(self) -> None:
        if self.visual is not None:
            next_state = replay_next(self.state, len(self.visual["entries"]))
            self._set_state(next_state)
            if next_state.stage == "summary":
                self.pause()
            return
        if self.index >= len(self._entries()) - 1:
            self.pause()
            return
        self.step(1)
