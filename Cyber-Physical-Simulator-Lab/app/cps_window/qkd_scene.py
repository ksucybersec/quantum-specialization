"""What the 3.3 Stepper draws for one recorded replay state, as plain data (no Qt, no clock, no randomness).

``scene_for`` reads only the validated trace, its visual block and the run metrics, so stepping back, scrubbing and
replaying always give the same scene. Every angle, spin, count and word comes from a recorded field; a position along
the fibre is a schematic place for the next recorded beat, never a measured one. The painter (``qkd_art``) and the tests
both read this one description.

Expressions follow recorded events only. Each face has two or three:
  Alice   preparing (she prepared this pulse), pleased (the pulse was kept), neutral (everything else)
  Bob     waiting (before his beat, or a check pulse), detected (a click, or a kept bit), puzzled (no click or no bit)
  Eve     idle (no recorded action yet or on this pulse), intercepting (a recorded intercept), watching (the public talk)
  source  idle, emitting (E91 pair source; one pair emitted on this pulse)
No face ever shows Eve as caught: one error, or one dark click, proves nothing, so her face never reacts to a check result.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple

SIFT_LABELS = {
    "lost": "lost", "bases_match": "bases match", "bases_differ": "bases differ",
    "b92_conclusive": "B92 conclusive", "b92_inconclusive": "B92 inconclusive",
    "sarg_conclusive": "SARG04 conclusive", "sarg_inconclusive": "SARG04 inconclusive",
    "e91_key": "E91 key setting", "e91_bell": "E91 Bell test setting", "e91_discard": "E91 unused setting",
    "cow_data": "COW data route", "cow_data_decoy": "COW decoy on data route",
    "cow_monitor_decoy": "COW decoy on monitor route", "cow_monitor_data": "COW data on monitor route",
}
E91_ALICE = (0, 45, 90)
E91_BOB = (45, 90, 135)
STATE_ANGLE = {"0": 0.0, "1": 90.0, "+": 45.0, "-": 135.0}      # linear states, degrees counter-clockwise from horizontal
CIRCULAR = {"+i": 1, "-i": -1}                                  # six-state Y states: a turning direction, not an angle
BASIS_AXIS = {"Z": 0.0, "X": 45.0}                              # a filter measures along this axis and the one across it
BASIS_NAME = {"Z": "Z (+)", "X": "X (x)", "Y": "Y (o)"}
EXPRESSIONS = {"alice": ("preparing", "neutral", "pleased"), "bob": ("waiting", "detected", "puzzled"),
               "eve": ("idle", "intercepting", "watching"), "source": ("idle", "emitting")}
ROLE_NAMES = {"alice": "Alice", "bob": "Bob", "eve": "Eve", "source": "Pair source"}
BEAT_NAMES = ("prepare", "channel/Eve", "Bob")
S_ALICE, S_EVE, S_EVE_E91, S_RESENT, S_LOST, S_BOB = 0.0, 0.5, 0.75, 0.64, 0.78, 1.0   # schematic places on the fibre
PM = ("bb84", "six_state", "b92", "sarg04")
CHECK_KINDS = ("bell", "monitor")


@dataclass(frozen=True)
class Actor:
    role: str                    # alice | bob | eve | source
    expression: str             # one of EXPRESSIONS[role]
    word: str                    # the short recorded fact printed under the name
    icon: str = ""               # outcome icon name (kept, discarded, lost, check, sampled) or ""


@dataclass(frozen=True)
class Photon:
    ident: str                   # main | resent | ghost | alice_arm | bob_arm | pair
    kind: str                    # linear | circular | bins | pair | blank
    s: float                     # place on the fibre, 0 at Alice and 1 at Bob
    angle: Optional[float] = None        # linear: degrees counter-clockwise from horizontal, from the recorded state
    turn: int = 0                        # circular: +1 or -1
    from_s: Optional[float] = None       # where the previous recorded beat had it (the only thing motion interpolates)
    bins: Tuple[str, ...] = ()           # COW: per time bin full | weak | empty
    lost: bool = False
    ghost: bool = False                  # the original photon that Eve absorbed
    label: str = ""
    move: str = ""                       # words for the labelled arrow shown instead of motion


@dataclass(frozen=True)
class Filt:
    owner: str                   # alice | bob | eve
    kind: str                    # axes (two orthogonal axes) | circular | single (one axis) | hidden | lines (COW detectors)
    angle: Optional[float] = None
    label: str = ""
    lit: str = ""                # COW: data | monitor


@dataclass(frozen=True)
class Card:
    kind: str                    # pulse kind for its theme color and letter
    tray: str                    # kept | sampled | discarded | checks
    text: str
    move: str


@dataclass(frozen=True)
class Tray:
    key: str
    title: str
    count: Optional[int]         # None: sifting has not started, so nothing is counted yet
    icon: str


@dataclass(frozen=True)
class KeyBar:
    bits: Optional[int]
    raw: Optional[int]
    fraction: float
    label: str
    note: str


@dataclass(frozen=True)
class Scene:
    protocol: str
    stage: str
    pulse: int
    beat: int
    shown: int
    total: int
    eve_present: bool
    actors: Tuple[Actor, ...]
    photons: Tuple[Photon, ...]
    filters: Tuple[Filt, ...]
    centre: str
    band: str                    # the text line under the scene (quantum stage, and the compact sifting line)
    card: Optional[Card]
    trays: Tuple[Tray, ...]
    key_bar: Optional[KeyBar]
    parts: Tuple[str, ...]
    alt: str

    def actor(self, role: str) -> Optional[Actor]:
        return next((a for a in self.actors if a.role == role), None)

    def expression(self, role: str) -> Optional[str]:
        a = self.actor(role)
        return a.expression if a else None

    @property
    def moves(self) -> bool:
        return any(p.from_s is not None and p.from_s != p.s for p in self.photons) or self.card is not None \
            or (self.key_bar is not None and self.key_bar.fraction > 0)


def eve_in_run(visual: Dict[str, Any], metrics: Dict[str, Any]) -> bool:
    """An eavesdropper is part of this run when its recorded Eve percentage is above zero, or any shown pulse records
    an Eve action. A run without one never draws her."""
    pct = (metrics or {}).get("eve_pct")
    if type(pct) in (int, float) and pct > 0:
        return True
    return any(e.get("eve_action", "none") != "none" for e in visual["entries"])


def state_photon(name: str, ident: str, s: float, **kw: Any) -> Photon:
    """A photon carrying the recorded state ``name`` (|0>, |1>, |+>, |->, |+i> or |-i>)."""
    if name in CIRCULAR:
        return Photon(ident, "circular", s, turn=CIRCULAR[name], label=f"|{name}> circular", **kw)
    angle = STATE_ANGLE[name]
    return Photon(ident, "linear", s, angle=angle, label=f"|{name}> {angle:g}°", **kw)


def basis_filter(owner: str, basis: str, label: str = "") -> Filt:
    if basis == "Y":
        return Filt(owner, "circular", None, label or BASIS_NAME["Y"])
    return Filt(owner, "axes", BASIS_AXIS[basis], label or BASIS_NAME[basis])


def _spin(value: Optional[int]) -> str:
    return "not measured" if value is None else "+" if value == 1 else "-"


def _category(kind: str, disclosed: bool) -> str:
    if kind == "sampled":
        return "sampled" if disclosed else "kept"
    if kind == "key":
        return "kept"
    if kind in CHECK_KINDS:
        return "checks"
    return "discarded"


TRAY_TITLES = {"kept": "Kept", "sampled": "Sampled", "discarded": "Discarded", "checks": "Checks"}
CARD_KIND = {"key": "key", "sampled": "sampled", "discarded": "discarded", "inconclusive": "inconclusive",
             "lost": "lost", "bell": "bell", "monitor": "monitor", "decoy": "decoy"}


def _trays(protocol: str, entries: Tuple[Dict[str, Any], ...], upto: int, disclosed: bool, counting: bool) -> Tuple[Tray, ...]:
    keys = ["kept"] + (["sampled"] if disclosed else []) + ["discarded"] + (["checks"] if protocol in ("e91", "cow") else [])
    counts = {k: 0 for k in keys}
    for e in entries[:upto + 1]:
        counts[_category(e["kind"], disclosed)] += 1
    icons = {"kept": "kept", "sampled": "sampled", "discarded": "discarded", "checks": "check"}
    return tuple(Tray(k, TRAY_TITLES[k], counts[k] if counting else None, icons[k]) for k in keys)


def scene_for(trace: Dict[str, Any], visual: Dict[str, Any], state: Any, metrics: Dict[str, Any]) -> Scene:
    """The scene for ``state`` (anything with ``stage``, ``pulse`` and ``beat``) of a validated run."""
    protocol = trace["protocol"]
    vis_entries = visual["entries"]
    n = len(vis_entries)
    p = max(0, min(state.pulse, n - 1))
    v, old = vis_entries[p], trace["entries"][p]
    stage, beat = state.stage, (state.beat if state.stage == "quantum" else 0)
    counts = trace["counts"]
    eve_run = eve_in_run(visual, metrics)
    tapped = v["eve_action"] != "none"
    det = bool(v["detected"])
    e91, cow = protocol == "e91", protocol == "cow"
    kept = old["sift_index"] is not None
    sampled = old["kind"] == "sampled"
    category = _category(old["kind"], stage == "disclosure")
    reason = v["sift_reason"]
    parts = ["alice", "bob", "fibre"] + (["eve"] if eve_run else []) + (["source"] if e91 else [])

    # ---- the filter (or detector) each party owns
    filters: list = []
    if e91:
        a_ang, b_ang = E91_ALICE[v["alice_setting"]], E91_BOB[v["bob_setting"]]
        filters.append(Filt("alice", "single", float(a_ang), f"Alice axis {a_ang}°"))
        bob_known = stage in ("sifting", "disclosure") or beat == 2
        filters.append(Filt("bob", "single", float(b_ang), f"Bob axis {b_ang}°") if bob_known
                       else Filt("bob", "hidden", None, "Bob's axis: not shown yet"))
    elif cow:
        bob_known = stage in ("sifting", "disclosure") or beat == 2
        filters.append(Filt("bob", "lines", None, "Bob: data line and monitor line",
                            v["bob_route"] if bob_known and det else ""))
    else:
        filters.append(basis_filter("alice", v["alice_basis"], f"Alice basis {BASIS_NAME[v['alice_basis']]}"))
        bob_known = stage in ("sifting", "disclosure") or beat == 2
        filters.append(basis_filter("bob", v["bob_basis"], f"Bob basis {BASIS_NAME[v['bob_basis']]}") if bob_known
                       else Filt("bob", "hidden", None, "Bob's basis: not shown yet"))
    if eve_run and tapped and (stage != "quantum" or beat >= 1):
        if protocol in PM:
            filters.append(basis_filter("eve", v["eve_basis"], f"Eve basis {BASIS_NAME[v['eve_basis']]}"))
        elif e91 and v["eve_axis_deg"] is not None:
            filters.append(Filt("eve", "single", float(v["eve_axis_deg"]), f"Eve axis {v['eve_axis_deg']}°"))

    if stage in ("disclosure", "summary"):
        filters = []                         # the public stages talk about outcomes, not about the apparatus
    # ---- photons on the fibre (quantum stage), parked after it (sifting)
    photons: list = []
    if stage in ("quantum", "sifting"):
        photons = _photons(protocol, v, beat if stage == "quantum" else 3, tapped and eve_run, det)
    # ---- who looks how, from recorded events only
    if stage == "quantum":
        looks = ("preparing" if beat == 0 else "neutral", "emitting" if beat == 0 else "idle",
                 "waiting" if beat < 2 else ("detected" if det else "puzzled"),
                 "intercepting" if tapped and beat >= 1 else "idle")
    elif stage == "sifting":
        looks = ("pleased" if kept else "neutral", "idle", "detected" if kept else "waiting" if category == "checks" else "puzzled",
                 "watching")
    elif stage == "disclosure":
        looks = ("pleased" if category == "kept" else "neutral", "idle",
                 "detected" if category == "kept" else "waiting" if category in ("checks", "sampled") else "puzzled", "watching")
    else:
        looks = ("neutral", "idle", "waiting", "watching")
    alice_x, src_x, bob_x, eve_x = looks

    # ---- the short recorded fact under each name
    if stage == "quantum":
        lead = "preparing " if beat == 0 else "sent "
        if e91:
            alice_word = f"axis {a_ang}°"
            if beat == 2 and det:
                alice_word = f"axis {a_ang}°, spin {_spin(v['alice_spin'])}"
        elif cow:
            alice_word = ("decoy, both bins" if v["decoy"] else f"{v['time_bins']} bin, bit {v['alice_bit']}")
        else:
            alice_word = lead + f"|{v['alice_state']}> in {v['alice_basis']}"
        if beat < 2:
            bob_word = "waiting"
        elif e91:
            bob_word = f"axis {b_ang}°, " + (f"spin {_spin(v['bob_spin'])}" if det else "lost")
        elif cow:
            if not det:
                bob_word = "no click (lost)"
            elif v["bob_route"] == "data":
                bob_word = "data: " + ("decoy" if v["decoy"] else
                                            f"{'early' if v['bob_result'] == 0 else 'late'}, bit {v['bob_result']}")
            else:
                bob_word = "monitor: " + (f"{v['monitor_port']} port" if v["monitor_port"] else "no decoy")
        else:
            bob_word = f"basis {v['bob_basis']}, " + (f"result {v['bob_result']}" if det else "no click")
        eve_word = ("waiting" if beat == 0 else
                    ("times the pulse, resends" if cow else "intercept and resend") if tapped else "not acting")
        bob_icon = ("kept" if det else "lost") if beat == 2 else ""
        alice_icon = ""
    else:
        if stage == "sifting":
            alice_word = "kept for now" if kept else "not kept"
            bob_word = "no click (lost)" if not det else "kept for now" if kept else "check data" if category == "checks" else "not kept"
        elif stage == "disclosure":
            alice_word = bob_word = {"kept": "kept (private)", "sampled": "sampled", "checks": "check data",
                                     "discarded": "not kept"}[category]
        else:
            alice_word = bob_word = "run complete"
        eve_word = "not identified" if stage == "summary" else "listening to the public talk"
        icon = ({"kept": "kept", "sampled": "sampled", "discarded": "lost" if not det else "discarded", "checks": "check"}[category]
                if stage != "summary" else "")
        alice_icon = bob_icon = icon
    actors = [Actor("alice", alice_x, alice_word, alice_icon), Actor("bob", bob_x, bob_word, bob_icon)]
    if e91:
        actors.insert(1, Actor("source", src_x, "emits one pair" if stage == "quantum" and beat == 0 else "pair source"))
    if eve_run:
        actors.insert(len(actors) - 1, Actor("eve", eve_x, eve_word))

    # ---- the centre line, the band line, the card and trays
    shown = len(vis_entries)
    total = trace["total_pulses"]
    centre, band = _centre(protocol, v, old, stage, beat, photons, reason, kept, category, p, shown, total, counts, metrics, trace)
    card = None
    trays: Tuple[Tray, ...] = ()
    key_bar = None
    if stage in ("sifting", "disclosure"):
        tray_key = category
        word = SIFT_LABELS[reason]
        card = Card(CARD_KIND.get(old["kind"], "unknown"), tray_key, f"Pulse {p + 1}: {word}",
                    f"to the {TRAY_TITLES[tray_key]} tray")
        trays = _trays(protocol, tuple(trace["entries"]), p, stage == "disclosure", True)
        parts += ["card", "trays"]
    elif stage == "quantum":
        trays = _trays(protocol, tuple(trace["entries"]), p, False, False)
    else:
        bits, raw = counts["secret_bits"], counts["raw_key"]
        outcome = {"key": "", "no_secret_key": " Too few bits for the estimate.", "aborted": " The run was aborted."}[trace["outcome"]]
        key_bar = KeyBar(bits, raw, (min(1.0, bits / raw) if raw else 0.0),
                         f"estimated secret bits: {bits}", f"of {raw} raw key bits in the whole run.{outcome}")
        parts += ["key_bar"]
    if photons:
        parts.append("photon")
    parts += [f"filter:{f.owner}" for f in filters if f.kind not in ("hidden",)]
    if any(f.kind == "hidden" for f in filters):
        parts += [f"filter_slot:{f.owner}" for f in filters if f.kind == "hidden"]
    alt = (f"{'; '.join(f'{ROLE_NAMES[a.role]} {a.expression}: {a.word}' for a in actors)}."
           + (f" Photon: {', '.join(ph.label for ph in photons if ph.label)}." if photons else "") + f" {centre}")
    return Scene(protocol, stage, p, beat, shown, total, eve_run, tuple(actors), tuple(photons), tuple(filters), centre,
                 band, card, trays, key_bar, tuple(parts), alt)


def _photons(protocol: str, v: Dict[str, Any], beat: int, tapped: bool, det: bool) -> list:
    """The photons for quantum beat 0, 1 or 2, or 3 for the parked pose after the quantum stage. ``from_s`` is where the
    previous recorded beat left the photon: motion only moves its place. Its arrow is always a recorded angle: Alice's until
    Eve's intercept point, then Eve's recorded resend angle (a step, never an in-between value)."""
    if protocol == "e91":
        if beat == 0:
            out = [Photon("pair", "pair", S_EVE, label="entangled pair: no single polarisation")]
        elif beat == 1:
            out = [Photon("alice_arm", "blank", 0.25, from_s=S_EVE, label="Alice's photon", move="pair source to Alice"),
                   Photon("bob_arm", "blank", S_EVE_E91 - 0.06, from_s=S_EVE, label="Bob's photon",
                          move="pair source to Bob" + (" through Eve" if tapped else ""))]
        elif det:
            out = [Photon("alice_arm", "blank", S_ALICE, from_s=0.25, label=f"Alice spin {_spin(v['alice_spin'])}",
                          move="arrives at Alice"),
                   Photon("bob_arm", "blank", S_BOB, from_s=S_EVE_E91 - 0.06, label=f"Bob spin {_spin(v['bob_spin'])}",
                          move="arrives at Bob")]
        else:
            out = [Photon("pair", "blank", S_EVE, lost=True, from_s=S_EVE, label="pair lost, arm not recorded",
                          move="pair lost")]
        return [replace(ph, from_s=None) for ph in out] if beat == 3 else out
    if protocol == "cow":
        bins = ("weak", "weak") if v["decoy"] else ("full", "empty") if v["alice_bit"] == 0 else ("empty", "full")
        label = "decoy: weak pulse in both bins" if v["decoy"] else f"{'early' if v['alice_bit'] == 0 else 'late'} bin"
        prev = S_RESENT if tapped else S_EVE
        if beat == 0:
            out = [Photon("main", "bins", 0.06, bins=bins, label=label)]
        elif beat == 1 and tapped:
            out = [Photon("ghost", "bins", S_EVE, bins=bins, ghost=True, from_s=0.06, label=label, move="Alice to Eve"),
                   Photon("resent", "bins", S_RESENT, bins=bins, from_s=S_EVE, label="Eve resends one pulse",
                          move="Eve towards Bob")]
        elif beat == 1:
            out = [Photon("main", "bins", S_EVE, bins=bins, from_s=0.06, label=label, move="Alice towards Bob")]
        elif det:
            out = [Photon("main", "bins", S_BOB, bins=bins, from_s=prev, label=label, move="arrives at Bob")]
        else:
            out = [Photon("main", "bins", S_LOST, bins=bins, lost=True, from_s=prev,
                          label="lost: where is not recorded", move="lost on the fibre")]
        if beat == 3:
            out = [replace(ph, from_s=None) for ph in out if not ph.ghost]
        return out
    sent = state_photon(v["alice_state"], "main", S_ALICE)
    if beat == 0:
        return [replace(sent, s=S_ALICE + 0.06)]
    final = v["eve_resend_state"] if tapped else v["alice_state"]
    if beat == 1 and tapped:
        return [state_photon(v["alice_state"], "ghost", S_EVE, ghost=True, from_s=S_ALICE + 0.06, move="Alice to Eve"),
                replace(state_photon(final, "resent", S_RESENT, from_s=S_EVE,
                                     move="Eve towards Bob"), label="resent " + state_photon(final, "x", 0).label)]
    if beat == 1:
        return [state_photon(v["alice_state"], "main", S_EVE, from_s=S_ALICE + 0.06, move="Alice towards Bob")]
    prev = S_RESENT if tapped else S_EVE
    ph = (state_photon(final, "main", S_BOB, from_s=prev, move="arrives at Bob") if det else
          replace(state_photon(final, "main", S_LOST, from_s=prev, move="lost on the fibre"), lost=True,
                  label="lost: where is not recorded", angle=None, turn=0, kind="blank"))
    return [replace(ph, from_s=None)] if beat == 3 else [ph]


def _centre(protocol, v, old, stage, beat, photons, reason, kept, category, p, shown, total, counts, metrics, trace):
    """(centre words, band words)."""
    if stage == "quantum":
        arrow_words = ""
        if protocol == "e91":
            centre = ("Pair source" if beat == 0 else "Two arms") + (": one entangled pair" if beat == 0 else "")
        else:
            centre = "; ".join(ph.label for ph in photons if ph.label and not ph.ghost) or ""
        band = (f"Replaying the first {shown} of {total} recorded pulses. "
                "Photon travel is schematic: no measured time or optical path.")
        return centre, band
    if stage == "sifting":
        word = SIFT_LABELS[reason]
        centre = f"{word}" + (": kept for now" if kept else "")
        return centre, f"Pulse {p + 1} of the first {shown}. Cards slide into the trays."
    if stage == "disclosure":
        if old["kind"] == "sampled":
            ok = "match" if old["alice_key_bit"] == old["bob_key_bit"] else "DIFFER"
            centre = f"Public sample: Alice {old['alice_key_bit']}, Bob {old['bob_key_bit']}: {ok}"
        elif old["kind"] == "key":
            centre = f"Retained raw bit #{old['retained_index'] + 1}"
        else:
            centre = "No sample decision"
        return centre, f"Pulse {p + 1} of the first {shown}. Cards slide into the trays."
    sample = counts["sample"]
    qber = (f"QBER {metrics['qber_obs_pct']:.2f}%: {counts['errors']} {'error' if counts['errors'] == 1 else 'errors'} in {sample} sampled bits"
            if sample else "QBER unavailable: no sample")
    return qber, f"First {shown} of {total} pulses are replayed; the totals cover all {total}."


def describe_expressions(scene: Scene) -> str:
    return "; ".join(f"{ROLE_NAMES[a.role]} is {a.expression}" for a in scene.actors)
