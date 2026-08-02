"""
Auto-checkers ("the referee") for Vibe Coding 26 - Attacks on QKD
Implementations. Students run these to verify their AI-generated code. Each
checker prints pass/fail per test with hints, never raises on student
mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds one- and two-classical-bit
circuits (BB84 state-prep, the h-sandwich intercept-resend idiom) and runs
them, shot by shot, on a local AerSimulator. Every function graded here
returns plain numbers (floats, or short tuples of floats) rather than
statevectors or counts dicts, so normalization only ever has to cope with
ints, numpy scalars, numeric strings, lists/tuples/arrays of the right
length, and, for garbage-input robustness, None, wrong-shaped returns, and
student functions that raise outright. None of that can crash a checker
here: every test is evaluated inside `_run`'s try/except, and a shared
`_memo_call` helper calls each (possibly expensive, possibly raising)
student function exactly ONCE per set of arguments, caching either the
result or the exception so several tests can share one shot-based run
without re-simulating it, a raising function still re-raises on every
access, so the usual hint-and-continue path fires for each test that
touches it.

Shared circuit conventions this module's exercises all follow (see
SPEC26.md's "Shared circuit conventions" for the frozen recipe): BB84
state-prep is bit-then-basis (X if bit==1, then H if basis==1); measuring in
a basis is H-then-measure (H if basis==1, then measure); intercept-resend is
the "h-sandwich" (H if eve_basis==1, measure, H again if eve_basis==1) on the
SAME qubit as Bob's later measurement, mid-circuit collapse being the
resend; every simulated round is a FRESH circuit with FRESH random coins,
looped in Python for `shots` (or `trials`) iterations.

Statistical tolerances mirror SPEC26.md's own Monte-Carlo-verified numbers:
tight (<0.01-0.02) for quantities that are mathematically exact zero (Bob's
untouched photon in 26.1/26.2, the blinding attack's QBER in 26.5) or exact
one (26.2's guaranteed-correct-basis lookup, 26.5's Eve accuracy); +-0.03 at
20,000 shots for genuinely stochastic fractions (a coin flip, 0.25f); +-0.05
for 26.4's Monte-Carlo-estimate-of-a-Monte-Carlo-estimate; generous ranges
for 26.6's finale, which only checks structure and rough magnitude.
"""
import numpy as np


def _ok(msg):
    print("  ✅ " + msg)


def _no(msg):
    print("  ❌ " + msg)


def _summary(passed, total, name):
    print()
    if passed == total:
        print(f"\U0001f389 {name}: all {total} checks passed! Immaculate vibes.")
    else:
        print(f"\U0001f501 {name}: {passed}/{total} checks passed. "
              "Refine your prompt (or the code) and re-run this cell.")


def _run(tests, name):
    passed = 0
    for desc, fn, hint in tests:
        try:
            if fn():
                _ok(desc)
                passed += 1
            else:
                _no(desc + ("" if not hint else f"  \U0001f4a1 Hint: {hint}"))
        except Exception as e:
            msg = f"{desc}, your code raised {type(e).__name__}: {e}"
            if hint:
                msg += f"  \U0001f4a1 Hint: {hint}"
            _no(msg)
    _summary(passed, len(tests), name)


def _memo_call(fn, *args):
    """Call fn(*args) exactly once and cache the outcome, so several tests
    can share one (possibly expensive, shot-based) result without
    re-running the simulation, but a raising fn still raises on every
    access, so _run's per-test hint-and-continue path fires normally for
    each test that touches it."""
    cache = {}

    def call():
        if "exc" in cache:
            raise cache["exc"]
        if "val" not in cache:
            try:
                cache["val"] = fn(*args)
            except Exception as e:
                cache["exc"] = e
                raise
        return cache["val"]
    return call


def _scalar(x):
    """Normalize a single-number return to a plain float. Tolerates ints,
    numpy scalars, 0-d/1-element arrays and numeric strings alike."""
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size != 1:
        raise ValueError(f"expected a single number, got shape {arr.shape}")
    return float(arr[0])


def _pair(x):
    """Normalize a 2-tuple/list/array return to two plain floats."""
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size != 2:
        raise ValueError(f"expected 2 values, got shape {arr.shape}")
    return float(arr[0]), float(arr[1])


def _quad(x):
    """Normalize a 4-tuple/list/array return to four plain floats."""
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size != 4:
        raise ValueError(f"expected 4 values, got shape {arr.shape}")
    return tuple(float(v) for v in arr)


# ----------------------------------------------------------------------
def check26_1(pns_two_photon):
    """Exercise 26.1 - the 2-photon PNS attack (section 26.1): Eve steals
    exactly one extra photon and guesses a basis; Bob's own photon is a
    separate, untouched qubit. Returns (bob_qber, eve_success_rate)."""
    _SHAPEHINT = ("return a 2-tuple (bob_qber, eve_success_rate), both "
                  "floats, from a loop of `shots` independent BB84 rounds")
    _BOBTOUCHHINT = ("Bob's photon in this exercise is never touched, it "
                      "is a separate, fresh qubit that PNS does not disturb "
                      "at all. If bob_qber is elevated, Bob's circuit got "
                      "routed through Eve's interception code by mistake "
                      "(easy to do if you copy-paste from a later exercise)")
    _COINFLIPHINT = ("did you count a lucky coin-flip guess as a "
                      "'confident' success? Eve's confident-success "
                      "condition is eve_basis == true_basis, NOT 'her "
                      "measured bit equals true_bit', a wrong-basis "
                      "reading is worthless random noise, not a partial win")

    call = _memo_call(pns_two_photon, 20000)
    call_small = _memo_call(pns_two_photon, 500)

    tests = [
        ("returns two numbers: (bob_qber, eve_success_rate)",
         lambda: len(_pair(call())) == 2, _SHAPEHINT),
        ("bob_qber is ~0, Bob's photon in THIS exercise is a separate, "
         "never-touched qubit; PNS never disturbs it",
         lambda: _pair(call())[0] < 0.01, _BOBTOUCHHINT),
        ("eve_success_rate is ~0.5, with ONE stolen photon, a random "
         "basis guess is right about half the time",
         lambda: abs(_pair(call())[1] - 0.5) < 0.03, _COINFLIPHINT),
        ("COIN-FLIP TRAP: eve_success_rate is nowhere near 0.75, a lucky "
         "guess on a WRONG-basis reading is not a 'confident' success",
         lambda: _pair(call())[1] < 0.65, _COINFLIPHINT),
        ("BOB-TOUCHED TRAP: bob_qber stays ~0 even at a much smaller shot "
         "count, it is mathematically exact zero, not merely small",
         lambda: _pair(call_small())[0] < 0.01, _BOBTOUCHHINT),
        ("both returned numbers are valid fractions in [0, 1]",
         lambda: all(0.0 <= v <= 1.0 for v in _pair(call())), _SHAPEHINT),
    ]
    _run(tests, "Exercise 26.1")


# ----------------------------------------------------------------------
def check26_2(pns_multiphoton):
    """Exercise 26.2 - the multi-photon PNS attack (section 26.1): Eve
    steals TWO extra photons and covers both bases; Bob's third photon is
    still a separate, untouched qubit. Returns (bob_qber, eve_success_rate)."""
    _SHAPEHINT = ("return a 2-tuple (bob_qber, eve_success_rate), both "
                  "floats, from a loop of `shots` independent BB84 rounds")
    _BOB3HINT = ("Bob's third copy in this exercise is a SEPARATE, "
                 "never-touched qubit, exactly like Exercise 26.1: PNS "
                 "never disturbs Bob's channel no matter how many extra "
                 "photons Eve steals")
    _SAMEBASISHINT = ("two copies in the same basis waste the second "
                       "photon, Eve must measure ONE stolen photon in "
                       "basis 0 and the OTHER in basis 1 (fixed, covering "
                       "both on purpose), then look up whichever used "
                       "true_basis. Measuring both in the same basis "
                       "collapses her success rate back to a coin flip")

    call = _memo_call(pns_multiphoton, 20000)
    call_small = _memo_call(pns_multiphoton, 200)

    tests = [
        ("returns two numbers: (bob_qber, eve_success_rate)",
         lambda: len(_pair(call())) == 2, _SHAPEHINT),
        ("bob_qber is ~0, Bob's THIRD photon is still a separate, "
         "never-touched qubit",
         lambda: _pair(call())[0] < 0.01, _BOB3HINT),
        ("eve_success_rate is > 0.995, covering BOTH bases with two "
         "stolen photons makes the correct-basis reading a certainty, not "
         "just a probability",
         lambda: _pair(call())[1] > 0.995, _SAMEBASISHINT),
        ("SAME-BASIS TRAP: eve_success_rate is nowhere near a 0.5 coin "
         "flip",
         lambda: _pair(call())[1] > 0.9, _SAMEBASISHINT),
        ("eve_success_rate is (near) exactly 1.0 even at a much smaller "
         "shot count, this is a deterministic correct-basis measurement, "
         "not a statistical trend that needs many shots to appear",
         lambda: _pair(call_small())[1] > 0.99, _SAMEBASISHINT),
        ("both returned numbers are valid fractions in [0, 1]",
         lambda: all(0.0 <= v <= 1.0 for v in _pair(call())), _SHAPEHINT),
    ]
    _run(tests, "Exercise 26.2")


# ----------------------------------------------------------------------
def check26_3(partial_intercept_qber):
    """Exercise 26.3 - partial intercept-resend (section 26.1): attacking a
    fraction f of qubits scales the population QBER linearly, QBER(f) =
    0.25 f. Returns qber (float)."""
    _RECIPEHINT = ("one continuous circuit per round: prep (true_bit, "
                   "true_basis); with probability f, do the h-sandwich "
                   "intercept-resend in a fresh eve_basis on the SAME "
                   "qubit; then measure that SAME qubit in true_basis "
                   "(Bob's sifted case). qber = fraction of rounds where "
                   "Bob's bit != true_bit")
    _HALFHINT = ("using 0.5*f instead of 0.25*f? Each attacked qubit still "
                 "carries the familiar 25% conditional error rate (a "
                 "wrong-basis guess AND a wrong outcome on remeasurement, "
                 "each independently 50%), diluted by the (1-f) fraction "
                 "that goes untouched, QBER(f) = 0.25*f, not 0.5*f")
    _INVERTHINT = ("inverting f (attacking a 1-f fraction instead of f)? "
                   "Double-check which fraction of rounds gets the "
                   "intercept-resend treatment: it is exactly f, not 1-f")
    _BOTHHINT = _HALFHINT + ". Also check you didn't invert f: " + _INVERTHINT

    c0 = _memo_call(partial_intercept_qber, 0.0, 20000)
    c25 = _memo_call(partial_intercept_qber, 0.25, 20000)
    c32 = _memo_call(partial_intercept_qber, 0.32, 20000)
    c100 = _memo_call(partial_intercept_qber, 1.0, 20000)
    c25_small = _memo_call(partial_intercept_qber, 0.25, 3000)

    tests = [
        ("f=0.0: no attack at all means QBER ~0 (tight tolerance)",
         lambda: _scalar(c0()) < 0.01, _RECIPEHINT),
        ("f=0.25: QBER ~0.0625 = 0.25 * 0.25",
         lambda: abs(_scalar(c25()) - 0.0625) < 0.03, _BOTHHINT),
        ("f=0.32: QBER ~0.08, the exact 'stay just under the 8% abort "
         "threshold' fraction from the lesson",
         lambda: abs(_scalar(c32()) - 0.08) < 0.03, _RECIPEHINT),
        ("f=1.0: full intercept-resend reproduces the familiar 25% number "
         "(module 20's very first attack)",
         lambda: abs(_scalar(c100()) - 0.25) < 0.03, _HALFHINT),
        ("QBER(f) grows with f: attacking everything (f=1.0) causes "
         "noticeably more error than attacking a quarter (f=0.25), not "
         "flat, not inverted",
         lambda: _scalar(c100()) > _scalar(c25()), _INVERTHINT),
        ("a smaller shot count still lands in the right ballpark, "
         "`shots` is honoured, not ignored or hard-coded",
         lambda: abs(_scalar(c25_small()) - 0.0625) < 0.05, _RECIPEHINT),
    ]
    _run(tests, "Exercise 26.3")


# ----------------------------------------------------------------------
def check26_4(detection_probability):
    """Exercise 26.4 - detection probability over m sifted comparison bits
    (section 26.1): 1 - (1 - 0.25 f) ** m. Returns a probability (float)."""
    _RECIPEHINT = ("run `trials` independent experiments, each comparing m "
                   "sifted bits produced by partial_intercept_qber-style "
                   "rounds at attack fraction f, and return the fraction "
                   "of experiments where at least one of the m bits "
                   "disagreed with Alice's, the formula is "
                   "1 - (1 - 0.25*f) ** m")
    _TRAP1HINT = ("using f directly as the per-bit error rate "
                  "(1 - (1-f)**m), forgetting the 0.25 factor? Only a "
                  "QUARTER of an attacked, sifted qubit's outcomes are "
                  "actually wrong, the per-bit error rate is 0.25*f, so "
                  "detection probability is 1 - (1 - 0.25*f) ** m")
    _TRAP2HINT = ("returning the MISS probability instead of the "
                  "detection probability (inverted: (1-0.25f)**m instead "
                  "of 1-(1-0.25f)**m)? That is the chance Eve stays "
                  "hidden, not the chance she is caught, the two should "
                  "sum to 1")

    T = 1500
    c_a = _memo_call(detection_probability, 1.0, 17, T)    # ~0.992
    c_b = _memo_call(detection_probability, 0.32, 17, T)   # ~0.758 (trap1)
    c_c = _memo_call(detection_probability, 1.0, 25, T)    # ~0.999 (trap2)
    c_d = _memo_call(detection_probability, 0.32, 50, T)   # ~0.985

    tests = [
        ("returns a single probability in [0, 1]",
         lambda: 0.0 <= _scalar(c_a()) <= 1.0, _RECIPEHINT),
        ("f=1.0, m=17: detection probability ~0.992, a loud, full "
         "intercept-resend attacker is caught almost immediately",
         lambda: abs(_scalar(c_a()) - 0.992) < 0.05, _RECIPEHINT),
        ("TRAP 1 TARGET: f=0.32, m=17: detection probability ~0.758, "
         "nowhere near the ~0.9985 a missing-0.25-factor bug would give",
         lambda: abs(_scalar(c_b()) - 0.758) < 0.05, _TRAP1HINT),
        ("TRAP 2 TARGET: f=1.0, m=25: detection probability ~0.999, "
         "nowhere near the ~0.00075 an inverted miss-probability bug "
         "would give",
         lambda: abs(_scalar(c_c()) - 0.999) < 0.05, _TRAP2HINT),
        ("f=0.32, m=50: detection probability ~0.985, more sifted bits "
         "compared means Eve is caught with higher confidence even at the "
         "stealthy f=0.32",
         lambda: abs(_scalar(c_d()) - 0.985) < 0.06, _RECIPEHINT),
        ("detection probability climbs with m: comparing more bits (m=50) "
         "catches Eve more often than comparing fewer (m=17) at the same "
         "f",
         lambda: _scalar(c_d()) > _scalar(c_b()), _RECIPEHINT),
    ]
    _run(tests, "Exercise 26.4")


# ----------------------------------------------------------------------
def check26_5(faked_state_attack):
    """Exercise 26.5 - the faked-state/detector-blinding attack (section
    26.1): click iff bob_basis == eve_basis; on the sifted subset, both
    Bob's and Eve's bits equal Alice's EXACTLY. Returns (click_rate,
    sifted_rate, bob_qber_final, eve_key_accuracy)."""
    _SHAPEHINT = ("return a 4-tuple (click_rate, sifted_rate, "
                  "bob_qber_final, eve_key_accuracy), all floats")
    _CLICKHINT = ("the click condition is bob_basis == eve_basis (the "
                  "blinding mechanic), NOT bob_basis == true_basis, and "
                  "not always True. If click_rate came out ~1.0, the click "
                  "condition is missing or inverted")
    _BLINDHINT = ("a detector-blinding attack is only scary because it "
                  "does NOT show up as QBER, if your simulation shows "
                  "nonzero error here, you've modeled ordinary sifting, "
                  "not blinding. Sifting here must be click AND "
                  "(true_basis == bob_basis), not just true_basis == "
                  "bob_basis alone; on every round that survives both "
                  "conditions, true_basis == eve_basis == bob_basis, so "
                  "bob's bit, Eve's kept bit and Alice's bit all coincide "
                  "exactly")

    call = _memo_call(faked_state_attack, 20000)

    tests = [
        ("returns four numbers: (click_rate, sifted_rate, bob_qber_final, "
         "eve_key_accuracy)",
         lambda: len(_quad(call())) == 4, _SHAPEHINT),
        ("click_rate is ~0.5, Bob's blinded detector only fires when HIS "
         "basis matches EVE's resend basis, a 50/50 coincidence",
         lambda: abs(_quad(call())[0] - 0.5) < 0.03, _CLICKHINT),
        ("CLICK TRAP: click_rate is nowhere near 1.0, a click is not "
         "guaranteed every round",
         lambda: _quad(call())[0] < 0.9, _CLICKHINT),
        ("sifted_rate is ~0.25, click AND (true_basis == bob_basis) is "
         "two independent 50% coincidences stacked",
         lambda: abs(_quad(call())[1] - 0.25) < 0.03, _BLINDHINT),
        ("BLINDING TRAP: bob_qber_final is (near) EXACTLY zero on the "
         "sifted subset, the whole point of the attack is that it is "
         "invisible to QBER monitoring",
         lambda: _quad(call())[2] < 0.02, _BLINDHINT),
        ("eve_key_accuracy is (near) EXACTLY 1.0, Eve reads every "
         "retained bit correctly, right along with Bob",
         lambda: _quad(call())[3] > 0.98, _BLINDHINT),
        ("all four returned numbers are valid fractions in [0, 1]",
         lambda: all(0.0 <= v <= 1.0 for v in _quad(call())), _SHAPEHINT),
    ]
    _run(tests, "Exercise 26.5")


# ----------------------------------------------------------------------
_SCORE_RANGES = {
    "pns_two_photon":        ((0.0, 0.03), (0.35, 0.65)),
    "pns_multiphoton":       ((0.0, 0.03), (0.9, 1.0)),
    "intercept_resend_full": ((0.15, 0.35), (0.9, 1.0)),
    "intercept_resend_f032": ((0.02, 0.16), (0.55, 0.95)),
    "faked_state_blinding":  ((0.0, 0.04), (0.93, 1.0)),
}


def check26_6(attack_scoreboard):
    """Exercise 26.6 (finale) - the scoreboard: no new physics, tabulate
    the five attack functions this module built, side by side. Returns a
    dict with 5 named keys, each a 2-tuple of floats (see SPEC26.md's exact
    dict contract)."""
    _DICTHINT = ("return a dict with keys 'pns_two_photon', "
                 "'pns_multiphoton', 'intercept_resend_full', "
                 "'intercept_resend_f032' and 'faked_state_blinding', each "
                 "mapping to a 2-tuple of floats, by calling this module's "
                 "other five functions at the parameters the mission text "
                 "spells out (shots for the direct calls, "
                 "detection_probability(f, 17, trials=2000) for the two "
                 "detect-prob entries)")

    call = _memo_call(attack_scoreboard, 20000)

    def entry(key):
        d = call()
        if not isinstance(d, dict):
            raise TypeError("attack_scoreboard did not return a dict "
                             f"(got {type(d).__name__})")
        if key not in d:
            raise KeyError(f"missing key {key!r}")
        return _pair(d[key])

    tests = [
        ("attack_scoreboard(shots) returns a dict",
         lambda: isinstance(call(), dict), _DICTHINT),
        ("the dict has all five named keys, each a 2-tuple of numbers",
         lambda: all(len(entry(k)) == 2 for k in _SCORE_RANGES), _DICTHINT),
    ]
    for key, ((lo1, hi1), (lo2, hi2)) in _SCORE_RANGES.items():
        def make_test(key=key, lo1=lo1, hi1=hi1, lo2=lo2, hi2=hi2):
            def t():
                a, b = entry(key)
                return lo1 <= a <= hi1 and lo2 <= b <= hi2
            return t
        tests.append((
            f"'{key}': both numbers fall in the expected ballpark "
            f"(~[{lo1}, {hi1}] and ~[{lo2}, {hi2}])",
            make_test(),
            f"re-check the {key} entry against its own exercise's "
            f"expected values. {_DICTHINT}"
        ))
    _run(tests, "Exercise 26.6")
