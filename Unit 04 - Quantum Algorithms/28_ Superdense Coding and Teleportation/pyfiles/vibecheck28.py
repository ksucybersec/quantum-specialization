"""
Auto-checkers ("the referee") for Vibe Coding 28 - Superdense Coding and
Quantum Teleportation. Students run these to verify their AI-generated
code. Each checker prints pass/fail per test with hints, never raises on
student mistakes.

The checkers are implementation-agnostic: they test only inputs and
outputs, so they run on pure NumPy internally and never need qiskit or Aer
themselves - even though the student code they grade builds two- and
three-qubit circuits (Bell-pair prep, Alice's conditional Z/X encoding,
Bob's CNOT-then-H decoding, Alice's mid-circuit measurement and Bob's
classically controlled corrections) and runs them, shot by shot, on a
local AerSimulator.

Graded functions return either a counts dict (string keys such as '01',
integer values, zero-count outcomes ABSENT because that is what
get_counts() does), a plain float fraction, or - in the finale - a dict of
those. Normalization below copes with all of that plus None, wrong-shaped
returns, numeric strings, numpy scalars and student functions that raise
outright. None of it can crash a checker: every test runs inside `_run`'s
try/except, and `_memo_call` calls each (expensive, shot-based) student
function exactly ONCE per argument set, caching the result or the
exception.

Shared circuit conventions this module's exercises all follow:
  * The shared e-bit is prepared with h(0) then cx(0, 1), giving
    (|00> + |11>)/sqrt(2) - qubit 0 is Alice's, qubit 1 is Bob's.
  * Alice encodes (a, b) on HER qubit as Z first (if a==1) then X (if
    b==1). ZX and XZ differ only by a global phase, so either order
    measures identically - the referee does not police the order.
  * Bob decodes with cx(alice_qubit, bob_qubit) then h(alice_qubit), then
    measures both.
  * qiskit's get_counts() key prints the HIGHEST-numbered clbit FIRST, so
    a two-clbit key reads 'c1c0'. Exercises that report a bit PAIR must
    reverse the key (key[::-1]) so it reads 'ab'. Several traps below fire
    precisely on a forgotten reversal.
  * Teleportation uses qubit 0 = Alice's data qubit, 1 = Alice's Bell
    half, 2 = Bob's Bell half; Alice applies cx(0,1) then h(0) and
    measures qubits 0 and 1.

Statistical tolerances: exact-by-construction quantities (a round trip
that lands on one outcome with probability 1; the verification
measurement in 28.5; the maximally-mixed 0.5 in the finale) are checked
tightly; genuinely stochastic fractions get +-0.03 at 20,000 shots.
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


def _counts(x):
    """Normalize a counts-dict return: string keys, integer values.
    Tolerates int keys, numpy integer values, and (correctly) assumes
    zero-count outcomes are simply absent, as get_counts() leaves them."""
    if not isinstance(x, dict):
        raise ValueError(f"expected a counts dict, got {type(x).__name__}")
    out = {}
    for k, v in x.items():
        key = k if isinstance(k, str) else format(int(k), "b")
        out[str(key).replace(" ", "")] = int(v)
    return out


def _frac(counts, key):
    """Fraction of shots landing on `key`, tolerating its total absence."""
    total = sum(counts.values())
    if total == 0:
        raise ValueError("counts dict is empty - did you return the counts?")
    return counts.get(key, 0) / total


# ----------------------------------------------------------------------
def check28_1(bell_pair_counts):
    """Exercise 28.1 - build the shared e-bit (section 28.1) and measure
    both halves. Returns a counts dict."""
    _SHAPEHINT = ("return the counts dict straight from "
                  "get_counts() - string keys like '00', integer values")
    _NOCXHINT = ("outcomes '01' and '10' should NEVER appear. If they do, "
                 "the two qubits are not entangled: you probably applied H "
                 "to both qubits, or left out the cx(0, 1) that turns "
                 "|+>|0> into (|00> + |11>)/sqrt(2)")
    _NOHHINT = ("if only ONE outcome appears you are measuring a plain "
                "basis state, not a superposition - the h(0) before the "
                "cx is what makes both '00' and '11' equally likely")

    call = _memo_call(bell_pair_counts, 20000)

    tests = [
        ("returns a counts dict with string keys and integer values",
         lambda: len(_counts(call())) > 0, _SHAPEHINT),
        ("the shots all add up - total counts == 20000",
         lambda: sum(_counts(call()).values()) == 20000, _SHAPEHINT),
        ("both '00' and '11' appear - the pair is in a superposition, not "
         "a single basis state",
         lambda: all(k in _counts(call()) for k in ("00", "11")), _NOHHINT),
        ("ANTI-CORRELATION TRAP: '01' and '10' never appear at all - the "
         "two halves of an e-bit always agree",
         lambda: not any(k in _counts(call()) for k in ("01", "10")), _NOCXHINT),
        ("'00' lands close to half the shots",
         lambda: abs(_frac(_counts(call()), "00") - 0.5) < 0.03, _NOHHINT),
        ("'11' lands close to half the shots",
         lambda: abs(_frac(_counts(call()), "11") - 0.5) < 0.03, _NOHHINT),
    ]
    _run(tests, "Exercise 28.1")


# ----------------------------------------------------------------------
def check28_2(superdense_roundtrip):
    """Exercise 28.2 - the full superdense coding round trip (section
    28.2): Bob reads Alice's two bits with certainty. Returns a counts
    dict that should sit entirely on the string 'ab'."""
    _SHAPEHINT = ("return the counts dict from get_counts() for one "
                  "(a, b) - string keys, integer values")
    _REVERSEHINT = ("qiskit's counts key prints the HIGHEST-numbered clbit "
                    "FIRST, so a two-clbit key reads 'c1c0'. If (a, b) = "
                    "(1, 0) is landing on '01' instead of '10', reverse "
                    "the key with key[::-1] before reporting it")
    _DECODEHINT = ("Bob's decoding is cx(alice_qubit, bob_qubit) FIRST, "
                   "then h(alice_qubit) - doing them in the other order, "
                   "or dropping one, smears the result across several "
                   "outcomes instead of landing on exactly one")

    calls = {(a, b): _memo_call(superdense_roundtrip, a, b, 20000)
             for a in (0, 1) for b in (0, 1)}

    def lands_on(a, b):
        return _frac(_counts(calls[(a, b)]()), f"{a}{b}") > 0.99

    def only_one_outcome(a, b):
        return len(_counts(calls[(a, b)]())) == 1

    tests = [
        ("returns a counts dict",
         lambda: len(_counts(calls[(0, 0)]())) > 0, _SHAPEHINT),
        ("(a, b) = (0, 0) is read as '00' essentially every shot",
         lambda: lands_on(0, 0), _DECODEHINT),
        ("(a, b) = (0, 1) is read as '01' essentially every shot",
         lambda: lands_on(0, 1), _REVERSEHINT),
        ("BIT-ORDER TRAP: (a, b) = (1, 0) is read as '10', NOT '01' - "
         "Alice's bit a comes first",
         lambda: lands_on(1, 0), _REVERSEHINT),
        ("(a, b) = (1, 1) is read as '11' essentially every shot",
         lambda: lands_on(1, 1), _DECODEHINT),
        ("the protocol is EXACT, not merely likely - each round trip "
         "produces exactly one outcome, with no spread at all",
         lambda: all(only_one_outcome(a, b)
                     for a in (0, 1) for b in (0, 1)), _DECODEHINT),
    ]
    _run(tests, "Exercise 28.2")


# ----------------------------------------------------------------------
def check28_3(superdense_without_ebit):
    """Exercise 28.3 - delete the shared e-bit and watch superdense coding
    collapse (section 28.1). Returns the fraction of shots on which Bob
    reads back exactly 'ab'."""
    _SHAPEHINT = ("return a single float: the fraction of shots on which "
                  "Bob's two bits equal 'ab'")
    _STILLENTANGLEDHINT = ("a success rate near 1.0 means the e-bit is "
                           "still there - this exercise REPLACES the Bell "
                           "pair with the plain product state |00>, so "
                           "delete the h(0) and cx(0, 1) preparation "
                           "entirely, keeping Alice's encoding and Bob's "
                           "decoding exactly as they were")
    _HALFHINT = ("without entanglement Bob still reads b perfectly but "
                 "learns NOTHING about a, so his two-bit answer is right "
                 "about half the time - one of the two bits is a coin "
                 "flip, not both")

    calls = {(a, b): _memo_call(superdense_without_ebit, a, b, 20000)
             for a in (0, 1) for b in (0, 1)}

    tests = [
        ("returns a single number",
         lambda: isinstance(_scalar(calls[(0, 0)]()), float), _SHAPEHINT),
        ("the success rate is a valid fraction in [0, 1]",
         lambda: all(0.0 <= _scalar(calls[k]()) <= 1.0 for k in calls), _SHAPEHINT),
        ("ENTANGLEMENT-STILL-THERE TRAP: the success rate is nowhere near "
         "1.0 - without the shared e-bit the protocol must NOT still work",
         lambda: all(_scalar(calls[k]()) < 0.75 for k in calls),
         _STILLENTANGLEDHINT),
        ("success sits near 0.5 for (a, b) = (0, 0)",
         lambda: abs(_scalar(calls[(0, 0)]()) - 0.5) < 0.03, _HALFHINT),
        ("success sits near 0.5 for (a, b) = (1, 0) - Alice's bit a is "
         "exactly the one that is lost",
         lambda: abs(_scalar(calls[(1, 0)]()) - 0.5) < 0.03, _HALFHINT),
        ("success sits near 0.5 for ALL FOUR messages - the loss does not "
         "depend on which pair Alice tried to send",
         lambda: all(abs(_scalar(calls[k]()) - 0.5) < 0.03 for k in calls),
         _HALFHINT),
    ]
    _run(tests, "Exercise 28.3")


# ----------------------------------------------------------------------
def check28_4(teleport_alice_outcomes):
    """Exercise 28.4 - Alice's two-bit measurement in teleportation
    (section 28.4.2) is uniform over the four outcomes no matter what
    state she is teleporting. Returns a counts dict."""
    _SHAPEHINT = ("return the counts dict over Alice's TWO measured "
                  "clbits - four possible keys, '00' '01' '10' '11'")
    _UNIFORMHINT = ("every one of Alice's four outcomes carries the same "
                    "factor 1/2 in the expansion, so each occurs with "
                    "probability exactly 1/4 - if your distribution is "
                    "lopsided you are probably measuring Bob's qubit too, "
                    "or measuring before the cx(0, 1) and h(0)")
    _LEAKHINT = ("this is the whole no-signalling argument: Alice's "
                 "outcome distribution must be IDENTICAL for two very "
                 "different input states. If it shifts when alpha and "
                 "beta change, the amplitudes are leaking into her "
                 "readout and something is wired wrong")

    call_mixed = _memo_call(teleport_alice_outcomes, 0.6, 0.8, 20000)
    call_basis = _memo_call(teleport_alice_outcomes, 1.0, 0.0, 20000)

    keys = ("00", "01", "10", "11")

    tests = [
        ("returns a counts dict",
         lambda: len(_counts(call_mixed())) > 0, _SHAPEHINT),
        ("all four of Alice's outcomes actually occur",
         lambda: all(k in _counts(call_mixed()) for k in keys), _UNIFORMHINT),
        ("each outcome lands near 1/4 for the state (0.6, 0.8)",
         lambda: all(abs(_frac(_counts(call_mixed()), k) - 0.25) < 0.03
                     for k in keys), _UNIFORMHINT),
        ("each outcome STILL lands near 1/4 for the basis state (1, 0)",
         lambda: all(abs(_frac(_counts(call_basis()), k) - 0.25) < 0.03
                     for k in keys), _UNIFORMHINT),
        ("NO-SIGNALLING TRAP: the two distributions agree with each other "
         "- Alice's readout leaks nothing about the amplitudes",
         lambda: all(abs(_frac(_counts(call_mixed()), k)
                         - _frac(_counts(call_basis()), k)) < 0.04
                     for k in keys), _LEAKHINT),
        ("the shots all add up - total counts == 20000",
         lambda: sum(_counts(call_mixed()).values()) == 20000, _SHAPEHINT),
    ]
    _run(tests, "Exercise 28.4")


# ----------------------------------------------------------------------
def check28_5(teleport_and_verify):
    """Exercise 28.5 - apply Bob's correction and prove the teleported
    qubit really is Alice's (section 28.4.3), by un-preparing it and
    checking Bob always reads 0. Returns that fraction."""
    _SHAPEHINT = ("return a single float: the fraction of shots on which "
                  "Bob's verification measurement reads 0")
    _NOCORRHINT = ("a fraction well below 1 means the correction is "
                   "missing or mis-wired. Bob applies X when Alice's "
                   "SECOND bit is 1 and Z when her FIRST bit is 1 - "
                   "swapping which bit drives which gate fails on exactly "
                   "the branches where the two bits differ")
    _EXACTHINT = ("teleportation succeeds with probability 1, not on "
                  "average - if you are seeing 0.9-something, one of the "
                  "four branches is being corrected wrongly rather than "
                  "all four being slightly noisy")

    call_a = _memo_call(teleport_and_verify, 0.7, 20000)
    call_b = _memo_call(teleport_and_verify, 0.3, 20000)
    call_c = _memo_call(teleport_and_verify, 1.2, 5000)

    tests = [
        ("returns a single number",
         lambda: isinstance(_scalar(call_a()), float), _SHAPEHINT),
        ("the fraction is a valid probability in [0, 1]",
         lambda: 0.0 <= _scalar(call_a()) <= 1.0, _SHAPEHINT),
        ("theta = 0.7: Bob's verification reads 0 on essentially every "
         "shot - the teleported qubit IS Alice's original",
         lambda: _scalar(call_a()) > 0.995, _NOCORRHINT),
        ("MISSING-CORRECTION TRAP: the fraction is not stuck around 0.5 "
         "or 0.75 - all four branches must be repaired, not just the "
         "'00' one that needs no gate at all",
         lambda: _scalar(call_a()) > 0.9, _NOCORRHINT),
        ("theta = 0.3 works too - success does not depend on which state "
         "Alice teleports",
         lambda: _scalar(call_b()) > 0.995, _EXACTHINT),
        ("theta = 1.2 works even at a much smaller shot count - this is "
         "exact, not a statistical trend that needs many shots",
         lambda: _scalar(call_c()) > 0.99, _EXACTHINT),
    ]
    _run(tests, "Exercise 28.5")


# ----------------------------------------------------------------------
def check28_6(teleport_scoreboard):
    """Exercise 28.6 (finale) - the three numbers that together say what
    teleportation does and does not do (sections 28.4.2, 28.4.3, 28.5).
    Returns a dict."""
    _KEYHINT = ("return a dict with exactly these three keys: "
                "'alice_outcomes' (a counts dict over Alice's four "
                "two-bit outcomes), 'bob_uncorrected_p0' (a float), and "
                "'bob_corrected_verify' (a float)")
    _MIXEDHINT = ("with Alice's outcome IGNORED rather than used, Bob's "
                  "qubit is maximally mixed: P(0) = 1/2 exactly, for "
                  "EVERY input state. That is the no-faster-than-light "
                  "result. If you are getting cos^2(theta) instead, you "
                  "are conditioning on Alice's outcome somewhere, or "
                  "applying the correction after all")
    _VERIFYHINT = ("'bob_corrected_verify' should reproduce Exercise "
                   "28.5's number - essentially 1.0")

    call = _memo_call(teleport_scoreboard, 0.7, 20000)
    call_other = _memo_call(teleport_scoreboard, 1.1, 20000)

    def d():
        r = call()
        if not isinstance(r, dict):
            raise ValueError(f"expected a dict, got {type(r).__name__}")
        return r

    tests = [
        ("returns a dict with the three required keys",
         lambda: all(k in d() for k in ("alice_outcomes",
                                        "bob_uncorrected_p0",
                                        "bob_corrected_verify")), _KEYHINT),
        ("'alice_outcomes' is a counts dict covering all four outcomes",
         lambda: all(k in _counts(d()["alice_outcomes"])
                     for k in ("00", "01", "10", "11")), _KEYHINT),
        ("'alice_outcomes' is still uniform - each outcome near 1/4",
         lambda: all(abs(_frac(_counts(d()["alice_outcomes"]), k) - 0.25) < 0.03
                     for k in ("00", "01", "10", "11")), _KEYHINT),
        ("NO-SIGNALLING TRAP: 'bob_uncorrected_p0' is 1/2 - with Alice's "
         "bits ignored, Bob's qubit carries no information at all",
         lambda: abs(_scalar(d()["bob_uncorrected_p0"]) - 0.5) < 0.03,
         _MIXEDHINT),
        ("'bob_uncorrected_p0' is STILL 1/2 at a different theta - it "
         "does not depend on the state Alice teleported, which is exactly "
         "why no signal gets through",
         lambda: abs(_scalar(call_other()["bob_uncorrected_p0"]) - 0.5) < 0.03,
         _MIXEDHINT),
        ("'bob_corrected_verify' is essentially 1.0 - once the two "
         "classical bits arrive, the same qubit becomes perfectly useful",
         lambda: _scalar(d()["bob_corrected_verify"]) > 0.995, _VERIFYHINT),
    ]
    _run(tests, "Exercise 28.6")
