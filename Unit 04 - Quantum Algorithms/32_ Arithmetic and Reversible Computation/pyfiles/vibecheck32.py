"""
Auto-checkers ("the referee") for Vibe Coding 32 - Arithmetic and
Reversible Computation. Students run these to verify their AI-generated
code. Each checker prints pass/fail per test with hints, and never raises
on student mistakes.

This module has two halves and the exercises follow suit. Exercises 32.1,
32.2 and 32.6 are CLASSICAL number theory and need no circuit at all -
that is the course policy working as intended (guide section 4: NumPy and
plain Python are correct for genuinely classical math). Exercises 32.3,
32.4 and 32.5 build reversible circuits and run them on a local
AerSimulator.

Shared conventions:
  * Reversible gadgets keep their inputs and write the answer into an
    ancilla wire prepared in |0>. AND is a Toffoli; fan-out is a CNOT;
    OR follows from De Morgan.
  * Truth tables are returned as dicts keyed by the input bits as a
    string, e.g. '01', with integer or string values as each exercise
    specifies.
  * qiskit's get_counts() prints the HIGHEST-numbered clbit FIRST, so a
    multi-clbit key must be reversed (key[::-1]).
  * Modular inverses exist exactly when gcd(x, N) = 1; the correct return
    for a non-invertible input is None, never a wrong number.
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

def _dictify(x, name="a dict"):
    if not isinstance(x, dict):
        raise ValueError("expected %s, got %s" % (name, type(x).__name__))
    return x


# ----------------------------------------------------------------------
def check32_1(gcd_trace):
    """Exercise 32.1 - Euclid's algorithm (section 32.2). Returns
    (gcd, steps) where steps lists the (a, b, q, r) quadruples."""
    _SHAPE = ("return a 2-tuple (gcd, steps); steps is a list of "
              "(a, b, q, r) quadruples, one per division performed")
    _ZERO = ("gcd(a, 0) is a, and the algorithm must stop there rather "
             "than dividing by zero")
    _TERM = ("the loop replaces (a, b) with (b, a mod b) and stops when b "
             "hits 0. If it never stops, the update is the wrong way round")
    _STEPS = ("the number of steps is the number of DIVISIONS performed, "
              "so gcd(48, 18) takes two: 48 = 2*18 + 12, then 18 = 1*12 + 6, "
              "then 12 = 2*6 + 0 -- three divisions in total")

    CASES = {(48, 18): 6, (1071, 462): 21, (17, 5): 1, (13, 13): 13,
             (100, 0): 100, (270, 192): 6}
    calls = {k: _memo_call(gcd_trace, *k) for k in CASES}

    def g(k):
        r = calls[k]()
        if not isinstance(r, (tuple, list)) or len(r) != 2:
            raise ValueError("expected a 2-tuple, got %r" % (r,))
        return int(_scalar(r[0])), list(r[1])

    tests = [
        ("returns a 2-tuple (gcd, steps)",
         lambda: len(g((48, 18))) == 2, _SHAPE),
        ("gcd(48, 18) = 6",
         lambda: g((48, 18))[0] == 6, _TERM),
        ("gcd(1071, 462) = 21 and gcd(270, 192) = 6",
         lambda: g((1071, 462))[0] == 21 and g((270, 192))[0] == 6, _TERM),
        ("COPRIME CASE: gcd(17, 5) = 1",
         lambda: g((17, 5))[0] == 1, _TERM),
        ("ZERO TRAP: gcd(100, 0) = 100, with no division attempted",
         lambda: g((100, 0))[0] == 100, _ZERO),
        ("the step list is non-empty for 48 and 18, and every quadruple "
         "has four entries",
         lambda: len(g((48, 18))[1]) >= 2
                 and all(len(s) == 4 for s in g((48, 18))[1]), _STEPS),
    ]
    _run(tests, "Exercise 32.1")


# ----------------------------------------------------------------------
def check32_2(modinv_or_none):
    """Exercise 32.2 - modular inverse via extended Euclid (section 32.2).
    Returns the inverse, or None when it does not exist."""
    _SHAPE = "return an int in range(N), or None when no inverse exists"
    _NONE = ("an inverse exists EXACTLY when gcd(x, N) = 1. When it does "
             "not, return None - never a wrong number, and never raise. "
             "This is the case module 34 turns into a factoring strategy")
    _RANGE = ("reduce the Bezout coefficient modulo N so the answer lands "
              "in range(N); a negative inverse is right modulo N but will "
              "not compare equal")
    _CHECK = ("the defining property is (x * inv) % N == 1 -- test that "
              "rather than trusting the algorithm")

    CASES = {(5, 13): 8, (3, 7): 5, (7, 40): 23, (1, 5): 1,
             (6, 9): None, (4, 8): None, (10, 15): None}
    calls = {k: _memo_call(modinv_or_none, *k) for k in CASES}

    def got(k):
        v = calls[k]()
        return None if v is None else int(_scalar(v))

    tests = [
        ("inverse of 5 modulo 13 is 8",
         lambda: got((5, 13)) == 8, _CHECK),
        ("inverse of 3 modulo 7 is 5, and of 7 modulo 40 is 23",
         lambda: got((3, 7)) == 5 and got((7, 40)) == 23, _CHECK),
        ("NO-INVERSE TRAP: gcd(6, 9) = 3, so the answer is None",
         lambda: got((6, 9)) is None, _NONE),
        ("gcd(4, 8) and gcd(10, 15) are both above 1, so both give None",
         lambda: got((4, 8)) is None and got((10, 15)) is None, _NONE),
        ("RANGE TRAP: every returned inverse lies in range(N), not "
         "negative",
         lambda: all(0 <= got(k) < k[1] for k in CASES if CASES[k] is not None),
         _RANGE),
        ("every returned inverse satisfies (x * inv) % N == 1",
         lambda: all((k[0] * got(k)) % k[1] == 1
                     for k in CASES if CASES[k] is not None), _CHECK),
    ]
    _run(tests, "Exercise 32.2")


# ----------------------------------------------------------------------
def check32_3(toffoli_truth_table):
    """Exercise 32.3 - the Toffoli gate as a reversible AND (section
    32.4). Returns {'abc': 'abc_out'} over all eight inputs."""
    _SHAPE = ("return a dict with all eight three-bit input strings as "
              "keys, mapped to the three-bit output string")
    _BOTH = ("the target flips only when BOTH controls are 1. If it flips "
             "when either one is, you have built an OR, not an AND")
    _CTRL = ("the two control wires must come back UNCHANGED - only the "
             "third bit may differ between input and output")
    _PERM = ("a Toffoli is a permutation of the eight basis states: every "
             "output must appear exactly once across the table. If two "
             "inputs share an output, the gate is not reversible")

    call = _memo_call(toffoli_truth_table)

    def t():
        return {str(k): str(v) for k, v in _dictify(call()).items()}

    def expect(k):
        a, b, c = (int(ch) for ch in k)
        return "%d%d%d" % (a, b, c ^ (a & b))

    tests = [
        ("returns a dict covering all eight inputs",
         lambda: len(t()) == 8, _SHAPE),
        ("CONTROLS-PRESERVED TRAP: the first two bits are unchanged on "
         "every row",
         lambda: all(t()[k][:2] == k[:2] for k in t()), _CTRL),
        ("AND-NOT-OR TRAP: '110' -> '111' but '100' and '010' are "
         "unchanged - only both controls together flip the target",
         lambda: t()["110"] == "111" and t()["100"] == "100"
                 and t()["010"] == "010", _BOTH),
        ("'111' -> '110': the flip is an XOR, so it toggles rather than "
         "sets",
         lambda: t()["111"] == "110", _BOTH),
        ("every row matches c XOR (a AND b)",
         lambda: all(t()[k] == expect(k) for k in t()), _BOTH),
        ("PERMUTATION TRAP: all eight outputs are distinct - the gate is "
         "reversible",
         lambda: len(set(t().values())) == 8, _PERM),
    ]
    _run(tests, "Exercise 32.3")


# ----------------------------------------------------------------------
def check32_4(reversible_gate_table):
    """Exercise 32.4 - reversible replacements for the classical gates
    (section 32.4). Returns {'ab': answer_bit} for a named gate."""
    _SHAPE = ("return a dict keyed by the input bits as a string, mapped "
              "to the single answer bit as an int")
    _AND = "AND is a Toffoli with the target prepared in |0>"
    _OR = ("OR follows from De Morgan: invert both inputs, take the "
           "Toffoli, then invert the output. Building it as 'flip the "
           "target twice' gives XOR instead")
    _FAN = ("fan-out is a CNOT onto a fresh |0> wire, so it copies a "
            "BASIS state. That is not cloning: module 28's theorem "
            "forbids copying an unknown superposition, which this circuit "
            "does not attempt")
    _NOT = "NOT is just X, which is already reversible and needs no ancilla"

    calls = {g: _memo_call(reversible_gate_table, g)
             for g in ("and", "or", "not", "fanout")}

    def t(g):
        return {str(k): int(v) for k, v in _dictify(calls[g]()).items()}

    tests = [
        ("returns a dict for each of the four gate names",
         lambda: all(len(t(g)) >= 2 for g in ("and", "or", "not", "fanout")),
         _SHAPE),
        ("AND matches its truth table on all four inputs",
         lambda: t("and") == {"00": 0, "01": 0, "10": 0, "11": 1}, _AND),
        ("DE-MORGAN TRAP: OR is 1 on '01', '10' and '11' - an XOR would "
         "give 0 on '11'",
         lambda: t("or") == {"00": 0, "01": 1, "10": 1, "11": 1}, _OR),
        ("NOT inverts a single bit",
         lambda: t("not") == {"0": 1, "1": 0}, _NOT),
        ("FAN-OUT TRAP: fan-out copies the bit, so '0' gives 0 and '1' "
         "gives 1 - it is a copy, not a negation",
         lambda: t("fanout") == {"0": 0, "1": 1}, _FAN),
        ("all four gadgets agree with their classical counterparts, which "
         "is what 'reversibility costs no computational power' means",
         lambda: t("and")["11"] == 1 and t("or")["00"] == 0
                 and t("not")["1"] == 0 and t("fanout")["1"] == 1, _AND),
    ]
    _run(tests, "Exercise 32.4")


# ----------------------------------------------------------------------
def check32_5(garbage_vs_clean):
    """Exercise 32.5 - compute-copy-uncompute (section 32.5). Returns
    (answer, ancilla_after_compute, ancilla_after_uncompute)."""
    _SHAPE = ("return a 3-tuple (answer_bit, ancilla_after_compute, "
              "ancilla_after_uncompute), all ints")
    _DIRTY = ("after the forward computation the ancilla holds an "
              "intermediate result, so for at least some inputs it is 1 - "
              "if it is always 0 the computation is not happening")
    _CLEAN = ("after running every gate backwards in reverse order the "
              "ancilla must be back to 0 on EVERY input. A nonzero value "
              "means the uncompute step is missing or incomplete, and that "
              "leftover stays entangled with the input and destroys "
              "interference")
    _ANS = ("the copied answer must survive the uncompute - that is the "
            "whole point of copying it onto a clean wire first")

    INPUTS = [(a, b) for a in (0, 1) for b in (0, 1)]
    calls = {ab: _memo_call(garbage_vs_clean, *ab) for ab in INPUTS}

    def trip(ab):
        r = calls[ab]()
        if not isinstance(r, (tuple, list)) or len(r) != 3:
            raise ValueError("expected a 3-tuple, got %r" % (r,))
        return tuple(int(_scalar(v)) for v in r)

    tests = [
        ("returns a 3-tuple of ints",
         lambda: len(trip((1, 1))) == 3, _SHAPE),
        ("the answer is the AND of the two inputs",
         lambda: all(trip(ab)[0] == (ab[0] & ab[1]) for ab in INPUTS), _ANS),
        ("DIRTY-ANCILLA CHECK: after the forward pass the ancilla is 1 "
         "for at least one input - it really is holding a result",
         lambda: any(trip(ab)[1] == 1 for ab in INPUTS), _DIRTY),
        ("UNCOMPUTE TRAP: after the reverse pass the ancilla is 0 on "
         "EVERY input",
         lambda: all(trip(ab)[2] == 0 for ab in INPUTS), _CLEAN),
        ("the answer still survives after uncomputation",
         lambda: trip((1, 1))[0] == 1 and trip((0, 1))[0] == 0, _ANS),
        ("the ancilla is dirty on exactly the inputs where the AND is 1 - "
         "that is what makes it garbage rather than noise",
         lambda: all((trip(ab)[1] == 1) == (ab[0] & ab[1] == 1)
                     for ab in INPUTS), _DIRTY),
    ]
    _run(tests, "Exercise 32.5")


# ----------------------------------------------------------------------
def check32_6(modmul_bijection_check):
    """Exercise 32.6 (finale) - x -> a*x mod N is a bijection exactly when
    gcd(a, N) = 1 (section 32.6). Returns (is_bijection, inverse, ok)."""
    _SHAPE = ("return a 3-tuple (is_bijection, inverse_or_None, "
              "roundtrip_ok)")
    _COPRIME = ("the map is a bijection EXACTLY when gcd(a, N) = 1. When "
                "they share a factor the map collapses several inputs onto "
                "the same output, so it is not invertible and has no "
                "in-place circuit")
    _INV = ("the inverse map is multiplication by a^-1 mod N, which is why "
            "Exercise 32.2's modular inverse was worth building")
    _ROUND = ("the roundtrip check must apply BOTH maps and land back on "
              "every starting value")

    CASES = {(5, 13): True, (2, 13): True, (7, 40): True,
             (6, 9): False, (4, 8): False, (3, 12): False}
    calls = {k: _memo_call(modmul_bijection_check, *k) for k in CASES}

    def trip(k):
        r = calls[k]()
        if not isinstance(r, (tuple, list)) or len(r) != 3:
            raise ValueError("expected a 3-tuple, got %r" % (r,))
        return bool(r[0]), (None if r[1] is None else int(_scalar(r[1]))), bool(r[2])

    tests = [
        ("returns a 3-tuple",
         lambda: len(trip((5, 13))) == 3, _SHAPE),
        ("x -> 5x mod 13 is a bijection, with inverse 8",
         lambda: trip((5, 13))[0] and trip((5, 13))[1] == 8, _INV),
        ("x -> 7x mod 40 is a bijection, with inverse 23",
         lambda: trip((7, 40))[0] and trip((7, 40))[1] == 23, _INV),
        ("COPRIME TRAP: x -> 6x mod 9 is NOT a bijection, and the inverse "
         "is None",
         lambda: (not trip((6, 9))[0]) and trip((6, 9))[1] is None, _COPRIME),
        ("the same holds for (4, 8) and (3, 12) - sharing any factor is "
         "enough to break it",
         lambda: all((not trip(k)[0]) and trip(k)[1] is None
                     for k in ((4, 8), (3, 12))), _COPRIME),
        ("the roundtrip flag is True for every coprime case and False "
         "otherwise",
         lambda: all(trip(k)[2] == CASES[k] for k in CASES), _ROUND),
    ]
    _run(tests, "Exercise 32.6")
