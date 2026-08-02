"""
Auto-checkers ("the referee") for Vibe Coding 31 - Simon's Algorithm.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, and never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and
outputs, so they run on pure NumPy internally and never need qiskit or Aer
themselves - even though the student code they grade builds 2n-qubit
circuits with an n-qubit output register and runs them on a local
AerSimulator.

Shared conventions every exercise here follows:
  * The input register is qubits 0..n-1 and the output register is
    qubits n..2n-1. Only the input register is measured.
  * The hidden string s is given as an n-character string of '0' and '1',
    with position 0 the LEFTMOST character and also qubit 0.
  * The promise: f(x) = f(z) exactly when z == x or z == x XOR s.
  * Simon's circuit: Hadamard the n input wires, ONE oracle call,
    Hadamard the n input wires again, measure the input register.
  * The measured y is uniform over {y : y.s = 0}; strings with y.s = 1
    have amplitude exactly zero and NEVER appear.
  * qiskit's get_counts() prints the HIGHEST-numbered clbit FIRST, so an
    n-clbit key must be reversed (key[::-1]) to read x0 x1 ... x(n-1).
  * get_counts() omits zero-count outcomes entirely - a missing key means
    zero, not an error.

Tolerances: the orthogonality of every observed outcome is exact by
construction and graded tightly. Only the finale is genuinely statistical:
quantum runs average about n + 0.6 and classical collision search about
1.25 * 2^(n/2), both measured over many trials, so it is graded on the
SHAPE of the growth rather than on precise values.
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

def bitdot(a, b):
    """Bitwise dot product modulo 2, as an int."""
    return bin(a & b).count("1") % 2


def _counts(x):
    if not isinstance(x, dict):
        raise ValueError("expected a counts dict, got %s" % type(x).__name__)
    out = {}
    for k, v in x.items():
        key = k if isinstance(k, str) else format(int(k), "b")
        out[str(key).replace(" ", "")] = int(v)
    return out


# ----------------------------------------------------------------------
def check31_1(simon_oracle_table):
    """Exercise 31.1 - build the two-to-one oracle and read its truth
    table (section 31.1.1). Returns {x_string: f(x)_string}."""
    _SHAPE = ("return a dict mapping every one of the 2^n input strings to "
              "the output string the circuit produced")
    _PAIR = ("the promise says f(x) must equal f(x XOR s) for EVERY x. If "
             "that fails, the oracle is not respecting the hidden string - "
             "the usual cause is XOR-ing s into the output instead of using "
             "it to decide which inputs collide")
    _COUNT = ("a two-to-one function takes exactly 2^(n-1) DISTINCT values, "
              "each hit by exactly two inputs. Seeing 2^n distinct values "
              "means the function is one-to-one and carries no hidden "
              "string at all")

    CASES = [("011", 3), ("101", 3), ("1010", 4)]
    calls = {s: _memo_call(simon_oracle_table, s) for s, _ in CASES}

    def table(s):
        t = calls[s]()
        if not isinstance(t, dict):
            raise ValueError("expected a dict, got %s" % type(t).__name__)
        return {str(a): str(b) for a, b in t.items()}

    def promise_holds(s_str, n):
        t, s = table(s_str), int(s_str, 2)
        for x in range(2 ** n):
            xs = format(x, "0%db" % n)
            zs = format(x ^ s, "0%db" % n)
            if xs not in t or zs not in t or t[xs] != t[zs]:
                return False
        return True

    tests = [
        ("returns a dict covering all 2^n inputs",
         lambda: len(table("011")) == 8, _SHAPE),
        ("TWO-TO-ONE TRAP: exactly 2^(n-1) distinct output values, not 2^n",
         lambda: len(set(table("011").values())) == 4, _COUNT),
        ("the promise holds for s = 011: f(x) = f(x XOR s) on every input",
         lambda: promise_holds("011", 3), _PAIR),
        ("the promise holds for a different 3-bit string, s = 101",
         lambda: promise_holds("101", 3), _PAIR),
        ("the promise holds at n = 4 too - the construction generalizes",
         lambda: promise_holds("1010", 4), _PAIR),
        ("no input maps to a value that only IT produces - every output is "
         "hit exactly twice",
         lambda: all(list(table("011").values()).count(v) == 2
                     for v in table("011").values()), _COUNT),
    ]
    _run(tests, "Exercise 31.1")


# ----------------------------------------------------------------------
def check31_2(simon_run):
    """Exercise 31.2 - Simon's circuit (section 31.3). Returns a counts
    dict over the n input qubits; every key must satisfy y.s = 0."""
    _SHAPE = ("return the counts dict over the n INPUT qubits only - the "
              "output register is discarded, not measured")
    _ORTH = ("every string y with y.s = 1 has amplitude exactly zero and "
             "must NEVER appear. If forbidden strings are showing up, the "
             "usual cause is a missing final Hadamard layer on the input "
             "register, which leaves the outcome uniform over everything")
    _UNIFORM = ("the 2^(n-1) allowed strings are EQUALLY likely - a lopsided "
                "distribution means the oracle is not producing a clean "
                "two-term superposition on the input register")
    _ZEROSTR = ("the all-zeros string satisfies y.s = 0 trivially and DOES "
                "appear, about 1/2^(n-1) of the time. It is a legal outcome "
                "that simply carries no information")

    calls = {s: _memo_call(simon_run, s, 20000) for s in ("011", "101", "1010")}

    def keys(s):
        return _counts(calls[s]())

    def all_orthogonal(s_str):
        s = int(s_str, 2)
        return all(bitdot(int(y, 2), s) == 0 for y in keys(s_str))

    tests = [
        ("returns a counts dict whose keys are n bits wide",
         lambda: all(len(k) == 3 for k in keys("011")), _SHAPE),
        ("ORTHOGONALITY TRAP: for s = 011 every observed y satisfies "
         "y.s = 0 - the forbidden strings never appear at all",
         lambda: all_orthogonal("011"), _ORTH),
        ("exactly 2^(n-1) = 4 distinct outcomes appear for a 3-bit s",
         lambda: len(keys("011")) == 4, _ORTH),
        ("the allowed outcomes are near-uniform, each about 1/4",
         lambda: all(abs(v / 20000 - 0.25) < 0.03 for v in keys("011").values()),
         _UNIFORM),
        ("the all-zeros string DOES appear - it is a legal, if useless, "
         "outcome",
         lambda: "000" in keys("011"), _ZEROSTR),
        ("orthogonality also holds for s = 101 and for the 4-bit s = 1010",
         lambda: all_orthogonal("101") and all_orthogonal("1010"), _ORTH),
    ]
    _run(tests, "Exercise 31.2")


# ----------------------------------------------------------------------
def check31_3(forbidden_mass):
    """Exercise 31.3 - measure the probability mass sitting on the
    forbidden strings (section 31.3.1). It is exactly zero."""
    _SHAPE = "return a single float: the fraction of shots with y.s = 1"
    _ZERO = ("this is exactly 0, by algebra rather than by luck: the "
             "amplitude of every y with y.s = 1 contains the factor "
             "(1 + (-1)^(s.y)) = 0. Anything above zero means the circuit "
             "is wrong, not that you need more shots")
    _HALF = ("a value near 1/2 means the outcome is uniform over ALL 2^n "
             "strings, which is what you get with the final Hadamard layer "
             "missing - the interference that kills the forbidden strings "
             "never happened")

    calls = {s: _memo_call(forbidden_mass, s, 20000) for s in ("011", "101", "1010", "1")}

    tests = [
        ("returns a single number",
         lambda: isinstance(_scalar(calls["011"]()), float), _SHAPE),
        ("the value is a valid fraction in [0, 1]",
         lambda: all(0.0 <= _scalar(calls[s]()) <= 1.0 for s in calls), _SHAPE),
        ("EXACT-ZERO TRAP: for s = 011 the forbidden mass is exactly 0, "
         "not merely small",
         lambda: _scalar(calls["011"]()) < 0.001, _ZERO),
        ("UNIFORM TRAP: the value is nowhere near 1/2 - that would mean no "
         "interference happened at all",
         lambda: _scalar(calls["011"]()) < 0.1, _HALF),
        ("still exactly zero for s = 101 and for the 4-bit s = 1010",
         lambda: _scalar(calls["101"]()) < 0.001 and _scalar(calls["1010"]()) < 0.001,
         _ZERO),
        ("the n = 1 edge case behaves too",
         lambda: _scalar(calls["1"]()) < 0.001, _ZERO),
    ]
    _run(tests, "Exercise 31.3")


# ----------------------------------------------------------------------
def check31_4(solve_from_constraints):
    """Exercise 31.4 - Gaussian elimination over GF(2) (section 31.4).
    Given constraint rows, return the unique nonzero solution string."""
    _SHAPE = ("return the unique nonzero solution as an n-character string "
              "of '0' and '1', or the empty string '' when the constraints "
              "do not pin one down")
    _ZERO = ("the all-zeros string always solves a homogeneous system, so "
             "it is never the answer - return the OTHER solution")
    _RANK = ("with fewer than n-1 independent rows the solution space is "
             "bigger than two elements, so no unique nonzero answer exists "
             "and you should return '' rather than guessing one")

    # Every expected value below was computed by brute-force enumeration of
    # the nullspace, not by hand -- two of them were wrong on the first pass.
    CASES = [(([0b100, 0b111], 3), "011"),
             (([0b011, 0b101], 3), "111"),
             (([0b1000, 0b0100, 0b0010], 4), "0001"),
             (([0b100], 3), ""),
             (([], 3), ""),
             (([0b1010, 0b0101, 0b1111], 4), "")]
    calls = {i: _memo_call(solve_from_constraints, rows, n)
             for i, ((rows, n), _) in enumerate(CASES)}

    def got(i):
        return str(calls[i]()).strip()

    tests = [
        ("two independent constraints on 3 bits give the unique answer 011",
         lambda: got(0) == CASES[0][1], _ZERO),
        ("a different pair gives 111 - the solver is general, not "
         "hard-coded",
         lambda: got(1) == CASES[1][1], _ZERO),
        ("three independent constraints on 4 bits give 0001",
         lambda: got(2) == CASES[2][1], _ZERO),
        ("UNDER-DETERMINED TRAP: a single constraint on 3 bits pins down "
         "nothing, so the answer is the empty string",
         lambda: got(3) == "", _RANK),
        ("no constraints at all also gives the empty string",
         lambda: got(4) == "", _RANK),
        ("RANK TRAP: three rows whose third is the XOR of the first two "
         "have rank 2, not 3, so they pin down nothing on 4 bits - what "
         "matters is rank, never row count",
         lambda: got(5) == "", _RANK),
    ]
    _run(tests, "Exercise 31.4")


# ----------------------------------------------------------------------
def check31_5(simon_solve):
    """Exercise 31.5 - the whole pipeline (sections 31.3-31.4): sample
    constraints, solve, return the hidden string."""
    _SHAPE = ("return the recovered hidden string, the same length as the "
              "one you were given")
    _REV = ("qiskit prints the HIGHEST-numbered clbit first. If the "
            "recovered string is the reverse of the hidden one, add "
            "key[::-1] when you read each measurement")
    _LOOP = ("keep sampling until you have n-1 INDEPENDENT constraints - a "
             "y already in the span of what you have (including the "
             "all-zeros string) adds nothing, so a fixed number of runs is "
             "not enough")

    STRINGS = ["011", "101", "1010", "10110", "1"]
    calls = {s: _memo_call(simon_solve, s, 200) for s in STRINGS}

    def got(s):
        return str(calls[s]()).strip()

    tests = [
        ("returns a string the same length as the hidden one",
         lambda: all(len(got(s)) == len(s) for s in STRINGS), _SHAPE),
        ("recovers s = 011",
         lambda: got("011") == "011", _LOOP),
        ("BIT-ORDER TRAP: recovers s = 1010 as '1010', not '0101'",
         lambda: got("1010") == "1010", _REV),
        ("recovers s = 101, which is its own reverse - so this one passes "
         "even with the bit order wrong, which is exactly why the previous "
         "test uses an asymmetric string",
         lambda: got("101") == "101", _REV),
        ("recovers the 5-bit string 10110",
         lambda: got("10110") == "10110", _LOOP),
        ("handles the n = 1 edge case",
         lambda: got("1") == "1", _SHAPE),
    ]
    _run(tests, "Exercise 31.5")


# ----------------------------------------------------------------------
def check31_6(simon_vs_classical):
    """Exercise 31.6 (finale) - measure the separation (sections 31.2,
    31.4.1). Returns (avg_quantum_runs, avg_classical_queries)."""
    _SHAPE = ("return a 2-tuple (avg_quantum_runs, avg_classical_queries), "
              "both floats, averaged over `trials` independent repetitions")
    _QLIN = ("the quantum cost is LINEAR in n - about n + 0.6 runs, since "
             "you need n-1 independent constraints and occasionally draw a "
             "dependent one. If it is growing exponentially, you are "
             "probably restarting from scratch on every dependent draw")
    _CEXP = ("the classical cost is the birthday bound, about "
             "1.25 * 2^(n/2) queries before a collision turns up. If your "
             "classical count is also linear, the search is not actually "
             "looking for collisions - it must query random inputs and "
             "watch for a REPEATED output value")
    _GAP = ("the whole point is that the ratio GROWS with n. If it is flat, "
            "one of the two costs is being measured wrongly")

    calls = {n: _memo_call(simon_vs_classical, n, 200) for n in (4, 8, 12)}

    def pair(n):
        return _pair(calls[n]())

    tests = [
        ("returns two numbers",
         lambda: len(pair(8)) == 2, _SHAPE),
        ("both costs are positive",
         lambda: all(v > 0 for n in (4, 8, 12) for v in pair(n)), _SHAPE),
        ("the quantum cost is roughly linear: at n=12 it sits between 11 "
         "and 20 runs, not hundreds",
         lambda: 11 <= pair(12)[0] <= 20, _QLIN),
        ("BIRTHDAY TRAP: the classical cost at n=12 is far above the "
         "quantum one - tens of queries, matching 1.25 * 2^(n/2) ~ 80",
         lambda: pair(12)[1] > 3 * pair(12)[0], _CEXP),
        ("the classical cost roughly DOUBLES from n=8 to n=12 twice over, "
         "as 2^(n/2) demands",
         lambda: pair(12)[1] > 2.5 * pair(8)[1], _CEXP),
        ("the ratio classical/quantum grows with n - it is larger at n=12 "
         "than at n=4, which is the separation itself",
         lambda: pair(12)[1] / pair(12)[0] > pair(4)[1] / pair(4)[0], _GAP),
    ]
    _run(tests, "Exercise 31.6")
