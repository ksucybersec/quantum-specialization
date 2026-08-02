"""
Auto-checkers ("the referee") for Vibe Coding 30 - Deutsch-Jozsa and Bernstein-Vazirani:
Deutsch-Jozsa and Bernstein-Vazirani. Students run these to verify their
AI-generated code. Each checker prints pass/fail per test with hints, and
never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and
outputs, so they run on pure NumPy internally and never need qiskit or Aer
themselves - even though the student code they grade builds (n+1)-qubit
oracle circuits and runs them, shot by shot, on a local AerSimulator.

Shared conventions every exercise here follows:
  * The input register is qubits 0..n-1 and the target is qubit n.
  * FUNCS names a function kind: 'const0', 'const1' (both constant),
    'balanced_parity' (balanced: f(x) = parity of x), and 'single_one'
    (NEITHER constant nor balanced - f(x)=1 on exactly one input; used
    only in the finale to break the promise on purpose).
  * The oracle is U_f|x>|y> = |x>|y XOR f(x)>, built from multi-controlled
    X gates; it preserves the input register.
  * Deutsch-Jozsa: prepare |0..0>|1>, Hadamard every wire, ONE oracle call,
    Hadamard the n input wires, measure the input register only.
  * qiskit's get_counts() key prints the HIGHEST-numbered clbit FIRST, so
    an n-clbit key must be reversed (key[::-1]) to read x0 x1 ... x(n-1).
  * get_counts() omits zero-count outcomes entirely - a missing key means
    zero, not an error.

Tolerances: the Deutsch-Jozsa outcomes are exact by construction (all the
probability on the all-zeros string, or none of it), so those are graded
tightly. The finale's broken-promise probability is a fixed algebraic
value, ((2^n - 2)/2^n)^2, graded at +-0.03 on 20,000 shots.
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

FUNCS = ("const0", "const1", "balanced_parity", "single_one")
CONSTANT = ("const0", "const1")
BALANCED = ("balanced_parity",)


def f_value(kind, x, n):
    """The reference definition of every function kind used in this module."""
    if kind == "const0":
        return 0
    if kind == "const1":
        return 1
    if kind == "balanced_parity":
        return bin(x).count("1") % 2
    if kind == "single_one":
        return 1 if x == 0 else 0
    raise ValueError("unknown function kind %r" % (kind,))


def _counts(x):
    if not isinstance(x, dict):
        raise ValueError("expected a counts dict, got %s" % type(x).__name__)
    out = {}
    for k, v in x.items():
        key = k if isinstance(k, str) else format(int(k), "b")
        out[str(key).replace(" ", "")] = int(v)
    return out


def _frac(counts, key):
    total = sum(counts.values())
    if total == 0:
        raise ValueError("counts dict is empty - did you return the counts?")
    return counts.get(key, 0) / total


# ----------------------------------------------------------------------
def check30_1(oracle_truth_table):
    """Exercise 30.1 - build U_f on n+1 qubits and read its truth table
    off the simulator (section 30.1)."""
    _SHAPE = ("return a dict mapping every n-bit input string x to the "
              "pair (x, y) the circuit produced, as a tuple of two strings")
    _INPUT = ("U_f must leave the input register UNTOUCHED - it only XORs "
              "f(x) into the target. If the returned x differs from the x "
              "you fed in, the input and target wires are crossed")
    _XOR = ("the target becomes y XOR f(x), not f(x). Overwriting the "
            "target is exactly the non-invertible gate section 30.1 rules "
            "out, and it gives the wrong answer whenever y starts at 1")
    _REV = ("qiskit prints the HIGHEST-numbered clbit first, so reverse "
            "the key with key[::-1] before splitting it into x and y")

    calls = {(k, n): _memo_call(oracle_truth_table, k, n)
             for k in ("const0", "const1", "balanced_parity") for n in (2, 3)}

    def table(k, n):
        t = calls[(k, n)]()
        if not isinstance(t, dict):
            raise ValueError("expected a dict, got %s" % type(t).__name__)
        return {str(a): tuple(str(v) for v in b) for a, b in t.items()}

    def correct(k, n):
        t = table(k, n)
        for x in range(2 ** n):
            xs = format(x, "0%db" % n)
            got = t.get(xs)
            if got is None or got[0] != xs:
                return False
            if int(got[1]) != f_value(k, x, n):
                return False
        return True

    tests = [
        ("returns a dict covering all 2^n inputs for n=2",
         lambda: len(table("balanced_parity", 2)) == 4, _SHAPE),
        ("INPUT-PRESERVED TRAP: the returned input string always equals "
         "the one fed in - U_f never disturbs the input register",
         lambda: all(table(k, n)[format(x, "0%db" % n)][0] == format(x, "0%db" % n)
                     for k in ("const0", "balanced_parity") for n in (2, 3)
                     for x in range(2 ** n)), _INPUT),
        ("const0 leaves the target alone on every input",
         lambda: correct("const0", 3), _XOR),
        ("const1 flips the target on every input",
         lambda: correct("const1", 3), _XOR),
        ("XOR TRAP: balanced_parity matches f(x) on every input, for n=2",
         lambda: correct("balanced_parity", 2), _REV),
        ("balanced_parity still matches on every input for n=3 - the "
         "construction generalizes rather than being hard-coded",
         lambda: correct("balanced_parity", 3), _REV),
    ]
    _run(tests, "Exercise 30.1")


# ----------------------------------------------------------------------
def check30_2(dj_run):
    """Exercise 30.2 - the full Deutsch-Jozsa circuit (section 30.4),
    measuring the n-qubit input register. Returns a counts dict."""
    _SHAPE = ("return the counts dict over the n INPUT qubits only - the "
              "target qubit is discarded, not measured")
    _FINALH = ("a spread across many outcomes means the final Hadamard "
               "layer is missing. Without it the answer is still sitting "
               "in the phases, where no measurement can see it")
    _XPREP = ("the target must start in |1> (an x on the target BEFORE "
              "the Hadamards) so that H turns it into |->. Starting it in "
              "|0> kills the kickback and every function looks constant")
    _EXACT = ("Deutsch-Jozsa is exact: a constant function puts ALL the "
              "probability on the all-zeros string, and a balanced one "
              "puts NONE there. Anything in between is a bug, not noise")

    calls = {(k, n): _memo_call(dj_run, k, n, 20000)
             for k in ("const0", "const1", "balanced_parity") for n in (2, 3)}

    def zeros(n):
        return "0" * n

    tests = [
        ("returns a counts dict whose keys are n bits wide",
         lambda: all(len(k) == 3 for k in _counts(calls[("const0", 3)]())), _SHAPE),
        ("const0, n=3: the all-zeros string is measured on every shot",
         lambda: _frac(_counts(calls[("const0", 3)]()), zeros(3)) > 0.99, _XPREP),
        ("const1, n=3: still all-zeros every shot - the constant VALUE "
         "does not matter, only that it is constant",
         lambda: _frac(_counts(calls[("const1", 3)]()), zeros(3)) > 0.99, _XPREP),
        ("FINAL-HADAMARD TRAP: balanced_parity, n=3 NEVER produces the "
         "all-zeros string",
         lambda: _frac(_counts(calls[("balanced_parity", 3)]()), zeros(3)) < 0.01,
         _FINALH),
        ("const0 at n=2 also lands entirely on all-zeros - the circuit "
         "generalizes over n",
         lambda: _frac(_counts(calls[("const0", 2)]()), zeros(2)) > 0.99, _EXACT),
        ("a constant function produces exactly ONE outcome - no spread "
         "at all",
         lambda: len(_counts(calls[("const1", 3)]())) == 1, _EXACT),
    ]
    _run(tests, "Exercise 30.2")


# ----------------------------------------------------------------------
def check30_3(dj_all_zero_probability):
    """Exercise 30.3 - reduce the whole algorithm to one number, the
    all-zeros probability (section 30.4.2). Returns a float."""
    _SHAPE = "return a single float: the fraction of shots reading all zeros"
    _SPLIT = ("the two cases are 1 and 0, not 'high' and 'low'. If you are "
              "seeing something in between for a function that satisfies "
              "the promise, the circuit is wrong somewhere")
    _CONST = ("for a constant function every branch carries the same sign, "
              "so the signs average to +-1 and the all-zeros amplitude has "
              "magnitude 1 - probability exactly 1")
    _BAL = ("for a balanced function the +1s and -1s cancel exactly, so "
            "the all-zeros amplitude is 0 - probability exactly 0")

    calls = {(k, n): _memo_call(dj_all_zero_probability, k, n, 20000)
             for k in ("const0", "const1", "balanced_parity") for n in (2, 3, 4)}

    tests = [
        ("returns a single number",
         lambda: isinstance(_scalar(calls[("const0", 3)]()), float), _SHAPE),
        ("the value is a valid probability in [0, 1]",
         lambda: all(0.0 <= _scalar(calls[k]()) <= 1.0 for k in calls), _SHAPE),
        ("constant functions give exactly 1 at n=3",
         lambda: all(_scalar(calls[(k, 3)]()) > 0.99 for k in CONSTANT), _CONST),
        ("ALL-OR-NOTHING TRAP: balanced_parity gives exactly 0 at n=3 - "
         "not merely a small number",
         lambda: _scalar(calls[("balanced_parity", 3)]()) < 0.01, _BAL),
        ("the same split holds at n=2 and n=4 - the gap does not shrink "
         "as n grows, which is why ONE query always suffices",
         lambda: all(_scalar(calls[(k, n)]()) > 0.99 for k in CONSTANT for n in (2, 4))
                 and all(_scalar(calls[("balanced_parity", n)]()) < 0.01 for n in (2, 4)),
         _SPLIT),
        ("constant and balanced are separated by more than 0.9 at every "
         "n tested",
         lambda: all(_scalar(calls[("const0", n)]()) - _scalar(calls[("balanced_parity", n)]()) > 0.9
                     for n in (2, 3, 4)), _SPLIT),
    ]
    _run(tests, "Exercise 30.3")


# ----------------------------------------------------------------------
def check30_4(bv_recover):
    """Exercise 30.4 - Bernstein-Vazirani (section 30.5): the same circuit
    returns the hidden string itself. Returns an n-bit string."""
    _SHAPE = ("return the recovered hidden string as an n-character string "
              "of '0' and '1', the same length as the string you were given")
    _REV = ("qiskit prints the HIGHEST-numbered clbit first. If your "
            "recovered string is the reverse of the hidden one, add "
            "key[::-1] before returning it")
    _ORACLE = ("the Bernstein-Vazirani oracle computes f(x) = s.x, the "
               "PARITY of the positions where s and x both have a 1 - "
               "that is a CNOT from input qubit i to the target for every "
               "i where s has a 1, not a single multi-controlled gate")

    STRINGS = ["1011", "10110", "0001", "1000", "111", "0000"]
    calls = {s: _memo_call(bv_recover, s, 20000) for s in STRINGS}

    def got(s):
        return str(calls[s]()).strip()

    tests = [
        ("returns a string of the same length as the hidden string",
         lambda: all(len(got(s)) == len(s) for s in STRINGS), _SHAPE),
        ("recovers s = 1011 exactly",
         lambda: got("1011") == "1011", _ORACLE),
        ("BIT-ORDER TRAP: recovers s = 1000 as '1000', not '0001'",
         lambda: got("1000") == "1000", _REV),
        ("recovers s = 0001 as '0001', not '1000'",
         lambda: got("0001") == "0001", _REV),
        ("recovers the 5-bit string 10110 - the method generalizes over n",
         lambda: got("10110") == "10110", _ORACLE),
        ("handles the edge cases s = 111 and s = 0000",
         lambda: got("111") == "111" and got("0000") == "0000", _ORACLE),
    ]
    _run(tests, "Exercise 30.4")


# ----------------------------------------------------------------------
def check30_5(bv_query_comparison):
    """Exercise 30.5 - count the queries each approach needs (section
    30.5). Returns (recovered, quantum_queries, classical_queries)."""
    _SHAPE = ("return a 3-tuple (recovered_string, quantum_queries, "
              "classical_queries)")
    _QQ = ("the quantum algorithm calls the oracle exactly ONCE, whatever "
           "n is - that is the whole point of the exercise")
    _CQ = ("the classical strategy queries e_i (a 1 in position i, 0 "
           "elsewhere) once per position, reading one bit of s each time, "
           "so it needs exactly n queries - not 1, and not 2^n")

    STRINGS = ["1011", "10110", "1101100"]
    calls = {s: _memo_call(bv_query_comparison, s, 20000) for s in STRINGS}

    def trip(s):
        r = calls[s]()
        if not isinstance(r, (tuple, list)) or len(r) != 3:
            raise ValueError("expected a 3-tuple, got %r" % (r,))
        return str(r[0]).strip(), int(_scalar(r[1])), int(_scalar(r[2]))

    tests = [
        ("returns a 3-tuple",
         lambda: len(trip("1011")) == 3, _SHAPE),
        ("the recovered string is correct for s = 1011",
         lambda: trip("1011")[0] == "1011", _SHAPE),
        ("the quantum query count is 1",
         lambda: trip("1011")[1] == 1, _QQ),
        ("QUERY-COUNT TRAP: the classical count is n, not 1 and not 2^n "
         "- for the 4-bit string that is 4",
         lambda: trip("1011")[2] == 4, _CQ),
        ("the classical count tracks n: 5 for the 5-bit string, 7 for "
         "the 7-bit string",
         lambda: trip("10110")[2] == 5 and trip("1101100")[2] == 7, _CQ),
        ("the quantum count stays at 1 for every string length - the gap "
         "grows entirely on the classical side",
         lambda: all(trip(s)[1] == 1 for s in STRINGS), _QQ),
    ]
    _run(tests, "Exercise 30.5")


# ----------------------------------------------------------------------
def check30_6(broken_promise_probability):
    """Exercise 30.6 (finale) - break the promise and watch the clean
    all-or-nothing answer dissolve (section 30.3). Returns a float."""
    _SHAPE = "return a single float: the measured all-zeros probability"
    _VALUE = ("with f equal to 1 on exactly ONE input out of N = 2^n, the "
              "all-zeros amplitude is the average of the signs, "
              "((N-1)(+1) + (1)(-1))/N = (N-2)/N, so the probability is "
              "((N-2)/N)^2. For n=3 that is (6/8)^2 = 0.5625")
    _PROMISE = ("this value is neither 0 nor 1 - that is the entire point. "
                "A function that satisfies neither half of the promise "
                "produces an answer the circuit cannot interpret, which is "
                "why Deutsch-Jozsa is a PROMISE problem")
    _CLOSE = ("0.5625 is much closer to 1 than to 0, so a single run looks "
              "like a weak 'constant' verdict - the failure is quiet, not "
              "loud, which is what makes it dangerous")

    exp = {n: ((2 ** n - 2) / 2 ** n) ** 2 for n in (2, 3, 4, 5)}
    calls = {n: _memo_call(broken_promise_probability, n, 20000) for n in (2, 3, 4, 5)}

    tests = [
        ("returns a single number",
         lambda: isinstance(_scalar(calls[3]()), float), _SHAPE),
        ("the value is a valid probability in [0, 1]",
         lambda: all(0.0 <= _scalar(calls[n]()) <= 1.0 for n in calls), _SHAPE),
        ("PROMISE-BROKEN TRAP: at n=3 the value is neither 0 nor 1 - the "
         "circuit gives an answer that means nothing",
         lambda: 0.05 < _scalar(calls[3]()) < 0.95, _PROMISE),
        ("at n=3 the value matches ((2^n - 2)/2^n)^2 = 0.5625",
         lambda: abs(_scalar(calls[3]()) - exp[3]) < 0.03, _VALUE),
        ("at n=2 the value matches (2/4)^2 = 0.25",
         lambda: abs(_scalar(calls[2]()) - exp[2]) < 0.03, _VALUE),
        ("the value climbs toward 1 as n grows (0.5625 at n=3, ~0.766 at "
         "n=4, ~0.879 at n=5) - the bigger the domain, the more a single "
         "wrong value looks like a constant function",
         lambda: all(abs(_scalar(calls[n]()) - exp[n]) < 0.03 for n in (4, 5))
                 and _scalar(calls[5]()) > _scalar(calls[3]()), _CLOSE),
    ]
    _run(tests, "Exercise 30.6")
