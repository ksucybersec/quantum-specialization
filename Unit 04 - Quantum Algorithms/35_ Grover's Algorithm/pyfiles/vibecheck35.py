"""
Auto-checkers ("the referee") for Vibe Coding 35 - Grover's Algorithm.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, and never raises on student mistakes.

Every exercise in this module runs a real circuit on a local AerSimulator.
Grover needs no classical post-processing, so unlike modules 32 and 34 there
is no classical half.

Shared conventions:
  * Wires 0 .. n-1 are the query register and wire n is the phase-kickback
    ancilla, prepared in H|1> and undone at the end. Only the query register
    is measured.
  * Counts are returned keyed by the INTEGER outcome, so int(key, 2) on
    qiskit's counts key is the string read with qubit 0 as the LEAST
    significant bit -- the same convention the X-preparation loop uses.
  * The oracle is a PHASE flip, Z_f|x> = (-1)^f(x) |x>. A bit-flip oracle
    is a different operator and produces different, wrong statistics.
  * The diffusion block is H^n Z_0 H^n = I - 2|h><h|, uses no ancilla and
    costs no oracle query.
  * Shot-based tolerances are generous; a genuinely correct circuit passes
    comfortably at the suggested shot counts.
"""
import math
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
    """Call fn(*args) exactly once and cache the outcome, so several tests can
    share one shot-based result, but a raising fn still raises on every
    access, so _run's per-test hint-and-continue path fires for each test."""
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


def _counts(x):
    if not isinstance(x, dict):
        raise ValueError("expected a dict of counts, got %s" % type(x).__name__)
    out = {}
    for k, v in x.items():
        key = int(k, 2) if isinstance(k, str) else int(k)
        out[key] = out.get(key, 0) + int(v)
    if not out:
        raise ValueError("the counts dict is empty, did the circuit measure anything?")
    return out


def _p(d, j):
    total = sum(d.values())
    return d.get(j, 0) / total if total else 0.0


def _peak(d):
    return max(d, key=d.get)


def _close(x, y, tol):
    return abs(x - y) <= tol


def _triple(x):
    if not isinstance(x, (tuple, list, np.ndarray)) or len(x) != 3:
        raise ValueError("expected a 3-tuple, got %r" % (x,))
    return tuple(x)


def _pairs(x):
    """Normalize a list of (k, probability) pairs."""
    if not isinstance(x, (list, tuple)):
        raise ValueError("expected a list of (k, probability) pairs, got %s"
                         % type(x).__name__)
    out = []
    for item in x:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("expected (k, probability) pairs, got %r" % (item,))
        out.append((int(item[0]), float(item[1])))
    return out


def _theory(a, N, k):
    """sin^2((2k+1) theta) with sin(theta) = sqrt(a/N), section 35.5."""
    theta = math.asin(math.sqrt(a / N))
    return math.sin((2 * k + 1) * theta) ** 2


# ----------------------------------------------------------------------
def check35_1(oracle_probe_counts):
    """Exercise 35.1 - the phase oracle, probed by Hadamards either side
    (section 35.2). Returns {integer outcome: count}."""
    _SHAPE = ("return a dict keyed by the integer outcome over the n query "
              "qubits, with the shot counts as values")
    _PEAK = ("H^n Z_f H^n applied to |0..0> leaves amplitude 1 - 2/N on the "
             "all-zero string and 2/N on every other, so the outcome 0 "
             "carries (1 - 2/N)^2 of the shots, 0.5625 at n = 3")
    _FLAT = ("every outcome other than 0 carries exactly 4/N^2, the same "
             "value for all of them. An uneven tail means the oracle is not "
             "a clean single-target sign flip")
    _PHASE = ("the oracle must flip the PHASE, not a bit, which means the "
              "ancilla has to start in H|1> = (|0> - |1>)/sqrt2. Prepared in "
              "|0> or |1> instead, B_f writes a bit and ENTANGLES the two "
              "registers, and the query register's statistics change")
    _TAIL = ("the seven non-zero outcomes each carry exactly 4/N^2 = 0.0625, "
             "because the reflection treats them all identically")
    _INDEP = ("the probe distribution does not depend on WHICH string is "
              "marked, the marked string is hidden in the signs, which "
              "this measurement cannot see. That is the point of the "
              "exercise, not a bug")

    c5 = _memo_call(oracle_probe_counts, 3, 5, 20000)
    c0 = _memo_call(oracle_probe_counts, 3, 0, 20000)
    c4 = _memo_call(oracle_probe_counts, 4, 11, 20000)

    def tail(call, n):
        d = _counts(call())
        return [_p(d, j) for j in range(1, 2 ** n)]

    tests = [
        ("returns a counts dict summing to the shot count",
         lambda: sum(_counts(c5()).values()) == 20000, _SHAPE),
        ("PHASE-NOT-BIT TRAP: at n = 3 the outcome 0 carries about 0.5625 "
         "of the shots, that is (1 - 2/N)^2",
         lambda: _close(_p(_counts(c5()), 0), 0.5625, 0.02), _PHASE),
        ("TAIL CHECK: every other outcome carries about 4/N^2 = 0.0625",
         lambda: all(_close(v, 0.0625, 0.015) for v in tail(c5, 3)), _TAIL),
        ("FLAT-TAIL TRAP: all seven non-zero outcomes agree to within "
         "sampling noise",
         lambda: max(tail(c5, 3)) - min(tail(c5, 3)) < 0.03, _FLAT),
        ("MARKED-INDEPENDENCE: marking string 0 instead of 5 gives the same "
         "picture, because the measurement cannot see the signs",
         lambda: _close(_p(_counts(c0()), 0), 0.5625, 0.02)
                 and max(tail(c0, 3)) - min(tail(c0, 3)) < 0.03, _INDEP),
        ("it scales: at n = 4 the outcome 0 carries (1 - 2/16)^2 = 0.7656 "
         "and the rest 4/256 = 0.0156 each",
         lambda: _close(_p(_counts(c4()), 0), 0.7656, 0.02)
                 and all(_close(v, 0.015625, 0.012) for v in tail(c4, 4)), _PEAK),
    ]
    _run(tests, "Exercise 35.1")


# ----------------------------------------------------------------------
def check35_2(diffusion_probe_counts):
    """Exercise 35.2 - the diffusion block on a basis state (section 35.3).
    Returns {integer outcome: count}."""
    _SHAPE = "return {integer outcome: count} over the n qubits"
    _REFL = ("the diffusion block is I - 2|h><h|, so applied to a basis "
             "state |s> it leaves amplitude 1 - 2/N on |s> and 2/N "
             "elsewhere, outcome s keeps (1 - 2/N)^2 = 0.5625 at n = 3. "
             "Getting 1.0 means you applied Z_0 on its own: Z_0 is DIAGONAL "
             "and moves no probability at all, so the Hadamard layers on "
             "either side are the entire content of the block")
    _CENTRE = ("the surviving peak sits on the state you STARTED from, "
               "wherever that was. If it always lands on 0 you are ignoring "
               "the `start` argument and preparing |0..0> every time")
    _NOORACLE = ("the diffusion block involves no oracle and no ancilla at "
                 "all: Z_0 marks the all-zero string, which has nothing to "
                 "do with f")
    _FLAT = ("the tail is uniform at 4/N^2, because the reflection treats "
             "every state other than |s> identically")
    _SCALE = "at n = 4 the peak is (1 - 2/16)^2 = 0.7656"

    d5 = _memo_call(diffusion_probe_counts, 3, 5, 20000)
    d0 = _memo_call(diffusion_probe_counts, 3, 0, 20000)
    d7 = _memo_call(diffusion_probe_counts, 3, 7, 20000)
    d4 = _memo_call(diffusion_probe_counts, 4, 9, 20000)

    tests = [
        ("returns a counts dict summing to the shot count",
         lambda: sum(_counts(d5()).values()) == 20000, _SHAPE),
        ("DIAGONAL TRAP: starting from |5> at n = 3, the outcome 5 carries "
         "about 0.5625 of the shots, not 1.0, and not 1/N",
         lambda: _close(_p(_counts(d5()), 5), 0.5625, 0.02), _REFL),
        ("CENTRE TRAP: starting from |0> the peak is at 0, and from |7> it "
         "is at 7, the peak follows the input",
         lambda: _peak(_counts(d0())) == 0 and _peak(_counts(d7())) == 7,
         _CENTRE),
        ("every other outcome carries about 4/N^2 = 0.0625",
         lambda: all(_close(_p(_counts(d5()), j), 0.0625, 0.015)
                     for j in range(8) if j != 5), _FLAT),
        ("NO-ORACLE CHECK: the block is the same operator whatever f is, so "
         "|0> and |7> give mirror-image pictures of the same shape",
         lambda: _close(_p(_counts(d0()), 0), _p(_counts(d7()), 7), 0.03),
         _NOORACLE),
        ("it scales: at n = 4 starting from |9> the peak is about 0.7656",
         lambda: _peak(_counts(d4())) == 9
                 and _close(_p(_counts(d4()), 9), 0.7656, 0.02), _SCALE),
    ]
    _run(tests, "Exercise 35.2")


# ----------------------------------------------------------------------
def check35_3(grover_counts):
    """Exercise 35.3 - the full Grover iterate (sections 35.3-35.5).
    Returns {integer outcome: count}."""
    _SHAPE = "return {integer outcome: count} over the n query qubits"
    _ZERO = ("with k = 0 no iterate runs at all, so the register is still "
             "the uniform superposition and every outcome carries 1/N")
    _ONE = ("after one iterate at n = 3 the marked string carries "
            "sin^2(3 theta) = 0.7812, a single query has already taken it "
            "from 1/8 to nearly 4/5")
    _ORDER = ("apply the oracle FIRST and the diffusion block second, "
              "k times. Reversing them within the loop changes the "
              "rotation and the numbers stop matching")
    _CREST = ("at n = 3 the crest is k = 2 with 0.9453; at n = 4 it is "
              "k = 3 with 0.9613. If your peak is at the wrong k, the "
              "rotation angle per iterate is wrong")
    _OVER = ("past the crest the probability FALLS. At n = 3, k = 4 gives "
             "0.0122, worse than doing nothing. That is over-rotation, "
             "not a bug")

    g30 = _memo_call(grover_counts, 3, 5, 0, 20000)
    g31 = _memo_call(grover_counts, 3, 5, 1, 20000)
    g32 = _memo_call(grover_counts, 3, 5, 2, 20000)
    g34 = _memo_call(grover_counts, 3, 5, 4, 20000)
    g43 = _memo_call(grover_counts, 4, 11, 3, 20000)
    g41 = _memo_call(grover_counts, 4, 11, 1, 20000)

    tests = [
        ("returns a counts dict summing to the shot count",
         lambda: sum(_counts(g31().copy()).values()) == 20000, _SHAPE),
        ("ZERO-ITERATE CASE: k = 0 leaves the uniform superposition, "
         "1/8 on every outcome",
         lambda: all(_close(_p(_counts(g30()), j), 0.125, 0.015)
                     for j in range(8)), _ZERO),
        ("ITERATE-ORDER TRAP: one iterate at n = 3 puts about 0.7812 on the "
         "marked string",
         lambda: _close(_p(_counts(g31()), 5), _theory(1, 8, 1), 0.025),
         _ORDER),
        ("CREST CHECK: two iterates at n = 3 give about 0.9453, and three "
         "at n = 4 give about 0.9613",
         lambda: _close(_p(_counts(g32()), 5), _theory(1, 8, 2), 0.02)
                 and _close(_p(_counts(g43()), 11), _theory(1, 16, 3), 0.02),
         _CREST),
        ("OVER-ROTATION TRAP: four iterates at n = 3 collapse the marked "
         "probability to about 0.012, far worse than k = 0",
         lambda: _p(_counts(g34()), 5) < 0.05, _OVER),
        ("the whole n = 4 curve matches sin^2((2k+1) theta): 0.4727 at "
         "k = 1 and 0.9613 at k = 3",
         lambda: _close(_p(_counts(g41()), 11), _theory(1, 16, 1), 0.025)
                 and _close(_p(_counts(g43()), 11), _theory(1, 16, 3), 0.02),
         _CREST),
    ]
    _run(tests, "Exercise 35.3")


# ----------------------------------------------------------------------
def check35_4(success_curve):
    """Exercise 35.4 - the rise, crest and decline (section 35.6). Returns
    a list of (k, probability) pairs for k = 0 .. k_max."""
    _SHAPE = ("return a list of (k, probability) pairs, one per k from 0 to "
              "k_max inclusive, so k_max + 1 entries")
    _RANGE = ("include k = 0: the curve starts at the raw success rate a/N, "
              "which is the baseline every iterate is trying to beat")
    _RISE = ("the curve rises monotonically up to the crest. At n = 3 that "
             "is 0.125, 0.781, 0.945 for k = 0, 1, 2")
    _CREST = ("the crest is at k = 2 for n = 3 and k = 3 for n = 4, the "
              "same floor((pi/4) sqrt N) the recipe gives")
    _FALL = ("after the crest the curve FALLS, and it keeps falling for a "
             "while. If yours plateaus you are probably clamping k or "
             "reusing one circuit")
    _MATCH = ("each entry must match sin^2((2k+1) theta) to within sampling "
              "noise, not merely have the right shape")

    c3 = _memo_call(success_curve, 3, 5, 5, 8000)
    c4 = _memo_call(success_curve, 4, 11, 6, 8000)

    def ps(call):
        return [p for _, p in _pairs(call())]

    def ks(call):
        return [k for k, _ in _pairs(call())]

    tests = [
        ("returns k_max + 1 pairs, indexed 0 .. k_max",
         lambda: len(_pairs(c3())) == 6 and ks(c3) == list(range(6)), _SHAPE),
        ("BASELINE TRAP: the k = 0 entry is the raw rate a/N = 0.125 at "
         "n = 3",
         lambda: _close(ps(c3)[0], 0.125, 0.02), _RANGE),
        ("the curve rises strictly for k = 0, 1, 2 at n = 3",
         lambda: ps(c3)[0] < ps(c3)[1] < ps(c3)[2], _RISE),
        ("CREST TRAP: the maximum sits at k = 2 for n = 3 and k = 3 for "
         "n = 4",
         lambda: max(range(6), key=lambda i: ps(c3)[i]) == 2
                 and max(range(7), key=lambda i: ps(c4)[i]) == 3, _CREST),
        ("OVER-ROTATION TRAP: at n = 3 the value at k = 4 is below the "
         "k = 0 baseline, more iterates made it worse than not running",
         lambda: ps(c3)[4] < ps(c3)[0], _FALL),
        ("every point matches sin^2((2k+1) theta), on both curves",
         lambda: all(_close(ps(c3)[k], _theory(1, 8, k), 0.035) for k in range(6))
                 and all(_close(ps(c4)[k], _theory(1, 16, k), 0.035)
                         for k in range(7)), _MATCH),
    ]
    _run(tests, "Exercise 35.4")


# ----------------------------------------------------------------------
def check35_5(multi_marked_counts):
    """Exercise 35.5 - several marked strings (section 35.7). Returns
    {integer outcome: count}."""
    _SHAPE = "return {integer outcome: count} over the n query qubits"
    _ALL = ("flip the sign of EVERY marked string inside each iterate, "
            "before the single diffusion block. One oracle pass per "
            "solution, one diffusion pass per iterate")
    _SHARE = ("the marked strings share the good probability equally, "
              "because the algorithm has no way to prefer one over another")
    _FASTER = ("with a = 2 among N = 16 the angle is larger, so the crest "
               "arrives sooner: k = 2 gives 0.9453 where a single solution "
               "would have needed k = 3")
    _OVER = ("MISJUDGING a is the failure mode. Using the a = 1 recipe "
             "k = 3 with two solutions over-rotates to about 0.33, worse "
             "than the k = 2 that matches")
    _K0 = ("at k = 0 the good probability is just a/N, so two marked "
           "strings among 16 start at 0.125 rather than 0.0625")

    m1 = _memo_call(multi_marked_counts, 4, [3, 11], 1, 20000)
    m2 = _memo_call(multi_marked_counts, 4, [3, 11], 2, 20000)
    m3 = _memo_call(multi_marked_counts, 4, [3, 11], 3, 20000)
    m0 = _memo_call(multi_marked_counts, 4, [3, 11], 0, 20000)

    def good(call, ms=(3, 11)):
        d = _counts(call())
        return sum(_p(d, m) for m in ms)

    tests = [
        ("returns a counts dict summing to the shot count",
         lambda: sum(_counts(m1()).values()) == 20000, _SHAPE),
        ("BASELINE: with two marked strings among 16, k = 0 gives "
         "a/N = 0.125",
         lambda: _close(good(m0), 0.125, 0.02), _K0),
        ("ALL-SOLUTIONS TRAP: one iterate lifts the pair to about 0.7812, "
         "which is sin^2(3 theta) with sin(theta) = sqrt(2/16)",
         lambda: _close(good(m1), _theory(2, 16, 1), 0.03), _ALL),
        ("EQUAL-SHARE CHECK: the two marked strings carry the same "
         "probability as each other",
         lambda: _close(_p(_counts(m1()), 3), _p(_counts(m1()), 11), 0.04),
         _SHARE),
        ("FASTER-CREST CHECK: k = 2 reaches about 0.9453, the crest for "
         "a = 2",
         lambda: _close(good(m2), _theory(2, 16, 2), 0.03), _FASTER),
        ("OVER-ROTATION TRAP: k = 3, the single-solution recipe, drops back "
         "to about 0.33, worse than the matched k = 2",
         lambda: _close(good(m3), _theory(2, 16, 3), 0.04)
                 and good(m3) < good(m2), _OVER),
    ]
    _run(tests, "Exercise 35.5")


# ----------------------------------------------------------------------
def check35_6(grover_search):
    """Exercise 35.6 (finale) - the whole search end to end (sections
    35.6, 35.8). Returns (best_string, success_fraction, queries)."""
    _SHAPE = ("return the 3-tuple (best_string, success_fraction, queries) "
              ", the most frequent outcome, its share of the shots, and the "
              "number of oracle queries used")
    _FIND = ("the most frequent outcome must BE the marked string. If it is "
             "not, the iteration count is wrong or the oracle is marking "
             "the wrong bit pattern")
    _K = ("the query count is k = floor((pi/4) sqrt N): 2 for n = 3, 3 for "
          "n = 4, 4 for n = 5. Each iterate is exactly one oracle query, "
          "which is what makes the cost O(sqrt N)")
    _FLOOR = ("section 35.6 guarantees the single-run success never drops "
              "below 1/2. A value under that means the count overshot")
    _SQRT = ("the query count must grow like sqrt(N), not like N. Doubling "
             "n roughly doubles the count rather than squaring it")
    _ANY = ("the marked string is an argument, so the search must work for "
            "any of them, including 0 and the all-ones string, which are "
            "where an X-sandwich bug usually shows up")

    CASES = {(3, 5): 2, (3, 0): 2, (3, 7): 2, (4, 11): 3, (5, 20): 4}
    calls = {k: _memo_call(grover_search, k[0], k[1], 8000) for k in CASES}

    def t(k):
        b, p, q = _triple(calls[k]())
        return int(b), float(p), int(q)

    tests = [
        ("returns a 3-tuple (best_string, success_fraction, queries)",
         lambda: len(t((3, 5))) == 3, _SHAPE),
        ("FIND TRAP: the most frequent outcome is the marked string, on "
         "every case",
         lambda: all(t(k)[0] == k[1] for k in CASES), _FIND),
        ("EDGE CASES: it also works for marked = 0 and for the all-ones "
         "string",
         lambda: t((3, 0))[0] == 0 and t((3, 7))[0] == 7, _ANY),
        ("QUERY-COUNT TRAP: the count is floor((pi/4) sqrt N), 2, 3 and 4 "
         "for n = 3, 4, 5",
         lambda: all(t(k)[2] == CASES[k] for k in CASES), _K),
        ("the success fraction clears the 1/2 floor everywhere, and reaches "
         "about 0.945 at n = 3 and 0.961 at n = 4",
         lambda: all(t(k)[1] >= 0.5 for k in CASES)
                 and _close(t((3, 5))[1], 0.9453, 0.03)
                 and _close(t((4, 11))[1], 0.9613, 0.03), _FLOOR),
        ("SQRT-SCALING CHECK: going from n = 3 to n = 5 quadruples the "
         "search space but only doubles the query count",
         lambda: t((5, 20))[2] <= 2 * t((3, 5))[2] and t((5, 20))[2] > t((4, 11))[2],
         _SQRT),
    ]
    _run(tests, "Exercise 35.6")
