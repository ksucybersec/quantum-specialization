"""
Auto-checkers ("the referee") for Vibe Coding 34 - Shor's Factoring
Algorithm. Students run these to verify their AI-generated code. Each
checker prints pass/fail per test with hints, and never raises on student
mistakes.

This module splits its tools deliberately. Exercises 34.2 and 34.3 build
real circuits and run them on a local AerSimulator, using N = 15 because
multiplication by 2 modulo 15 is literally a cyclic bit rotation -- three
swaps, no arithmetic circuit -- which is the only modulus small enough to
build honestly at teaching scale. Exercises 34.1, 34.4, 34.5 and 34.6 are
the classical number theory that wraps around the quantum step, and they
use plain Python, which is exactly where that work happens in the real
algorithm too.

Shared conventions:
  * The control register is qubits 0 .. m-1 and the 4-qubit target sits on
    qubits m .. m+3, prepared in |1>. Only the control register is measured.
  * Counts are keyed by the INTEGER outcome. The QFT ends with a wire
    reversal, so int(key, 2) is already the integer y.
  * The order cycle starts at a^0 = 1 and stops just before returning to 1,
    so its LENGTH is the order.
  * A recovered denominator DIVIDES the order; only the least common
    multiple of several runs is the order itself.
"""
from math import gcd
import numpy as np

MOD15_TABLE = {a: {x: (15 if x == 15 else (a * x) % 15) for x in range(16)}
               for a in (2, 4, 8)}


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


def _int(x):
    arr = np.asarray(x).ravel()
    if arr.size != 1:
        raise ValueError(f"expected a single integer, got shape {arr.shape}")
    return int(arr[0])


def _pair(x):
    if not isinstance(x, (tuple, list)) or len(x) != 2:
        raise ValueError("expected a 2-tuple, got %r" % (x,))
    return x[0], x[1]


def _quad(x):
    if not isinstance(x, (tuple, list)) or len(x) != 4:
        raise ValueError("expected a 4-tuple, got %r" % (x,))
    return tuple(x)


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


def _table(x):
    if not isinstance(x, dict):
        raise ValueError("expected a dict, got %s" % type(x).__name__)
    return {int(k): int(v) for k, v in x.items()}


# ----------------------------------------------------------------------
def check34_1(order_and_cycle):
    """Exercise 34.1 - the multiplicative order (section 34.1). Returns
    (r, cycle) with cycle = [a^0, a^1, ..., a^{r-1}] mod N."""
    _SHAPE = ("return the 2-tuple (r, cycle) where cycle is the list of "
              "distinct powers starting at a^0 = 1")
    _START = ("the cycle starts at a^0 = 1, not at a^1. Its LENGTH is then "
              "exactly the order, with no off-by-one correction needed")
    _COPRIME = ("when gcd(a, N) > 1 the order does not exist, no power of a "
                "ever returns to 1. Return (None, []) rather than looping "
                "forever or returning a wrong number")
    _DIVIDES = ("Euler's theorem forces the order to divide phi(N). If yours "
                "does not, you are counting steps rather than distinct powers")
    _ONE = "a = 1 has order 1, with the single-element cycle [1]"

    calls = {k: _memo_call(order_and_cycle, *k)
             for k in ((2, 21), (2, 15), (4, 21), (3, 21), (1, 21), (8, 15))}

    def rc(k):
        return _pair(calls[k]())

    def phi(N):
        return sum(1 for x in range(1, N) if gcd(x, N) == 1)

    tests = [
        ("returns a 2-tuple (r, cycle)",
         lambda: len(rc((2, 21))) == 2, _SHAPE),
        ("order of 2 modulo 21 is 6, with cycle [1, 2, 4, 8, 16, 11]",
         lambda: _int(rc((2, 21))[0]) == 6
                 and list(rc((2, 21))[1]) == [1, 2, 4, 8, 16, 11], _START),
        ("START-AT-ONE TRAP: the cycle begins with 1 and its length is the "
         "order, on every case",
         lambda: all(list(rc(k)[1])[0] == 1 and len(rc(k)[1]) == _int(rc(k)[0])
                     for k in ((2, 21), (2, 15), (4, 21), (8, 15))), _START),
        ("COPRIME TRAP: gcd(3, 21) = 3, so there is no order, (None, [])",
         lambda: rc((3, 21))[0] is None and list(rc((3, 21))[1]) == [], _COPRIME),
        ("order of 2 modulo 15 is 4 and of 4 modulo 21 is 3",
         lambda: _int(rc((2, 15))[0]) == 4 and _int(rc((4, 21))[0]) == 3,
         _DIVIDES),
        ("IDENTITY CASE: a = 1 has order 1, and every order divides phi(N)",
         lambda: _int(rc((1, 21))[0]) == 1 and list(rc((1, 21))[1]) == [1]
                 and all(phi(k[1]) % _int(rc(k)[0]) == 0
                         for k in ((2, 21), (2, 15), (4, 21), (8, 15))), _ONE),
    ]
    _run(tests, "Exercise 34.1")


# ----------------------------------------------------------------------
def check34_2(modmul15_table):
    """Exercise 34.2 - the multiply-by-a circuit on Z_15 (section 34.2).
    Returns {x: a*x mod 15} read off the simulator."""
    _SHAPE = ("return a dict covering all 16 basis states of the 4-qubit "
              "register, keyed by the input integer")
    _ROT = ("doubling modulo 15 is a cyclic LEFT rotation of the four bits, "
            "because 2^4 = 16 = 1 (mod 15). Multiplying by a = 2^t is t "
            "rotations; rotating the wrong way computes division by 2 instead")
    _PERM = ("the map is a permutation of all 16 basis states, that is what "
             "makes it unitary, and it is the module 32 condition "
             "gcd(a, 15) = 1 doing the work")
    _PAD = ("x = 15 is the padding state. The lecture fixes M_a to the "
            "identity there, and the rotation gives exactly that: 1111 "
            "rotates to 1111")
    _POWERS = ("a = 4 must be the square of the a = 2 map and a = 8 the cube. "
               "If they are not, your rotation count is off")

    calls = {a: _memo_call(modmul15_table, a, 1) for a in (2, 4, 8)}

    def t(a):
        return _table(calls[a]())

    tests = [
        ("returns a dict over all 16 basis states",
         lambda: len(t(2)) == 16, _SHAPE),
        ("ROTATION TRAP: a = 2 matches x -> 2x mod 15 on every input",
         lambda: t(2) == MOD15_TABLE[2], _ROT),
        ("a = 4 and a = 8 match their tables too",
         lambda: t(4) == MOD15_TABLE[4] and t(8) == MOD15_TABLE[8], _ROT),
        ("PERMUTATION CHECK: each table hits all 16 outputs exactly once",
         lambda: all(sorted(t(a).values()) == list(range(16))
                     for a in (2, 4, 8)), _PERM),
        ("PADDING TRAP: x = 15 maps to itself, since M_a is the identity "
         "outside Z_N",
         lambda: all(t(a)[15] == 15 for a in (2, 4, 8)), _PAD),
        ("COMPOSITION CHECK: applying the a = 2 map twice gives the a = 4 "
         "map, and three times gives a = 8",
         lambda: all(t(2)[t(2)[x]] == t(4)[x] and t(2)[t(4)[x]] == t(8)[x]
                     for x in range(16)), _POWERS),
    ]
    _run(tests, "Exercise 34.2")


# ----------------------------------------------------------------------
def check34_3(order_finding_counts):
    """Exercise 34.3 - order finding on Z_15 (sections 34.3, 34.4).
    Returns {integer outcome: count} over the m control qubits."""
    _SHAPE = ("return {integer outcome: count} over the CONTROL register "
              "only; the 4-qubit target is discarded")
    _MULT = ("with order r the outcomes concentrate on the r multiples of "
             "2^m / r, one per eigenphase j/r. For a = 2 (r = 4) with m = 4 "
             "that is exactly {0, 4, 8, 12}")
    _UNIFORM = ("the r peaks are equally likely, because |1> is the UNIFORM "
                "superposition of the r eigenvectors. A lopsided "
                "distribution means the target was not prepared in |1>")
    _TARGET = ("prepare the target register in |1>, not |0>. Starting at |0> "
               "makes the multiplication a no-op (0 is a fixed point) and "
               "every shot reads 0")
    _ORDER2 = ("a = 4 has order 2 modulo 15, so only two outcomes survive: "
               "0 and 2^m / 2. Getting four peaks means the controlled "
               "powers are applying the wrong multiplier")
    _SCALE = ("the peak positions scale with m: at m = 5 the r = 4 case "
              "peaks at {0, 8, 16, 24}, not at {0, 4, 8, 12}")

    c2 = _memo_call(order_finding_counts, 2, 4, 4000)
    c4 = _memo_call(order_finding_counts, 4, 4, 4000)
    c8 = _memo_call(order_finding_counts, 8, 4, 4000)
    c25 = _memo_call(order_finding_counts, 2, 5, 4000)

    def keys(call, cut=0.05):
        d = _counts(call())
        tot = sum(d.values())
        return sorted(k for k, v in d.items() if v / tot > cut)

    tests = [
        ("returns a counts dict summing to the shot count",
         lambda: sum(_counts(c2().copy()).values()) == 4000, _SHAPE),
        ("MULTIPLES TRAP: a = 2 (order 4) with m = 4 gives exactly the "
         "outcomes {0, 4, 8, 12}",
         lambda: keys(c2) == [0, 4, 8, 12], _MULT),
        ("TARGET-STATE TRAP: those four peaks are equally likely, about "
         "1/4 each",
         lambda: all(0.18 <= v / sum(_counts(c2()).values()) <= 0.32
                     for v in _counts(c2()).values()), _TARGET),
        ("ORDER-2 CASE: a = 4 has order 2, so only {0, 8} survive",
         lambda: keys(c4) == [0, 8], _ORDER2),
        ("a = 8 also has order 4, giving {0, 4, 8, 12} again",
         lambda: keys(c8) == [0, 4, 8, 12], _MULT),
        ("PRECISION SCALING: at m = 5 the same a = 2 case peaks at "
         "{0, 8, 16, 24}",
         lambda: keys(c25) == [0, 8, 16, 24], _SCALE),
    ]
    _run(tests, "Exercise 34.3")


# ----------------------------------------------------------------------
def check34_4(convergent_denominator):
    """Exercise 34.4 - continued fractions (section 34.6). Returns the
    denominator of the unique low-denominator convergent of y/2^m."""
    _SHAPE = "return a single positive integer, the denominator"
    _LOWEST = ("the answer is the denominator in LOWEST terms. y = 341 with "
               "m = 10 and N = 21 approximates 2/6, which reduces to 1/3, so "
               "the answer is 3, not 6, and certainly not 1024")
    _BOUND = ("only convergents with denominator BELOW N are admissible. "
              "Without that cutoff the algorithm walks all the way to "
              "y/2^m itself and returns 2^m or a large divisor of it")
    _TOL = ("keep the last convergent within 1/(2 N^2) of y/2^m. That "
            "tolerance is exactly what the uniqueness fact of section 34.6 "
            "needs, and it is why m = 2n bits were required")
    _ZERO = ("y = 0 is a legal readout. It represents the eigenphase 0/r, "
             "the fraction 0/1, so the denominator is 1, useless but not an "
             "error")
    _DIV = ("every recovered denominator must DIVIDE the true order. If one "
            "does not, the convergent you kept is not k/r")

    CASES = {(853, 10, 21): 6, (171, 10, 21): 6, (341, 10, 21): 3,
             (683, 10, 21): 3, (512, 10, 21): 2, (0, 10, 21): 1}
    calls = {k: _memo_call(convergent_denominator, *k) for k in CASES}

    def d(k):
        return _int(calls[k]())

    tests = [
        ("returns a positive integer",
         lambda: d((853, 10, 21)) >= 1, _SHAPE),
        ("DENOMINATOR-BOUND TRAP: y = 853 and y = 171 recover 6, not 1024, "
         "only convergents with denominator below N are admissible",
         lambda: d((853, 10, 21)) == 6 and d((171, 10, 21)) == 6, _BOUND),
        ("LOWEST-TERMS TRAP: y = 341 recovers 3, not 6, 2/6 reduces",
         lambda: d((341, 10, 21)) == 3 and d((683, 10, 21)) == 3, _LOWEST),
        ("y = 512 is exactly 1/2, so it recovers 2 with no approximation "
         "needed",
         lambda: d((512, 10, 21)) == 2, _TOL),
        ("ZERO CASE: y = 0 recovers the denominator 1",
         lambda: d((0, 10, 21)) == 1, _ZERO),
        ("every recovered denominator divides the true order 6",
         lambda: all(6 % d(k) == 0 for k in CASES), _DIV),
    ]
    _run(tests, "Exercise 34.4")


# ----------------------------------------------------------------------
def check34_5(order_from_runs):
    """Exercise 34.5 - combining several runs (section 34.6.1). Returns the
    least common multiple of the recovered denominators."""
    _SHAPE = "return a single positive integer, the recovered order"
    _LCM = ("combine the denominators with the LEAST COMMON MULTIPLE, not "
            "the maximum. Runs giving 3 and 2 combine to 6; taking the "
            "maximum would report 3 and you would never notice, because 3 "
            "is a perfectly plausible order")
    _ONE = ("a run returning y = 0 contributes the denominator 1, which is "
            "harmless: lcm with 1 changes nothing. It must not reset the "
            "answer or be treated as an error")
    _LUCKY = ("a single index coprime to r recovers the order on its own, "
              "y = 853 gives 6 immediately")
    _STUCK = ("two runs that both reduce to the same divisor leave you "
              "stuck there. Runs giving 3 and 3 combine to 3, not 6, and "
              "the correct response is to keep sampling")
    _EMPTY = ("an empty list of runs means no information at all, so the "
              "answer is 1, the lcm of nothing")

    CASES = {(tuple([853]), 10, 21): 6, (tuple([341, 512]), 10, 21): 6,
             (tuple([341, 683]), 10, 21): 3, (tuple([0]), 10, 21): 1,
             (tuple([0, 853]), 10, 21): 6, (tuple([512, 341, 0]), 10, 21): 6,
             (tuple([]), 10, 21): 1}
    calls = {k: _memo_call(order_from_runs, list(k[0]), k[1], k[2])
             for k in CASES}

    def r(k):
        return _int(calls[k]())

    tests = [
        ("returns a positive integer",
         lambda: r((tuple([853]), 10, 21)) >= 1, _SHAPE),
        ("LUCKY CASE: a single run at y = 853 recovers the order 6",
         lambda: r((tuple([853]), 10, 21)) == 6, _LUCKY),
        ("LCM TRAP: runs giving denominators 3 and 2 combine to 6, not 3",
         lambda: r((tuple([341, 512]), 10, 21)) == 6, _LCM),
        ("STUCK CASE: two runs that both reduce to 3 stay at 3",
         lambda: r((tuple([341, 683]), 10, 21)) == 3, _STUCK),
        ("ZERO-RUN CASE: y = 0 contributes 1 and does not spoil the "
         "combination",
         lambda: r((tuple([0]), 10, 21)) == 1
                 and r((tuple([0, 853]), 10, 21)) == 6
                 and r((tuple([512, 341, 0]), 10, 21)) == 6, _ONE),
        ("EMPTY CASE: no runs at all gives 1",
         lambda: r((tuple([]), 10, 21)) == 1, _EMPTY),
    ]
    _run(tests, "Exercise 34.5")


# ----------------------------------------------------------------------
def check34_6(shor_trial):
    """Exercise 34.6 (finale) - one pass of the factoring loop (section
    34.7). Returns (status, r, factor, cofactor)."""
    _SHAPE = ("return the 4-tuple (status, r, factor, cofactor) with status "
              "one of 'lucky', 'split', 'odd-order', 'minus-one'")
    _LUCKY = ("check gcd(a, N) FIRST. When it exceeds 1 you already have a "
              "factor and no order finding is needed, that branch is a win, "
              "not a failure, and the order is not even defined there")
    _ODD = ("an odd order means r/2 is not an integer, so the difference of "
            "squares does not apply. a = 4 modulo 21 has order 3")
    _MINUS = ("when a^(r/2) = -1 mod N, the modulus divides a^(r/2) + 1 and "
              "gcd(a^(r/2) - 1, N) is 1, a trivial factor, so the trial "
              "fails. a = 5 modulo 21 gives 5^3 = 125 = 20 = -1")
    _SPLIT = ("the factor is gcd(a^(r/2) - 1, N) and the cofactor is N over "
              "it. For a = 2 modulo 21 that is gcd(7, 21) = 7 and 3")
    _PROD = "on a successful split the two factors must multiply back to N"

    CASES = ((2, 21), (5, 21), (6, 21), (4, 21), (20, 21), (10, 21),
             (2, 15), (14, 15), (11, 15))
    calls = {k: _memo_call(shor_trial, *k) for k in CASES}

    def q(k):
        s, r, f, c = _quad(calls[k]())
        return (str(s), r, f, c)

    tests = [
        ("returns a 4-tuple (status, r, factor, cofactor)",
         lambda: len(q((2, 21))) == 4, _SHAPE),
        ("SPLIT CASE: a = 2 modulo 21 has order 6 and splits into 7 and 3",
         lambda: q((2, 21))[0] == "split" and _int(q((2, 21))[1]) == 6
                 and {_int(q((2, 21))[2]), _int(q((2, 21))[3])} == {3, 7},
         _SPLIT),
        ("LUCKY TRAP: a = 6 shares a factor with 21, so the trial short-cuts "
         "before any order finding",
         lambda: q((6, 21))[0] == "lucky"
                 and {_int(q((6, 21))[2]), _int(q((6, 21))[3])} == {3, 7},
         _LUCKY),
        ("ODD-ORDER TRAP: a = 4 modulo 21 has order 3, which is odd",
         lambda: q((4, 21))[0] == "odd-order" and _int(q((4, 21))[1]) == 3,
         _ODD),
        ("MINUS-ONE TRAP: a = 5 modulo 21 and a = 14 modulo 15 both hit "
         "a^(r/2) = -1",
         lambda: q((5, 21))[0] == "minus-one" and q((14, 15))[0] == "minus-one"
                 and q((20, 21))[0] == "minus-one", _MINUS),
        ("every successful split multiplies back to N, across both moduli",
         lambda: all(_int(q(k)[2]) * _int(q(k)[3]) == k[1]
                     and 1 < _int(q(k)[2]) < k[1]
                     for k in CASES if q(k)[0] in ("split", "lucky")), _PROD),
    ]
    _run(tests, "Exercise 34.6")
