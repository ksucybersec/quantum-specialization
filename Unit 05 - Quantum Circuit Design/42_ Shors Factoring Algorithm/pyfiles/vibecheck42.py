"""
Auto-checkers ("the referee") for Vibe Coding 42 - Shor's Factoring Algorithm.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, and never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs, so
they run on pure NumPy internally and never need qiskit or Aer themselves -
even though Exercise 42.2's student code builds a twelve-qubit circuit and runs
it on a local AerSimulator.

Shared conventions every exercise here follows:
  * N = 15 is the only modulus small enough to simulate: n = 4 bottom qubits,
    m = 2n = 8 top qubits, 2^12 = 4096 amplitudes. N = 371 would need m = 18
    and a 134-million-amplitude joint state, so every N = 247 and N = 371 claim
    in this set is computed classically (plain Python / NumPy), never simulated.
  * The top register holds x, the bottom register holds a^x Mod N. Top qubit j
    carries the 2^j-weight bit of x; bottom qubit i carries the 2^i-weight bit
    of y. Exercises return plain Python ints, so a bit-order slip shows up as a
    scrambled arithmetic progression rather than as a reversed string.
  * "Period" always means r = the SMALLEST r >= 1 with a^r = 1 Mod N. Zero is
    not a period, and neither is the index at which the table first repeats.
  * The four branch names are exactly "gcd_exit", "odd", "minus_one" and
    "factored" (sections 42.9.1 to 42.9.3).
  * get_counts() omits zero-count outcomes entirely - a missing key means zero,
    not an error.

Tolerances: Exercises 42.1, 42.4, 42.5 and 42.6 are exact integer arithmetic
and are graded exactly. Exercise 42.3's probabilities are 0.5, 0.25 or 0.125 by
construction and are graded to +-0.01; its amplitudes are graded to 1e-6
because they are computed, not sampled. Exercise 42.2 is the only shot-based
one, and it is graded on WHICH outcomes appear rather than on how often: at
20,000 shots each of the 256 index/value pairs is expected about 78 times, so
"did it appear at all" needs no statistical tolerance.
"""
import math
import time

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


def _memo_call(fn, *args, **kwargs):
    """Call fn(*args) exactly once and cache the outcome, so several tests can
    share one (possibly expensive, shot-based) result without re-running the
    simulation - but a raising fn still raises on every access, so _run's
    per-test hint-and-continue path fires normally for each test."""
    cache = {}

    def call():
        if "exc" in cache:
            raise cache["exc"]
        if "val" not in cache:
            try:
                cache["val"] = fn(*args, **kwargs)
            except Exception as e:
                cache["exc"] = e
                raise
        return cache["val"]
    return call


def _scalar(x):
    """Normalize a single-number return to a plain float."""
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


def _counts(x):
    """Normalize a counts dict: string keys, int values, spaces stripped."""
    if not isinstance(x, dict):
        raise ValueError("expected a counts dict, got %s" % type(x).__name__)
    out = {}
    for k, v in x.items():
        key = k if isinstance(k, str) else format(int(k), "b")
        out[str(key).replace(" ", "")] = int(v)
    return out


def _frac(counts, key):
    """Fraction of shots on `key`, tolerating a missing zero-count key."""
    total = sum(counts.values())
    if total == 0:
        raise ValueError("counts dict is empty")
    return counts.get(key, 0) / total


def _bits(x, n=2):
    return format(int(x), f"0{n}b")


# ----------------------------------------------------------------------
# module-42 normalizers and reference number theory
# ----------------------------------------------------------------------
def _ints(x):
    """Normalize a sequence of integers (list/tuple/ndarray) to a list of int."""
    arr = np.asarray(x).ravel()
    return [int(round(float(v))) for v in arr]


def _intkey_dict(x):
    """Normalize {int-ish key: sequence of ints} to {int: sorted list of int}."""
    if not isinstance(x, dict):
        raise ValueError("expected a dict, got %s" % type(x).__name__)
    return {int(k): sorted(_ints(v)) for k, v in x.items()}


def _strval_dict(x):
    """Normalize {int-ish key: string value} to {int: str}."""
    if not isinstance(x, dict):
        raise ValueError("expected a dict, got %s" % type(x).__name__)
    return {int(k): str(v) for k, v in x.items()}


def _progression(xs):
    """Return (t0, step) if xs is an arithmetic progression of length >= 2,
    otherwise None."""
    xs = sorted(int(v) for v in xs)
    if len(xs) < 2:
        return None
    step = xs[1] - xs[0]
    if step <= 0 or any(b - a != step for a, b in zip(xs, xs[1:])):
        return None
    return xs[0], step


def _peaklist(x):
    """Normalize a sequence of (position, probability) pairs."""
    return sorted((int(j), float(p)) for j, p in x)


def _order(a, N):
    """Reference period: the smallest r >= 1 with a^r = 1 Mod N."""
    a, N = int(a), int(N)
    r, value = 1, a % N
    while value != 1:
        value = (value * a) % N
        r += 1
        if r > N:
            raise ValueError("no period - a and N are not co-prime")
    return r


def _branch(a, N):
    """Reference branch name for a given (a, N), Step 2 tested first."""
    g = math.gcd(int(a), int(N))
    if g != 1:
        return "gcd_exit"
    r = _order(a, N)
    if r % 2:
        return "odd"
    return "minus_one" if pow(int(a), r // 2, int(N)) == int(N) - 1 else "factored"


BRANCH_NAMES = ("gcd_exit", "odd", "minus_one", "factored")


# ======================================================================
def check42_1(mod_exp_table, period_of, digits_of_power):
    """Exercise 42.1 - modular exponentiation by iterated reduction, the period
    of f_{a,N}, and the size of the integer you must never build (sections
    42.2, 42.3.2 to 42.3.4)."""
    _OFFONE = ("OFF BY ONE: the table runs x = 0, 1, ..., xmax inclusive, so it "
               "holds xmax + 1 entries and entry 0 is a^0 Mod N = 1. Starting "
               "at x = 1 shifts every value one place and quietly changes the "
               "offset of the progression you will build in Exercise 42.2")
    _REDUCE = ("some entry came out >= N. Equation (6.157) makes every step "
               "((previous Mod N) * a) Mod N, so nothing in the table can ever "
               "reach N, a larger value means the reduction was applied only "
               "at the end, or not at all")
    _PERIOD = ("the period r is the SMALLEST r >= 1 with a^r = 1 Mod N. "
               "Searching from r = 0 returns 0, because a^0 = 1 always; "
               "reporting the index of the second 1 minus one is off by one in "
               "the other direction (section 42.3.2)")
    _BLOWUP = ("BLOWUP: the table took seconds rather than milliseconds, which "
               "is the signature of computing a^x first and reducing "
               "afterwards. Section 42.3.3: reduce at every step and no "
               "intermediate ever exceeds N")
    _DIGITS = ("count the digits with logarithms: floor(x * log10(a)) + 1. "
               "len(str(a ** x)) raises ValueError above 4300 digits, Python "
               "itself enforces section 42.3.3's warning. Mind the + 1: 10^3 "
               "has four digits, not three")

    t13 = _memo_call(mod_exp_table, 13, 15, 12)
    t24 = _memo_call(mod_exp_table, 24, 371, 8)
    t7 = _memo_call(mod_exp_table, 7, 247, 12)

    def timed_big():
        start = time.time()
        table = _ints(mod_exp_table(24, 371, 30000))
        return time.time() - start, table

    big = _memo_call(timed_big)

    tests = [
        ("OFF-BY-ONE TRAP: the table has xmax + 1 entries and reads "
         "1, 13, 4, 7, 1, ... (equation 6.153)",
         lambda: _ints(t13()) == [1, 13, 4, 7, 1, 13, 4, 7, 1, 13, 4, 7, 1],
         _OFFONE),
        ("REDUCTION TRAP: f_24,371 reads 1, 24, 205, 97, 102, ... and never "
         "reaches N (equation 6.157)",
         lambda: _ints(t24()) == [1, 24, 205, 97, 102, 222, 134, 248, 16]
                 and max(_ints(t24())) < 371, _REDUCE),
        ("f_7,247 returns to 1 at x = 12 and nowhere earlier",
         lambda: _ints(t7()) == [1, 7, 49, 96, 178, 11, 77, 45, 68, 229, 121,
                                 106, 1], _REDUCE),
        ("BLOWUP TRAP: 30,001 values of f_24,371 come back in well under a "
         "second, all of them below 371",
         lambda: big()[0] < 3.0 and max(big()[1]) < 371
                 and big()[1][30000] == pow(24, 30000, 371), _BLOWUP),
        ("PERIOD OFF-BY-ONE TRAP: a = 13, 2, 4 at N = 15 give r = 4, 4, 2, "
         "never 0, never 5",
         lambda: [int(period_of(a, 15)) for a in (13, 2, 4)] == [4, 4, 2],
         _PERIOD),
        ("the book's periods come out right: 156, 26, 78 at N = 371 and "
         "36, 18, 18, 12, 9 at N = 247",
         lambda: [int(period_of(a, 371)) for a in (2, 6, 24)] == [156, 26, 78]
                 and [int(period_of(a, 247)) for a in (2, 17, 23, 7, 9)]
                 == [36, 18, 18, 12, 9], _PERIOD),
        ("every reported r satisfies a^r = 1 Mod N while a^(r-1) does not "
         "(equation 6.161)",
         lambda: all(pow(a, int(period_of(a, N)), N) == 1
                     and pow(a, int(period_of(a, N)) - 1, N) != 1
                     for a, N in [(13, 15), (2, 371), (7, 247), (9, 247),
                                  (24, 371)]), _PERIOD),
        ("DIGIT TRAP: 24^39 has 54 decimal digits, 2^10 has 4, and 24^262143 "
         "has 361,813, counted, not built",
         lambda: [int(digits_of_power(a, x))
                  for a, x in ((24, 39), (2, 10), (24, 262143))]
                 == [54, 4, 361813], _DIGITS),
    ]
    _run(tests, "Exercise 42.1")


# ======================================================================
def check42_2(bottom_conditioned_tops):
    """Exercise 42.2 - the period-finding circuit at N = 15, run on Aer.
    Returns {bottom value y: sorted list of the distinct top values x seen
    alongside it} (sections 42.4.2, 42.5.1)."""
    _SHAPE = ("return a dict mapping each measured bottom value y (an int) to "
              "the sorted list of distinct top values x (ints) that appeared "
              "with it")
    _ORBIT = ("the bottom register can only ever read a value in the orbit of "
              "a. For a = 13, N = 15 that is exactly {1, 13, 4, 7}, the four "
              "values of equation (6.153). Anything else means the bottom "
              "register was not preset to |1> before the controlled "
              "multiplications, or a^(2^j) was not squared between blocks")
    _COUNT = ("each possible bottom reading should be accompanied by "
              "floor(2^m / r) top values, 64 of them for m = 8, r = 4 "
              "(equation 6.177). Fewer means shots are being dropped; more "
              "means the top values are not grouped by bottom reading")
    _PROG = ("BIT ORDER: the surviving top values must form an arithmetic "
             "progression of common difference r (equation 6.178). No constant "
             "spacing is the signature of reading the top register's bits in "
             "the opposite order, measure top qubit j into classical bit j of "
             "the top classical register and parse that register's own "
             "substring, or reverse the string before int(..., 2)")
    _OFFSET = ("the offset t0 is the smallest x with a^x = y Mod N, so y = 1 "
               "comes with t0 = 0, y = 13 with t0 = 1, y = 4 with t0 = 2 and "
               "y = 7 with t0 = 3 (section 42.5.1). Identical offsets for all "
               "four readings mean the two registers were never entangled")
    _GENERIC = ("the same code has to work for another a and another m. a = 4 "
                "has period 2, so m = 6 gives two bottom readings with 32 top "
                "values each, spaced 2 apart")

    c13 = _memo_call(bottom_conditioned_tops, 13, 8, 20000)
    c2 = _memo_call(bottom_conditioned_tops, 2, 8, 20000)
    c4 = _memo_call(bottom_conditioned_tops, 4, 6, 8000)

    def d(call):
        return _intkey_dict(call())

    tests = [
        ("returns a dict of bottom readings to lists of top values",
         lambda: len(d(c13)) > 0
                 and all(isinstance(v, list) for v in d(c13).values()), _SHAPE),
        ("ORBIT TRAP: the four bottom readings are exactly 1, 4, 7 and 13",
         lambda: sorted(d(c13)) == [1, 4, 7, 13], _ORBIT),
        ("each reading leaves floor(2^8 / 4) = 64 top values standing",
         lambda: all(len(v) == 64 for v in d(c13).values()), _COUNT),
        ("PROGRESSION TRAP: every surviving set is an arithmetic progression of "
         "common difference r = 4",
         lambda: all(_progression(v) is not None and _progression(v)[1] == 4
                     for v in d(c13).values()), _PROG),
        ("OFFSET TRAP: the four offsets are 0, 1, 2, 3 and each matches "
         "13^t0 Mod 15",
         lambda: [_progression(d(c13)[y])[0] for y in (1, 13, 4, 7)]
                 == [0, 1, 2, 3], _OFFSET),
        ("a = 2 gives the same picture with readings 1, 2, 4, 8 and offsets "
         "0, 1, 2, 3",
         lambda: sorted(d(c2)) == [1, 2, 4, 8]
                 and all(_progression(v)[1] == 4 for v in d(c2).values())
                 and [_progression(d(c2)[y])[0] for y in (1, 2, 4, 8)]
                 == [0, 1, 2, 3], _ORBIT),
        ("GENERIC TRAP: a = 4 at m = 6 gives two readings of 32 values spaced "
         "2 apart",
         lambda: sorted(d(c4)) == [1, 4]
                 and all(len(v) == 32 and _progression(v)[1] == 2
                         for v in d(c4).values()), _GENERIC),
    ]
    _run(tests, "Exercise 42.2")


# ======================================================================
def check42_3(comb_state, dft_dagger, offset_sweep):
    """Exercise 42.3 - what DFT-dagger does to a periodic comb (section
    42.6.4): the period r becomes a spacing of 2^m / r, and the offset
    disappears."""
    _NORM = ("comb_state must be a unit vector of length 2^m, equal amplitudes "
             "on x = t0, t0 + r, t0 + 2r, ... and zero elsewhere. Normalise by "
             "the number of surviving terms you actually placed, not by a "
             "hard-coded floor(2^m / r), where r does not divide 2^m those "
             "differ, which is the imprecision section 42.5.2 flags")
    _SPACING = ("the peaks after DFT-dagger sit at multiples of 2^m / r, not at "
                "multiples of r. For r = 4, m = 8 that is 0, 64, 128, 192 and "
                "nothing else (section 42.6.4). Peaks at 0, 4, 8, ... mean the "
                "transform was never applied")
    _SQUARE = ("UNSQUARED: a probability is |amplitude|^2. Each of the four "
               "peaks has amplitude 1/2 and probability 1/4. Reporting 0.5 "
               "means the modulus was reported in place of its square")
    _CONJ = ("SIGN OF THE EXPONENT: DFT-dagger[j,k] = omega^(-jk)/sqrt(M), with "
             "a MINUS in the exponent (equation 6.186). With t0 = 1, r = 4, "
             "m = 8 the amplitude at x = 64 is -0.5i; the forward DFT gives "
             "+0.5i. The probabilities are identical either way, which is "
             "exactly why this bug survives testing")
    _SHAPE = ("offset_sweep(r, m) returns {t0: [(x, probability), ...]} for "
              "t0 = 0, 1, ..., r - 1, listing every x whose probability exceeds "
              "1e-9, sorted by x")
    _OFFSET = ("THE LOAD-BEARING CLAIM: all r offsets must give the SAME "
               "probability distribution. The offset is pushed into a phase and "
               "the Born rule discards phases (section 42.6.4). Distributions "
               "that differ usually mean abs() was taken before the transform, "
               "or the peaks were re-sorted by height instead of by position")

    v34 = _memo_call(comb_state, 3, 4, 8)
    v04 = _memo_call(comb_state, 0, 4, 8)
    v14 = _memo_call(comb_state, 1, 4, 8)
    s4 = _memo_call(offset_sweep, 4, 8)
    s8 = _memo_call(offset_sweep, 8, 8)
    s2 = _memo_call(offset_sweep, 2, 6)

    def vec(call):
        return np.asarray(call(), dtype=complex).ravel()

    def after(call):
        return np.asarray(dft_dagger(call()), dtype=complex).ravel()

    def probs(call):
        p = np.abs(after(call)) ** 2
        return sorted((int(j), float(p[j])) for j in np.nonzero(p > 1e-9)[0])

    def sweep(call):
        out = call()
        if not isinstance(out, dict):
            raise ValueError("expected a dict keyed by offset")
        return {int(k): _peaklist(v) for k, v in out.items()}

    def sig(call, t0):
        return tuple(round(p, 8) for _, p in sweep(call)[t0])

    tests = [
        ("comb_state(3, 4, 8) is a unit vector of length 256 with 64 equal "
         "spikes at 3, 7, 11, ...",
         lambda: len(vec(v34)) == 256
                 and abs(float(np.linalg.norm(vec(v34))) - 1.0) < 1e-9
                 and _progression(np.nonzero(np.abs(vec(v34)) > 1e-12)[0])
                 == (3, 4), _NORM),
        ("SPACING TRAP: after DFT-dagger exactly four peaks survive, at "
         "0, 64, 128, 192, spacing 2^m/r, not r",
         lambda: [j for j, _ in probs(v34)] == [0, 64, 128, 192], _SPACING),
        ("UNSQUARED TRAP: each peak carries probability 0.25, and they sum to 1",
         lambda: all(abs(p - 0.25) < 0.01 for _, p in probs(v34))
                 and abs(sum(p for _, p in probs(v34)) - 1.0) < 0.01, _SQUARE),
        ("CONJUGATE TRAP: the amplitude at x = 64 is +0.5 for t0 = 0 and -0.5i "
         "for t0 = 1",
         lambda: abs(after(v04)[64] - 0.5) < 1e-6
                 and abs(after(v14)[64] + 0.5j) < 1e-6, _CONJ),
        ("offset_sweep(4, 8) reports all four offsets, each with four peaks",
         lambda: sorted(sweep(s4)) == [0, 1, 2, 3]
                 and all(len(v) == 4 for v in sweep(s4).values()), _SHAPE),
        ("OFFSET TRAP: all four offsets give literally the same distribution, "
         "peaks and probabilities alike",
         lambda: len({sig(s4, t) for t in range(4)}) == 1
                 and [j for j, _ in sweep(s4)[2]] == [0, 64, 128, 192],
         _OFFSET),
        ("r = 8 gives eight peaks of 0.125 spaced 32 apart, still offset-blind",
         lambda: len({sig(s8, t) for t in range(8)}) == 1
                 and [j for j, _ in sweep(s8)[5]]
                 == [0, 32, 64, 96, 128, 160, 192, 224]
                 and all(abs(p - 0.125) < 0.01 for _, p in sweep(s8)[5]),
         _SPACING),
        ("r = 2 at m = 6 gives two peaks of 0.5 at 0 and 32, for both offsets",
         lambda: len({sig(s2, t) for t in range(2)}) == 1
                 and [j for j, _ in sweep(s2)[1]] == [0, 32]
                 and all(abs(p - 0.5) < 0.01 for _, p in sweep(s2)[1]),
         _OFFSET),
    ]
    _run(tests, "Exercise 42.3")


# ======================================================================
def check42_4(factors_from_period):
    """Exercise 42.4 - the difference of squares and the two GCDs (section
    42.8). Returns (half, gcd_plus, gcd_minus, factors)."""
    _SHAPE = ("return a 4-tuple (half, gcd_plus, gcd_minus, factors): "
              "half = a^(r/2) Mod N, the two GCDs of equations (6.198) and "
              "(6.199) in that order, and the sorted list of NONTRIVIAL factors")
    _HALF = ("half is a^(r/2) reduced Mod N, equation (6.197) only means "
             "anything with the reduction in place. For a = 24, N = 371, "
             "r = 78 it is 160, the value Example 6.5.12 quotes")
    _GCD = ("gcd_plus uses half + 1 and gcd_minus uses half - 1, in that order "
            "(equations 6.198 and 6.199). Swapping them makes N = 15, a = 2 "
            "report 3 and 5 where the book reports 5 and 3")
    _ODD = ("ODD PERIOD: when r is odd, a^(r/2) is not an integer and equation "
            "(6.197) does not exist. Return no factors and half = None, do "
            "NOT floor r // 2 and carry on, which is how a wrong answer gets "
            "returned with full confidence (section 42.9.1)")
    _TRIVIAL = ("N IS NOT A FACTOR OF ITSELF: when a^(r/2) = -1 Mod N the left "
                "GCD comes out N and the right one comes out 1. Neither is a "
                "nontrivial factor, so the list must be empty. Filter with "
                "1 < d < N (section 42.9.2)")
    _BOTH = ("both nontrivial GCDs belong in the list, sorted and without "
             "duplicates: N = 247 with a = 7, r = 12 gives [13, 19]")

    def call(a, N, r):
        half, gcd_plus, gcd_minus, factors = factors_from_period(a, N, r)
        return (None if half is None else int(half),
                None if gcd_plus is None else int(gcd_plus),
                None if gcd_minus is None else int(gcd_minus),
                sorted(int(f) for f in factors))

    tests = [
        ("Example 6.5.10: a = 2, N = 15, r = 4 gives half = 4, GCDs 5 and 3, "
         "factors [3, 5]",
         lambda: call(2, 15, 4) == (4, 5, 3, [3, 5]), _SHAPE),
        ("ORDER TRAP: gcd_plus is GCD(half + 1, N) and gcd_minus is "
         "GCD(half - 1, N), not the other way round",
         lambda: call(2, 15, 4)[1:3] == (5, 3)
                 and call(11, 15, 2)[1:3] == (3, 5), _GCD),
        ("Example 6.5.12: a = 24, N = 371, r = 78 gives half = 160 and "
         "371 = 7 x 53",
         lambda: call(24, 371, 78) == (160, 7, 53, [7, 53]), _HALF),
        ("Exercise 6.5.7: a = 7, N = 247, r = 12 gives half = 77 and "
         "247 = 13 x 19",
         lambda: call(7, 247, 12) == (77, 13, 19, [13, 19]), _BOTH),
        ("MINUS-ONE TRAP: Example 6.5.11, a = 6, N = 371, r = 26 returns NO "
         "factors, its GCDs are 371 and 1",
         lambda: call(6, 371, 26) == (370, 371, 1, []), _TRIVIAL),
        ("the same trap at N = 15: a = 14, r = 2 gives GCDs 15 and 1 and an "
         "empty list",
         lambda: call(14, 15, 2) == (14, 15, 1, []), _TRIVIAL),
        ("ODD-PERIOD TRAP: a = 9, N = 247, r = 9 returns half = None and no "
         "factors",
         lambda: call(9, 247, 9) == (None, None, None, []), _ODD),
        ("across all eight test cases no returned factor is ever 1 or N",
         lambda: all(all(1 < f < N for f in call(a, N, r)[3])
                     for a, N, r in [(2, 15, 4), (13, 15, 4), (11, 15, 2),
                                     (14, 15, 2), (7, 247, 12), (24, 371, 78),
                                     (6, 371, 26), (9, 247, 9)]), _TRIVIAL),
    ]
    _run(tests, "Exercise 42.4")


# ======================================================================
def check42_5(branch_sweep, retry_fractions):
    """Exercise 42.5 - sweep every candidate a and classify which branch of the
    specification it takes (section 42.9). branch_sweep(N) -> {a: branch};
    retry_fractions(N) -> {branch: fraction among the co-prime a}."""
    _COVER = ("branch_sweep(N) classifies every a with 1 < a < N, so it has "
              "N - 2 entries keyed 2 through N - 1, and every value is one of "
              'the four names "gcd_exit", "odd", "minus_one", "factored"')
    _GCDEXIT = ("Step 2's GCD test comes FIRST, before any period is computed. "
                "a = 3 at N = 15 shares a factor with N, so no quantum work "
                "happens at all and its branch is gcd_exit (section 42.9.3). "
                "Computing a period first raises or loops, because a "
                "non-co-prime a has no period")
    _ODD = ('a = 9 at N = 247 has period 9, which is odd, so its branch is '
            '"odd" (section 42.9.1). Calling it "factored" means r % 2 was '
            "never tested")
    _MINUS = ('a = 6 at N = 371 has an even period, 26, and still fails: '
              "6^13 = 370 = -1 Mod 371, so its branch is minus_one (section "
              "42.9.2). This is the retry condition implementations forget, "
              "because everything up to it looks healthy")
    _COUNTS = ("N = 247 splits 162 factored / 26 odd / 27 minus_one / 30 "
               "gcd_exit and N = 371 splits 234 / 38 / 39 / 58. Totals that "
               "are close but not exact usually mean a = 2 or a = N - 1 fell "
               "off the end of the range")
    _DENOM = ("retry_fractions divides by the number of CO-PRIME a, not by "
              "N - 2. For N = 15 that is 7 candidates, so the factored "
              "fraction is 6/7 = 0.857, not 6/13 = 0.462, the lucky exits "
              "never reach Step 3, so they are neither successes of the "
              "quantum part nor retries of it. The three fractions must sum "
              "to 1")

    b15 = _memo_call(branch_sweep, 15)
    b247 = _memo_call(branch_sweep, 247)
    b371 = _memo_call(branch_sweep, 371)
    b21 = _memo_call(branch_sweep, 21)
    f15 = _memo_call(retry_fractions, 15)
    f247 = _memo_call(retry_fractions, 247)
    f371 = _memo_call(retry_fractions, 371)

    def d(call):
        return _strval_dict(call())

    def tally(call):
        values = list(d(call).values())
        return {b: values.count(b) for b in BRANCH_NAMES}

    def fr(call):
        out = call()
        if not isinstance(out, dict):
            raise ValueError("expected a dict of branch name -> fraction")
        return {str(k): float(v) for k, v in out.items()}

    tests = [
        ("branch_sweep(15) classifies all 13 candidates a = 2 .. 14 with legal "
         "branch names",
         lambda: sorted(d(b15)) == list(range(2, 15))
                 and set(d(b15).values()) <= set(BRANCH_NAMES), _COVER),
        ("GCD-EXIT TRAP: a = 3, 5, 6, 9, 10, 12 at N = 15 are lucky exits, not "
         "period computations",
         lambda: all(d(b15)[a] == "gcd_exit" for a in (3, 5, 6, 9, 10, 12)),
         _GCDEXIT),
        ("MINUS-ONE TRAP: a = 14 at N = 15 and a = 6 at N = 371 are both "
         "minus_one retries",
         lambda: d(b15)[14] == "minus_one" and d(b371)[6] == "minus_one",
         _MINUS),
        ("ODD-PERIOD TRAP: a = 9 at N = 247 is an odd retry, while N = 15 has "
         "no odd case at all",
         lambda: d(b247)[9] == "odd" and tally(b15)["odd"] == 0, _ODD),
        ("the N = 15 tally is 6 factored, 0 odd, 1 minus_one, 6 gcd_exit",
         lambda: tally(b15) == {"gcd_exit": 6, "odd": 0, "minus_one": 1,
                                "factored": 6}, _COUNTS),
        ("COUNT TRAP: N = 247 splits 162/26/27/30 and N = 371 splits "
         "234/38/39/58",
         lambda: tally(b247) == {"factored": 162, "odd": 26, "minus_one": 27,
                                 "gcd_exit": 30}
                 and tally(b371) == {"factored": 234, "odd": 38,
                                     "minus_one": 39, "gcd_exit": 58},
         _COUNTS),
        ("every classification agrees with an independent recomputation, for "
         "N = 21 too",
         lambda: all(d(b21)[a] == _branch(a, 21) for a in range(2, 21)),
         _COVER),
        ("DENOMINATOR TRAP: retry_fractions(15) reports 6/7 factored and 1/7 "
         "minus_one, and the three fractions sum to 1",
         lambda: abs(fr(f15)["factored"] - 6 / 7) < 1e-6
                 and abs(fr(f15)["minus_one"] - 1 / 7) < 1e-6
                 and all(abs(sum(fr(c)[b] for b in ("factored", "odd",
                                                    "minus_one")) - 1.0) < 1e-6
                         for c in (f15, f247, f371)), _DENOM),
        ("about a quarter of the co-prime a retry at both N = 247 and N = 371",
         lambda: abs(fr(f247)["odd"] + fr(f247)["minus_one"] - 53 / 215) < 1e-6
                 and abs(fr(f371)["odd"] + fr(f371)["minus_one"] - 77 / 311)
                 < 1e-6, _COUNTS),
    ]
    _run(tests, "Exercise 42.5")


# ======================================================================
def check42_6(shor_factor, period_from_measurement):
    """Exercise 42.6 - the whole pipeline with its retry loop, plus the two
    designer's errors the loop is blind to (sections 42.7.2 to 42.7.4, 42.9.4,
    42.10)."""
    _SHAPE = ('shor_factor(N) returns a dict with keys "status", "factors" and '
              '"attempts"; status is one of "factored", "prime", '
              '"prime_power", "gave_up", and attempts is a list of '
              "(a, branch) pairs")
    _FACTOR = ("the returned factors must be nontrivial and must multiply back "
               "to N: 15 = 3 x 5, 247 = 13 x 19, 371 = 7 x 53, 91 = 7 x 13")
    _LOOP = ("RETRY LOOP: Step 4 sends odd and minus_one branches back to "
             "Step 2 (section 42.10), so every recorded attempt except the "
             "last must be one of those two, and the last must be the one that "
             "succeeded. An implementation that returns after a single a is "
             "not an implementation of Shor's algorithm")
    _PRIME = ("STEP 1 SKIPPED: modulo a prime the only square roots of 1 are "
              "+1 and -1, so a^(r/2) is forced to -1 whenever r is even, Step 4 "
              "rejects every single a, and the loop never terminates (section "
              '42.9.4). Test primality FIRST and return status "prime" with no '
              "factors")
    _PPOW = ('N = 25 is 5^2, and prime powers loop exactly as primes do. Step 1 '
             'catches them too: return status "prime_power" with factors '
             "[5, 5]")
    _CF = ("expand x / 2^m as a continued fraction, walk the convergents, and "
           "accept the first denominator k with 0 < k < N AND a^k = 1 Mod N "
           "(section 42.7.2). For x = 38229, m = 16, a = 7, N = 247 that is 12")
    _NONE = ("None is the CORRECT answer for a shot that carries no usable "
             "period: discard it and run the circuit again. x = 49152 and "
             "x = 16384 are both such shots, and so are x = 0 and x = 128 at "
             "N = 15 (section 42.7.3)")
    _UNVER = ("UNVERIFIED CONVERGENT: with verify=False, 49152/65536 reduces to "
              "3/4 on the nose and hands back r = 4, no rounding, no "
              "near-miss, and completely wrong, because lambda = 9 and r = 12 "
              "shared a factor of 3. One modular exponentiation catches it and "
              "an implementation optimising for elegance leaves it out "
              "(section 42.7.3)")
    _TOOFEW = ("TOO FEW TOP QUBITS: at m = 5 not one of the 32 possible "
               "measurements has a convergent that verifies, so the success "
               "probability is exactly zero and the outer loop spins on a "
               "perfectly good a. That is where m = 2n comes from: 2^m must be "
               "at least N^2 (section 42.7.4)")

    r15 = _memo_call(shor_factor, 15)
    r247 = _memo_call(shor_factor, 247)
    r371 = _memo_call(shor_factor, 371)
    r91 = _memo_call(shor_factor, 91)
    r33 = _memo_call(shor_factor, 33)
    r13 = _memo_call(shor_factor, 13)
    r25 = _memo_call(shor_factor, 25)

    def rec(call):
        out = call()
        if not isinstance(out, dict):
            raise ValueError("expected a dict, got %s" % type(out).__name__)
        return out

    def facs(call):
        return sorted(int(f) for f in rec(call).get("factors", []))

    def prod_ok(call, N):
        f = facs(call)
        return len(f) == 2 and f[0] * f[1] == N and all(1 < d < N for d in f)

    def att(call):
        return [str(pair[1]) for pair in rec(call).get("attempts", [])]

    tests = [
        ('shor_factor(15) reports status "factored" with the factors 3 and 5',
         lambda: rec(r15).get("status") == "factored" and facs(r15) == [3, 5],
         _SHAPE),
        ("247 = 13 x 19, 371 = 7 x 53, 91 = 7 x 13 and 33 = 3 x 11 all come "
         "out nontrivially",
         lambda: all(prod_ok(c, N) for c, N in [(r247, 247), (r371, 371),
                                                (r91, 91), (r33, 33)])
                 and facs(r247) == [13, 19] and facs(r371) == [7, 53],
         _FACTOR),
        ("RETRY TRAP: attempts are recorded as (a, branch), every branch name "
         "is legal, and only the last attempt succeeded",
         lambda: all(len(att(c)) >= 1 and set(att(c)) <= set(BRANCH_NAMES)
                     and att(c)[-1] in ("factored", "gcd_exit")
                     and all(b in ("odd", "minus_one") for b in att(c)[:-1])
                     for c in (r15, r247, r371, r33)), _LOOP),
        ('PRIME TRAP: shor_factor(13) returns status "prime" and no factors '
         "instead of looping forever",
         lambda: rec(r13).get("status") == "prime" and facs(r13) == [], _PRIME),
        ('PRIME-POWER TRAP: shor_factor(25) returns status "prime_power" with '
         "factors [5, 5]",
         lambda: rec(r25).get("status") == "prime_power"
                 and facs(r25) == [5, 5], _PPOW),
        ("period_from_measurement(38229, 16, 7, 247) recovers the true period "
         "12, five wrong convergents later",
         lambda: int(period_from_measurement(38229, 16, 7, 247)) == 12, _CF),
        ("NONE-IS-AN-ANSWER TRAP: x = 49152 and x = 16384 return None, and at "
         "N = 15 only x = 64 and x = 192 are usable",
         lambda: period_from_measurement(49152, 16, 7, 247) is None
                 and period_from_measurement(16384, 16, 7, 247) is None
                 and [period_from_measurement(x, 8, 13, 15)
                      for x in (0, 64, 128, 192)] == [None, 4, None, 4], _NONE),
        ("UNVERIFIED-CONVERGENT TRAP: with verify=False that same x = 49152 "
         "hands back a confident, wrong r = 4",
         lambda: int(period_from_measurement(49152, 16, 7, 247,
                                             verify=False)) == 4, _UNVER),
        ("TOO-FEW-QUBITS TRAP: at m = 5 all 32 measurements return None, while "
         "at the specified m = 16 the same expansion recovers r = 12 for 316 "
         "of 8192 sampled x",
         lambda: all(period_from_measurement(x, 5, 7, 247) is None
                     for x in range(32))
                 and sum(1 for x in range(0, 65536, 8)
                         if period_from_measurement(x, 16, 7, 247) == 12) == 316,
         _TOOFEW),
    ]
    _run(tests, "Exercise 42.6")
