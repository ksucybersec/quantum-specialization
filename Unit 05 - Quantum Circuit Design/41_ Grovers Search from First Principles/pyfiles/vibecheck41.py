"""
Auto-checkers ("the referee") for Vibe Coding 41 - Grover's Search from First
Principles. Students run these to verify their AI-generated code. Each checker
prints pass/fail per test with hints, and never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs, so
they run on pure NumPy internally and never need qiskit or Aer themselves -
even though the student code they grade builds seven-qubit Grover circuits and
runs them on a local AerSimulator.

Shared conventions every exercise here follows:
  * BIG-ENDIAN labels. Qubit 0 is the LEFTMOST character of a top-register
    string, so the string "101" means qubit 0 reads 1, qubit 1 reads 0 and
    qubit 2 reads 1. Amplitude and probability lists are always indexed by
    int(label, 2), i.e. counting order 000, 001, 010, ... 111.
  * Exercises 41.1 and 41.2 keep the book's answer wire: qubits 0..n-1 are the
    top register and qubit n is the bottom wire y of U_f. Counts keys there read
    x0 x1 ... x(n-1) y, which is n+1 characters.
  * Exercises 41.4 onward drop the answer wire, because equation (6.113) shows
    it factors out as |-> and never changes again. Phase inversion is then the
    diagonal gate that puts -1 on the marked string.
  * get_counts() omits zero-count outcomes entirely - a missing key means zero,
    not an error.

Tolerances: quantities that are exactly 0 or 1 by construction are graded within
0.01; plateaus like 1/2^n and 0.25 within 0.02; genuinely statistical multi-part
fingerprints (whole probability curves at 4000 shots) within 0.03. The pure
arithmetic of Exercise 41.3 is graded within 1e-9, because there is no
simulation in it at all.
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
    share one (possibly expensive, shot-based) result without re-running the
    simulation - but a raising fn still raises on every access, so _run's
    per-test hint-and-continue path fires normally for each test."""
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
# module-41 specific helpers
# ----------------------------------------------------------------------

def _vec(x, size=None):
    """Normalize a returned amplitude/probability list to a real 1-D array.

    Digests Python lists, tuples, NumPy arrays and Aer statevector objects
    (anything exposing __array__). Complex entries are kept complex so that a
    student returning a complex vector is not silently mangled; the caller
    takes .real where a real number is expected.
    """
    arr = np.asarray(x, dtype=complex).ravel()
    if size is not None and arr.size != size:
        raise ValueError(f"expected {size} numbers, got {arr.size}")
    return arr


def _real(x, size=None):
    """Same as :func:`_vec` but insists the imaginary part is negligible."""
    arr = _vec(x, size)
    if np.max(np.abs(arr.imag)) > 1e-6:
        raise ValueError("expected real numbers, got complex ones")
    return arr.real.astype(float)


def _grover_vector(n, target, k):
    """Reference amplitudes after k rounds, in the book's -I + 2A convention."""
    v = np.ones(2 ** n) / math.sqrt(2 ** n)
    m = int(target, 2)
    for _ in range(k):
        v = v.copy()
        v[m] = -v[m]
        v = -v + 2 * v.mean()
    return v


def _grover_prob(n, target, k):
    return float(_grover_vector(n, target, k)[int(target, 2)] ** 2)


# ----------------------------------------------------------------------
def check41_1(attempt1_search):
    """Exercise 41.1 - attempt 1, circuit (6.102) (section 41.3). Returns
    (counts, P(bottom reads 1), P(top register is the target | bottom reads 1))."""
    _SHAPE = ("return a 3-tuple: the counts dict straight from get_counts(), then "
              "two floats - P(the answer wire reads 1) and the conditional "
              "probability that the top register holds the target given that it did")
    _KEYS = ("every key must be n+1 characters: the n top-register wires and then "
             "the answer wire y. Measuring only the top register loses the "
             "consolation prize of section 41.3.1 entirely")
    _OMIT = ("exactly 2^n keys appear, one per string x, because U_f writes f(x) "
             "into y and only one x has f(x) = 1. get_counts() omits zero-count "
             "outcomes, so a missing key means zero, not an error")
    _FLAT = ("the whole point of section 41.3: the top register is EXACTLY "
             "uniform. If one string is coming out ahead you have accidentally "
             "built a working algorithm, which at this stage means the "
             "measurement is not on the top register you think it is")
    _ORDER = ("BIG-ENDIAN: qubit 0 is the LEFTMOST character. qiskit prints the "
              "highest-numbered clbit first, so measure qubit i into clbit n-i "
              "and the answer wire into clbit 0 - or reverse the key yourself")
    _ONE = ("P(the answer wire reads 1) is 1/2^n, not 1/2. Exactly one branch of "
            "the superposition has f(x) = 1, and all 2^n branches are equally "
            "weighted (equation 6.106)")
    _COND = ("this is the consolation prize of section 41.3.1 and it is 1.0 "
             "exactly. The two registers are entangled, so seeing a 1 on the "
             "answer wire collapses the top register onto x0 with certainty. If "
             "you got 1/2^n you have computed P(target AND y=1) and forgotten to "
             "divide by P(y=1)")

    calls = {c: _memo_call(attempt1_search, c[0], c[1], 20000)
             for c in ((3, "101"), (2, "10"), (4, "1101"))}

    def part(c, i):
        return calls[c]()[i]

    def cnt(c):
        return _counts(part(c, 0))

    def top_dist(c):
        n = c[0]
        d = cnt(c)
        total = sum(d.values())
        out = np.zeros(2 ** n)
        for k, v in d.items():
            out[int(k[:n], 2)] += v / total
        return out

    tests = [
        ("returns (counts, P(y reads 1), P(target | y reads 1))",
         lambda: len(calls[(3, "101")]()) == 3 and isinstance(part((3, "101"), 0), dict),
         _SHAPE),
        ("COUNTS-KEY TRAP: every key is n+1 characters - top register then the "
         "answer wire",
         lambda: all(len(k) == 4 for k in cnt((3, "101"))), _KEYS),
        ("exactly 2^n keys appear, and get_counts() omitted the rest",
         lambda: len(cnt((3, "101"))) == 8, _OMIT),
        ("UNIFORM-FAILURE: the top register is flat - every string within 0.02 "
         "of 1/2^n",
         lambda: np.max(np.abs(top_dist((3, "101")) - 1 / 8)) < 0.02, _FLAT),
        ("BIT-ORDER TRAP: at n = 4 the one key whose last character is 1 reads "
         "11011, not 10111",
         lambda: ([k for k in cnt((4, "1101")) if k[-1] == "1"] == ["11011"]
                  and [k for k in cnt((3, "101")) if k[-1] == "1"] == ["1011"]),
         _ORDER),
        ("CONSOLATION PRIZE: P(the answer wire reads 1) is about 1/8, not 1/2",
         lambda: abs(_scalar(part((3, "101"), 1)) - 0.125) < 0.02, _ONE),
        ("CONDITIONAL TRAP: given that 1, the top register is the answer with "
         "probability 1.0",
         lambda: abs(_scalar(part((3, "101"), 2)) - 1.0) < 0.01, _COND),
        ("the same flat failure and the same certain consolation prize at n = 2 "
         "and n = 4",
         lambda: all(np.max(np.abs(top_dist(c) - 1 / 2 ** c[0])) < 0.02
                     and abs(_scalar(part(c, 1)) - 1 / 2 ** c[0]) < 0.02
                     and abs(_scalar(part(c, 2)) - 1.0) < 0.01
                     for c in ((2, "10"), (4, "1101"))), _FLAT),
    ]
    _run(tests, "Exercise 41.1")


# ----------------------------------------------------------------------
def check41_2(phase_inversion_probe):
    """Exercise 41.2 - phase inversion alone, circuit (6.108) (section 41.4).
    Returns (signs, probs), both lists of 2^n numbers in counting order."""
    _SHAPE = ("return two lists of 2^n numbers each: the amplitude SIGNS read "
              "from the state vector, then the measured probabilities from shots")
    _SIGNS = ("equation (6.113) says the state is (-1)^f(x)|x>|->, so exactly one "
              "sign is negative and the other 2^n - 1 are positive. If every sign "
              "is +1 the answer wire is not in |->: it must start in |1> and then "
              "get a Hadamard, not start in |0>")
    _ORDER = ("BIG-ENDIAN: signs[j] belongs to the label format(j, '0nb'), so the "
              "negative entry sits at int(target, 2). qiskit's state-vector index "
              "puts qubit 0 in the LEAST significant position, so the amplitude of "
              "the top-register string s with the answer wire at 0 lives at index "
              "int(s[::-1], 2)")
    _FLAT = ("this is section 41.4's punchline: the probabilities are still all "
             "1/2^n. Both |+1/2|^2 and |-1/2|^2 are 1/4. If one probability is "
             "bigger than the others you have added a diffusion step that this "
             "exercise is not supposed to have")
    _SWAP = ("the first list is signs (+1 and -1) and the second is probabilities "
             "(non-negative, summing to 1). Returning them the other way round "
             "makes the whole exercise read backwards")
    _NOTSQ = ("do not square the amplitudes to get the signs - squaring is exactly "
              "the operation that destroys the sign, which is the failure this "
              "exercise exists to demonstrate")

    cases = ((3, "101"), (3, "110"), (2, "10"), (4, "1011"))
    calls = {c: _memo_call(phase_inversion_probe, c[0], c[1], 20000) for c in cases}

    def signs(c):
        return _real(calls[c]()[0], 2 ** c[0])

    def probs(c):
        return _real(calls[c]()[1], 2 ** c[0])

    tests = [
        ("returns two lists of 2^n numbers",
         lambda: len(signs((3, "101"))) == 8 and len(probs((3, "101"))) == 8,
         _SHAPE),
        ("SIGN TRAP: exactly one amplitude sign is negative, the other seven "
         "positive",
         lambda: int(np.sum(signs((3, "101")) < 0)) == 1
                 and int(np.sum(signs((3, "101")) > 0)) == 7, _SIGNS),
        ("the negative sign sits on the marked string 101",
         lambda: signs((3, "101"))[int("101", 2)] < 0, _ORDER),
        ("BIT-ORDER TRAP: for the asymmetric target 110 the negative sign is at "
         "index 6, not index 3",
         lambda: signs((3, "110"))[6] < 0 and signs((3, "110"))[3] > 0, _ORDER),
        ("FLAT-FAILURE: all eight measured probabilities are 1/8 to within 0.02 - "
         "the sign is invisible",
         lambda: np.max(np.abs(probs((3, "101")) - 1 / 8)) < 0.02, _FLAT),
        ("SQUARING TRAP: signs are +-1 and probs are non-negative and sum to 1",
         lambda: np.allclose(np.abs(signs((3, "101"))), 1.0, atol=1e-6)
                 and probs((3, "101")).min() >= -1e-9
                 and abs(probs((3, "101")).sum() - 1.0) < 0.01, _SWAP),
        ("the probabilities never reveal the target: the marked string is not "
         "measured more often than the rest",
         lambda: abs(probs((3, "101"))[5] - probs((3, "101"))[0]) < 0.03, _NOTSQ),
        ("one negative sign and a flat distribution at n = 2 and n = 4 as well",
         lambda: all(int(np.sum(signs(c) < 0)) == 1
                     and signs(c)[int(c[1], 2)] < 0
                     and np.max(np.abs(probs(c) - 1 / 2 ** c[0])) < 0.02
                     for c in ((2, "10"), (4, "1011"))), _SIGNS),
    ]
    _run(tests, "Exercise 41.2")


# ----------------------------------------------------------------------
def check41_3(invert_about_mean, mean_iteration):
    """Exercise 41.3 - inversion about the mean as pure arithmetic (section
    41.5). No quantum content, so no tolerance either: graded at 1e-9."""
    _BOOK = ("the book's own numbers, page 199: 53, 38, 17, 23, 79 have average "
             "42 and invert to 31, 46, 67, 61, 5. If yours differ, print the "
             "average first - it should be exactly 42")
    _MEAN = ("equation (6.115) preserves the average: every displacement changes "
             "sign and none changes length, so they still sum to zero")
    _642 = ("Exercise 6.4.2: 5, 38, 62, 58, 21, 35 have average 36.5, so 2a = 73 "
            "and each v goes to 73 - v, giving 68, 35, 11, 15, 52, 38. A "
            "non-integer average is a nuisance and nothing more - do not round it")
    _DOUBLE = ("DOUBLING: v' = -v + 2a, not -v + a. Dropping the 2 is the bug of "
               "section 41.9.4: the matrix becomes -I + A, which is singular, and "
               "in a real circuit the state evaporates a little more every round")
    _ABS = ("the average is the SIGNED average. Taking the mean of the absolute "
            "values is not a linear operation, so it is not a matrix, so it "
            "cannot be a quantum gate - and section 41.9.4 shows it still looks "
            "plausible on the printout")
    _INV = ("-I + 2A is its own inverse (equation 6.124), so inverting twice must "
            "give the original list back exactly")
    _FIX = ("a flat list is a FIXED POINT: reflecting a constant list about its "
            "own average changes nothing. That single line of arithmetic is why "
            "diffusion with no phase inversion does nothing at all (section 41.9.2)")
    _ITER = ("mean_iteration returns rounds + 1 vectors and entry 0 is the "
             "starting list, before anything has happened. Example 6.4.1: "
             "[10,10,10,10,10] -> [2,2,2,22,2] -> [-7.6,-7.6,-7.6,16.4,-7.6]")

    def inv(v):
        return _real(invert_about_mean(v), len(v))

    def it(v, m, r):
        out = mean_iteration(v, m, r)
        return [_real(row, len(v)) for row in out]

    def close(a, b):
        return bool(np.allclose(np.asarray(a, dtype=float),
                                np.asarray(b, dtype=float), atol=1e-9))

    tests = [
        ("the book's five numbers 53, 38, 17, 23, 79 invert to 31, 46, 67, 61, 5",
         lambda: close(inv([53, 38, 17, 23, 79]), [31, 46, 67, 61, 5]), _BOOK),
        ("MEAN-PRESERVED: the average of the inverted list is still 42",
         lambda: abs(float(np.mean(inv([53, 38, 17, 23, 79]))) - 42.0) < 1e-9,
         _MEAN),
        ("Exercise 6.4.2's six numbers, with their non-integer average, give "
         "68, 35, 11, 15, 52, 38",
         lambda: close(inv([5, 38, 62, 58, 21, 35]), [68, 35, 11, 15, 52, 38]),
         _642),
        ("DOUBLING TRAP: [10, 10, 10, -10, 10] inverts to [2, 2, 2, 22, 2]",
         lambda: close(inv([10, 10, 10, -10, 10]), [2, 2, 2, 22, 2]), _DOUBLE),
        ("ABSOLUTE-VALUE TRAP: that same list uses the signed average 6, not the "
         "absolute average 10",
         lambda: not close(inv([10, 10, 10, -10, 10]), [10, 10, 10, 30, 10]),
         _ABS),
        ("INVOLUTION: inverting twice returns the original list",
         lambda: close(inv(inv([53, 38, 17, 23, 79])), [53, 38, 17, 23, 79]),
         _INV),
        ("FIXED-POINT TRAP: a flat list comes back unchanged",
         lambda: close(inv([10, 10, 10, 10, 10]), [10, 10, 10, 10, 10]), _FIX),
        ("OFF-BY-ONE: mean_iteration reproduces Example 6.4.1, with the "
         "untouched starting list as entry 0",
         lambda: (len(it([10] * 5, 3, 2)) == 3
                  and close(it([10] * 5, 3, 2)[0], [10] * 5)
                  and close(it([10] * 5, 3, 2)[1], [2, 2, 2, 22, 2])
                  and close(it([10] * 5, 3, 2)[2],
                            [-7.6, -7.6, -7.6, 16.4, -7.6])), _ITER),
    ]
    _run(tests, "Exercise 41.3")


# ----------------------------------------------------------------------
def check41_4(grover_amplitudes):
    """Exercise 41.4 - the two tricks together, Example 6.4.2 (section 41.8).
    Returns the 2^n top-register amplitudes after `iterations` rounds."""
    _SHAPE = ("return 2^n real amplitudes in counting order (index j is the label "
              "format(j, '0nb')), read from a state-vector run - not a counts dict")
    _NORM = ("the squares must sum to 1. If they sum to 1/2 you are reading the "
             "full n+1 qubit vector and forgetting that the |-> answer wire "
             "carries a factor of 1/sqrt(2) on each of its two slots")
    _SQ = ("these are AMPLITUDES, not probabilities. After one round at n = 3 the "
           "seven unmarked entries are 1/(2 sqrt 8) = 0.17678 and the marked one "
           "is 5/(2 sqrt 8) = 0.88388, which is equation (6.141). Squared they "
           "would be 0.03125 and 0.78125")
    _FLAT = ("the vector after one round must NOT be flat. A flat 1/sqrt(8) "
             "everywhere means one of the two tricks is missing: with no phase "
             "inversion the uniform state is an exact fixed point of -I + 2A "
             "(section 41.9.2), and with no inversion about the mean only a sign "
             "changes and every magnitude stays put (section 41.9.3)")
    _BOOK = ("equation (6.146): after two rounds the marked amplitude is "
             "11/(4 sqrt 8) = 0.97227 and the other seven are -1/(4 sqrt 8) = "
             "-0.08839")
    _PHASE = ("the standard circuit for the diffusion step - Hadamards, X gates, a "
              "multi-controlled Z, X gates, Hadamards - builds I - 2A, which is "
              "MINUS the book's -I + 2A. That is a global phase and it is "
              "invisible in every measurement (section 41.9.4), so the referee "
              "accepts the whole vector negated. What it does not accept is the "
              "marked entry having the SAME sign as the rest after two rounds")
    _ORDER = ("BIG-ENDIAN: index j is the label format(j, '0nb'), so the spike for "
              "target 110 belongs at index 6. Index 3 means qubit 0 was read as "
              "the least significant bit somewhere in your indexing")

    cases = ((3, "101", 1), (3, "101", 2), (3, "110", 2), (2, "10", 1),
             (4, "1101", 3))
    calls = {c: _memo_call(grover_amplitudes, *c) for c in cases}

    def amp(c):
        return _real(calls[c](), 2 ** c[0])

    def matches(c):
        """True when the student's vector is the book's, up to a global sign."""
        want = _grover_vector(c[0], c[1], c[2])
        got = amp(c)
        return bool(np.allclose(got, want, atol=0.005)
                    or np.allclose(got, -want, atol=0.005))

    tests = [
        ("returns 2^n real amplitudes whose squares sum to 1",
         lambda: len(amp((3, "101", 2))) == 8
                 and abs(float(np.sum(amp((3, "101", 2)) ** 2)) - 1.0) < 0.01,
         _NORM),
        ("SQUARING TRAP: after one round the magnitudes are 0.17678 seven times "
         "and 0.88388 once",
         lambda: np.allclose(np.sort(np.abs(amp((3, "101", 1)))),
                             np.array([0.1767767] * 7 + [0.8838835]), atol=0.005),
         _SQ),
        ("FIXED-POINT TRAP: the round-one vector is not flat - both tricks are "
         "doing work",
         lambda: np.ptp(np.abs(amp((3, "101", 1)))) > 0.3, _FLAT),
        ("Example 6.4.2 to the last decimal: 0.97227 on 101 and 0.08839 on the "
         "other seven after two rounds",
         lambda: abs(abs(amp((3, "101", 2))[5]) - 0.9722718) < 0.005
                 and abs(abs(amp((3, "101", 2))[0]) - 0.0883883) < 0.005, _BOOK),
        ("GLOBAL-PHASE, taught not punished: the whole vector may be negated, but "
         "the marked entry must have the OPPOSITE sign to the other seven",
         lambda: amp((3, "101", 2))[5] * amp((3, "101", 2))[0] < 0, _PHASE),
        ("the book's vector, up to that overall sign, after one round and after two",
         lambda: matches((3, "101", 1)) and matches((3, "101", 2)), _BOOK),
        ("BIT-ORDER TRAP: for target 110 the spike sits at index 6",
         lambda: int(np.argmax(np.abs(amp((3, "110", 2))))) == 6, _ORDER),
        ("n = 2 in one round is certainty (amplitude 1 on 10), and n = 4 in three "
         "rounds gives 251/256 = 0.98047",
         lambda: abs(abs(amp((2, "10", 1))[2]) - 1.0) < 0.01
                 and abs(abs(amp((4, "1101", 3))[13]) - 251 / 256) < 0.005,
         _BOOK),
    ]
    _run(tests, "Exercise 41.4")


# ----------------------------------------------------------------------
def check41_5(overcooking_curve):
    """Exercise 41.5 - overcooking (section 41.9.1). Returns the measured
    success probability after k = 0, 1, ... kmax iterations."""
    _SHAPE = ("return kmax + 1 probabilities, one for each k from 0 to kmax "
              "inclusive, each measured from its own shot-based run")
    _ZERO = ("OFF-BY-ONE: entry 0 is ZERO iterations - the bare uniform "
             "superposition, which finds the target with probability 1/2^n. If "
             "entry 0 already looks like a working Grover run, your loop is "
             "running one round too many everywhere")
    _PEAK = ("at n = 3 the optimum is 2 iterations and the probability there is "
             "121/128 = 0.94531 (equation 6.146 squared)")
    _MONO = ("MONOTONIC TRAP: more iterations do NOT keep helping. Grover's "
             "iteration is a rotation and rotations come back around: at n = 3, "
             "four iterations give 0.0122. If your curve only ever climbs, you "
             "are almost certainly re-running from scratch with the wrong loop "
             "bound, or taking a running maximum")
    _WORSE = ("0.0122 is below 1/8 = 0.125, so four iterations is a TENTH as good "
              "as not running the circuit at all. Overcooking is not a degraded "
              "answer, it is an anti-informative one (section 41.9.1)")
    _N2 = ("n = 2 is the cautionary case of section 41.9.1: one iteration finds "
           "the answer with certainty and the book's own rule of sqrt(4) = 2 "
           "iterations undoes it completely, back to the uniform 0.25")
    _N6 = ("at n = 6 the optimum is 6 iterations at 0.9966, and twelve iterations "
           "gives 0.00007 - more than two hundred times worse than the 1/64 you "
           "get by guessing. Twelve is not far past the book's rule of 8")

    cases = ((3, "101", 12, 4000), (2, "10", 6, 4000), (6, "101101", 12, 4000))
    calls = {c: _memo_call(overcooking_curve, *c) for c in cases}

    def cur(c):
        return _real(calls[c](), c[2] + 1)

    tests = [
        ("returns kmax + 1 probabilities, all between 0 and 1",
         lambda: len(cur(cases[0])) == 13
                 and cur(cases[0]).min() >= -0.01 and cur(cases[0]).max() <= 1.01,
         _SHAPE),
        ("OFF-BY-ONE: entry 0 is zero iterations, so it is 1/8 at n = 3",
         lambda: abs(cur(cases[0])[0] - 0.125) < 0.03, _ZERO),
        ("the peak at n = 3 is entry 2, at about 0.945",
         lambda: abs(cur(cases[0])[2] - 0.9453125) < 0.03, _PEAK),
        ("MONOTONIC TRAP: the curve comes back down - entry 4 is about 0.012",
         lambda: cur(cases[0])[4] < 0.05, _MONO),
        ("WORSE THAN GUESSING: that entry 4 is below the blind-guess line of 1/8",
         lambda: cur(cases[0])[4] < 0.125, _WORSE),
        ("n = 2: one iteration is certainty and the book's two iterations are "
         "exactly the uniform 0.25",
         lambda: abs(cur(cases[1])[1] - 1.0) < 0.01
                 and abs(cur(cases[1])[2] - 0.25) < 0.03, _N2),
        ("n = 6: entry 6 is about 0.997 and entry 12 has fallen to essentially "
         "zero",
         lambda: abs(cur(cases[2])[6] - 0.9965859) < 0.03
                 and cur(cases[2])[12] < 0.005, _N6),
        ("the whole n = 3 curve matches the exact one, iteration by iteration",
         lambda: np.max(np.abs(cur(cases[0])
                               - np.array([_grover_prob(3, "101", k)
                                           for k in range(13)]))) < 0.03, _MONO),
    ]
    _run(tests, "Exercise 41.5")


# ----------------------------------------------------------------------
def check41_6(best_iterations):
    """Exercise 41.6 - find the optimal iteration count from measurement alone
    and compare it against the book's sqrt(2^n) rule (sections 41.7, 41.9.1).
    Returns (k_best, p_best, k_book, p_book)."""
    _SHAPE = ("return four values: the iteration count at the first peak of the "
              "measured curve, the probability there, the book's count "
              "floor(sqrt(2^n)), and the probability at the book's count")
    _BOOK = ("the book's Step 3 says sqrt(2^n) times, so k_book is "
             "floor(sqrt(2**n)): 2 at n = 2, 2 at n = 3, 4 at n = 4, 5 at n = 5. "
             "It is not floor((pi/4) sqrt(2^n)) - that is the honest count you "
             "are supposed to REDISCOVER, not assume")
    _N2 = ("n = 2 is the module's sharpest number. One iteration finds the answer "
           "with certainty; the book's two iterations return exactly the uniform "
           "0.25 (section 41.9.1)")
    _N4 = ("n = 4 is Exercise 6.4.5: three iterations give (251/256)^2 = 0.96132 "
           "and the book's four give 0.58170. The book's rule overcooks here too")
    _FIRST = ("FIRST-PEAK TRAP: take the FIRST k whose probability is not beaten "
              "by k+1, not the global maximum of a long sweep. Grover revives: at "
              "n = 3 with kmax = 6, k = 6 scores 0.99979, higher than the correct "
              "answer of k = 2 at 0.94531 - and it costs three times the queries")
    _AGREE = ("at n = 3 the two counts agree by luck: sqrt(8) = 2.83 and "
              "(pi/4) sqrt(8) = 2.22 both floor to 2. That coincidence is exactly "
              "why the book's rule survives a casual test")
    _ORDER = ("the order is (k_best, p_best, k_book, p_book). p_best must be at "
              "least as large as p_book, since k_best is where the measured curve "
              "peaks")

    cases = ((2, "10", 5, 4000), (4, "1101", 7, 4000), (3, "101", 6, 4000),
             (5, "11011", 9, 4000))
    calls = {c: _memo_call(best_iterations, *c) for c in cases}

    def r(c):
        out = calls[c]()
        vals = list(np.asarray(out, dtype=object).ravel())
        if len(vals) != 4:
            raise ValueError(f"expected 4 values, got {len(vals)}")
        return int(vals[0]), float(vals[1]), int(vals[2]), float(vals[3])

    tests = [
        ("returns (k_best, p_best, k_book, p_book)",
         lambda: len(r(cases[0])) == 4 and r(cases[0])[3] >= 0.0, _SHAPE),
        ("k_book is the book's own floor(sqrt(2^n)): 2 at n = 2, 4 at n = 4, "
         "5 at n = 5",
         lambda: r(cases[0])[2] == 2 and r(cases[1])[2] == 4
                 and r(cases[3])[2] == 5, _BOOK),
        ("n = 2: the measured peak is at 1 iteration, with probability 1.0",
         lambda: r(cases[0])[0] == 1 and abs(r(cases[0])[1] - 1.0) < 0.01, _N2),
        ("OVERCOOK TRAP: at n = 2 the book's two iterations score exactly 0.25 - "
         "the uniform distribution, undone completely",
         lambda: abs(r(cases[0])[3] - 0.25) < 0.03, _N2),
        ("n = 4: the peak is at 3 iterations (about 0.961) while the book's 4 "
         "give about 0.582",
         lambda: r(cases[1])[0] == 3 and abs(r(cases[1])[1] - 0.96132) < 0.03
                 and abs(r(cases[1])[3] - 0.58170) < 0.03, _N4),
        ("FIRST-PEAK TRAP: at n = 3 with kmax = 6 the answer is still 2, even "
         "though k = 6 measures higher",
         lambda: r(cases[2])[0] == 2, _FIRST),
        ("at n = 3 the book's rule happens to agree, and both probabilities are "
         "about 0.945",
         lambda: r(cases[2])[2] == 2
                 and abs(r(cases[2])[1] - r(cases[2])[3]) < 0.04, _AGREE),
        ("n = 5: the peak is at 4 iterations (about 0.999) against the book's 5 "
         "(about 0.860), and p_best is never below p_book",
         lambda: r(cases[3])[0] == 4 and abs(r(cases[3])[1] - 0.99918) < 0.03
                 and abs(r(cases[3])[3] - 0.85964) < 0.03
                 and all(r(c)[1] >= r(c)[3] - 0.03 for c in cases), _ORDER),
    ]
    _run(tests, "Exercise 41.6")
