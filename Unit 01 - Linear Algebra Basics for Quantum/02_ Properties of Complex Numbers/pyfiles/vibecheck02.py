"""
Auto-checkers ("the referee") for Vibe Coding 02 - Properties of Complex Numbers.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never import qiskit or Aer, even
though the finale (Exercise 2.6) grades code that builds a circuit and runs
it on a local AerSimulator. Numeric returns are normalized with complex(...)
/ float(...); (a, b)-tuple returns with a size-2 float cast; Exercise 2.2's
(lhs, rhs) return with a size-4 float cast split into halves; the finale
returns a plain float fraction of shots.
"""
import numpy as np

_S2 = np.sqrt(2) / 2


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


def _pair(x):
    """Normalize an (a, b) tuple return to a flat float array.
    A correct return has exactly 2 entries, the reals a and b."""
    return np.asarray(x, dtype=float).ravel()


def _pair_is(x, a, b):
    """True iff x normalizes to a size-2 real pair close to (a, b).
    (A wrong size means the function did not return an (a, b) tuple.)"""
    p = _pair(x)
    if p.size != 2:
        return False
    return bool(np.allclose(p, [a, b]))


def _sides(x):
    """Normalize a (lhs, rhs) return (a pair of (a, b) tuples) to its two
    halves as float arrays, or None if it does not flatten to exactly 4
    reals (i.e. the function did not return TWO pairs)."""
    p = np.asarray(x, dtype=float).ravel()
    if p.size != 4:
        return None
    return p[:2], p[2:]


# ----------------------------------------------------------------------
def check02_1(c_neg, c_sub):
    """Exercise 2.1 - negation distributes -1; subtraction is addition in
    disguise (sections 2.1, 2.3)."""
    tests = [
        ("c_neg((2, -3)) is (-2, 3), both entries negated",
         lambda: _pair_is(c_neg((2, -3)), -2, 3),
         "negate BOTH entries: (-a, -b), section 2.3's negation distributes "
         "−1 over the whole pair"),
        ("c_neg((4, 3)) is (-4, -3)",
         lambda: _pair_is(c_neg((4, 3)), -4, -3),
         None),
        ("c_sub((4, 3), (5, 11)) is (-1, -8)",
         lambda: _pair_is(c_sub((4, 3), (5, 11)), -1, -8),
         "subtraction is NOT a new operation: c_sub(c1, c2) is "
         "c_add(c1, c_neg(c2)), section 2.3"),
        ("c_sub((5, 11), (4, 3)) is (1, 8), the other order: exactly the "
         "negation of the last answer",
         lambda: (_pair_is(c_sub((5, 11), (4, 3)), 1, 8)
                  and _pair_is(c_neg(c_sub((4, 3), (5, 11))), 1, 8)),
         None),
        ("c_sub((1, 1), (1, 1)) is (0, 0)",
         lambda: _pair_is(c_sub((1, 1), (1, 1)), 0, 0),
         None),
        ("c_sub((0, 0), (7, -2)) is (-7, 2), subtracting from zero IS negation",
         lambda: _pair_is(c_sub((0, 0), (7, -2)), -7, 2),
         None),
    ]
    _run(tests, "Exercise 2.1")


# ----------------------------------------------------------------------
def check02_2(distribute):
    """Exercise 2.2 - both sides of section 2.3's distributive law."""
    quiz = ((4, 3), (5, 11), (0, 4))   # Quiz 2.1's c1, c2, c3

    def lhs_is(args, a, b):
        s = _sides(distribute(*args))
        return s is not None and bool(np.allclose(s[0], [a, b]))

    def rhs_is(args, a, b):
        s = _sides(distribute(*args))
        return s is not None and bool(np.allclose(s[1], [a, b]))

    def both_are(args, a, b):
        s = _sides(distribute(*args))
        return (s is not None and bool(np.allclose(s[0], [a, b]))
                and bool(np.allclose(s[1], [a, b])))

    def law_holds(args):
        s = _sides(distribute(*args))
        return s is not None and bool(np.allclose(s[0], s[1]))

    tests = [
        ("Quiz 2.1's triple: lhs is (-25, 75), c1 × (c2 + c3)",
         lambda: lhs_is(quiz, -25, 75),
         "lhs is c1 times the SUM c2 + c3, c_add first, then c_mult"),
        ("Quiz 2.1's triple: rhs is (-25, 75), (c1 × c2) + (c1 × c3)",
         lambda: rhs_is(quiz, -25, 75),
         "rhs adds the two products c1×c2 = (-13, 59) and c1×c3 = (-12, 16)"),
        ("Quiz 2.1's triple: lhs equals rhs, the law, holding",
         lambda: law_holds(quiz),
         None),
        ("((1,2), (3,4), (5,6)): lhs equals rhs, and both are (-12, 26)",
         lambda: (law_holds(((1, 2), (3, 4), (5, 6)))
                  and both_are(((1, 2), (3, 4), (5, 6)), -12, 26)),
         "both sides should be (-12, 26) here: (1,2) × (8,10) = "
         "(8 − 20, 10 + 16)"),
        ("((0,1), (0,1), (0,1)): both sides are (-2, 0), i × (i + i) = 2i² = −2",
         lambda: both_are(((0, 1), (0, 1), (0, 1)), -2, 0),
         None),
        ("return shape: distribute((1,0), (1,0), (1,0)) returns TWO pairs "
         "((2, 0), (2, 0))",
         lambda: both_are(((1, 0), (1, 0), (1, 0)), 2, 0),
         "return the tuple (lhs, rhs), two (a, b) tuples, not just one side"),
    ]
    _run(tests, "Exercise 2.2")


# ----------------------------------------------------------------------
def check02_3(c_div):
    """Exercise 2.3 - section 2.3's division formula on (a, b) tuples."""
    tests = [
        ("c_div((5, 11), (4, 3)) is (2.12, 1.16), Quiz 2.1's c2/c1",
         lambda: _pair_is(c_div((5, 11), (4, 3)), 2.12, 1.16),
         "one shared denominator a2² + b2² = 25; and the x-numerator has a "
         "PLUS: a1*a2 + b1*b2"),
        ("c_div((4, 3), (0, 4)) is (0.75, -1.0), Quiz 2.1's c1/c3",
         lambda: _pair_is(c_div((4, 3), (0, 4)), 0.75, -1.0),
         "denominator 16; the y-numerator is a2*b1 − a1*b2 = 0·3 − 4·4 = −16"),
        ("c_div((1, 0), (0, 1)) is (0, -1), 1/i = −i",
         lambda: _pair_is(c_div((1, 0), (0, 1)), 0, -1),
         "if you got (0, 1), the order in the y-numerator flipped: it is "
         "a2*b1 − a1*b2, not a1*b2 − a2*b1"),
        ("c_div((-13, 59), (4, 3)) is (5, 11), dividing UNDOES Quiz 2.1 Q1's "
         "multiplication",
         lambda: _pair_is(c_div((-13, 59), (4, 3)), 5, 11),
         None),
        ("c_div((0, 1), (0, 1)) is (1, 0), anything (nonzero) over itself is 1",
         lambda: _pair_is(c_div((0, 1), (0, 1)), 1, 0),
         None),
        ("c_div((25, 0), (3, 4)) is (3, -4), 25/(3+4i) lands on the "
         "conjugate: foreshadowing",
         lambda: _pair_is(c_div((25, 0), (3, 4)), 3, -4),
         "denominator 25, numerators 75 and −100"),
    ]
    _run(tests, "Exercise 2.3")


# ----------------------------------------------------------------------
def check02_4(modulus, conjugate):
    """Exercise 2.4 - the modulus |c| = +sqrt(a²+b²) and the conjugate
    (a, -b) (section 2.4)."""
    tests = [
        ("modulus((5, 7)) is √74 ≈ 8.60233, section 2.4's worked example",
         lambda: np.isclose(float(modulus((5, 7))), np.sqrt(74)),
         "the modulus is the +sqrt of a² + b² = 74, if you got 74, the "
         "square root went missing"),
        ("modulus((3, 1)) is √10 and modulus((1, 21)) is √442, Quiz 2.2",
         lambda: (np.isclose(float(modulus((3, 1))), np.sqrt(10))
                  and np.isclose(float(modulus((1, 21))), np.sqrt(442))),
         None),
        ("modulus((10, 10)) is √200 ≈ 14.14214, Quiz 2.2: 10·√2",
         lambda: np.isclose(float(modulus((10, 10))), np.sqrt(200)),
         None),
        ("modulus((0.6, 0.8)) is 1.0, remember this pair",
         lambda: np.isclose(float(modulus((0.6, 0.8))), 1.0),
         "0.36 + 0.64 = 1, this exact number returns in the finale (and "
         "rules unit 2)"),
        ("conjugate((2, -3)) is (2, 3), section 2.4's worked example",
         lambda: _pair_is(conjugate((2, -3)), 2, 3),
         "flip the sign of the SECOND entry only, (a, -b), never (-a, b)"),
        ("conjugate((0, -101)) is (0, 101) and conjugate((20, 1)) is (20, -1) "
         ", Quiz 2.2",
         lambda: (_pair_is(conjugate((0, -101)), 0, 101)
                  and _pair_is(conjugate((20, 1)), 20, -1)),
         None),
        ("conjugate((-1, 441)) is (-1, -441), Quiz 2.2",
         lambda: _pair_is(conjugate((-1, 441)), -1, -441),
         "the real part keeps its sign, even when negative"),
    ]
    _run(tests, "Exercise 2.4")


# ----------------------------------------------------------------------
def check02_5(div_via_conjugate):
    """Exercise 2.5 - division rebuilt from the conjugate and the modulus:
    c1/c2 = c1·conj(c2)/|c2|² (sections 2.3-2.4)."""

    def agree():
        for c1, c2 in [((2, 50), (3, 0.5)), ((1, 2), (3, 4))]:
            z = complex(*c1) / complex(*c2)   # the checker's own division
            p = _pair(div_via_conjugate(c1, c2))
            if p.size != 2 or not np.allclose(p, [z.real, z.imag],
                                              rtol=0, atol=1e-12):
                return False
        return True

    tests = [
        ("div_via_conjugate((5, 11), (4, 3)) is (2.12, 1.16), Quiz 2.1 again",
         lambda: _pair_is(div_via_conjugate((5, 11), (4, 3)), 2.12, 1.16),
         "c1 · conj(c2) / |c2|², conjugate the DIVISOR, not the dividend"),
        ("div_via_conjugate((4, 3), (0, 4)) is (0.75, -1.0)",
         lambda: _pair_is(div_via_conjugate((4, 3), (0, 4)), 0.75, -1.0),
         None),
        ("div_via_conjugate((1, 0), (0, 1)) is (0, -1), 1/i = −i, via the mirror",
         lambda: _pair_is(div_via_conjugate((1, 0), (0, 1)), 0, -1),
         "conj((0, 1)) = (0, -1) and |i|² = 1, so 1/i IS −i with no "
         "arithmetic at all"),
        ("div_via_conjugate((-13, 59), (4, 3)) is (5, 11), the undo test",
         lambda: _pair_is(div_via_conjugate((-13, 59), (4, 3)), 5, 11),
         None),
        ("div_via_conjugate((3, 4), (3, 4)) is (1, 0)",
         lambda: _pair_is(div_via_conjugate((3, 4), (3, 4)), 1, 0),
         None),
        ("agreement: div_via_conjugate matches division itself to 1e-12 on "
         "((2,50),(3,0.5)) and ((1,2),(3,4))",
         agree,
         "scale BOTH entries of c_mult(c1, conjugate(c2)) by the SAME 1/|c2|²"),
    ]
    _run(tests, "Exercise 2.5")


# ----------------------------------------------------------------------
def check02_6(zero_fraction):
    """Exercise 2.6 (finale) - measured probabilities ARE modulus squared.
    Graded purely on the returned fractions, this file never imports qiskit."""
    _QNOTE = ("the finale needs qiskit + qiskit-aer, pip install qiskit "
              "qiskit-aer, then restart the kernel and re-run Setup; it is "
              "OPTIONAL for unit 1, so skipping the finale is fine too")

    def frac(psi, shots):
        return float(zero_fraction(psi, shots))

    tests = [
        ("zero_fraction([0.6, 0.8], 20000) ≈ 0.36 (±0.02), |0.6|² of the "
         "shots, NOT 0.6 of them",
         lambda: abs(frac([0.6, 0.8], 20000) - 0.36) <= 0.02,
         "the probability of '0' is the modulus SQUARED of the FIRST "
         "amplitude: |0.6|² = 0.36, not 0.6; and " + _QNOTE),
        ("zero_fraction([0.8, 0.6], 20000) ≈ 0.64 (±0.02), the amplitudes, "
         "swapped",
         lambda: abs(frac([0.8, 0.6], 20000) - 0.64) <= 0.02,
         _QNOTE),
        ("zero_fraction([1, 0], 2000) is 1.0 (±0.01), a certain outcome",
         lambda: abs(frac([1, 0], 2000) - 1.0) <= 0.01,
         "state [1, 0] always measures '0', and get_counts may omit the "
         "'1' key entirely, so counts.get('1', 0); and " + _QNOTE),
        ("zero_fraction([0, 1], 2000) is 0.0 (±0.01), never '0'",
         lambda: abs(frac([0, 1], 2000) - 0.0) <= 0.01,
         "counts.get('0', 0), the '0' key may be absent when '0' never "
         "occurred; and " + _QNOTE),
        ("zero_fraction([√2/2, √2/2], 20000) ≈ 0.5 (±0.02), a fair coin",
         lambda: abs(frac([_S2, _S2], 20000) - 0.5) <= 0.02,
         _QNOTE),
        ("phase blindness: zero_fraction([0.6j, 0.8], 20000) ≈ 0.36 (±0.02), "
         "the i is invisible to the modulus",
         lambda: abs(frac([0.6j, 0.8], 20000) - 0.36) <= 0.02,
         "|0.6i|² = 0.36, the modulus ignores the i; and " + _QNOTE),
    ]
    _run(tests, "Exercise 2.6 (finale)")
