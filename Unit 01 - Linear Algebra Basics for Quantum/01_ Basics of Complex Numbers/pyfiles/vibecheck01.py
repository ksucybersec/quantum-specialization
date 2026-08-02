"""
Auto-checkers ("the referee") for Vibe Coding 01 - The Basics of Complex Numbers.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never import qiskit or Aer, even
though the finale (Exercise 1.6) grades code that builds a circuit and runs
it on a local AerSimulator. Numeric returns are normalized with complex(...)
/ float(...); (a, b)-tuple returns with a size-2 float cast; the finale's
amplitude returns with np.asarray(...), which digests the statevector
objects Aer returns.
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


def _vec(x):
    """Normalize a state to a flat complex array. Works on lists, arrays,
    tuples of numbers, and the statevector objects Aer returns alike."""
    return np.asarray(x, dtype=complex).ravel()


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


def _two_roots(got):
    """Normalize a solve_quadratic return to a sorted list of two complex
    roots, sorted by (imag, real) so the pair can be compared unordered."""
    r = [complex(z) for z in np.asarray(got, dtype=complex).ravel()]
    return sorted(r, key=lambda z: (z.imag, z.real))


def _roots_are(got, e1, e2):
    """True iff `got` is the unordered pair {e1, e2} (isclose comparison)."""
    r = _two_roots(got)
    e = sorted([complex(e1), complex(e2)], key=lambda z: (z.imag, z.real))
    return len(r) == 2 and bool(np.allclose(r, e))


# ----------------------------------------------------------------------
def check01_1(make_complex, real_part, imag_part):
    """Exercise 1.1 - a complex number is a pair of reals (section 1.4)."""
    tests = [
        ("make_complex(3, -7) is the Python complex 3 - 7i, section 1.4's a + bi",
         lambda: complex(make_complex(3, -7)) == complex(3, -7),
         "complex(a, b) or a + b*1j, note the 1j: Python spells i as 1j, and "
         "a bare j is a NameError"),
        ("real_part(3 - 7j) is 3.0",
         lambda: np.isclose(float(real_part(complex(3, -7))), 3.0),
         "the real part of a + b·i is a, c.real hands it to you as a float"),
        ("imag_part(3 - 7j) is -7.0, a REAL number",
         lambda: np.isclose(float(imag_part(complex(3, -7))), -7.0),
         "the imaginary PART is the REAL number b, not b·i, if you returned "
         "-7j, re-read section 1.4: c.imag is already the real coefficient b"),
        ("make_complex(2.5, 0) equals plain 2.5, every real number IS complex",
         lambda: complex(make_complex(2.5, 0)) == 2.5,
         "a real number is a complex number with b = 0, section 1.2's "
         "nesting: R sits inside C"),
        ("imag_part(1j) is 1.0 and real_part(1j) is 0.0, i itself, taken apart",
         lambda: (np.isclose(float(imag_part(1j)), 1.0)
                  and np.isclose(float(real_part(1j)), 0.0)),
         None),
        ("make_complex(0, 1) squared is -1, Python already knows section 1.3",
         lambda: np.isclose(complex(make_complex(0, 1)) ** 2, -1),
         "i² must be −1, section 1.3's defining equation; make_complex(0, 1) "
         "has to build the number i, i.e. 1j"),
    ]
    _run(tests, "Exercise 1.1")


# ----------------------------------------------------------------------
def check01_2(power_of_i):
    """Exercise 1.2 - the period-4 powers of i (section 1.3), answered EXACTLY."""
    tests = [
        ("power_of_i(0) is exactly 1",
         lambda: complex(power_of_i(0)) == 1,
         "i^0 = 1, the pattern [1, 1j, -1, -1j] starts at index 0"),
        ("power_of_i(1), (2), (3) are exactly i, -1, -i, section 1.3's ladder",
         lambda: (complex(power_of_i(1)) == 1j
                  and complex(power_of_i(2)) == -1
                  and complex(power_of_i(3)) == -1j),
         None),
        ("power_of_i(4) is exactly 1, the cycle closes",
         lambda: complex(power_of_i(4)) == 1,
         "the powers of i repeat with period 4, use n % 4"),
        ("power_of_i(225) is EXACTLY i, Quiz 1.1, on the nose (==, no tolerance)",
         lambda: complex(power_of_i(225)) == 1j,
         "Quiz 1.1's answer is i EXACTLY, if you are off by ~1e-14, you "
         "brute-forced (1j)**n instead of using the n % 4 pattern; the pattern "
         "is exact, floating-point exponentiation is not"),
        ("power_of_i(1000003) is EXACTLY -i",
         lambda: complex(power_of_i(1000003)) == -1j,
         "1000003 % 4 = 3, so the answer is exactly -i, the n % 4 lookup "
         "never drifts; (1j)**n does"),
        ("periodicity: power_of_i(n) == power_of_i(n + 4) for every n in 0..19",
         lambda: all(complex(power_of_i(n)) == complex(power_of_i(n + 4))
                     for n in range(20)),
         None),
    ]
    _run(tests, "Exercise 1.2")


# ----------------------------------------------------------------------
def check01_3(c_add, c_mult):
    """Exercise 1.3 - section 1.5's formulas on (a, b) tuples of reals."""
    tests = [
        ("c_add((5,11), (3,8)) is (8, 19), section 1.5's worked example",
         lambda: _pair_is(c_add((5, 11), (3, 8)), 8, 19),
         "add real parts and imaginary parts separately: (a1 + a2, b1 + b2), "
         "and return an (a, b) tuple of two reals"),
        ("c_mult((5,11), (3,8)) is (-73, 73), section 1.5's worked example",
         lambda: _pair_is(c_mult((5, 11), (3, 8)), -73, 73),
         "the product formula is (a1·a2 − b1·b2, a1·b2 + a2·b1)"),
        ("c_mult((0,1), (0,1)) is (-1, 0), that's i × i",
         lambda: _pair_is(c_mult((0, 1), (0, 1)), -1, 0),
         "if you got (1, 0), the minus sign in a1·a2 − b1·b2 went missing, "
         "that minus sign IS i² = −1; without it, i × i = +1 and imaginary "
         "numbers stop being imaginary"),
        ("c_add((2,50), (3,0.5)) is (5, 50.5), Quiz 1.2",
         lambda: _pair_is(c_add((2, 50), (3, 0.5)), 5, 50.5),
         None),
        ("c_mult((2,50), (3,0.5)) is (-19, 151), Quiz 1.2",
         lambda: _pair_is(c_mult((2, 50), (3, 0.5)), -19, 151),
         "real: 2·3 − 50·0.5 = −19; imaginary: 2·0.5 + 3·50 = 151"),
        ("c_mult((7,0), (3,0.5)) is (21, 3.5), Quiz 1.2's 7 × c2: a real "
         "scalar is just (7, 0)",
         lambda: _pair_is(c_mult((7, 0), (3, 0.5)), 21, 3.5),
         None),
        ("c_mult((1,2), (3,4)) is (-5, 10), both cross terms, please",
         lambda: _pair_is(c_mult((1, 2), (3, 4)), -5, 10),
         "the imaginary part is a1·b2 + a2·b1 (here 1·4 + 3·2 = 10), "
         "not b1·b2"),
    ]
    _run(tests, "Exercise 1.3")


# ----------------------------------------------------------------------
def check01_4(solve_quadratic):
    """Exercise 1.4 - the quadratic formula over C (sections 1.2-1.3)."""
    _CSQRT = ("with a negative discriminant you need the COMPLEX square root, "
              "np.sqrt(disc + 0j) or cmath.sqrt(disc); plain np.sqrt(-1) is "
              "nan and math.sqrt raises")

    def sub_ok():
        a, b, c = 1, 2, 10
        roots = _two_roots(solve_quadratic(a, b, c))
        return (len(roots) == 2
                and all(abs(a * x * x + b * x + c) < 1e-9 for x in roots))

    tests = [
        ("x² + 1 = 0 has roots {i, -i}, the equation that started it all "
         "(section 1.3)",
         lambda: _roots_are(solve_quadratic(1, 0, 1), 1j, -1j),
         _CSQRT),
        ("x² + 25 = 0 has roots {5i, -5i}, Quiz 1.1",
         lambda: _roots_are(solve_quadratic(1, 0, 25), 5j, -5j),
         _CSQRT),
        ("x² + 5x + 6 = 0 has roots {-2, -3}, the easy real case still works",
         lambda: _roots_are(solve_quadratic(1, 5, 6), -2, -3),
         None),
        ("x² + 2x + 10 = 0 has roots {-1+3i, -1-3i}, Quiz 1.2",
         lambda: _roots_are(solve_quadratic(1, 2, 10), -1 + 3j, -1 - 3j),
         None),
        ("2x² + 2x + 5 = 0 has roots {-0.5+1.5i, -0.5-1.5i}",
         lambda: _roots_are(solve_quadratic(2, 2, 5), -0.5 + 1.5j, -0.5 - 1.5j),
         "the denominator of the quadratic formula is 2a, not 2, a is not "
         "always 1"),
        ("substitution: both roots of x² + 2x + 10 really zero the polynomial "
         "(|a·x² + b·x + c| < 1e-9)",
         sub_ok,
         "a root that does not zero the polynomial is not a root"),
    ]
    _run(tests, "Exercise 1.4")


# ----------------------------------------------------------------------
def check01_5(c_power):
    """Exercise 1.5 - integer powers via repeated c_mult (C is closed under x)."""
    tests = [
        ("c_power((1,1), 2) is (0, 2), (1+i)² = 2i",
         lambda: _pair_is(c_power((1, 1), 2), 0, 2),
         "(1+i)² = 1 + 2i + i² = 2i, the i² ate the 1"),
        ("c_power((1,1), 8) is (16, 0), eight multiplications, purely real",
         lambda: _pair_is(c_power((1, 1), 8), 16, 0),
         "square (1+i)² three times: 1+i → 2i → −4 → 16"),
        ("c_power((0,1), 225) is (0, 1), Quiz 1.1's i^225, answered by the "
         "general machine",
         lambda: _pair_is(c_power((0, 1), 225), 0, 1),
         None),
        ("c_power((2,0), 10) is (1024, 0), real numbers keep behaving like "
         "real numbers",
         lambda: _pair_is(c_power((2, 0), 10), 1024, 0),
         None),
        ("c_power((3,4), 0) is (1, 0)",
         lambda: _pair_is(c_power((3, 4), 0), 1, 0),
         "anything to the 0th power is 1 = (1, 0), start the loop from there"),
        ("c_power((5,11), 1) is (5, 11)",
         lambda: _pair_is(c_power((5, 11), 1), 5, 11),
         "n = 1 means exactly ONE multiplication by c, check how many times "
         "your loop runs"),
        ("c_power((3,4), 2) is (-7, 24)",
         lambda: _pair_is(c_power((3, 4), 2), -7, 24),
         "(3+4i)² = 9 + 24i + 16i² = −7 + 24i"),
    ]
    _run(tests, "Exercise 1.5")


# ----------------------------------------------------------------------
def check01_6(amplitudes_after):
    """Exercise 1.6 (finale) - H then n S gates: amplitudes [√2/2, i^n·√2/2].
    Graded purely on the returned numbers, this file never imports qiskit."""
    _QNOTE = ("the finale needs qiskit + qiskit-aer, pip install qiskit "
              "qiskit-aer, then restart the kernel and re-run Setup; it is "
              "OPTIONAL for unit 1, so skipping the finale is fine too")

    def amp(n):
        return _vec(amplitudes_after(n))

    def close(n, expect):
        v = amp(n)
        return v.size == 2 and bool(np.allclose(v, expect, atol=1e-6))

    def ratios():
        return all(np.isclose(amp(n)[1] / amp(n)[0], 1j ** (n % 4), atol=1e-6)
                   for n in range(6))

    tests = [
        ("amplitudes_after(0) is [√2/2, √2/2], H alone: two EQUAL real "
         "amplitudes",
         lambda: close(0, [_S2, _S2]),
         "H on |0> gives amplitudes [sqrt(2)/2, sqrt(2)/2], and " + _QNOTE),
        ("amplitudes_after(1) is [√2/2, i·√2/2], S multiplied the second "
         "amplitude by exactly i",
         lambda: close(1, [_S2, _S2 * 1j]),
         "apply qc.s(0) after qc.h(0), one S gate = one multiplication by i; "
         "and " + _QNOTE),
        ("amplitudes_after(2) is [√2/2, -√2/2], i·i = −1, in silicon",
         lambda: close(2, [_S2, -_S2]),
         "two S gates = multiplication by i², section 1.3's defining "
         "equation; and " + _QNOTE),
        ("amplitudes_after(3) is [√2/2, -i·√2/2]",
         lambda: close(3, [_S2, -_S2 * 1j]),
         _QNOTE),
        ("amplitudes_after(4) is [√2/2, √2/2], the period-4 cycle closes, "
         "i⁴ = 1",
         lambda: close(4, [_S2, _S2]),
         _QNOTE),
        ("ratio test: second/first amplitude is exactly i^(n % 4) for n = 0..5",
         ratios,
         "the second-to-first amplitude ratio is exactly i^n, Exercise 1.2's "
         "pattern, executed by a machine; and " + _QNOTE),
    ]
    _run(tests, "Exercise 1.6 (finale)")
