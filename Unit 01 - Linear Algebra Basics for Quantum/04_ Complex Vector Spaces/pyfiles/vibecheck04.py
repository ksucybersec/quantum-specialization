"""
Auto-checkers ("the referee") for Vibe Coding 04 - Complex Vector Spaces.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never import qiskit or Aer, even
though the finale (Exercise 4.6) grades code that builds a circuit and runs
it on a local AerSimulator. Vector and matrix returns are normalized with
np.asarray(..., dtype=complex) (which also digests the statevector objects
Aer returns); shape and size guards return False (so the hints fire)
instead of raising.
"""
import numpy as np

_S2 = np.sqrt(2) / 2

# ------- frozen lesson matrices (Quiz 4.2 / Quiz 4.3, section 4.8's P and Q) ---
_QUIZ42_A = np.array([[1 + 1j, 2], [-3, 1 - 1j]], dtype=complex)
_QUIZ42_B = np.array([[-1, 5j], [6 + 11j, 5 - 9j]], dtype=complex)
_QUIZ43_A = np.array([[2, 1 - 3j], [-1 - 3j, 4]], dtype=complex)
_QUIZ43_B = np.array([[1j, -1j], [4 + 1j, 5j]], dtype=complex)
_P48 = np.array([[3 + 2j, 1, 2j], [4, 6 + 1j, 0], [2j, 5j, -1]], dtype=complex)
_Q48 = np.array([[0, 1], [1j, 6 - 4j], [2j, 1]], dtype=complex)
_H2 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_I2 = np.array([[1, 0], [0, 1]], dtype=complex)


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


def _mat(x):
    """Normalize a matrix return to a complex NumPy array."""
    return np.asarray(x, dtype=complex)


def _vecn(x):
    """Normalize a vector return to a flat complex array. Works on lists,
    arrays, and the statevector objects Aer returns alike."""
    return np.asarray(x, dtype=complex).ravel()


def _vec_is(x, expect):
    """True iff x normalizes (flattened) to the expected vector, with a size
    guard that returns False, so the hint fires rather than a crash."""
    v = _vecn(x)
    e = np.asarray(expect, dtype=complex).ravel()
    if v.size != e.size:
        return False
    return bool(np.allclose(v, e))


def _mat_is(x, expect):
    """True iff x normalizes to the expected matrix, shape included."""
    m = _mat(x)
    e = np.asarray(expect, dtype=complex)
    if m.shape != e.shape:
        return False
    return bool(np.allclose(m, e))


def _flat_is(x, expect):
    """True iff x is a FLAT length-n vector equal to expect. An (n, 1) column
    (or (1, n) row) matrix fails the guard, mat_vec must return 1-D."""
    v = np.asarray(x, dtype=complex)
    e = np.asarray(expect, dtype=complex).ravel()
    if v.shape != e.shape:
        return False
    return bool(np.allclose(v, e))


# ----------------------------------------------------------------------
def check04_1(vec_add, scalar_mult):
    """Exercise 4.1 - vectors in C^n: elementwise + and scalar * (sections 4.2-4.4)."""
    X41 = [5j, 5 - 1j, 7 + 10j]   # Quiz 4.1's X
    Y41 = [-2j, 3 + 5j, 12]       # Quiz 4.1's Y
    tests = [
        ("vec_add([7j,0,4], [1-2j,5+1j,-3]) is [1+5j, 5+1j, 1], section "
         "4.2's worked example",
         lambda: _vec_is(vec_add([7j, 0, 4], [1 - 2j, 5 + 1j, -3]),
                         [1 + 5j, 5 + 1j, 1]),
         "elementwise: (7i)+(1−2i) = 1+5i in the first slot"),
        ("scalar_mult(2+5j, [7j,0,4]) is [-35+14j, 0, 8+20j], section "
         "4.3's worked example",
         lambda: _vec_is(scalar_mult(2 + 5j, [7j, 0, 4]),
                         [-35 + 14j, 0, 8 + 20j]),
         "(2+5i)·7i = 14i + 35i² = −35 + 14i, module 1's i² at work in "
         "slot one"),
        ("vec_add(X, Y) is [3j, 8+4j, 19+10j], Quiz 4.1's X+Y",
         lambda: _vec_is(vec_add(X41, Y41), [3j, 8 + 4j, 19 + 10j]),
         None),
        ("X − Y via vec_add(X, scalar_mult(-1, Y)) is [7j, 2-6j, -5+10j], "
         "Quiz 4.1, composed from your own functions",
         lambda: _vec_is(vec_add(X41, scalar_mult(-1, Y41)),
                         [7j, 2 - 6j, -5 + 10j]),
         "subtraction is adding the additive inverse, section 4.4; if this "
         "fails but 1–3 pass, scalar_mult mishandles c = −1"),
        ("c1·X + c2·Y is [-45+8j, 45+23j, -44+9j], Quiz 4.1, with c1 = 2+7i "
         "and c2 = 1−5i, composed from your own functions",
         lambda: _vec_is(vec_add(scalar_mult(2 + 7j, X41),
                                 scalar_mult(1 - 5j, Y41)),
                         [-45 + 8j, 45 + 23j, -44 + 9j]),
         None),
        ("scalar_mult(1j, [1, 1j]) is [1j, -1], multiplying a vector by i",
         lambda: _vec_is(scalar_mult(1j, [1, 1j]), [1j, -1]),
         "i·i = −1: the second entry is a plain real −1"),
    ]
    _run(tests, "Exercise 4.1")


# ----------------------------------------------------------------------
def check04_2(transpose_m, conjugate_m, dagger):
    """Exercise 4.2 - transpose, conjugate, dagger (sections 4.6-4.7)."""
    tests = [
        ("transpose_m(A) is [[1+1j, -3],[2, 1-1j]], rows become columns, "
         "values untouched",
         lambda: _mat_is(transpose_m(_QUIZ42_A), [[1 + 1j, -3], [2, 1 - 1j]]),
         "transpose moves entries; it conjugates NOTHING"),
        ("conjugate_m(A) is [[1-1j, 2],[-3, 1+1j]], signs of i flip, "
         "nothing moves",
         lambda: _mat_is(conjugate_m(_QUIZ42_A), [[1 - 1j, 2], [-3, 1 + 1j]]),
         "conjugate touches values; it moves NOTHING"),
        ("dagger(A) is [[1-1j, -3],[2, 1+1j]], Quiz 4.2's A-dagger: both "
         "at once",
         lambda: _mat_is(dagger(_QUIZ42_A), [[1 - 1j, -3], [2, 1 + 1j]]),
         "if your dagger equals the transpose, the conjugate went missing; "
         "if it equals the conjugate, the transpose did"),
        ("dagger(B) is [[-1, 6-11j],[-5j, 5+9j]], Quiz 4.2's B",
         lambda: _mat_is(dagger(_QUIZ42_B), [[-1, 6 - 11j], [-5j, 5 + 9j]]),
         None),
        ("idempotence: dagger(dagger(B)) is B again, section 4.7",
         lambda: _mat_is(dagger(dagger(_QUIZ42_B)), _QUIZ42_B),
         "two daggers must cancel exactly: conjugate twice = nothing, "
         "transpose twice = nothing"),
        ("dagger on a non-square 3×2: dagger([[1j,2],[3,4j],[5,6]]) is "
         "[[-1j, 3, 5],[2, -4j, 6]], shape (2, 3)",
         lambda: _mat_is(dagger([[1j, 2], [3, 4j], [5, 6]]),
                         [[-1j, 3, 5], [2, -4j, 6]]),
         "dagger flips the SHAPE too: (3, 2) → (2, 3)"),
    ]
    _run(tests, "Exercise 4.2")


# ----------------------------------------------------------------------
def check04_3(mat_mult):
    """Exercise 4.3 - matrix multiplication from the definition (section 4.8)."""
    tests = [
        ("section 4.8's worked example: P (3×3) · Q (3×2) reproduced, all "
         "six entries",
         lambda: _mat_is(mat_mult(_P48, _Q48),
                         [[-4 + 1j, 9], [-1 + 6j, 44 - 18j],
                          [-5 - 2j, 19 + 32j]]),
         "R[j,l] = Σₖ P[j,k]·Q[k,l], top-left is (3+2i)·0 + 1·i + 2i·2i "
         "= −4 + i"),
        ("Quiz 4.3: mat_mult(A, B) is [[7-9j, 15+3j],[19+3j, -3+21j]]",
         lambda: _mat_is(mat_mult(_QUIZ43_A, _QUIZ43_B),
                         [[7 - 9j, 15 + 3j], [19 + 3j, -3 + 21j]]),
         None),
        ("Quiz 4.3 reversed: mat_mult(B, A) is [[-3+3j, 3-3j],[23-3j, 7+9j]] "
         ", NOT equal to A·B",
         lambda: _mat_is(mat_mult(_QUIZ43_B, _QUIZ43_A),
                         [[-3 + 3j, 3 - 3j], [23 - 3j, 7 + 9j]]),
         "if this equals your answer to A·B, your loop indexes are symmetric "
         "somewhere they must not be"),
        ("identity: mat_mult(I2, A) and mat_mult(A, I2) both give A back, "
         "section 4.9",
         lambda: (_mat_is(mat_mult(_I2, _QUIZ43_A), _QUIZ43_A)
                  and _mat_is(mat_mult(_QUIZ43_A, _I2), _QUIZ43_A)),
         None),
        ("shape law: mat_mult of a (2×3) and a (3×2) has shape (2, 2) and "
         "equals [[1, 1+1j],[2j, 0]]",
         lambda: _mat_is(mat_mult([[1, 0, 1j], [0, 2, 0]],
                                  [[1, 1], [1j, 0], [0, 1]]),
                         [[1, 1 + 1j], [2j, 0]]),
         "the k-loop runs over the INNER dimension (3 here); the result is "
         "outer × outer = 2×2"),
        ("column vector: mat_mult(H2, [[1],[0]]) is [[0.7071...],[0.7071...]] "
         ", a matrix times a one-column matrix",
         lambda: _mat_is(mat_mult(_H2, [[1], [0]]), [[_S2], [_S2]]),
         "a vector is a matrix with one column (section 4.6), shapes "
         "(2,2)·(2,1) → (2,1); this exact product is about to matter"),
    ]
    _run(tests, "Exercise 4.3")


# ----------------------------------------------------------------------
def check04_4(dagger_of_product):
    """Exercise 4.4 - (P·Q)-dagger = Q-dagger · P-dagger (section 4.10, prop. 7)."""
    _DAB = np.array([[7 + 9j, 19 - 3j], [15 - 3j, -3 - 21j]], dtype=complex)
    _E48 = (_P48 @ _Q48).conj().T          # (P·Q)† for section 4.8's pair, (2, 3)
    _SAN_P = np.array([[1j, 1], [0, 2]], dtype=complex)
    _SAN_Q = np.array([[1, 1j], [1, 0]], dtype=complex)
    _SAN_E = (_SAN_P @ _SAN_Q).conj().T    # checker-internal recomputation

    def _sides(P, Q):
        got = dagger_of_product(P, Q)
        return _mat(got[0]), _mat(got[1])

    def t3():
        lhs, rhs = _sides(_QUIZ43_A, _QUIZ43_B)
        return lhs.shape == rhs.shape and bool(np.allclose(lhs, rhs))

    def t4():
        lhs, rhs = _sides(_P48, _Q48)
        return (lhs.shape == (2, 3) and rhs.shape == (2, 3)
                and bool(np.allclose(lhs, _E48))
                and bool(np.allclose(rhs, _E48)))

    def t5():
        lhs, rhs = _sides(_I2, _QUIZ43_A)
        da = _QUIZ43_A.conj().T
        return _mat_is(lhs, da) and _mat_is(rhs, da)

    def t6():
        lhs, rhs = _sides(_SAN_P, _SAN_Q)
        return _mat_is(lhs, _SAN_E) and _mat_is(rhs, _SAN_E)

    tests = [
        ("Quiz 4.3's (A, B): lhs is [[7+9j, 19-3j],[15-3j, -3-21j]], the "
         "dagger of A·B",
         lambda: _mat_is(_sides(_QUIZ43_A, _QUIZ43_B)[0], _DAB),
         "dagger the PRODUCT: conjugate and transpose all four entries "
         "of A·B"),
        ("Quiz 4.3's (A, B): rhs is the same matrix",
         lambda: _mat_is(_sides(_QUIZ43_A, _QUIZ43_B)[1], _DAB),
         "rhs must be mat_mult(dagger(Q), dagger(P)), Q-dagger comes FIRST; "
         "P†·Q† is the classic wrong answer and does NOT equal the lhs"),
        ("Quiz 4.3's (A, B): lhs equals rhs, section 4.10's property 7, "
         "holding",
         t3,
         None),
        ("non-square shapes: section 4.8's P (3×3) and Q (3×2), lhs and rhs "
         "both have shape (2, 3) and agree",
         t4,
         "(P·Q)† has shape (p, m), the reversal is forced by the shapes "
         "alone: Q† (2×3) · P† (3×3) works; P†·Q† cannot even be multiplied"),
        ("with the identity: dagger_of_product(I2, A), both sides equal "
         "dagger(A)",
         t5,
         None),
        ("sanity on [[1j,1],[0,2]] and [[1,1j],[1,0]]: lhs and rhs both match "
         "the checker's own recomputation of (P·Q)†",
         t6,
         None),
    ]
    _run(tests, "Exercise 4.4")


# ----------------------------------------------------------------------
def check04_5(mat_vec):
    """Exercise 4.5 - a matrix acting on a vector (sections 4.6 + 4.8)."""
    _Y2 = [[0, -1j], [1j, 0]]
    tests = [
        ("mat_vec([[1,0],[0,1]], [3+1j, 2]) is [3+1j, 2], the identity does "
         "nothing (section 4.9)",
         lambda: _flat_is(mat_vec([[1, 0], [0, 1]], [3 + 1j, 2]), [3 + 1j, 2]),
         "return a FLAT length-2 array, not a 2×1 matrix"),
        ("mat_vec([[0,1],[1,0]], [1, 0]) is [0, 1], the flip matrix swaps "
         "the entries",
         lambda: _flat_is(mat_vec([[0, 1], [1, 0]], [1, 0]), [0, 1]),
         None),
        ("mat_vec(H2, [1, 0]) is [0.70710678, 0.70710678], the pair from "
         "two finales ago",
         lambda: _flat_is(mat_vec(_H2, [1, 0]), [_S2, _S2]),
         "(1/√2)(1·1 + 1·0) = √2/2 in both slots"),
        ("mat_vec(H2, [0.70710678, 0.70710678]) is [1, 0], H undoes H",
         lambda: _flat_is(mat_vec(_H2, [_S2, _S2]), [1, 0]),
         None),
        ("mat_vec([[0,-1j],[1j,0]], [1, 0]) is [0, 1j], the third famous "
         "matrix",
         lambda: _flat_is(mat_vec(_Y2, [1, 0]), [0, 1j]),
         None),
        ("3×3: mat_vec(section 4.8's P, [1, 0, 1j]) is [1+2j, 4, 1j], n = 3 "
         "works too",
         lambda: _flat_is(mat_vec(_P48, [1, 0, 1j]), [1 + 2j, 4, 1j]),
         "the sum in slot j runs over ALL of row j: P[j,0]·v[0] + P[j,1]·v[1] "
         "+ P[j,2]·v[2]"),
    ]
    _run(tests, "Exercise 4.5")


# ----------------------------------------------------------------------
def check04_6(circuit_amplitudes):
    """Exercise 4.6 (finale) - gate sequences vs your own matrix products.
    Graded purely on the returned numbers, this file never imports qiskit."""
    _QNOTE = ("the finale needs qiskit + qiskit-aer, pip install qiskit "
              "qiskit-aer, then restart the kernel and re-run Setup; it is "
              "OPTIONAL for unit 1, so skipping the finale is fine too")

    def close(seq, expect):
        v = _vecn(circuit_amplitudes(seq))
        return v.size == 2 and bool(np.allclose(v, expect, atol=1e-6))

    tests = [
        ("circuit_amplitudes('H') is [√2/2, √2/2]",
         lambda: close('H', [_S2, _S2]),
         "H on [1,0], Exercise 4.5's test 3, now on hardware; and " + _QNOTE),
        ("circuit_amplitudes('HS') is [√2/2, i·√2/2], module 1's finale, "
         "reborn as the matrix product S·H",
         lambda: close('HS', [_S2, _S2 * 1j]),
         "'HS' means H FIRST, as matrices that is S·H (rightmost acts "
         "first); and " + _QNOTE),
        ("circuit_amplitudes('HH') is [1, 0], H·H = I: the matrix that "
         "undoes itself",
         lambda: close('HH', [1, 0]),
         _QNOTE),
        ("circuit_amplitudes('X') is [0, 1], the flip matrix flips",
         lambda: close('X', [0, 1]),
         _QNOTE),
        ("circuit_amplitudes('XH') is [√2/2, -√2/2], X first, then H: the "
         "matrix product is H·X",
         lambda: close('XH', [_S2, -_S2]),
         "if you got [√2/2, √2/2], the gates were applied in reverse, 'XH' "
         "applies X FIRST; and " + _QNOTE),
        ("circuit_amplitudes('HSSH') is [0, 1], H·S·S·H = X: four gates "
         "make a flip",
         lambda: close('HSSH', [0, 1]),
         "S·S = [[1,0],[0,−1]], and H·(S·S)·H is exactly the flip matrix, "
         "verify with your own mat_mult; and " + _QNOTE),
    ]
    _run(tests, "Exercise 4.6 (finale)")
