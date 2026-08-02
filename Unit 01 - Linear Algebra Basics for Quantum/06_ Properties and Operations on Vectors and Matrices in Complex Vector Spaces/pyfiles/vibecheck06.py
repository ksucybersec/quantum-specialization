"""
Auto-checkers ("the referee") for Vibe Coding 06 - Inner Products, Norms and
Orthogonality. Students run these to verify their AI-generated code. Each
checker prints pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never import qiskit or Aer, even
though the finale (Exercise 6.6) grades code that builds a circuit and runs
it on a local AerSimulator. Numeric returns are normalized with complex(...)
/ float(...) / bool(...); vector returns with _vecn (np.asarray(...,
dtype=complex).ravel(), which also digests the statevector objects Aer
returns).
"""
import numpy as np

_S2 = np.sqrt(2) / 2

# ------- frozen lesson data (section 6.3's Example 3 and Quiz 6.1c) -----------
_A63 = np.array([[1 + 2j, 3 + 4j, 5],
                 [1j, -1, -1j - 1],
                 [4, 4 - 5j, 3]], dtype=complex)
_B63 = np.array([[-2j, 1, -5 + 7j],
                 [1, -1j + 2, -1],
                 [1, 0, 3 + 4j]], dtype=complex)
_QA = np.array([[-2j, 0, 5 + 4j],
                [1, -1, -1 - 1j],
                [0, 4 - 5j, 1]], dtype=complex)
_QB = np.array([[4 - 2j, 1, -5],
                [1j, 2 - 1j, 1],
                [1, 0, 3 + 4j]], dtype=complex)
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


# ----------------------------------------------------------------------
def check06_1(inner_product):
    """Exercise 6.1 - <V1, V2> = V1-dagger . V2 (sections 6.1-6.3)."""
    def vv():
        return complex(inner_product([3, 4, -10j], [3, 4, -10j]))

    tests = [
        ("inner_product([1,2,3], [4,-5,6]) is 12, section 6.3's Example 1",
         lambda: np.isclose(complex(inner_product([1, 2, 3], [4, -5, 6])), 12),
         "real vectors first, with no imaginary parts the dagger is "
         "invisible and <V1, V2> is the familiar dot product"),
        ("inner_product([1+2j,-2,4j], [1j,-5+3j,7]) is 12-33j, section 6.3's "
         "Example 2",
         lambda: np.isclose(complex(inner_product([1 + 2j, -2, 4j],
                                                  [1j, -5 + 3j, 7])), 12 - 33j),
         "if you got 8+23i, the conjugate went missing, np.dot conjugates "
         "nothing; np.vdot conjugates its FIRST argument, which is section "
         "6.1's dagger on V1"),
        ("inner_product([3,4,-10j], [3-2j,0,1+1j]) is -1+4j, Quiz 6.1(a)",
         lambda: np.isclose(complex(inner_product([3, 4, -10j],
                                                  [3 - 2j, 0, 1 + 1j])), -1 + 4j),
         None),
        ("inner_product([-3,-4,10j], [-3+2j,0,-1-1j]) is -1+4j, Quiz 6.1(b): "
         "negating BOTH vectors changes nothing",
         lambda: np.isclose(complex(inner_product([-3, -4, 10j],
                                                  [-3 + 2j, 0, -1 - 1j])), -1 + 4j),
         "conj(−1)·(−1) = 1, the two minus signs cancel through the dagger"),
        ("conjugate symmetry: inner_product(V2, V1) is 12+33j on section 6.3's "
         "pair, swapping the slots conjugates the answer",
         lambda: np.isclose(complex(inner_product([1j, -5 + 3j, 7],
                                                  [1 + 2j, -2, 4j])), 12 + 33j),
         "section 6.2, property 6: <V1, V2> = conj(<V2, V1>)"),
        ("inner_product(V, V) of [3,4,-10j] is 125, exactly real, a squared "
         "length",
         lambda: (abs(vv().imag) < 1e-9 and np.isclose(vv().real, 125)),
         "<V, V> = 9 + 16 + conj(−10i)·(−10i) = 25 + 100, always real and "
         "non-negative (section 6.2, property 1); if you got −75, the dagger "
         "went missing"),
    ]
    _run(tests, "Exercise 6.1")


# ----------------------------------------------------------------------
def check06_2(matrix_inner):
    """Exercise 6.2 - <P, Q> = Trace(P-dagger . Q) (sections 6.1, 6.3)."""
    def aa():
        return complex(matrix_inner(_A63, _A63))

    tests = [
        ("matrix_inner(A, B) is -14+40j, section 6.3's Example 3",
         lambda: np.isclose(complex(matrix_inner(_A63, _B63)), -14 + 40j),
         "Trace(P†·Q): dagger the FIRST matrix, then multiply, then sum the "
         "diagonal"),
        ("Quiz 6.1(c)'s pair gives -21+35j",
         lambda: np.isclose(complex(matrix_inner(_QA, _QB)), -21 + 35j),
         None),
        ("matrix_inner(A, A) of section 6.3's A is real and positive, a "
         "matrix's squared size",
         lambda: (abs(aa().imag) < 1e-9 and aa().real > 0),
         "section 6.2, property 1 holds for matrices too, a missing "
         "conjugate makes this complex"),
        ("matrix_inner(I2, I2) is 2, the identity's inner product with "
         "itself counts its diagonal",
         lambda: np.isclose(complex(matrix_inner(_I2, _I2)), 2),
         None),
        ("conjugate symmetry: matrix_inner(B, A) is -14-40j, the swap "
         "conjugates section 6.3's answer",
         lambda: np.isclose(complex(matrix_inner(_B63, _A63)), -14 - 40j),
         "section 6.2, property 6 extends to matrices: <Q, P> = conj(<P, Q>)"),
    ]
    _run(tests, "Exercise 6.2")


# ----------------------------------------------------------------------
def check06_3(norm_vec):
    """Exercise 6.3 - |V| = sqrt(<V, V>) (section 6.4)."""
    tests = [
        ("norm_vec([9,4,-10]) is sqrt(197) ≈ 14.03567, section 6.4's example",
         lambda: np.isclose(float(norm_vec([9, 4, -10])), np.sqrt(197)),
         "the norm is sqrt(<V, V>), reuse inner_product from Exercise 6.1"),
        ("norm_vec([3,4,-10j]) is sqrt(125) ≈ 11.18034, complex entries, "
         "REAL length",
         lambda: np.isclose(float(norm_vec([3, 4, -10j])), np.sqrt(125)),
         "if you got nan, the dagger went missing, np.dot([3,4,−10j], "
         "[3,4,−10j]) is −75 and sqrt(−75) is nan; the conjugate keeps "
         "<V, V> = 125, real and positive"),
        ("norm_vec([0.6, 0.8]) is 1.0",
         lambda: np.isclose(float(norm_vec([0.6, 0.8])), 1.0),
         None),
        ("norm_vec([1j, 0]) is 1.0, i has length 1",
         lambda: np.isclose(float(norm_vec([1j, 0])), 1.0),
         "conj(i)·i = 1, not i² = −1, the dagger is what makes i a "
         "unit-length number"),
        ("norm_vec([√2/2, i·√2/2]) is 1.0, complex amplitudes, unit length",
         lambda: np.isclose(float(norm_vec([_S2, _S2 * 1j])), 1.0),
         None),
        ("homogeneity: norm_vec((5-5j)·[3,4,-10j]) is |5−5j|·sqrt(125) "
         "≈ 79.056942",
         lambda: np.isclose(
             float(norm_vec((5 - 5j) * np.array([3, 4, -10j], dtype=complex))),
             abs(5 - 5j) * np.sqrt(125)),
         "Quiz 6.2's |c·V| = |c|·|V|, here abs(5−5j)·sqrt(125) = "
         "7.0710678 × 11.180340"),
    ]
    _run(tests, "Exercise 6.3")


# ----------------------------------------------------------------------
def check06_4(is_orthogonal, is_orthonormal_basis):
    """Exercise 6.4 - orthogonal pairs and orthonormal bases (sections 6.5-6.6)."""
    tests = [
        ("is_orthogonal([1,0,-1], [1,√2,1]) is True, section 6.5's Example 1",
         lambda: bool(is_orthogonal([1, 0, -1], [1, np.sqrt(2), 1])) is True,
         None),
        ("is_orthogonal([1,2], [2,-1]) is True and is_orthogonal([1,2], [1,1]) "
         "is False, section 6.5's Example 2, plus a non-example",
         lambda: (bool(is_orthogonal([1, 2], [2, -1])) is True
                  and bool(is_orthogonal([1, 2], [1, 1])) is False),
         None),
        ("is_orthogonal([1,1j], [1j,1]) is True, the conjugate decides",
         lambda: bool(is_orthogonal([1, 1j], [1j, 1])) is True,
         "⟨[1,i],[i,1]⟩ = conj(1)·i + conj(i)·1 = i − i = 0; without the "
         "conjugate you get 2i and the wrong verdict"),
        ("is_orthonormal_basis([[1,0],[0,1]]) is True, the standard basis",
         lambda: bool(is_orthonormal_basis([[1, 0], [0, 1]])) is True,
         None),
        ("is_orthonormal_basis([[√2/2,√2/2],[√2/2,-√2/2]]) is True, the "
         "Hadamard basis",
         lambda: bool(is_orthonormal_basis([[_S2, _S2], [_S2, -_S2]])) is True,
         None),
        ("is_orthonormal_basis([[1,1],[1,-1]]) is False, orthogonal but "
         "NOT normal",
         lambda: bool(is_orthonormal_basis([[1, 1], [1, -1]])) is False,
         "both vectors have length √2, orthoNORMAL needs norm 1 too "
         "(section 6.6)"),
        ("is_orthonormal_basis([[√2/2, i·√2/2],[√2/2, -i·√2/2]]) is True, "
         "the circular basis, complex conjugates and all",
         lambda: bool(is_orthonormal_basis(
             [[_S2, _S2 * 1j], [_S2, -_S2 * 1j]])) is True,
         "the pairwise inner product needs the dagger: ⟨b0,b1⟩ = "
         "(1·1 + conj(i)·(−i))/2 = (1 − 1)/2 = 0"),
    ]
    _run(tests, "Exercise 6.4")


# ----------------------------------------------------------------------
def check06_5(project):
    """Exercise 6.5 - projection of V1 onto V2 (section 6.7)."""
    def resid_ok():
        # along + across: the residual must be orthogonal to V2, checked on
        # a real pair AND a complex pair (the complex one catches a swapped
        # coefficient order, which real vectors cannot see).
        for V1, V2 in (([3, 4], [1, 1]), ([1, 1j], [1, 1])):
            r = _vecn(V1) - _vecn(project(V1, V2))
            if r.size != 2 or abs(np.vdot(np.asarray(V2, dtype=complex),
                                          r)) > 1e-9:
                return False
        return True

    tests = [
        ("project([3,4], [1,0]) is [3, 0], the shadow on the x-axis",
         lambda: _vec_is(project([3, 4], [1, 0]), [3, 0]),
         "the shadow on the x-axis keeps only the x-component"),
        ("project([3,4], [0,1]) is [0, 4]",
         lambda: _vec_is(project([3, 4], [0, 1]), [0, 4]),
         None),
        ("project([3,4], [1,1]) is [3.5, 3.5]",
         lambda: _vec_is(project([3, 4], [1, 1]), [3.5, 3.5]),
         "coefficient = ⟨V2,V1⟩/⟨V2,V2⟩ = 7/2"),
        ("project([1,2], [2,-1]) is [0, 0], projecting onto an orthogonal "
         "direction leaves nothing (section 6.5's pair)",
         lambda: _vec_is(project([1, 2], [2, -1]), [0, 0]),
         None),
        ("project(V, V) is V for V = [0.6, 0.8j], a vector is its own shadow",
         lambda: _vec_is(project([0.6, 0.8j], [0.6, 0.8j]), [0.6, 0.8j]),
         None),
        ("residual orthogonality: V1 − project(V1, V2) is orthogonal to V2, "
         "for V1=[3,4] AND for the complex V1=[1,i], both onto V2=[1,1]",
         resid_ok,
         "if the residual is not orthogonal, check the ORDER: the "
         "coefficient is ⟨V2,V1⟩ over ⟨V2,V2⟩, the direction vector V2 is "
         "the daggered one"),
    ]
    _run(tests, "Exercise 6.5")


# ----------------------------------------------------------------------
def check06_6(hadamard_zero_fraction):
    """Exercise 6.6 (finale) - Hadamard-basis measurement: the '0' fraction
    approximates |<h+, psi>|^2. Graded purely on the returned number, this
    file never imports qiskit."""
    _QNOTE = ("the finale needs qiskit + qiskit-aer, pip install qiskit "
              "qiskit-aer, then restart the kernel and re-run Setup; it is "
              "OPTIONAL for unit 1, so skipping the finale is fine too")

    def close(psi, expect, tol):
        return abs(float(hadamard_zero_fraction(psi, 20000)) - expect) < tol

    tests = [
        ("hadamard_zero_fraction([√2/2, √2/2], 20000) ≈ 1.0, the basis "
         "vector itself",
         lambda: close([_S2, _S2], 1.0, 0.01),
         "⟨h+, h+⟩ = 1, so probability 1, every shot clicks '0'; and "
         + _QNOTE),
        ("hadamard_zero_fraction([√2/2, -√2/2], 20000) ≈ 0.0",
         lambda: close([_S2, -_S2], 0.0, 0.01),
         "[√2/2, −√2/2] is orthogonal to h+, so probability 0, remember "
         "get_counts OMITS outcomes that never occurred: counts.get('0', 0); "
         "and " + _QNOTE),
        ("hadamard_zero_fraction([1, 0], 20000) ≈ 0.5, a perfect coin flip",
         lambda: close([1, 0], 0.5, 0.02),
         _QNOTE),
        ("hadamard_zero_fraction([0.6, 0.8], 20000) ≈ 0.98",
         lambda: close([0.6, 0.8], 0.98, 0.01),
         "|⟨h+, ψ⟩|² = |(0.6+0.8)/√2|² = 0.98, if you got ≈ 0.36, the H "
         "gate never made it into the circuit (that is the STANDARD-basis "
         "answer |0.6|²); and " + _QNOTE),
        ("hadamard_zero_fraction([0.6, -0.8], 20000) ≈ 0.02, one sign flip, "
         "certainty to almost-never",
         lambda: close([0.6, -0.8], 0.02, 0.01),
         _QNOTE),
        ("hadamard_zero_fraction([0, 1], 20000) ≈ 0.5",
         lambda: close([0, 1], 0.5, 0.02),
         _QNOTE),
    ]
    _run(tests, "Exercise 6.6 (finale)")
