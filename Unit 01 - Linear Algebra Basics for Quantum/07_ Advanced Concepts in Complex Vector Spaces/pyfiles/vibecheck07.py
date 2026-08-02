"""
Auto-checkers ("the referee") for Vibe Coding 07 - Eigenvalues, Hermitian and
Unitary Matrices. Students run these to verify their AI-generated code. Each
checker prints pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never import qiskit or Aer, even
though the finale (Exercise 7.6) grades code that builds circuits and runs
them on a local AerSimulator. Vector returns are normalized with
np.asarray(..., dtype=complex).ravel() (which digests the statevector objects
Aer returns); predicate returns with bool(...); matrices with a complex-array
cast.
"""
import numpy as np

_S2 = np.sqrt(2) / 2
_H = _S2 * np.array([[1, 1], [1, -1]], dtype=complex)
_S = np.array([[1, 0], [0, 1j]], dtype=complex)
_U72A = 0.5 * np.array([[1 + 1j, 1 + 1j], [1 - 1j, -1 + 1j]], dtype=complex)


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
    """Normalize a vector/state return to a flat complex array. Works on
    lists, arrays, tuples of numbers, and the statevector objects Aer
    returns alike."""
    return np.asarray(x, dtype=complex).ravel()


def _mat(x):
    """Normalize a matrix to a complex NumPy array."""
    return np.asarray(x, dtype=complex)


def _vec_is(x, expect, atol=1e-8):
    """True iff x normalizes to a complex vector allclose to `expect`."""
    v = _vecn(x)
    e = _vecn(expect)
    return v.size == e.size and bool(np.allclose(v, e, atol=atol))


def _is_true(r):
    """True iff a predicate return is truthy (bool cast, None rejected)."""
    return r is not None and bool(r)


def _is_false(r):
    """True iff a predicate return is an honest falsy answer, None (an
    unfilled scaffold) does not count as False."""
    return r is not None and not bool(r)


# ----------------------------------------------------------------------
def check07_1(is_hermitian):
    """Exercise 7.1 - Hermitian means A-dagger = A (section 7.3)."""
    tests = [
        ("is_hermitian([[1, 2-i], [2+i, 0]]) is True, section 7.3's first "
         "example",
         lambda: _is_true(is_hermitian([[1, 2 - 1j], [2 + 1j, 0]])),
         "dagger = conjugate + transpose, compare with allclose"),
        ("is_hermitian on section 7.3's 3×3 example is True",
         lambda: _is_true(is_hermitian([[-1, 1 - 2j, 0],
                                        [1 + 2j, 0, 1j],
                                        [0, -1j, 1]])),
         None),
        ("is_hermitian([[1, i], [i, 1]]) is False, symmetric but NOT "
         "Hermitian",
         lambda: _is_false(is_hermitian([[1, 1j], [1j, 1]])),
         "A^T = A here, but the dagger also CONJUGATES: A† has −i where A "
         "has i, for complex matrices symmetry is not enough (§7.3)"),
        ("is_hermitian([[2, -i], [i, 1]]) is True, Quiz 7.1",
         lambda: _is_true(is_hermitian([[2, -1j], [1j, 1]])),
         None),
        ("is_hermitian on Quiz 7.1's 3×3 [[1,1+i,2i],[1-i,5,-3],[-2i,-3,0]] "
         "is True",
         lambda: _is_true(is_hermitian([[1, 1 + 1j, 2j],
                                        [1 - 1j, 5, -3],
                                        [-2j, -3, 0]])),
         None),
        ("is_hermitian([[1, 1], [0, 1]]) is False",
         lambda: _is_false(is_hermitian([[1, 1], [0, 1]])),
         None),
    ]
    _run(tests, "Exercise 7.1")


# ----------------------------------------------------------------------
def check07_2(is_unitary):
    """Exercise 7.2 - unitary means U-dagger . U = I (section 7.4)."""
    _rot = np.array([[np.cos(0.7), -np.sin(0.7)],
                     [np.sin(0.7), np.cos(0.7)]], dtype=complex)
    _3x3 = 0.5 * np.array([[1, -1j, -1 + 1j],
                           [1j, 1, 1 + 1j],
                           [1 + 1j, -1 + 1j, 0]], dtype=complex)
    tests = [
        ("is_unitary(½·[[1+i, 1+i], [1-i, -1+i]]) is True, Quiz 7.2a",
         lambda: _is_true(is_unitary(_U72A)),
         "U†U must be the identity, dagger, matrix-multiply, allclose vs "
         "np.eye"),
        ("is_unitary(H) is True (H = √2/2 · [[1,1],[1,-1]])",
         lambda: _is_true(is_unitary(_H)),
         None),
        ("is_unitary(S) is True (S = [[1,0],[0,i]])",
         lambda: _is_true(is_unitary(_S)),
         None),
        ("is_unitary(rotation, θ=0.7) is True, section 7.4's first example",
         lambda: _is_true(is_unitary(_rot)),
         None),
        ("is_unitary on section 7.4's 3×3 ½·[[1,-i,-1+i],[i,1,1+i],"
         "[1+i,-1+i,0]] is True",
         lambda: _is_true(is_unitary(_3x3)),
         None),
        ("is_unitary([[1, 1], [0, 1]]) is False and is_unitary(2·H) is False",
         lambda: (_is_false(is_unitary([[1, 1], [0, 1]]))
                  and _is_false(is_unitary(2 * _H))),
         "2H stretches every length by 2, unitaries stretch nothing"),
        ("is_unitary([[1, 1], [1, -1]]) is False, H without its 1/√2",
         lambda: _is_false(is_unitary([[1, 1], [1, -1]])),
         "the 1/√2 is what makes H unitary, without it U†U = 2I, not I"),
    ]
    _run(tests, "Exercise 7.2")


# ----------------------------------------------------------------------
def check07_3(is_eigenpair):
    """Exercise 7.3 - verify A . v = c . v by multiplication (sections 7.1-7.2)."""
    tests = [
        ("is_eigenpair([[6,-1.5],[3,1.5]], [1,1], 4.5) is True, section "
         "7.1's worked example",
         lambda: _is_true(is_eigenpair([[6, -1.5], [3, 1.5]], [1, 1], 4.5)),
         "A·v = [4.5, 4.5] = 4.5·[1,1], multiply and compare with allclose"),
        ("is_eigenpair([[0,1],[-2,-3]], [1,-1], -1) is True, section 7.2's "
         "example",
         lambda: _is_true(is_eigenpair([[0, 1], [-2, -3]], [1, -1], -1)),
         None),
        ("is_eigenpair([[0,1],[-2,-3]], [-1,2], -2) is True, its second "
         "eigenpair",
         lambda: _is_true(is_eigenpair([[0, 1], [-2, -3]], [-1, 2], -2)),
         None),
        ("wrong eigenvalue: is_eigenpair([[6,-1.5],[3,1.5]], [1,1], 5) is "
         "False",
         lambda: _is_false(is_eigenpair([[6, -1.5], [3, 1.5]], [1, 1], 5)),
         None),
        ("is_eigenpair([[2,-4],[-1,-1]], [4,-1], 3) is True, Quiz 7.1a",
         lambda: _is_true(is_eigenpair([[2, -4], [-1, -1]], [4, -1], 3)),
         None),
        ("scaling freedom: is_eigenpair([[0,1],[-2,-3]], [7,-7], -1) is True "
         ", multiples of an eigenvector are eigenvectors",
         lambda: _is_true(is_eigenpair([[0, 1], [-2, -3]], [7, -7], -1)),
         "A·(7v) = 7·(A·v) = 7·c·v = c·(7v)"),
        ("zero-vector guard: is_eigenpair([[6,-1.5],[3,1.5]], [0,0], 0) is "
         "False",
         lambda: _is_false(is_eigenpair([[6, -1.5], [3, 1.5]], [0, 0], 0)),
         "v = 0 satisfies A·v = c·v for EVERY c, that is why §7.2's "
         "definition excludes it; return False for the zero vector"),
    ]
    _run(tests, "Exercise 7.3")


# ----------------------------------------------------------------------
def check07_4(eigenvalues_sorted):
    """Exercise 7.4 - all eigenvalues at once, sorted (sections 7.1-7.3)."""
    def _canon(w):
        """Sort by (real, imag) using ROUNDED keys, so a conjugate pair whose
        real parts differ only by ~1e-16 of LAPACK dust counts as tied and
        either order is accepted. Eigenvalues that genuinely differ in real
        part are still forced into ascending order."""
        w = np.asarray(w, dtype=complex)
        return w[np.lexsort((w.imag.round(9), w.real.round(9)))]

    def eigs_are(A, expect):
        got = _vecn(eigenvalues_sorted(A))
        e = _vecn(expect)
        if got.size != e.size:
            return False
        # the returned order must be ascending in real part (ties, equal to
        # within the dust tolerance, may come in either order)
        r = got.real
        if any(r[i] > r[i + 1] + 1e-9 for i in range(r.size - 1)):
            return False
        return bool(np.allclose(_canon(got), _canon(e)))

    tests = [
        ("eigenvalues_sorted([[2,-4],[-1,-1]]) is [-2, 3], Quiz 7.1a",
         lambda: eigs_are([[2, -4], [-1, -1]], [-2, 3]),
         "np.linalg.eig returns (values, vectors), take [0], sort by real "
         "part"),
        ("eigenvalues_sorted([[3,-2],[4,-1]]) is [1-2i, 1+2i], Quiz 7.1b: "
         "COMPLEX eigenvalues from a real matrix",
         lambda: eigs_are([[3, -2], [4, -1]], [1 - 2j, 1 + 2j]),
         "sorted by real THEN imaginary part, 1−2i before 1+2i (the two "
         "real parts are both 1, so LAPACK's last-digit dust decides the "
         "tie: either order of the conjugate pair is accepted here, but the "
         "PAIR itself must be right)"),
        ("eigenvalues_sorted([[0,1],[-2,-3]]) is [-2, -1], section 7.2's "
         "example",
         lambda: eigs_are([[0, 1], [-2, -3]], [-2, -1]),
         None),
        ("eigenvalues_sorted([[2,-i],[i,1]]) is [0.381966, 2.618034], "
         "Hermitian, so REAL (the (3∓√5)/2 pair)",
         lambda: eigs_are([[2, -1j], [1j, 1]],
                          [(3 - np.sqrt(5)) / 2, (3 + np.sqrt(5)) / 2]),
         "if your answers carry imaginary parts far above 1e-10, something "
         "is off, Hermitian matrices have real eigenvalues"),
        ("eigenvalues_sorted([[6,-1.5],[3,1.5]]) is [3, 4.5], section 7.1's "
         "worked 4.5 plus its partner",
         lambda: eigs_are([[6, -1.5], [3, 1.5]], [3, 4.5]),
         None),
        ("eigenvalues_sorted(H) is [-1, 1], unit-circle eigenvalues for a "
         "unitary",
         lambda: eigs_are(_H, [-1, 1]),
         None),
    ]
    _run(tests, "Exercise 7.4")


# ----------------------------------------------------------------------
def check07_5(evolve_and_undo):
    """Exercise 7.5 - U evolves, U-dagger undoes (section 7.5)."""
    def part(U, v, i):
        return _vecn(evolve_and_undo(U, v)[i])

    def s_both():
        e, r = evolve_and_undo(_S, [_S2, _S2])
        return (_vec_is(e, [_S2, _S2 * 1j]) and _vec_is(r, [_S2, _S2]))

    def m_fails_honestly():
        e, r = evolve_and_undo([[1, 1], [0, 1]], [1, 1])
        r = _vecn(r)
        return (r.size == 2 and bool(np.allclose(r, [2, 3]))
                and not bool(np.allclose(r, [1, 1])))

    tests = [
        ("evolve_and_undo(H, [1,0]): evolved is [√2/2, √2/2]",
         lambda: _vec_is(part(_H, [1, 0], 0), [_S2, _S2]),
         "return the TUPLE (evolved, recovered), evolved first"),
        ("evolve_and_undo(H, [1,0]): recovered is [1, 0], H undone",
         lambda: _vec_is(part(_H, [1, 0], 1), [1, 0]),
         "recovered = U†·(U·v), for unitary U that is v again (§7.5)"),
        ("evolve_and_undo(H, [0.6, 0.8]): recovered is [0.6, 0.8]",
         lambda: _vec_is(part(_H, [0.6, 0.8], 1), [0.6, 0.8]),
         None),
        ("evolve_and_undo(S, [√2/2, √2/2]): evolved is [√2/2, i·√2/2] and "
         "recovered is [√2/2, √2/2], module 1's finale, undone",
         s_both,
         None),
        ("evolve_and_undo(Quiz 7.2a's U, [i, 2]): recovered is [i, 2]",
         lambda: _vec_is(part(_U72A, [1j, 2], 1), [1j, 2]),
         "recovered must be built with the DAGGER (U.conj().T) not U "
         "again: H hid that bug (H† = H), this complex U does not"),
        ("NON-unitary M = [[1,1],[0,1]], v = [1,1]: recovered is [2, 3], "
         "NOT v; your function must report the failure honestly",
         m_fails_honestly,
         "do not special-case anything: just compute U†·U·v, for this M it "
         "is genuinely [2, 3], and that failure is §7.5's whole point"),
    ]
    _run(tests, "Exercise 7.5")


# ----------------------------------------------------------------------
def check07_6(evolve_then_undo):
    """Exercise 7.6 (finale) - gates, then daggers in reverse order: the
    state walks home to [1, 0]. Graded purely on the returned numbers,
    this file never imports qiskit."""
    _QNOTE = ("the finale needs qiskit + qiskit-aer, pip install qiskit "
              "qiskit-aer, then restart the kernel and re-run Setup; it is "
              "OPTIONAL for unit 1, so skipping the finale is fine too")

    def close(x, expect):
        v = _vecn(x)
        return v.size == 2 and bool(np.allclose(v, expect, atol=1e-6))

    def both(seq, em, ef):
        m, f = evolve_then_undo(seq)
        return close(m, em) and close(f, ef)

    tests = [
        ("evolve_then_undo('H'): middle is [√2/2, √2/2]",
         lambda: close(evolve_then_undo('H')[0], [_S2, _S2]),
         "middle = the statevector after running the gates of seq alone, "
         "BEFORE any undo; and " + _QNOTE),
        ("evolve_then_undo('H'): final is [1, 0], H undoes H",
         lambda: close(evolve_then_undo('H')[1], [1, 0]),
         _QNOTE),
        ("evolve_then_undo('HS'): middle is [√2/2, i·√2/2] and final is "
         "[1, 0], the undo is sdg THEN h",
         lambda: both('HS', [_S2, _S2 * 1j], [1, 0]),
         "reverse order, each daggered, S's dagger is the sdg gate "
         "(qc.sdg(0)); if final is not [1,0], check the ORDER of your undo; "
         "and " + _QNOTE),
        ("evolve_then_undo('X'): middle is [0, 1] and final is [1, 0]",
         lambda: both('X', [0, 1], [1, 0]),
         _QNOTE),
        ("evolve_then_undo('SXH'): middle is [√2/2, -√2/2] and final is "
         "[1, 0]",
         lambda: both('SXH', [_S2, -_S2], [1, 0]),
         _QNOTE),
        ("evolve_then_undo('HSSH'): middle is [0, 1] and final is [1, 0]",
         lambda: both('HSSH', [0, 1], [1, 0]),
         _QNOTE),
    ]
    _run(tests, "Exercise 7.6 (finale)")
