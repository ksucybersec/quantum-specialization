"""
Auto-checkers ("the referee") for Vibe Coding 05 - Linear Combination,
Independence, Basis and Dimensions. Students run these to verify their
AI-generated code. Each checker prints pass/fail per test with hints, never
raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never import qiskit or Aer, even
though the finale (Exercise 5.6) grades code that builds a circuit and runs
it on a local AerSimulator. Vector returns are normalized with
np.asarray(..., dtype=complex).ravel() (which digests the statevector
objects Aer returns) plus a length guard; bool/int returns are cast with
bool(...) / int(...).
"""
import numpy as np

_S2 = np.sqrt(2) / 2

# Frozen expected arrays, section 5.5's worked example and Quiz 5.3 Q1b:
# H·[1/2, √3i/2] = [(1+√3i)/(2√2), (1−√3i)/(2√2)]
_EX55 = np.array([0.35355339 + 0.61237244j, 0.35355339 - 0.61237244j])
# H·[i/√3, √2/√3] = [(i+√2)/√6, (i−√2)/√6]
_Q53B = np.array([0.57735027 + 0.40824829j, -0.57735027 + 0.40824829j])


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


def _vecn(x, n):
    """Normalize a vector return to a flat complex array, guarding the length:
    returns None unless the result has exactly n entries. Digests lists,
    tuples, NumPy arrays, and the statevector objects Aer returns alike."""
    v = np.asarray(x, dtype=complex).ravel()
    return v if v.size == n else None


def _vec_is(x, expect, atol=1e-8):
    """True iff x normalizes to a complex vector of the SAME length as
    `expect` and matches it entrywise. (The length guard catches functions
    that concatenate instead of summing.)"""
    e = np.asarray(expect, dtype=complex).ravel()
    v = _vecn(x, e.size)
    return v is not None and bool(np.allclose(v, e, atol=atol))


# ----------------------------------------------------------------------
def check05_1(linear_combination):
    """Exercise 5.1 - linear combinations c0·V0 + ... + c_{n-1}·V_{n-1}
    (section 5.1)."""
    tests = [
        ("linear_combination([2, 3], [[1,0],[0,1]]) is [2, 3], coefficients "
         "on the standard basis are just coordinates",
         lambda: _vec_is(linear_combination([2, 3], [[1, 0], [0, 1]]), [2, 3]),
         "c0·[1,0] + c1·[0,1] = [c0, c1], scale each vector by its "
         "coefficient and sum"),
        ("linear_combination([1, 1, -1], [[1,1,1],[1,1,0],[2,2,1]]) is "
         "[0, 0, 0], section 5.2's dependent set, caught in the act",
         lambda: _vec_is(linear_combination([1, 1, -1],
                                            [[1, 1, 1], [1, 1, 0], [2, 2, 1]]),
                         [0, 0, 0]),
         "V0 + V1 − V2 must vanish, that is exactly what \"not independent\" "
         "means (section 5.1)"),
        ("linear_combination([2, -1, -1], [[1,1,0],[1,2,-1],[1,0,1]]) is "
         "[0, 0, 0], Quiz 5.1's first set, dependent too",
         lambda: _vec_is(linear_combination([2, -1, -1],
                                            [[1, 1, 0], [1, 2, -1],
                                             [1, 0, 1]]),
                         [0, 0, 0]),
         None),
        ("complex coefficients: linear_combination([1j, 2], [[1,0],[0,1j]]) "
         "is [i, 2i]",
         lambda: _vec_is(linear_combination([1j, 2], [[1, 0], [0, 1j]]),
                         [1j, 2j]),
         "coefficients are COMPLEX scalars, module 4's scalar_mult, summed"),
        ("one vector: linear_combination([5], [[1, 1j]]) is [5, 5i]",
         lambda: _vec_is(linear_combination([5], [[1, 1j]]), [5, 5j]),
         None),
        ("length preserved: combining three 3-vectors returns a 3-vector",
         lambda: _vecn(linear_combination([1, 1, -1],
                                          [[1, 1, 1], [1, 1, 0], [2, 2, 1]]),
                       3) is not None,
         "the sum of length-3 vectors is a length-3 vector, do not "
         "concatenate"),
    ]
    _run(tests, "Exercise 5.1")


# ----------------------------------------------------------------------
def check05_2(is_independent):
    """Exercise 5.2 - the independence detector (sections 5.1-5.2)."""
    tests = [
        ("is_independent([[1,1,1],[0,1,1],[0,0,1]]) is True, section 5.2's "
         "independent set",
         lambda: bool(is_independent([[1, 1, 1], [0, 1, 1],
                                      [0, 0, 1]])) is True,
         "column-stack the vectors, take np.linalg.det, test abs(det) > 1e-10"),
        ("is_independent([[1,1,1],[1,1,0],[2,2,1]]) is False, section 5.2's "
         "dependent set",
         lambda: bool(is_independent([[1, 1, 1], [1, 1, 0],
                                      [2, 2, 1]])) is False,
         "V0 + V1 = V2 here, so the determinant is exactly 0"),
        ("is_independent([[1,1,0],[1,2,-1],[1,0,1]]) is False, Quiz 5.1 set 1",
         lambda: bool(is_independent([[1, 1, 0], [1, 2, -1],
                                      [1, 0, 1]])) is False,
         None),
        ("is_independent([[2,-1,1],[3,-4,-2],[5,-10,-8]]) is False, Quiz 5.1 "
         "set 2: det ≈ −1.2e-14, which is float dust, not independence",
         lambda: bool(is_independent([[2, -1, 1], [3, -4, -2],
                                      [5, -10, -8]])) is False,
         "compare abs(det) > 1e-10, the exact-zero test det != 0 is defeated "
         "by 1e-14 of dust"),
        ("is_independent([[1,0],[0,1]]) and is_independent([[1,1],[1,-1]]) "
         "are both True, Quiz 5.2's two bases of C²",
         lambda: (bool(is_independent([[1, 0], [0, 1]])) is True
                  and bool(is_independent([[1, 1], [1, -1]])) is True),
         None),
        ("is_independent([[1,2],[2,4]]) is False, one vector is twice the "
         "other",
         lambda: bool(is_independent([[1, 2], [2, 4]])) is False,
         None),
        ("complex: is_independent([[1, 1j],[1j, -1]]) is False, the second "
         "column is i times the first",
         lambda: bool(is_independent([[1, 1j], [1j, -1]])) is False,
         "dependence can hide behind an i: [1j, −1] = i·[1, 1j], complex "
         "scalars count (section 5.1)"),
    ]
    _run(tests, "Exercise 5.2")


# ----------------------------------------------------------------------
def check05_3(coordinates_in):
    """Exercise 5.3 - coordinates of v in a basis, via solve (section 5.3)."""
    def rebuild_ok():
        basis = [[1, 1], [1, -1]]
        v = np.array([2, 3 + 1j])
        c = _vecn(coordinates_in([2, 3 + 1j], basis), 2)
        if c is None:
            return False
        rebuilt = sum(ck * np.asarray(bk, dtype=complex)
                      for ck, bk in zip(c, basis))
        return bool(np.allclose(rebuilt, v))

    tests = [
        ("coordinates_in([3,5,6], [[1,1,1],[0,1,1],[0,0,1]]) is [3, 2, 1], "
         "section 5.2's independent set as a working basis",
         lambda: _vec_is(coordinates_in([3, 5, 6],
                                        [[1, 1, 1], [0, 1, 1], [0, 0, 1]]),
                         [3, 2, 1]),
         "the basis vectors go in as COLUMNS, if you got [-2, -1, 6], they "
         "went in as rows"),
        ("coordinates_in([2,0], [[1,1],[1,-1]]) is [1, 1], Quiz 5.2's B2",
         lambda: _vec_is(coordinates_in([2, 0], [[1, 1], [1, -1]]), [1, 1]),
         "[2, 0] = 1·[1,1] + 1·[1,−1]"),
        ("coordinates_in([7, -2+1j], [[1,0],[0,1]]) is [7, -2+1j], "
         "standard-basis coordinates are the entries themselves (section 5.3)",
         lambda: _vec_is(coordinates_in([7, -2 + 1j], [[1, 0], [0, 1]]),
                         [7, -2 + 1j]),
         None),
        ("complex basis: coordinates_in([1, 0], [[1, 1j],[1, -1j]]) is "
         "[0.5, 0.5]",
         lambda: _vec_is(coordinates_in([1, 0], [[1, 1j], [1, -1j]]),
                         [0.5, 0.5]),
         None),
        ("rebuild test: for v = [2, 3+1j] in the basis {[1,1],[1,-1]}, "
         "Σ cₖ·bₖ of the returned coefficients lands back on v",
         rebuild_ok,
         "whatever c you return must satisfy c0·[1,1] + c1·[1,−1] = v, that "
         "equation IS the definition"),
        ("coordinates_in([1, 1], [[0.6, 0.8],[-0.8, 0.6]]) is [1.4, -0.2], "
         "a rotated basis",
         lambda: _vec_is(coordinates_in([1, 1], [[0.6, 0.8], [-0.8, 0.6]]),
                         [1.4, -0.2]),
         None),
    ]
    _run(tests, "Exercise 5.3")


# ----------------------------------------------------------------------
def check05_4(span_dimension):
    """Exercise 5.4 - dimension of the span, via matrix_rank (section 5.4)."""
    tests = [
        ("span_dimension([[1,1,1],[0,1,1],[0,0,1]]) is 3, a basis of C³ "
         "scores full marks (sections 5.3-5.4)",
         lambda: int(span_dimension([[1, 1, 1], [0, 1, 1], [0, 0, 1]])) == 3,
         "np.linalg.matrix_rank of the column-stacked matrix"),
        ("span_dimension([[1,1,1],[1,1,0],[2,2,1]]) is 2, three vectors, two "
         "directions (section 5.2's dependent set)",
         lambda: int(span_dimension([[1, 1, 1], [1, 1, 0], [2, 2, 1]])) == 2,
         "V2 = V0 + V1 adds no new direction, rank counts directions, not "
         "vectors"),
        ("span_dimension([[2,-1,1],[3,-4,-2],[5,-10,-8]]) is 2, Quiz 5.1 "
         "set 2",
         lambda: int(span_dimension([[2, -1, 1], [3, -4, -2],
                                     [5, -10, -8]])) == 2,
         None),
        ("span_dimension([[1, 1j]]) is 1, one vector, one direction",
         lambda: int(span_dimension([[1, 1j]])) == 1,
         None),
        ("span_dimension([[1,0],[0,1]]) and span_dimension([[1,1],[1,-1]]) "
         "are both 2, Quiz 5.2's bases",
         lambda: (int(span_dimension([[1, 0], [0, 1]])) == 2
                  and int(span_dimension([[1, 1], [1, -1]])) == 2),
         None),
        ("span_dimension([[1,2],[2,4]]) is 1, two vectors on one line",
         lambda: int(span_dimension([[1, 2], [2, 4]])) == 1,
         "if you returned 2, dependence slipped past, matrix_rank on the "
         "stacked matrix, not len(vectors)"),
    ]
    _run(tests, "Exercise 5.4")


# ----------------------------------------------------------------------
def check05_5(to_hadamard):
    """Exercise 5.5 - Hadamard-basis coefficients via H·v (section 5.5)."""
    tests = [
        ("to_hadamard([√2/2, √2/2]) is [1, 0], Quiz 5.3: the first Hadamard "
         "basis vector has coordinates (1, 0) in its own basis",
         lambda: _vec_is(to_hadamard([_S2, _S2]), [1, 0]),
         "H·[√2/2, √2/2] = [1, 0], if you got [√2, 0], the 1/√2 in H went "
         "missing"),
        ("to_hadamard([1, 0]) is [√2/2, √2/2], and the first STANDARD basis "
         "vector sits at 45° in the Hadamard wardrobe",
         lambda: _vec_is(to_hadamard([1, 0]), [_S2, _S2]),
         None),
        ("section 5.5's worked example: to_hadamard([1/2, √3i/2]) is "
         "[0.35355339+0.61237244j, 0.35355339-0.61237244j]",
         lambda: _vec_is(to_hadamard([0.5, np.sqrt(3) * 1j / 2]), _EX55,
                         atol=1e-6),
         "H·v exactly as printed in section 5.5, both entries complex"),
        ("Quiz 5.3 Q1b: to_hadamard([i/√3, √2/√3]) is "
         "[0.57735027+0.40824829j, -0.57735027+0.40824829j]",
         lambda: _vec_is(to_hadamard([1j / np.sqrt(3),
                                      np.sqrt(2) / np.sqrt(3)]), _Q53B,
                         atol=1e-6),
         None),
        ("involution: to_hadamard(to_hadamard([0.6, 0.8j])) is [0.6, 0.8j], "
         "H undoes H (Quiz 5.3 Q2)",
         lambda: _vec_is(to_hadamard(to_hadamard([0.6, 0.8j])), [0.6, 0.8j]),
         "H·H = I, if the round trip scales your vector by 2, the 1/√2 went "
         "missing (twice)"),
        ("to_hadamard([√2/2, -√2/2]) is [0, 1], the OTHER Hadamard basis "
         "vector",
         lambda: _vec_is(to_hadamard([_S2, -_S2]), [0, 1]),
         None),
    ]
    _run(tests, "Exercise 5.5")


# ----------------------------------------------------------------------
def check05_6(gate_change_of_basis):
    """Exercise 5.6 (finale) - the H gate performs section 5.5's change of
    basis. Graded purely on the returned numbers, this file never imports
    qiskit."""
    _QNOTE = ("the finale needs qiskit + qiskit-aer, pip install qiskit "
              "qiskit-aer, then restart the kernel and re-run Setup; it is "
              "OPTIONAL for unit 1, so skipping the finale is fine too")

    def close(v, expect):
        got = _vecn(gate_change_of_basis(v), 2)
        return got is not None and bool(np.allclose(got, expect, atol=1e-6))

    def twice_ok():
        once = _vecn(gate_change_of_basis([0.6, 0.8]), 2)
        if once is None:
            return False
        again = _vecn(gate_change_of_basis(list(once)), 2)
        return again is not None and bool(np.allclose(again, [0.6, 0.8],
                                                      atol=1e-6))

    tests = [
        ("gate_change_of_basis([√2/2, √2/2]) is [1, 0], the first Hadamard "
         "basis vector lands on [1, 0]",
         lambda: close([_S2, _S2], [1, 0]),
         "the H gate performs Exercise 5.5's change of basis, "
         "H·[√2/2, √2/2] = [1, 0]; and " + _QNOTE),
        ("gate_change_of_basis([1, 0]) is [√2/2, √2/2]",
         lambda: close([1, 0], [_S2, _S2]),
         _QNOTE),
        ("gate_change_of_basis([√2/2, -√2/2]) is [0, 1]",
         lambda: close([_S2, -_S2], [0, 1]),
         _QNOTE),
        ("section 5.5's worked example: gate_change_of_basis([1/2, √3i/2]) is "
         "[0.35355339+0.61237244j, 0.35355339-0.61237244j]",
         lambda: close([0.5, np.sqrt(3) * 1j / 2], _EX55),
         "the circuit must reproduce section 5.5's (1±√3i)/(2√2), the "
         "transition matrix IS the gate; and " + _QNOTE),
        ("Quiz 5.3 Q1b state: gate_change_of_basis([i/√3, √2/√3]) is "
         "[0.57735027+0.40824829j, -0.57735027+0.40824829j]",
         lambda: close([1j / np.sqrt(3), np.sqrt(2) / np.sqrt(3)], _Q53B),
         _QNOTE),
        ("own inverse: gate_change_of_basis applied twice to [0.6, 0.8] "
         "returns [0.6, 0.8], two H gates cancel",
         twice_ok,
         "H·H = I, two H gates cancel exactly (Quiz 5.3 Q2); and " + _QNOTE),
    ]
    _run(tests, "Exercise 5.6 (finale)")
