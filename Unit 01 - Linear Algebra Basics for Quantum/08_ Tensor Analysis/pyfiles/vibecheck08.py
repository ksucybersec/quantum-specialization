"""
Auto-checkers ("the referee") for Vibe Coding 08 - Tensor Products.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never import qiskit or Aer, even
though the finale (Exercise 8.6) grades code that builds a two-qubit circuit
and runs it on a local AerSimulator. Vector returns are normalized with
np.asarray(..., dtype=complex).ravel(), which digests the statevector
objects Aer returns; matrix returns with a shape-preserving complex cast.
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


def _vecn(x):
    """Normalize a state to a flat complex array. Works on lists, arrays,
    tuples of numbers, and the statevector objects Aer returns alike."""
    return np.asarray(x, dtype=complex).ravel()


def _mat(x):
    """Normalize a matrix return to a complex NumPy array, keeping shape."""
    return np.asarray(x, dtype=complex)


def _veq(got, expect):
    """True iff `got` normalizes to a flat complex vector equal to `expect`."""
    v = _vecn(got)
    e = np.asarray(expect, dtype=complex).ravel()
    return v.size == e.size and bool(np.allclose(v, e))


def _meq(got, expect):
    """True iff `got` is a complex matrix matching `expect` in shape AND values."""
    g = _mat(got)
    e = np.asarray(expect, dtype=complex)
    return g.shape == e.shape and bool(np.allclose(g, e))


# Gate and lesson constants used by checkers 8.4-8.6 (pure NumPy, no qiskit here)
_I2 = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_H = np.array([[1, 1], [1, -1]], dtype=complex) * _S2
_S = np.array([[1, 0], [0, 1j]], dtype=complex)
_A86 = np.array([[3, 4j], [1 + 7j, 0]], dtype=complex)      # section 8.6's A
_B86 = np.array([[2 - 17j], [4]], dtype=complex)            # section 8.6's B (2x1)
_U72 = np.array([[1 + 1j, 1 + 1j], [1 - 1j, -1 + 1j]], dtype=complex) / 2  # Quiz 7.2a


# ----------------------------------------------------------------------
def check08_1(tensor_vec):
    """Exercise 8.1 - tensor product of vectors (sections 8.1-8.3)."""
    tests = [
        ("tensor_vec([1,2j], [2+3j,4]) is [2+3j, 4, -6+4j, 8j], section 8.3's "
         "worked example",
         lambda: _veq(tensor_vec([1, 2j], [2 + 3j, 4]),
                      [2 + 3j, 4, -6 + 4j, 8j]),
         "entry (j, k) is V[j]·W[k], j-major: V[0]·W first, then V[1]·W; the "
         "−6+4i is 2i·(2+3i), module 1's i² at work"),
        ("tensor_vec([5,4,10], [-1,2]) is [-5, 10, -4, 8, -10, 20], Quiz 8.1",
         lambda: _veq(tensor_vec([5, 4, 10], [-1, 2]),
                      [-5, 10, -4, 8, -10, 20]),
         None),
        ("tensor_vec([2+3j,10-4j], [4,-1+1j]) is [8+12j, -5-1j, 40-16j, -6+14j] "
         ", Quiz 8.1",
         lambda: _veq(tensor_vec([2 + 3j, 10 - 4j], [4, -1 + 1j]),
                      [8 + 12j, -5 - 1j, 40 - 16j, -6 + 14j]),
         None),
        ("order matters: [1,0]⊗[0.6,0.8] is [0.6, 0.8, 0, 0] but "
         "[0.6,0.8]⊗[1,0] is [0.6, 0, 0.8, 0]",
         lambda: (_veq(tensor_vec([1, 0], [0.6, 0.8]), [0.6, 0.8, 0, 0])
                  and _veq(tensor_vec([0.6, 0.8], [1, 0]), [0.6, 0, 0.8, 0])),
         "V-major layout: the FIRST factor decides the coarse blocks"),
        ("sizes multiply: a 3-vector ⊗ a 2-vector has 6 entries "
         "([1,1,1]⊗[1,1] is [1, 1, 1, 1, 1, 1])",
         lambda: _veq(tensor_vec([1, 1, 1], [1, 1]), [1] * 6),
         "sizes multiply (section 8.2), do not add them"),
        ("norms multiply: |[0.6,0.8] ⊗ [√2/2,√2/2]| is 1, two unit states "
         "make one unit joint state",
         lambda: np.isclose(
             np.linalg.norm(_vecn(tensor_vec([0.6, 0.8], [_S2, _S2]))), 1.0),
         "|V⊗W| = |V|·|W|, two unit states make one unit joint state; that "
         "is why multi-qubit states stay normalized"),
    ]
    _run(tests, "Exercise 8.1")


# ----------------------------------------------------------------------
def check08_2(tensor_mat):
    """Exercise 8.2 - tensor product of matrices (sections 8.5-8.6)."""
    _XI = [[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]]
    _IX = [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]

    def col_consistent():
        got = tensor_mat([[1], [2j]], [[2 + 3j], [4]])
        return (_mat(got).shape == (4, 1)
                and _veq(got, [2 + 3j, 4, -6 + 4j, 8j]))

    tests = [
        ("section 8.6's example: A⊗B is [[6-51j, 68+8j], [12, 16j], "
         "[121-3j, 0], [4+28j, 0]]",
         lambda: _meq(tensor_mat([[3, 4j], [1 + 7j, 0]], [[2 - 17j], [4]]),
                      [[6 - 51j, 68 + 8j], [12, 16j],
                       [121 - 3j, 0], [4 + 28j, 0]]),
         "block (j,k) is A[j,k]·B, the (2,0) entry is (1+7i)(2−17i) = 121−3i"),
        ("shape law: a (2×2) ⊗ a (3×3) has shape (6, 6)",
         lambda: _mat(tensor_mat(np.eye(2), np.ones((3, 3)))).shape == (6, 6),
         "shapes MULTIPLY: (m, n) ⊗ (p, q) is (m·p, n·q)"),
        ("I₂ ⊗ I₂ is I₄, the do-nothing joint operation",
         lambda: _meq(tensor_mat(np.eye(2), np.eye(2)), np.eye(4)),
         None),
        ("X ⊗ I₂ is [[0,0,1,0], [0,0,0,1], [1,0,0,0], [0,1,0,0]]",
         lambda: _meq(tensor_mat(_X, np.eye(2)), _XI),
         None),
        ("I₂ ⊗ X is [[0,1,0,0], [1,0,0,0], [0,0,0,1], [0,0,1,0]], and NOT "
         "equal to X ⊗ I₂: position in the tensor decides WHICH system the "
         "gate touches",
         lambda: (_meq(tensor_mat(np.eye(2), _X), _IX)
                  and not _meq(tensor_mat(np.eye(2), _X), _XI)),
         "I⊗X acts on the second slot, X⊗I on the first, the block layout "
         "is the whole difference"),
        ("consistency with 8.1: column vectors [[1],[2j]] ⊗ [[2+3j],[4]] give "
         "section 8.3's vector answer as a (4, 1) column",
         col_consistent,
         "a vector is a one-column matrix (section 4.6), the two definitions "
         "must agree"),
    ]
    _run(tests, "Exercise 8.2")


# ----------------------------------------------------------------------
def check08_3(is_product_state):
    """Exercise 8.3 - the entanglement detector (section 8.4)."""
    tests = [
        ("[2, 0, 0, 1] is False, section 8.4's entangled example",
         lambda: not is_product_state([2, 0, 0, 1]),
         "a0·a3 − a1·a2 = 2·1 − 0·0 = 2 ≠ 0, no pair of 2-vectors multiplies "
         "out to this state"),
        ("[2+3j, 4, -6+4j, 8j] is True, section 8.3's worked product",
         lambda: bool(is_product_state([2 + 3j, 4, -6 + 4j, 8j])),
         "it was BUILT as [1,2i]⊗[2+3i,4], so a0·a3 − a1·a2 must vanish"),
        ("[1, 0, 0, 0] is True and [0, 1, 0, 0] is True, basis states factor",
         lambda: (bool(is_product_state([1, 0, 0, 0]))
                  and bool(is_product_state([0, 1, 0, 0]))),
         None),
        ("[√2/2, 0, 0, √2/2] is False, entangled",
         lambda: not is_product_state([_S2, 0, 0, _S2]),
         "d = 1/2, this is the famous entangled state unit 2 will build with "
         "two gates"),
        ("[0.6·√2/2, 0.6·√2/2, 0.8·√2/2, 0.8·√2/2] is True, it is "
         "[0.6,0.8]⊗[√2/2,√2/2]",
         lambda: bool(is_product_state(
             [0.6 * _S2, 0.6 * _S2, 0.8 * _S2, 0.8 * _S2])),
         None),
        ("threshold sanity: [1, 1e-13, 1e-13, 1] is False (d ≈ 1) but "
         "[1, 1e-13, 0, 0] is True (d = 0)",
         lambda: (not is_product_state([1, 1e-13, 1e-13, 1])
                  and bool(is_product_state([1, 1e-13, 0, 0]))),
         "compare |d| < 1e-10, never d == 0"),
    ]
    _run(tests, "Exercise 8.3")


# ----------------------------------------------------------------------
def check08_4(dagger_of_tensor):
    """Exercise 8.4 - (A tensor B)-dagger = A-dagger tensor B-dagger, SAME
    order (section 8.7)."""
    _ASQ = np.array([[1, 1j], [0, 2]], dtype=complex)
    # Frozen in the sandbox: np.kron(_ASQ, _X).conj().T, all 16 entries.
    _FROZEN = np.array([[0, 1, 0, 0],
                        [1, 0, 0, 0],
                        [0, -1j, 0, 2],
                        [-1j, 0, 2, 0]], dtype=complex)

    def _sides(A, B):
        lhs, rhs = dagger_of_tensor(A, B)
        return _mat(lhs), _mat(rhs)

    def shapes_ok():
        lhs, rhs = _sides(_A86, _B86)
        return lhs.shape == (2, 4) and rhs.shape == (2, 4)

    def equal_86():
        lhs, rhs = _sides(_A86, _B86)
        return lhs.shape == rhs.shape and bool(np.allclose(lhs, rhs))

    def square_case():
        lhs, rhs = _sides(_ASQ, _X)
        return _meq(lhs, _FROZEN) and _meq(rhs, _FROZEN)

    def identity_case():
        expected = np.kron(_I2, _S.conj().T)   # diag(1, -1j, 1, -1j)
        lhs, rhs = _sides(_I2, _S)
        return _meq(lhs, expected) and _meq(rhs, expected)

    def not_flipped():
        flipped = np.kron(_B86.conj().T, _A86.conj().T)   # the WRONG order
        lhs, _ = _sides(_A86, _B86)
        return lhs.shape != flipped.shape or not bool(np.allclose(lhs, flipped))

    tests = [
        ("shapes agree: for section 8.6's (A, B), lhs and rhs both come out "
         "(2, 4)",
         shapes_ok,
         "(A⊗B) is (4,2), so its dagger is (2,4); A† is (2,2), B† is (1,2), "
         "and (2,2)⊗(1,2) = (2,4), same-order works shape-wise"),
        ("section 8.6's (A, B): lhs equals rhs, the dagger kept the tensor "
         "order",
         equal_86,
         "(A⊗B)† = A†⊗B†, SAME order; if they differ you flipped to B†⊗A†, "
         "which is module 4's rule leaking in"),
        ("square case A=[[1,1j],[0,2]], B=[[0,1],[1,0]]: lhs equals rhs equals "
         "the hand-frozen 4×4",
         square_case,
         None),
        ("dagger_of_tensor(I₂, S): both sides are I₂⊗S† = diag(1, -1j, 1, -1j)",
         identity_case,
         None),
        ("order-sensitivity: your lhs does NOT equal the flipped-order B†⊗A†",
         not_flipped,
         "same order, A† first"),
    ]
    _run(tests, "Exercise 8.4")


# ----------------------------------------------------------------------
def check08_5(mixed_product):
    """Exercise 8.5 - the mixed-product property (A⊗B)·(V⊗W) = (A·V)⊗(B·W)."""
    def _sides(A, B, V, W):
        lhs, rhs = mixed_product(A, B, V, W)
        return _vecn(lhs), _vecn(rhs)

    def t1():
        lhs, rhs = _sides(_H, _I2, [1, 0], [1, 0])
        return (_veq(rhs, [_S2, 0, _S2, 0])
                and lhs.size == rhs.size and bool(np.allclose(lhs, rhs)))

    def t2():
        lhs, rhs = _sides(_I2, _X, [1, 0], [1, 0])
        return _veq(lhs, [0, 1, 0, 0]) and _veq(rhs, [0, 1, 0, 0])

    def t3():
        # Checker's own kron computation: [0, 0.98995, 0, -0.14142]
        expected = np.kron(_H @ np.array([0.6, 0.8]),
                           _X @ np.array([1, 0], dtype=complex))
        lhs, rhs = _sides(_H, _X, [0.6, 0.8], [1, 0])
        return _veq(lhs, expected) and _veq(rhs, expected)

    def t4():
        lhs, rhs = _sides(_S, _S, [_S2, _S2 * 1j], [1, 0])
        return lhs.size == 4 and lhs.size == rhs.size and bool(
            np.allclose(lhs, rhs))

    def t5():
        V = np.array([1j, 2]) / np.sqrt(5)
        W = np.array([0.6, 0.8])
        expected = np.kron(_U72 @ V, _H @ W)   # recomputed with np.kron
        lhs, rhs = _sides(_U72, _H, V, W)
        return (_vecn(lhs).size == 4
                and bool(np.allclose(_vecn(lhs), expected, atol=1e-10))
                and bool(np.allclose(_vecn(rhs), expected, atol=1e-10)))

    tests = [
        ("(H, I, [1,0], [1,0]): rhs is H|0>⊗|0> = [√2/2, 0, √2/2, 0] and lhs "
         "matches",
         t1,
         "H|0> ⊗ |0> = [√2/2, 0, √2/2, 0], H-major blocks"),
        ("(I, X, [1,0], [1,0]): both sides are [0, 1, 0, 0], only the second "
         "system moved",
         t2,
         "I⊗X leaves the first slot alone"),
        ("(H, X, [0.6,0.8], [1,0]): lhs equals rhs equals the checker's own "
         "kron computation",
         t3,
         None),
        ("(S, S, [√2/2, i·√2/2], [1,0]): lhs equals rhs",
         t4,
         None),
        ("complex stress (Quiz 7.2a's U, H, [i,2]/√5, [0.6,0.8]): lhs equals "
         "rhs to 1e-10",
         t5,
         "if lhs ≠ rhs, check that rhs tensors in the SAME order: (A·V) "
         "first, (B·W) second"),
    ]
    _run(tests, "Exercise 8.5")


# ----------------------------------------------------------------------
def check08_6(two_qubit_product):
    """Exercise 8.6 (finale) - two one-qubit gates, one joint statevector.
    Graded purely on the returned numbers, this file never imports qiskit."""
    _QNOTE = ("the finale needs qiskit + qiskit-aer, pip install qiskit "
              "qiskit-aer, then restart the kernel and re-run Setup; it is "
              "OPTIONAL for unit 1, so skipping the finale is fine too")

    def close(g0, g1, expect):
        v = _vecn(two_qubit_product(g0, g1))
        return v.size == 4 and bool(np.allclose(v, expect, atol=1e-6))

    tests = [
        ("two_qubit_product('H','I') is [√2/2, √2/2, 0, 0], qubit 0 is the "
         "FINE index",
         lambda: close('H', 'I', [_S2, _S2, 0, 0]),
         "qiskit puts qubit 0 in the LEAST significant bit: the statevector "
         "is tensor(state1, state0) = |0>⊗H|0> = [√2/2, √2/2, 0, 0]; if you "
         "got [√2/2, 0, √2/2, 0] the machine's byte-order disagrees with your "
         "guess, flip your mental tensor; and " + _QNOTE),
        ("two_qubit_product('I','H') is [√2/2, 0, √2/2, 0]",
         lambda: close('I', 'H', [_S2, 0, _S2, 0]),
         _QNOTE),
        ("two_qubit_product('X','X') is [0, 0, 0, 1], the state |11>",
         lambda: close('X', 'X', [0, 0, 0, 1]),
         _QNOTE),
        ("two_qubit_product('H','H') is [0.5, 0.5, 0.5, 0.5]",
         lambda: close('H', 'H', [0.5, 0.5, 0.5, 0.5]),
         _QNOTE),
        ("two_qubit_product('H','X') is [0, 0, √2/2, √2/2], X on qubit 1 "
         "sets the coarse block",
         lambda: close('H', 'X', [0, 0, _S2, _S2]),
         _QNOTE),
        ("two_qubit_product('S','H') is [√2/2, 0, √2/2, 0], S on |0> does "
         "nothing visible; H on qubit 1 splits the blocks",
         lambda: close('S', 'H', [_S2, 0, _S2, 0]),
         "S only phases the |1> component, and qubit 0 is in |0>, the S is "
         "invisible here; and " + _QNOTE),
    ]
    _run(tests, "Exercise 8.6 (finale)")
