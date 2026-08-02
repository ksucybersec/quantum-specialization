"""
Auto-checkers ("the referee") for Vibe Coding 18 - Multi-Qubit Gates and Operations.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds two- and three-qubit circuits and
runs them on a local AerSimulator. Statevectors are digested with
np.asarray(..., dtype=complex).ravel() (which swallows the statevector objects
Aer returns) and matrices with a reshape-tolerant (4, 4) cast, so lists,
tuples, arrays and Aer objects are all fine.

One convention runs through every test: the lesson's TOP wire is the FIRST
symbol of |ab>, the MOST significant bit of the 4-vector index (|ab> sits at
index 2a+b), and therefore qiskit's QUBIT 1 in a two-qubit circuit. np.kron(A, B)
puts A on that top wire.

Unlike module 16, every statevector comparison here is EXACT (np.allclose, no
global-phase slack). The expected vectors below are the ones qiskit actually
produces for these circuits, initialize + named gates introduce no stray phase,
and in this module the relative signs (the minus in |phi->, the minus in the
H-sandwich's fourth amplitude) are the physics.
"""
import numpy as np

_S2 = 1 / np.sqrt(2)

# the single-qubit gate matrices of module 14 (sections 14.2-14.3)
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_S = np.array([[1, 0], [0, 1j]], dtype=complex)
_T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)

# section 18.1's worked example: X on the top wire, Z on the bottom
_XZ = np.array([[0, 0, 1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, -1, 0, 0]], dtype=complex)
_PSI_181 = np.array([_S2, _S2, 0, 0], dtype=complex)     # (|00> + |01>)/sqrt2
_OUT_181 = np.array([0, 0, _S2, -_S2], dtype=complex)    # (|10> - |11>)/sqrt2

# section 18.2.1's CNOT (control = the TOP wire) and its role-reversed twin
_CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
_CNOT_REV = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)
_SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)

# the four two-qubit basis states, |00> ... |11>
_B = [np.eye(4, dtype=complex)[k] for k in range(4)]

# the four Bell pairs, in the exact form the section-18.2 circuit produces them
_PHI_P = np.array([_S2, 0, 0, _S2], dtype=complex)        # from |00>
_PSI_P = np.array([0, _S2, _S2, 0], dtype=complex)        # from |01>
_PHI_M = np.array([_S2, 0, 0, -_S2], dtype=complex)       # from |10>
_PSI_M = np.array([0, _S2, -_S2, 0], dtype=complex)       # from |11>

# the H-sandwich of section 18.2's "exercise for the reader"
_HSAND = np.array([[.5, .5, .5, -.5], [.5, .5, -.5, .5],
                   [.5, -.5, .5, .5], [-.5, .5, .5, .5]], dtype=complex)
_QUIZ162 = np.array([.5, .5, .5, -.5], dtype=complex)     # = _HSAND @ |00>

# a generic complex state: no symmetry to hide a bug behind
_GEN = np.array([0.1 + 0.2j, 0.3 - 0.4j, 0.5j, 0.6 + 0.1j], dtype=complex)
_GEN = _GEN / np.linalg.norm(_GEN)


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


def _mat(x, n=4):
    """Normalize a returned gate to an n x n complex array, tolerates lists of
    lists, np.matrix, and anything flat with n*n entries."""
    return np.asarray(x, dtype=complex).reshape(n, n)


def _det(psi):
    """Module 16's factorization test: a00*a11 - a01*a10 (zero <=> product)."""
    a = _vec(psi)
    return complex(a[0] * a[3] - a[1] * a[2])


def _unitary(M):
    M = _mat(M)
    return bool(np.allclose(M.conj().T @ M, np.eye(M.shape[0])))


# ----------------------------------------------------------------------
def check18_1(tensor_gate):
    """Exercise 18.1 - parallel single-qubit gates compose by tensor product
    (section 18.1). tensor_gate(A, B) = np.kron(A, B): A on the TOP wire."""
    _THINT = ("return np.kron(A, B), nothing else: np.kron puts the FIRST "
              "argument on the lesson's TOP wire (section 18.1)")
    _ORDER = ("np.kron(A, B) puts A on the TOP wire, the tensor product does "
              "not commute (section 18.1)")

    def tg(A, B):
        return _mat(tensor_gate(A, B))

    tests = [
        ("X on the top wire, Z on the bottom: the joint gate is section 18.1's "
         "own 4x4 matrix",
         lambda: np.allclose(tg(_X, _Z), _XZ), _THINT),
        ("the joint gate is 4x4, two qubits, four amplitudes",
         lambda: tg(_X, _Z).shape == (4, 4), _THINT),
        ("acting on (|00> + |01>)/sqrt2 it gives (|10> - |11>)/sqrt2, the "
         "lesson's worked example, to the last sign",
         lambda: np.allclose(tg(_X, _Z) @ _PSI_181, _OUT_181),
         "matrix @ vector, in that order: U @ psi with U = np.kron(X, Z)"),
        ("ORDER TRAP: tensor_gate(Z, X) is Z on top and X on the bottom, a "
         "DIFFERENT matrix from tensor_gate(X, Z)",
         lambda: np.allclose(tg(_Z, _X), np.kron(_Z, _X))
         and not np.allclose(tg(_Z, _X), tg(_X, _Z)), _ORDER),
        ("X on top with nothing on the bottom = kron(X, I): it moves |00> to "
         "|10>, not to |01>",
         lambda: np.allclose(tg(_X, _I), np.kron(_X, _I))
         and np.allclose(tg(_X, _I) @ _B[0], _B[2]), _ORDER),
        ("doing nothing to either qubit is the 4x4 identity",
         lambda: np.allclose(tg(_I, _I), np.eye(4)),
         "kron(I, I) = eye(4), parallel identities are still one joint gate"),
        ("H on both wires is (1/2)[[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],"
         "[1,-1,-1,1]], every entry +-1/2",
         lambda: np.allclose(tg(_H, _H), 0.5 * np.array(
             [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])),
         "kron(H, H): each 2x2 block is H scaled by an entry of H, the signs "
         "are NOT symmetric under transposing the block pattern"),
        ("complex entries survive: Y on top, S on the bottom",
         lambda: np.allclose(tg(_Y, _S), np.kron(_Y, _S)), _ORDER),
        ("a tensor product of unitaries is unitary, the joint gate is a legal "
         "quantum operation (section 14.1)",
         lambda: _unitary(tg(_H, _Z)) and _unitary(tg(_X, _T)),
         "if this fails, the entries are right but the shape is not: check "
         "that you returned a 4x4, not a 2x2 or a flat list"),
    ]
    _run(tests, "Exercise 18.1")


# ----------------------------------------------------------------------
def check18_2(parallel_gates):
    """Exercise 18.2 - the same parallel gates, as a circuit (section 18.1).
    The lesson's TOP wire is qiskit's QUBIT 1."""
    _PHINT = ("QuantumCircuit(2) -> qc.initialize(psi, [0, 1]) -> put the TOP "
              "gate on qiskit's QUBIT 1 and the bottom gate on QUBIT 0 "
              "(getattr(qc, name)(1) / (0)), skipping 'i' -> return "
              "get_statevector(qc)")
    _ENDIAN = ("the lesson's top wire is qiskit's qubit 1: getattr(qc, "
               "top_gate)(1) for the top wire, getattr(qc, bottom_gate)(0) for "
               "the bottom one, swap them and the physics belongs to someone "
               "else's circuit")

    def pg(psi, top, bottom):
        return _vec(parallel_gates(psi, top, bottom))

    tests = [
        ("section 18.1's worked example: 'x' on top, 'z' on the bottom, acting "
         "on (|00> + |01>)/sqrt2, gives (|10> - |11>)/sqrt2",
         lambda: np.allclose(pg(_PSI_181, 'x', 'z'), _OUT_181), _PHINT),
        ("...and it agrees with Exercise 18.1's matrix, amplitude for "
         "amplitude: circuit == kron(X, Z) @ psi",
         lambda: np.allclose(pg(_PSI_181, 'x', 'z'), _XZ @ _PSI_181), _PHINT),
        ("ENDIANNESS TRAP: 'x' on top, identity on the bottom, sends |00> to "
         "|10>, index 2, not index 1",
         lambda: np.allclose(pg(_B[0], 'x', 'i'), _B[2]), _ENDIAN),
        ("...and the mirror: identity on top, 'x' on the bottom, sends |00> "
         "to |01>",
         lambda: np.allclose(pg(_B[0], 'i', 'x'), _B[1]), _ENDIAN),
        ("'h' on both wires turns |00> into [0.5, 0.5, 0.5, 0.5] = |+>|+>",
         lambda: np.allclose(pg(_B[0], 'h', 'h'), [.5, .5, .5, .5]),
         "two H gates in parallel, one per wire, that is kron(H, H) acting "
         "on |00>"),
        ("'i' really means NO gate: 'i','i' returns a generic state untouched",
         lambda: np.allclose(pg(_GEN, 'i', 'i'), _GEN),
         "qiskit's identity method is qc.id, not qc.i, simplest is to apply "
         "nothing at all when the name is 'i'"),
        ("'z','z' on |+>|+> gives [0.5, -0.5, -0.5, 0.5], two phase flips, "
         "four signs",
         lambda: np.allclose(pg([.5, .5, .5, .5], 'z', 'z'),
                             np.kron(_Z, _Z) @ np.array([.5, .5, .5, .5])),
         "kron(Z, Z) flips the sign of |01> and |10> and leaves |00>, |11> "
         "alone"),
        ("phases multiply: 's' on top and 't' on the bottom send |11> to "
         "i * exp(i*pi/4) |11>",
         lambda: np.allclose(pg(_B[3], 's', 't'), np.kron(_S, _T) @ _B[3]),
         "no absolute values anywhere, this exercise compares AMPLITUDES, "
         "phases included"),
        ("the output is still a normalized state (gates are unitary)",
         lambda: np.isclose(np.linalg.norm(pg(_GEN, 'h', 'y')), 1.0),
         "return the statevector itself, not its probabilities"),
    ]
    _run(tests, "Exercise 18.2")


# ----------------------------------------------------------------------
def check18_3(cnot_action):
    """Exercise 18.3 - the CNOT gate (section 18.2.1): control = the lesson's
    TOP wire = qiskit's qubit 1, target = qubit 0."""
    _CHINT = ("QuantumCircuit(2) -> qc.initialize(psi, [0, 1]) -> qc.cx(1, 0) "
              "(control = the lesson's TOP wire = qubit 1, target = qubit 0) "
              "-> return get_statevector(qc)")
    _ROLES = ("cx(CONTROL, TARGET): the lesson's control is the TOP wire, "
              "qiskit's qubit 1, qc.cx(1, 0). Written the other way round, "
              "cx(0, 1), the gate sends |01> to |11> and leaves |10> alone: "
              "the roles are reversed (section 18.2.1)")

    def ca(psi):
        return _vec(cnot_action(psi))

    tests = [
        ("|00> -> |00>: control 0, nothing happens",
         lambda: np.allclose(ca(_B[0]), _B[0]), _CHINT),
        ("|01> -> |01>: control still 0, the TARGET being 1 changes nothing",
         lambda: np.allclose(ca(_B[1]), _B[1]), _ROLES),
        ("|10> -> |11>: control 1, so the bottom qubit gets an X, "
         "|x,y> -> |x, x XOR y>",
         lambda: np.allclose(ca(_B[2]), _B[3]), _ROLES),
        ("|11> -> |10>: control 1 again, and 1 XOR 1 = 0",
         lambda: np.allclose(ca(_B[3]), _B[2]), _ROLES),
        ("on a generic complex superposition the output is exactly the "
         "lesson's matrix times psi",
         lambda: np.allclose(ca(_GEN), _CNOT @ _GEN),
         "the four basis mappings ARE the four columns of section 18.2.1's "
         "matrix; linearity does the rest"),
        ("|+>|+> = [0.5, 0.5, 0.5, 0.5] is a FIXED POINT, swapping two equal "
         "amplitudes changes nothing (a symmetric state hides bugs)",
         lambda: np.allclose(ca([.5, .5, .5, .5]), _CNOT @ np.array([.5] * 4)),
         "this one passes even for a broken CNOT, which is exactly why the "
         "other tests exist"),
        ("CNOT twice is the identity: it is its own inverse (section 18.2.1)",
         lambda: np.allclose(ca(ca(_GEN)), _GEN),
         "if a single application is right, this is automatic, a failure here "
         "means your function mutates its input"),
        ("the output is a normalized state",
         lambda: np.isclose(np.linalg.norm(ca(_GEN)), 1.0),
         "return the statevector, not counts or probabilities"),
    ]
    _run(tests, "Exercise 18.3")


# ----------------------------------------------------------------------
def check18_4(bell_pair):
    """Exercise 18.4 - the Bell factory (section 18.2, "CNOT for
    entanglement"): H on the TOP wire, then CNOT(top -> bottom)."""
    _BHINT = ("QuantumCircuit(2); qc.x(1) if x else nothing and qc.x(0) if y "
              "else nothing (the FIRST character of |xy> is the TOP wire = "
              "qubit 1); then qc.h(1); then qc.cx(1, 0); return "
              "get_statevector(qc)")
    _ORDER = ("|xy>: x is the TOP wire (qiskit's qubit 1), y is the bottom one "
              "(qubit 0). Swap them and bell_pair(0, 1) returns |phi-> where "
              "|psi+> belongs")

    def bp(x, y):
        return _vec(bell_pair(x, y))

    def all_four():
        return [bp(0, 0), bp(0, 1), bp(1, 0), bp(1, 1)]

    tests = [
        ("bell_pair(0, 0) = (|00> + |11>)/sqrt2 = |phi+>: the H puts the top "
         "qubit in superposition, the CNOT copies it",
         lambda: np.allclose(bp(0, 0), _PHI_P), _BHINT),
        ("bell_pair(0, 1) = (|01> + |10>)/sqrt2 = |psi+>",
         lambda: np.allclose(bp(0, 1), _PSI_P), _ORDER),
        ("bell_pair(1, 0) = (|00> - |11>)/sqrt2 = |phi->: the minus arrives "
         "with H|1> = |->",
         lambda: np.allclose(bp(1, 0), _PHI_M),
         "apply the X gates FIRST, then the H, then the CNOT, H acting on a "
         "|1> is what produces the minus sign. " + _ORDER),
        ("bell_pair(1, 1) = (|01> - |10>)/sqrt2 = |psi->",
         lambda: np.allclose(bp(1, 1), _PSI_M), _ORDER),
        ("all four outputs are normalized states",
         lambda: all(np.isclose(np.linalg.norm(v), 1.0) for v in all_four()),
         _BHINT),
        ("all four are ENTANGLED: module 16's determinant a00*a11 - a01*a10 is "
         "+-1/2, never 0, no pair of single-qubit states can describe them",
         lambda: all(np.isclose(abs(_det(v)), 0.5) for v in all_four()),
         "a determinant of 0 means your output still factors, the usual cause "
         "is a missing H (CNOT alone on a basis state produces another basis "
         "state) or an H on the wrong wire"),
        ("the four outputs are mutually orthogonal, they are a BASIS, the "
         "Bell basis",
         lambda: all(abs(np.vdot(a, b)) < 1e-9
                     for i, a in enumerate(all_four())
                     for b in all_four()[i + 1:]),
         "four different inputs must give four different Bell pairs; if two "
         "outputs coincide, one of the X gates is missing"),
        ("|phi+> and |phi-> differ (bell_pair(0,0) is not bell_pair(1,0)), "
         "and the difference is a relative sign, not a global phase",
         lambda: not np.allclose(bp(0, 0), bp(1, 0))
         and not np.allclose(bp(0, 0), -bp(1, 0)),
         "the X on the top wire flips H|0> to H|1>, i.e. |+> to |->, which "
         "flips the sign of the |11> term only"),
    ]
    _run(tests, "Exercise 18.4")


# ----------------------------------------------------------------------
def check18_5(controlled_matrix):
    """Exercise 18.5 - the general controlled-U (section 18.2.2): the block
    matrix [[I, 0], [0, U]]."""
    _MHINT = ("build a 4x4 from two blocks: the upper-left 2x2 is the identity "
              "and the lower-right 2x2 is U (section 18.2.2's [[I, 0], [0, U]]) "
              ", np.eye(4, dtype=complex) then M[2:, 2:] = U works")
    _CORNER = ("the control acts when it is |1>, U belongs in the LOWER-RIGHT "
               "block (section 18.2.2). [[U, 0], [0, I]] would apply U when the "
               "control is |0>: the opposite gate")

    def cm(U):
        return _mat(controlled_matrix(U))

    tests = [
        ("controlled-X IS the CNOT gate: controlled_matrix(X) reproduces "
         "section 18.2.1's matrix exactly",
         lambda: np.allclose(cm(_X), _CNOT), _CORNER + ". " + _MHINT),
        ("controlled-Z is diag(1, 1, 1, -1), a sign on |11> and nothing else",
         lambda: np.allclose(cm(_Z), np.diag([1, 1, 1, -1]).astype(complex)),
         _CORNER),
        ("controlled-I is the 4x4 identity: a controlled do-nothing does "
         "nothing",
         lambda: np.allclose(cm(_I), np.eye(4)), _MHINT),
        ("the result is 4x4 for any 2x2 U",
         lambda: cm(_H).shape == (4, 4), _MHINT),
        ("control 0 means hands off: the matrix leaves |00> and |01> exactly "
         "where they are, for any U",
         lambda: np.allclose(cm(_H) @ _B[0], _B[0])
         and np.allclose(cm(_H) @ _B[1], _B[1]), _CORNER),
        ("control 1 applies U to the bottom qubit: controlled-H sends |10> to "
         "|1>(H|0>) = [0, 0, 1/sqrt2, 1/sqrt2]",
         lambda: np.allclose(cm(_H) @ _B[2], [0, 0, _S2, _S2]), _CORNER),
        ("controlled-U is unitary whenever U is, so it is a legal gate "
         "(section 14.1)",
         lambda: _unitary(cm(_H)) and _unitary(cm(_Y)),
         "the off-diagonal blocks must be ZERO and the upper-left block "
         "exactly I; anything else breaks unitarity"),
        ("complex U works too: controlled-S is diag(1, 1, 1, i)",
         lambda: np.allclose(cm(_S), np.diag([1, 1, 1, 1j])),
         "build the array with dtype=complex, or the imaginary part is "
         "silently discarded"),
    ]
    _run(tests, "Exercise 18.5")


# ----------------------------------------------------------------------
def check18_6(swap_via_cnots, h_sandwich):
    """Exercise 18.6 (finale) - three CNOTs make a SWAP (section 18.2), and the
    H-sandwich the lesson leaves "as an exercise for the reader"."""
    _SHINT = ("QuantumCircuit(2) -> qc.initialize(psi, [0, 1]) -> qc.cx(1, 0); "
              "qc.cx(0, 1); qc.cx(1, 0) -> return get_statevector(qc). THREE "
              "CNOTs, alternating control and target (section 18.2's figure)")
    _HHINT = ("QuantumCircuit(2) -> qc.initialize(psi, [0, 1]) -> qc.h(1); "
              "qc.cx(1, 0); qc.h(1) -> return get_statevector(qc). Both H gates "
              "go on the TOP wire = qubit 1, the CONTROL")

    def sw(psi):
        return _vec(swap_via_cnots(psi))

    def hs(psi):
        return _vec(h_sandwich(psi))

    tests = [
        ("SWAP: |01> and |10> trade places, three CNOTs and not one qubit "
         "moved",
         lambda: np.allclose(sw(_B[1]), _B[2]) and np.allclose(sw(_B[2]), _B[1]),
         _SHINT),
        ("SWAP: |00> and |11> are untouched, the states that are already "
         "symmetric",
         lambda: np.allclose(sw(_B[0]), _B[0]) and np.allclose(sw(_B[3]), _B[3]),
         _SHINT),
        ("SWAP on a generic complex state: exactly the SWAP matrix's action, "
         "the two middle amplitudes exchanged, phases and all",
         lambda: np.allclose(sw(_GEN), _SWAP @ _GEN),
         "TWO CNOTs are not enough, with only cx(1,0), cx(0,1) the generic "
         "amplitudes come out scrambled, not swapped. " + _SHINT),
        ("SWAP twice returns the original state",
         lambda: np.allclose(sw(sw(_GEN)), _GEN), _SHINT),
        ("the lesson's open exercise: h_sandwich(|00>) = "
         "[0.5, 0.5, 0.5, -0.5], every amplitude 1/2, and the LAST one "
         "negative",
         lambda: np.allclose(hs(_B[0]), _QUIZ162), _HHINT),
        ("...so the top qubit is NOT unchanged: the output is not |00>, and "
         "the H-sandwich is not the CNOT of Exercise 18.3",
         lambda: not np.allclose(hs(_B[0]), _B[0]), _HHINT),
        ("h_sandwich(|00>) is ENTANGLED, determinant a00*a11 - a01*a10 = -1/2, "
         "which is Quiz 16.2's state: a product went in, entanglement came out",
         lambda: np.isclose(_det(hs(_B[0])), -0.5),
         "the H gates belong on the CONTROL wire (qubit 1) BEFORE and AFTER "
         "the cx, an H on the target instead leaves a product state"),
        ("the sandwich is its own inverse: applying it twice returns the "
         "input (both H's and the CNOT are self-inverse)",
         lambda: np.allclose(hs(hs(_GEN)), _GEN), _HHINT),
        ("h_sandwich on a generic state matches the sandwich matrix "
         "(H(x)I) CNOT (H(x)I) exactly",
         lambda: np.allclose(hs(_GEN), _HSAND @ _GEN),
         "the four basis outputs are the four columns of that matrix: "
         "[[.5,.5,.5,-.5],[.5,.5,-.5,.5],[.5,-.5,.5,.5],[-.5,.5,.5,.5]]"),
        ("both outputs are normalized states",
         lambda: np.isclose(np.linalg.norm(sw(_GEN)), 1.0)
         and np.isclose(np.linalg.norm(hs(_GEN)), 1.0),
         "return the statevector itself"),
    ]
    _run(tests, "Exercise 18.6 (finale)")
