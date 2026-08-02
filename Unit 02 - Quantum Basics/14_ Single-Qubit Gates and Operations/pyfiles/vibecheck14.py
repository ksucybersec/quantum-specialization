"""
Auto-checkers ("the referee") for Vibe Coding 14 - Single-Qubit Gates and Operations.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds circuits and runs them on a
local AerSimulator. Student state returns are normalized with np.asarray(...)
(which digests Aer statevector objects); counts dictionaries may use str or
int keys and may omit outcomes that never occurred. State comparisons are
EXACT (np.allclose, global-phase-strict) on purpose: in this module the
phases ARE the curriculum.
"""
import numpy as np

_S2 = 1 / np.sqrt(2)
_KET0 = np.array([1, 0], dtype=complex)
_KET1 = np.array([0, 1], dtype=complex)
_PLUS = np.array([_S2, _S2], dtype=complex)
_MINUS = np.array([_S2, -_S2], dtype=complex)

# the module's gate zoo (sections 14.2-14.3 + Quiz 1), used to compute expectations
_G = {
    'x': np.array([[0, 1], [1, 0]], dtype=complex),
    'y': np.array([[0, -1j], [1j, 0]], dtype=complex),
    'z': np.array([[1, 0], [0, -1]], dtype=complex),
    'h': np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
    's': np.array([[1, 0], [0, 1j]], dtype=complex),
    't': np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex),
}


def _seq(gates):
    """The operator of a gate sequence in CIRCUIT order: rightmost factor first."""
    U = np.eye(2, dtype=complex)
    for g in gates:
        U = _G[g] @ U
    return U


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


# ----------------------------------------------------------------------
def check14_1(apply_gate):
    """Exercise 14.1 - the named gates, one circuit instruction each."""
    _AHINT = ("QuantumCircuit(1) -> initialize(psi, 0) -> getattr(qc, gate)(0) "
              "-> return get_statevector(qc)")

    def out(psi, g):
        return _vec(apply_gate(psi, g))

    tests = [
        ("X|0> = |1>, the bit flip flips (section 14.3)",
         lambda: np.allclose(out(_KET0, 'x'), _KET1), _AHINT),
        ("X|1> = |0>",
         lambda: np.allclose(out(_KET1, 'x'), _KET0), _AHINT),
        ("Z|0> = |0>, Z leaves |0> alone",
         lambda: np.allclose(out(_KET0, 'z'), _KET0), None),
        ("Z|1> = -|1>, the phase flip, minus sign and all",
         lambda: np.allclose(out(_KET1, 'z'), -_KET1),
         "the referee compares exact amplitudes: [0, -1], sign included, if "
         "you got [0, 1], the z gate never made it into the circuit"),
        ("Y|0> = i|1>, bit flip AND phase in one gate",
         lambda: np.allclose(out(_KET0, 'y'), 1j * _KET1),
         "Y = iXZ (section 14.3), that i genuinely lands in the amplitudes: "
         "expect [0, 1j], not [0, 1]"),
        ("H|0> = |+>",
         lambda: np.allclose(out(_KET0, 'h'), _PLUS), None),
        ("H|1> = |->",
         lambda: np.allclose(out(_KET1, 'h'), _MINUS), None),
        ("Z|+> = |->, Z is the NOT of the Hadamard basis (section 14.3)",
         lambda: np.allclose(out(_PLUS, 'z'), _MINUS),
         "by linearity Z flips the sign of the |1> half of |+>: out come the "
         "amplitudes [1/sqrt2, -1/sqrt2]"),
        ("S|1> = i|1>, a quarter-turn of phase (Quiz 1)",
         lambda: np.allclose(out(_KET1, 's'), 1j * _KET1), None),
    ]
    _run(tests, "Exercise 14.1")


# ----------------------------------------------------------------------
def check14_2(rotate):
    """Exercise 14.2 - the lesson's R(theta) is qiskit's ry(theta)."""
    _RHINT = ("QuantumCircuit(1) -> initialize(psi, 0) -> qc.ry(theta, 0) -> "
              "return get_statevector(qc); qiskit's ry(theta) IS section 14.2's "
              "R(theta), pass theta through unchanged")

    def out(psi, th):
        return _vec(rotate(psi, th))

    th = 0.8
    tests = [
        ("rotate(|0>, pi/2) = |+>, the lesson's own example (section 14.2)",
         lambda: np.allclose(out(_KET0, np.pi / 2), _PLUS), _RHINT),
        ("rotate(|0>, 0.8) = [cos 0.4, sin 0.4], HALF-angles inside the matrix",
         lambda: np.allclose(out(_KET0, th), [np.cos(th / 2), np.sin(th / 2)]),
         "R(theta) carries theta/2 inside its matrix (section 14.2), and "
         "qiskit's ry(theta) already does too, if you doubled or halved theta "
         "before calling ry, undo that"),
        ("rotate(|1>, 0.8) = [-sin 0.4, cos 0.4], R's second column (section 14.2)",
         lambda: np.allclose(out(_KET1, th), [-np.sin(th / 2), np.cos(th / 2)]),
         None),
        ("rotate(|0>, pi) = |1>, a rotation by pi is a NOT",
         lambda: np.allclose(out(_KET0, np.pi), _KET1), None),
        ("reversibility (section 14.1): rotate(rotate(psi, 1.234), -1.234) is psi",
         lambda: np.allclose(_vec(rotate(out([0.6, 0.8], 1.234), -1.234)),
                             [0.6, 0.8]),
         "unitaries are reversible: R(-theta) must undo R(theta) exactly"),
        ("composition: rotating twice by 0.7 = rotating once by 1.4",
         lambda: np.allclose(_vec(rotate(out(_KET0, 0.7), 0.7)),
                             [np.cos(0.7), np.sin(0.7)]),
         "R(a)R(b) = R(a+b): two turns of the same crank add up"),
    ]
    _run(tests, "Exercise 14.2")


# ----------------------------------------------------------------------
def check14_3(circuit_effect, matrix_effect):
    """Exercise 14.3 - circuits read left to right, matrices act right to left."""
    _REV = ("the circuit reads left to right, the algebra right to left: "
            "'Z then X' is the matrix XZ, not ZX (section 14.5), for circuit "
            "order [g1, g2, ...] multiply as ... @ G2 @ G1, rightmost first")
    psi_c = np.array([0.6, 0.8j])            # a complex state, phases in play
    LONG = ['h', 't', 'x', 's', 'h']

    tests = [
        ("circuit_effect(['z','x'], |+>) = [-1/sqrt2, 1/sqrt2], the worked "
         "example of section 14.5",
         lambda: np.allclose(_vec(circuit_effect(['z', 'x'], _PLUS)),
                             _seq(['z', 'x']) @ _PLUS),
         "ONE circuit: initialize |+>, then z, then x, the circuit order IS "
         "the list order; apply each with getattr(qc, g)(0)"),
        ("circuit_effect(['x','z'], |+>) = [1/sqrt2, -1/sqrt2], swap the "
         "gates, swap the signs: order matters",
         lambda: np.allclose(_vec(circuit_effect(['x', 'z'], _PLUS)),
                             _seq(['x', 'z']) @ _PLUS), None),
        ("circuit_effect handles all six gates: ['h','t','x','s','h'] on a "
         "complex state",
         lambda: np.allclose(_vec(circuit_effect(LONG, psi_c)),
                             _seq(LONG) @ psi_c),
         "loop over the list in order and apply each gate with getattr(qc, g)(0)"),
        ("matrix_effect(['z','x'], |+>) matches section 14.5: XZ|+> = "
         "[-1/sqrt2, 1/sqrt2]",
         lambda: np.allclose(_vec(matrix_effect(['z', 'x'], _PLUS)),
                             _seq(['z', 'x']) @ _PLUS), _REV),
        ("matrix_effect(['h','t','x','s','h'], complex psi), the long-sequence "
         "reversal trap",
         lambda: np.allclose(_vec(matrix_effect(LONG, psi_c)),
                             _seq(LONG) @ psi_c), _REV),
        ("matrix_effect(['h'], |0>) = |+>, a one-gate product is just the gate",
         lambda: np.allclose(_vec(matrix_effect(['h'], _KET0)), _PLUS), None),
        ("two roads, one answer: matrix_effect equals circuit_effect on "
         "['z','x'] with |+>",
         lambda: np.allclose(_vec(matrix_effect(['z', 'x'], _PLUS)),
                             _vec(circuit_effect(['z', 'x'], _PLUS))), _REV),
    ]
    _run(tests, "Exercise 14.3")


# ----------------------------------------------------------------------
def check14_4(same_operation):
    """Exercise 14.4 - gate identities on trial (Quiz 1)."""
    _IHINT = ("send BOTH |0> and |+> through both sequences (circuit_effect "
              "from 14.3 works), align ONE common global phase, then compare "
              "both output pairs")

    def same(a, b):
        return bool(same_operation(a, b))

    tests = [
        ("same_operation(['h','z','h'], ['x']) is True, Quiz 1's X = HZH",
         lambda: same(['h', 'z', 'h'], ['x']), _IHINT),
        ("same_operation(['t','t'], ['s']) is True, Quiz 1's S = T^2",
         lambda: same(['t', 't'], ['s']), _IHINT),
        ("same_operation(['h','h'], []) is True, HH = I, and [] means identity",
         lambda: same(['h', 'h'], []),
         "the empty sequence must be allowed: it is the do-nothing operation "
         "(circuit_effect([], psi) simply returns psi)"),
        ("same_operation(['z','z'], []) is True, two phase flips cancel",
         lambda: same(['z', 'z'], []), None),
        ("same_operation(['s'], ['z']) is False, they only LOOK alike on |0>",
         lambda: not same(['s'], ['z']),
         "did you test only |0>? S and Z agree there and nowhere else, "
         "S|+> = [1, i]/sqrt2 while Z|+> = |->"),
        ("same_operation(['x'], ['y']) is False, a RELATIVE phase apart",
         lambda: not same(['x'], ['y']),
         "on |0> alone they differ only by the phase i (the measurement stats "
         "even match!), but X|+> = |+> while Y|+> = -i|->, no SINGLE common "
         "phase fixes both outputs"),
        ("same_operation(['z','x'], ['y']) is True, section 14.3's Y = iXZ",
         lambda: same(['z', 'x'], ['y']),
         "XZ = -iY: same physical operation, different global phase, align "
         "one common phase before comparing (don't demand raw amplitude "
         "equality)"),
    ]
    _run(tests, "Exercise 14.4")


# ----------------------------------------------------------------------
def check14_5(apply_matrix):
    """Exercise 14.5 - any unitary is a gate; nothing else is (Quiz 1's sqrt-NOT)."""
    SQRT_NOT = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])
    H = _G['h']
    NOT_UNITARY = np.array([[1, 1], [0, 1]], dtype=complex)
    _UHINT = ("QuantumCircuit(1) -> initialize(psi, 0) -> qc.unitary(M, [0]) -> "
              "return get_statevector(qc)")

    def once():
        return _vec(apply_matrix(_KET0, SQRT_NOT))

    def twice(start):
        return _vec(apply_matrix(_vec(apply_matrix(start, SQRT_NOT)), SQRT_NOT))

    def rejects():
        try:
            apply_matrix(_KET0, NOT_UNITARY)
        except Exception:
            return True
        return False

    tests = [
        ("sqrt(NOT)|0> is half-flipped: |alpha|^2 = |beta|^2 = 1/2",
         lambda: np.allclose(np.abs(once()) ** 2, [0.5, 0.5]), _UHINT),
        ("...with exactly the amplitudes [(1+i)/2, (1-i)/2], 50/50 like |+>, "
         "but NOT |+>",
         lambda: np.allclose(once(), [(1 + 1j) / 2, (1 - 1j) / 2]),
         "same measurement statistics as H|0>, different phases, the referee "
         "reads amplitudes, not counts"),
        ("applied twice from |0>: exactly |1>, the square root of NOT, "
         "squared, is NOT",
         lambda: np.allclose(twice(_KET0), _KET1), _UHINT),
        ("applied twice from |1>: exactly |0>",
         lambda: np.allclose(twice(_KET1), _KET0), None),
        ("apply_matrix(|0>, H-matrix) = |+>, matches apply_gate(|0>, 'h') "
         "from Exercise 14.1",
         lambda: np.allclose(_vec(apply_matrix(_KET0, H)), _PLUS),
         "named gate or raw matrix, same physics: qc.unitary(M, [0]) with the "
         "Hadamard matrix must act exactly like qc.h(0)"),
        ("the non-unitary [[1,1],[0,1]] is REFUSED (raises), the machine "
         "enforces section 14.1: only unitaries are physical",
         rejects,
         "do NOT catch the exception inside apply_matrix, qc.unitary refusing "
         "a non-unitary matrix is the physics working; if nothing raised, M "
         "never reached qc.unitary"),
    ]
    _run(tests, "Exercise 14.5")


# ----------------------------------------------------------------------
def check14_6(interference_counts):
    """Exercise 14.6 (finale) - the H-sandwich turns phases into bits."""
    SHOTS = 20000
    _SHINT = ("QuantumCircuit(1, 1): h(0), then each middle gate in list order, "
              "then h(0) again, then measure(0, 0); run on AerSimulator() with "
              "the given shots and return get_counts()")

    def frac1(middle):
        c = interference_counts(middle, SHOTS)
        n0 = c.get('0', c.get(0, 0))
        n1 = c.get('1', c.get(1, 0))
        if n0 + n1 != SHOTS:
            return None
        return n1 / SHOTS

    def close(middle, expect):
        f = frac1(middle)
        return f is not None and abs(f - expect) < 0.01

    tests = [
        ("the counts add up to the number of shots",
         lambda: frac1(['z']) is not None, _SHINT),
        ("[] -> all '0': HH = I, the sandwich with nothing inside does nothing",
         lambda: close([], 0.0), _SHINT),
        ("['z'] -> all '1': HZH = X (Quiz 1), the invisible phase flip came "
         "out as a deterministic bit flip",
         lambda: close(['z'], 1.0),
         "Z alone leaves |0>'s statistics untouched... between two Hadamards "
         "it becomes a NOT, that is the whole point of this exercise"),
        ("['x'] -> all '0': HXH = Z, and Z|0> = |0>",
         lambda: close(['x'], 0.0),
         "many predict all '1' here, but the sandwich turns the bit flip "
         "into a phase flip, and |0> does not feel phase flips"),
        ("['s','s'] -> all '1': S^2 = Z (Quiz 1's S = T^2 story, one rung up)",
         lambda: close(['s', 's'], 1.0), None),
        ("['t','t','t','t'] -> all '1': T^4 = Z, four eighth-turns make a "
         "phase flip",
         lambda: close(['t', 't', 't', 't'], 1.0),
         "T^2 = S and S^2 = Z, so four T's are one Z, and the sandwich reads "
         "it out as a bit"),
        ("['z','z'] -> all '0': Z^2 = I, two phase flips cancel",
         lambda: close(['z', 'z'], 0.0), None),
    ]
    _run(tests, "Exercise 14.6 (finale)")
