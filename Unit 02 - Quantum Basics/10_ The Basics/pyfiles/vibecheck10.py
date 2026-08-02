"""
Auto-checkers ("the referee") for Vibe Coding 10 - Basics of Quantum Computing/Cryptography.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds circuits and runs them on a
local AerSimulator. Student state returns are normalized with np.asarray(...)
(which happily digests the statevector object that Aer's get_statevector
returns) and numeric returns with complex(...); counts dictionaries may use
str or int keys and may omit outcomes that never occurred.
"""
import numpy as np

_S2 = 1 / np.sqrt(2)
_KET0 = np.array([1, 0], dtype=complex)
_KET1 = np.array([0, 1], dtype=complex)
_PLUS = np.array([_S2, _S2], dtype=complex)
_MINUS = np.array([_S2, -_S2], dtype=complex)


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


def _counts_frac0(counts, shots):
    """Accept {'0': n, '1': m} or {0: n, 1: m}; tolerate missing keys
    (Aer's get_counts omits outcomes that never occurred).
    Return the fraction of 0 outcomes."""
    n0 = counts.get('0', counts.get(0, 0))
    return n0 / shots


def _counts_n(counts, outcome):
    """Count for one outcome, tolerating str/int keys and missing keys."""
    return counts.get(str(outcome), counts.get(int(outcome), 0))


# ----------------------------------------------------------------------
def check10_1(ket0, ket1, ket_plus, ket_minus, is_valid_qubit):
    """Exercise 10.1 - the four famous kets (from circuits) and a validator."""
    tests = [
        ("ket0 holds the amplitudes [1, 0]",
         lambda: np.allclose(_vec(ket0), _KET0),
         "a fresh 1-qubit circuit with NO gates is already |0>, "
         "get_statevector(QuantumCircuit(1)); look at it with np.asarray(ket0)"),
        ("ket1 holds the amplitudes [0, 1]",
         lambda: np.allclose(_vec(ket1), _KET1),
         "|1> is an X gate away from |0>: qc.x(0), then get_statevector(qc)"),
        ("ket_plus is (|0> + |1>)/sqrt(2)",
         lambda: np.allclose(_vec(ket_plus), _PLUS),
         "one Hadamard gate on a fresh qubit: qc.h(0)"),
        ("ket_minus is (|0> - |1>)/sqrt(2)",
         lambda: np.allclose(_vec(ket_minus), _MINUS),
         "|-> = H after X: qc.x(0) then qc.h(0), check which amplitude "
         "came out negative"),
        ("is_valid_qubit(ket_plus) is True",
         lambda: bool(is_valid_qubit(ket_plus)), None),
        ("is_valid_qubit([1/sqrt(2), i/sqrt(2)]) is True (complex amplitudes)",
         lambda: bool(is_valid_qubit([_S2, 1j * _S2])),
         "|alpha|^2 + |beta|^2 must equal 1, QuantumCircuit(1).initialize(psi, 0) "
         "succeeds exactly when it does; wrap it in try/except"),
        ("is_valid_qubit([0.6, 0.8]) is True",
         lambda: bool(is_valid_qubit([0.6, 0.8])), None),
        ("is_valid_qubit([1, 1]) is False",
         lambda: not is_valid_qubit([1, 1]),
         "initialize raises on [1, 1], catch the exception and return False"),
        ("is_valid_qubit([0.5, 0.5]) is False",
         lambda: not is_valid_qubit([0.5, 0.5]),
         "0.25 + 0.25 is not 1, amplitudes are not probabilities!"),
    ]
    _run(tests, "Exercise 10.1")


# ----------------------------------------------------------------------
def check10_2(measure_qubit):
    """Exercise 10.2 - simulating measurement collapse on the Aer simulator."""
    def total_is_shots():
        c = measure_qubit(_PLUS, 1000)
        n0 = _counts_n(c, 0)
        n1 = _counts_n(c, 1)
        return n0 + n1 == 1000

    tests = [
        ("measuring ket0 10000 times gives '0' every single time",
         lambda: np.isclose(_counts_frac0(measure_qubit(_KET0, 10000), 10000), 1.0),
         "QuantumCircuit(1, 1) -> initialize(psi, 0) -> measure(0, 0) -> run on "
         "AerSimulator() with shots, note get_counts omits outcomes with zero counts"),
        ("counts for ket_plus add up to the number of shots",
         total_is_shots,
         "return the dictionary from result.get_counts(), e.g. {'0': 508, '1': 492}"),
        ("measuring ket_plus: about half the outcomes are '0'",
         lambda: abs(_counts_frac0(measure_qubit(_PLUS, 20000), 20000) - 0.5) < 0.02,
         "probabilities are |alpha|^2 and |beta|^2, the simulator squares for you"),
        ("measuring [0.6, 0.8]: about 36% of outcomes are '0' (not 60%!)",
         lambda: abs(_counts_frac0(measure_qubit([0.6, 0.8], 20000), 20000) - 0.36) < 0.02,
         "P(0) = |0.6|^2 = 0.36, did the AI square the amplitude?"),
        ("measuring [i/sqrt(2), 1/sqrt(2)]: about 50% zeros (complex amplitudes work)",
         lambda: abs(_counts_frac0(measure_qubit([1j * _S2, _S2], 20000), 20000) - 0.5) < 0.02,
         "P(0) = |i/sqrt(2)|^2 = 1/2, initialize takes complex amplitudes just fine"),
    ]
    _run(tests, "Exercise 10.2")


# ----------------------------------------------------------------------
def check10_3(inner_product, are_orthonormal):
    """Exercise 10.3 - bra-ket inner products and orthonormality."""
    phi = np.array([_S2, 1j * _S2])
    psi = np.array([_S2, -1j * _S2])
    tests = [
        ("<0|1> = 0",
         lambda: np.isclose(complex(inner_product(_KET0, _KET1)), 0), None),
        ("<+|+> = 1",
         lambda: np.isclose(complex(inner_product(_PLUS, _PLUS)), 1), None),
        ("<0|+> = 1/sqrt(2)",
         lambda: np.isclose(complex(inner_product(_KET0, _PLUS)), _S2), None),
        ("the conjugate test: for phi=[1/√2, i/√2] and psi=[1/√2, -i/√2], <phi|psi> = 0",
         lambda: np.isclose(complex(inner_product(phi, psi)), 0),
         "if you got 1, the conjugate (the dagger in phi-dagger psi) went missing, "
         "np.vdot(phi, psi) conjugates its FIRST argument for you"),
        ("are_orthonormal(ket0, ket1) is True",
         lambda: bool(are_orthonormal(_KET0, _KET1)), None),
        ("are_orthonormal(ket_plus, ket_minus) is True (the Hadamard basis)",
         lambda: bool(are_orthonormal(_PLUS, _MINUS)), None),
        ("are_orthonormal(ket0, ket_plus) is False (not orthogonal)",
         lambda: not are_orthonormal(_KET0, _PLUS), None),
        ("are_orthonormal(ket0, 2*ket1) is False (orthogonal but not normalized)",
         lambda: not are_orthonormal(_KET0, 2 * _KET1),
         "orthoNORMAL needs zero inner product AND both norms equal to 1, "
         "sqrt of inner_product(b, b) is each vector's norm"),
    ]
    _run(tests, "Exercise 10.3")


# ----------------------------------------------------------------------
def check10_4(to_hadamard_basis):
    """Exercise 10.4 - rewriting states in the {|+>, |->} basis."""
    def reconstructs(psi):
        c = _vec(to_hadamard_basis(psi))
        return np.allclose(c[0] * _PLUS + c[1] * _MINUS, _vec(psi))

    tests = [
        ("ket0 becomes (1/sqrt(2), 1/sqrt(2)), as shown in section 10.8",
         lambda: np.allclose(_vec(to_hadamard_basis(_KET0)), [_S2, _S2]), None),
        ("ket1 becomes (1/sqrt(2), -1/sqrt(2))",
         lambda: np.allclose(_vec(to_hadamard_basis(_KET1)), [_S2, -_S2]), None),
        ("ket_plus becomes (1, 0), no superposition in its own basis!",
         lambda: np.allclose(_vec(to_hadamard_basis(_PLUS)), [1, 0]), None),
        ("the new coefficients rebuild the original state (psi = [0.6, 0.8i])",
         lambda: reconstructs([0.6, 0.8j]),
         "c_plus = <+|psi>: np.vdot conjugates its FIRST argument, so the basis "
         "vector goes on the left, np.vdot(plus, psi)"),
        ("the new coefficients still form a valid qubit (moduli squared sum to 1)",
         lambda: np.isclose(np.sum(np.abs(_vec(to_hadamard_basis([0.6, 0.8j]))) ** 2), 1),
         "changing basis never changes the total probability"),
    ]
    _run(tests, "Exercise 10.4")


# ----------------------------------------------------------------------
def check10_5(is_superposition):
    """Exercise 10.5 - superposition is relative to a basis."""
    std = [_KET0, _KET1]
    had = [_PLUS, _MINUS]
    tests = [
        ("ket_plus IS a superposition in the standard basis",
         lambda: bool(is_superposition(_PLUS, std)), None),
        ("ket_plus is NOT a superposition in the Hadamard basis",
         lambda: not is_superposition(_PLUS, had),
         "in its own basis, |+> is just the first basis vector"),
        ("ket0 is NOT a superposition in the standard basis",
         lambda: not is_superposition(_KET0, std), None),
        ("ket0 IS a superposition in the Hadamard basis (section 10.8!)",
         lambda: bool(is_superposition(_KET0, had)), None),
        ("e^(i*pi) * ket_minus is NOT a superposition in the Hadamard basis (global phase)",
         lambda: not is_superposition(np.exp(1j * np.pi) * _MINUS, had),
         "compare |coefficient| against zero with a small tolerance, not with =="),
        ("[0.6, 0.8] IS a superposition in the standard basis",
         lambda: bool(is_superposition([0.6, 0.8], std)), None),
    ]
    _run(tests, "Exercise 10.5")


# ----------------------------------------------------------------------
def check10_6(make_plus_and_measure, measure_in_hadamard_basis):
    """Exercise 10.6 (finale) - real circuits, real sampling, basis-relative measurement."""
    _QHINT = ("if this raised an import error: pip install qiskit qiskit-aer, restart "
              "the kernel; otherwise: QuantumCircuit(1, 1), qc.h(0), qc.measure(0, 0), "
              "then run on AerSimulator() with shots and return get_counts()")
    _EHINT = ("initialize(psi, 0) first, THEN qc.h(0), then measure, the H gate is "
              "what rotates the Hadamard basis onto the computational one; did it go "
              "missing? (pip install qiskit qiskit-aer if the import failed)")

    def totals():
        counts = make_plus_and_measure(1000)
        return sum(counts.values()) == 1000

    def half_half():
        counts = make_plus_and_measure(20000)
        return abs(_counts_frac0(counts, 20000) - 0.5) < 0.02

    def plus_deterministic():
        counts = measure_in_hadamard_basis([_S2, _S2], 2000)
        return _counts_n(counts, 0) == 2000

    def minus_deterministic():
        counts = measure_in_hadamard_basis([_S2, -_S2], 2000)
        return _counts_n(counts, 1) == 2000

    def ket0_random():
        counts = measure_in_hadamard_basis([1, 0], 20000)
        return abs(_counts_frac0(counts, 20000) - 0.5) < 0.02

    tests = [
        ("make_plus_and_measure: the counts add up to the number of shots",
         totals, _QHINT),
        ("make_plus_and_measure: H|0> measures to '0' about half the time, "
         "same physics as Exercise 10.2!",
         half_half, _QHINT),
        ("measuring |+> in the Hadamard basis gives '0' EVERY time (deterministic!)",
         plus_deterministic, _EHINT),
        ("measuring |-> in the Hadamard basis gives '1' every time (H|-> = |1>)",
         minus_deterministic, _EHINT),
        ("measuring |0> in the Hadamard basis is 50/50, |0> is the superposition now",
         ket0_random, _EHINT),
    ]
    _run(tests, "Exercise 10.6 (finale)")
