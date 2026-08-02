"""
Auto-checkers ("the referee") for Vibe Coding 9 - From Probabilistic Systems to Quantum Systems.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test inputs and outputs only,
and run on pure NumPy internally (no Qiskit import needed by the referee).
Student functions may return the statevector objects that Aer's
result.get_statevector() hands back, those are normalized with np.asarray
before comparison.
"""
import numpy as np


def _arr(x):
    """Normalize any student return value (list, NumPy array, the object
    returned by Aer's get_statevector, ...) to a plain complex NumPy array."""
    return np.asarray(x, dtype=complex)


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


# ----------------------------------------------------------------------
def check9_1(is_prob_vector):
    """Exercise 9.1 - probability vector validator (classical -> NumPy)."""
    tests = [
        ("[4/5, 1/5] is a valid probability vector",
         lambda: is_prob_vector([4 / 5, 1 / 5]) is True or bool(is_prob_vector([4 / 5, 1 / 5])),
         "entries are non-negative and sum to 1"),
        ("np.array([0.5, 0.5]) is valid (should accept NumPy arrays too)",
         lambda: bool(is_prob_vector(np.array([0.5, 0.5]))),
         "convert the input with np.asarray first"),
        ("[0.5, 0.6] is NOT valid (sums to 1.1)",
         lambda: not is_prob_vector([0.5, 0.6]), None),
        ("[-0.2, 1.2] is NOT valid (negative entry)",
         lambda: not is_prob_vector([-0.2, 1.2]),
         "check every entry is >= 0, not just the sum"),
        ("[0.2, 0.3, 0.5] is valid (any length should work)",
         lambda: bool(is_prob_vector([0.2, 0.3, 0.5])), None),
        ("[0.1, 0.2, 0.7000000000000002] is valid (floating point tolerance!)",
         lambda: bool(is_prob_vector([0.1, 0.2, 0.7000000000000002])),
         "never compare floats with ==; ask your AI to use np.isclose"),
    ]
    _run(tests, "Exercise 9.1")


# ----------------------------------------------------------------------
def check9_2(NOT, NOT_prob, measure_many):
    """Exercise 9.2 - operations on probabilistic bits + simulated measurement."""
    v = np.array([4 / 5, 1 / 5])
    tests = [
        ("NOT matrix flips [4/5, 1/5] into [1/5, 4/5]",
         lambda: np.allclose(np.asarray(NOT, dtype=float) @ v, [1 / 5, 4 / 5]), None),
        ("NOT_prob is the matrix [[1/4, 3/4], [3/4, 1/4]] from section 9.3",
         lambda: np.allclose(np.asarray(NOT_prob, dtype=float), [[0.25, 0.75], [0.75, 0.25]]), None),
        ("columns of NOT_prob each sum to 1 (it keeps probability vectors valid)",
         lambda: np.allclose(np.asarray(NOT_prob, dtype=float).sum(axis=0), [1, 1]), None),
        ("measure_many([1, 0], 500) returns exactly 1.0 (system is surely in state 0)",
         lambda: np.isclose(measure_many([1, 0], 500), 1.0), None),
        ("measure_many([0.8, 0.2], 20000) is close to 0.8 (statistics!)",
         lambda: abs(measure_many([0.8, 0.2], 20000) - 0.8) < 0.02,
         "sample with np.random.choice(2, size=n, p=v) and return the fraction of 0s"),
    ]
    _run(tests, "Exercise 9.2")


# ----------------------------------------------------------------------
def check9_3(is_valid_quantum_state, is_unitary):
    """Exercise 9.3 - quantum state and unitary validators (the circuit way)."""
    s2 = 1 / np.sqrt(2)
    U3 = np.array([[s2, s2, 0], [-1j * s2, 1j * s2, 0], [0, 0, 1j]])
    tests = [
        ("[1, 0] is a valid quantum state",
         lambda: bool(is_valid_quantum_state([1, 0])),
         "try qc = QuantumCircuit(1); qc.initialize(psi, 0) inside try/except, "
         "if initialize accepts the amplitudes, the state is valid"),
        ("[i/sqrt(2), 1/sqrt(2)] is valid (complex amplitudes!)",
         lambda: bool(is_valid_quantum_state([1j * s2, s2])),
         "sum of |entry|^2 must be 1, qc.initialize refuses anything else, "
         "so the try/except does the physics for you"),
        ("[2/sqrt(5), 1/sqrt(5)] is valid",
         lambda: bool(is_valid_quantum_state([2 / np.sqrt(5), 1 / np.sqrt(5)])), None),
        ("[4/5, 1/5] is NOT a valid quantum state (it's a probability vector!)",
         lambda: not is_valid_quantum_state([4 / 5, 1 / 5]),
         "quantum states need the *squares* of the moduli to sum to 1, "
         "initialize should raise on this one, and your except should return False"),
        ("[1, 1] is NOT valid",
         lambda: not is_valid_quantum_state([1, 1]), None),
        ("The Pauli Y-like matrix [[0, -i], [i, 0]] is unitary",
         lambda: bool(is_unitary([[0, -1j], [1j, 0]])),
         "compute M @ M.conj().T with NumPy and compare it to np.eye(len(M)) "
         "with np.allclose"),
        ("[[1, 0], [0, -1]] is unitary",
         lambda: bool(is_unitary([[1, 0], [0, -1]])), None),
        ("The 3x3 example from section 9.5 is unitary",
         lambda: bool(is_unitary(U3)),
         "the by-hand NumPy check M @ M.conj().T ≈ I works for any size, "
         "circuit gates would only accept 2^n x 2^n matrices"),
        ("NOT_prob = [[1/4, 3/4], [3/4, 1/4]] is NOT unitary",
         lambda: not is_unitary([[0.25, 0.75], [0.75, 0.25]]),
         "stochastic matrices preserve probability, unitaries preserve modulus squared"),
        ("[[1, 1], [0, 1]] is NOT unitary",
         lambda: not is_unitary([[1, 1], [0, 1]]),
         "the dagger is the *conjugate* transpose M.conj().T, "
         "plain M.T is the classic slip"),
    ]
    _run(tests, "Exercise 9.3")


# ----------------------------------------------------------------------
def check9_4(evolve_state, time_travel):
    """Exercise 9.4 - evolving states with U and reversing with U-dagger."""
    s2 = 1 / np.sqrt(2)
    X = [[0, 1], [1, 0]]
    H = [[s2, s2], [s2, -s2]]

    def _rand_u(n):
        M = np.random.randn(n, n) + 1j * np.random.randn(n, n)
        Q, _ = np.linalg.qr(M)
        return Q

    def _rand_psi(n):
        psi = np.random.randn(n) + 1j * np.random.randn(n)
        return psi / np.linalg.norm(psi)

    def round_trips():
        for _ in range(4):
            U, psi = _rand_u(2), _rand_psi(2)
            if not np.allclose(_arr(time_travel(psi, U)), psi):
                return False
        return True

    def return_leg_ran():
        forward = _arr(evolve_state([1, 0], H))
        round_trip = _arr(time_travel([1, 0], H))
        return not np.allclose(round_trip, forward)

    tests = [
        ("evolve_state([1, 0], NOT-matrix) gives [0, 1]",
         lambda: np.allclose(_arr(evolve_state([1, 0], X)), [0, 1]),
         "initialize psi into a QuantumCircuit(1), apply qc.unitary(U, [0]), "
         "qc.save_statevector(), run on AerSimulator(method='statevector') and "
         "return result.get_statevector()"),
        ("evolve_state([1, 0], H) gives the superposition [1/sqrt(2), 1/sqrt(2)]",
         lambda: np.allclose(_arr(evolve_state([1, 0], H)), [s2, s2]), None),
        ("time_travel returns every state to where it started (random unitaries!)",
         lambda: round_trips(),
         "after the U gate, append the dagger np.conj(U).T (or "
         "UnitaryGate(U).inverse()) before save_statevector, that's the trip back"),
        ("time_travel([1, 0], H) differs from evolve_state([1, 0], H), the return leg actually ran",
         lambda: return_leg_ran(),
         "time_travel's circuit must contain *both* gates: U forward, "
         "then U-dagger backward"),
    ]
    _run(tests, "Exercise 9.4")


# ----------------------------------------------------------------------
def check9_5(transmission):
    """Exercise 9.5 - the three-polarizer experiment, shot by shot on Aer."""
    tests = [
        ("one filter alone: transmission([0]) == 1.0 exactly (no hops, empty product)",
         lambda: float(transmission([0])) == 1.0,
         "a single filter has no consecutive pairs, no circuits to run, "
         "the empty product is exactly 1.0"),
        ("crossed filters: transmission([0, 90]) ≈ 0, the dark screen!",
         lambda: abs(float(transmission([0, 90]))) < 0.01,
         "at Δθ = 90°, ry(2·Δθ_rad) turns |0⟩ into |1⟩, the counts should "
         "contain no '0' at all"),
        ("the magic: inserting a 45-degree filter in the middle gives ≈ 0.25",
         lambda: abs(float(transmission([0, 45, 90])) - 0.25) < 0.02,
         "each hop is its own circuit: qc.ry(2 * delta_rad, 0) then measure, "
         "mind the factor of 2 AND the degrees-to-radians conversion"),
        ("four filters at [0, 30, 60, 90] give ≈ (cos² 30°)³ = 0.421875",
         lambda: abs(float(transmission([0, 30, 60, 90])) - 0.421875) < 0.03,
         "convert each angle *difference* from degrees to radians before "
         "handing it to ry"),
        ("45 degrees is the brightest choice for the middle filter",
         lambda: float(transmission([0, 45, 90])) > float(transmission([0, 20, 90]))
         and float(transmission([0, 45, 90])) > float(transmission([0, 70, 90])), None),
    ]
    _run(tests, "Exercise 9.5")


# ----------------------------------------------------------------------
def check9_6(photon_experiment):
    """Exercise 9.6 (grand finale) - photon polarization, counted on Aer."""
    tests = [
        ("photon at 0 degrees always passes the vertical filter",
         lambda: abs(photon_experiment(0, 2000) - 1.0) < 0.02,
         "did you pip install qiskit qiskit-aer? Prepare the photon with "
         "qc.ry(2 * theta_rad, 0) (note the factor of 2) then measure"),
        ("photon at 90 degrees never passes",
         lambda: abs(photon_experiment(90, 2000) - 0.0) < 0.02, None),
        ("photon at 30 degrees passes about cos^2(30) = 75% of the time",
         lambda: abs(photon_experiment(30, 4000) - 0.75) < 0.05,
         "ry(2·θ)|0⟩ has amplitudes [cos θ, sin θ]; run on AerSimulator with "
         "the given shots and return the fraction of '0' counts"),
        ("photon at 45 degrees passes about 50% of the time",
         lambda: abs(photon_experiment(45, 4000) - 0.5) < 0.05, None),
    ]
    _run(tests, "Exercise 9.6 (grand finale)")
