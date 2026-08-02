"""
Auto-checkers ("the referee") for Vibe Coding 11 - Basics of Measuring a Qubit.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds circuits and runs them on a
local AerSimulator. Student state returns are normalized with np.asarray(...),
numeric returns with complex(...) / float(...); counts dictionaries may use
str or int keys and may omit outcomes that never occurred.
"""
import numpy as np

_S2 = 1 / np.sqrt(2)
_KET0 = np.array([1, 0], dtype=complex)
_KET1 = np.array([0, 1], dtype=complex)
_PLUS = np.array([_S2, _S2], dtype=complex)
_MINUS = np.array([_S2, -_S2], dtype=complex)
_CIRC_R = np.array([_S2, 1j * _S2], dtype=complex)    # [1,  i]/sqrt(2)
_CIRC_L = np.array([_S2, -1j * _S2], dtype=complex)   # [1, -i]/sqrt(2)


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
    """Count for one outcome, tolerating str/int keys and missing keys.
    Works for 1-bit ('0') and 2-bit ('01') outcome strings alike."""
    return counts.get(str(outcome), counts.get(int(outcome), 0))


# ----------------------------------------------------------------------
def check11_1(transition_amplitude, transition_probability):
    """Exercise 11.1 - transition amplitudes and probabilities."""
    psi_lesson = np.array([1j / 2, -np.sqrt(3) / 2])   # section 11.2's example
    psi_pair = _S2 * np.array([1, 1j])                 # (sqrt2/2)[1,  i]
    phi_pair = _S2 * np.array([1j, -1])                # (sqrt2/2)[i, -1]
    tests = [
        ("<0|[i/2, -sqrt(3)/2]> = i/2, the worked example of section 11.2",
         lambda: np.isclose(complex(transition_amplitude(_KET0, psi_lesson)), 0.5j),
         "amplitude = np.vdot(to_state, from_state), the BRA (the target state) "
         "goes FIRST, because np.vdot conjugates its first argument (the dagger)"),
        ("...and its probability is 1/4",
         lambda: np.isclose(float(transition_probability(_KET0, psi_lesson)), 0.25),
         "probability = |amplitude|**2, abs() first, then square"),
        ("<1|same state> has probability 3/4",
         lambda: np.isclose(float(transition_probability(_KET1, psi_lesson)), 0.75),
         None),
        ("the lesson's pair: <phi|psi> = -i for psi=(sqrt2/2)[1,i], phi=(sqrt2/2)[i,-1]",
         lambda: np.isclose(complex(transition_amplitude(phi_pair, psi_pair)), -1j),
         "if you got 0, the conjugate (the dagger in the bra) went missing, plain "
         "np.dot turns this CERTAIN transition (prob 1) into an IMPOSSIBLE one "
         "(prob 0); np.vdot conjugates its first argument for you"),
        ("orthogonal states never transition: <+|-> = 0",
         lambda: np.isclose(complex(transition_amplitude(_PLUS, _MINUS)), 0), None),
        ("sanity: |<0|+>|^2 = 1/2, module 10's coin flip, recomputed",
         lambda: np.isclose(float(transition_probability(_KET0, _PLUS)), 0.5), None),
    ]
    _run(tests, "Exercise 11.1")


# ----------------------------------------------------------------------
def check11_2(measure_in_basis):
    """Exercise 11.2 - measuring in an arbitrary orthonormal basis, on circuits."""
    STD = [_KET0, _KET1]
    HAD = [_PLUS, _MINUS]
    th = np.deg2rad(30)
    B30 = [np.array([np.cos(th), np.sin(th)]),
           np.array([-np.sin(th), np.cos(th)])]
    CIRC = [_CIRC_R, _CIRC_L]
    _CHINT = ("QuantumCircuit(1, 1) -> initialize(psi, 0) -> qc.unitary(U, [0]) "
              "with U = np.array([np.conj(b0), np.conj(b1)]) -> measure(0, 0) -> "
              "run on AerSimulator() with shots and return get_counts()")

    def totals():
        c = measure_in_basis(_PLUS, STD, 1000)
        return _counts_n(c, 0) + _counts_n(c, 1) == 1000

    tests = [
        ("counts for |+> in the standard basis add up to the number of shots",
         totals, _CHINT),
        ("standard basis on [0.6, 0.8]: about 36% '0', reproduces measure_qubit "
         "from NB10",
         lambda: abs(_counts_frac0(measure_in_basis([0.6, 0.8], STD, 20000),
                                   20000) - 0.36) < 0.02, _CHINT),
        ("Hadamard basis on |+>: '0' every single time (deterministic)",
         lambda: abs(_counts_frac0(measure_in_basis(_PLUS, HAD, 20000),
                                   20000) - 1.0) < 0.01,
         "for the Hadamard basis, U is exactly the H gate, if you see 50/50 "
         "here, U never made it into the circuit"),
        ("Hadamard basis on |0>: about 50/50, |0> is the superposition now",
         lambda: abs(_counts_frac0(measure_in_basis(_KET0, HAD, 20000),
                                   20000) - 0.5) < 0.02, None),
        ("the 30-degree basis measuring its own first vector: '0' every time",
         lambda: abs(_counts_frac0(
             measure_in_basis([np.cos(th), np.sin(th)], B30, 20000),
             20000) - 1.0) < 0.01,
         "measuring a basis state in its own basis is deterministic (section 11.1)"),
        ("the COMPLEX basis {[1,i]/sqrt2, [1,-i]/sqrt2} measuring [1,i]/sqrt2: "
         "'0' every time",
         lambda: abs(_counts_frac0(measure_in_basis(_CIRC_R, CIRC, 20000),
                                   20000) - 1.0) < 0.01,
         "did you CONJUGATE the basis vectors when building U's rows? "
         "U = np.array([np.conj(b0), np.conj(b1)]), skip the conjugate and this "
         "complex basis gives exactly the wrong answer"),
    ]
    _run(tests, "Exercise 11.2")


# ----------------------------------------------------------------------
def check11_3(measure_twice):
    """Exercise 11.3 - measurement changes the state (repeat measurements agree)."""
    _MHINT = ("QuantumCircuit(1, 2): initialize(psi, 0), measure(0, 0), then "
              "measure(0, 1) AGAIN on the SAME qubit, no reset in between; run "
              "on AerSimulator() and return get_counts() (2-bit keys like '00')")

    def never_disagree():
        c = measure_twice(_PLUS, 20000)
        return _counts_n(c, '01') + _counts_n(c, '10') == 0

    tests = [
        ("|+> measured twice, 20000 shots: '01' and '10' NEVER appear",
         never_disagree,
         "the second measurement must AGREE with the first, the first one "
         "collapsed the state (section 11.1); if '01' or '10' shows up, your two "
         "measurements are not landing on the same qubit"),
        ("|+> measured twice: about half the shots give '00'",
         lambda: abs(_counts_n(measure_twice(_PLUS, 20000), '00') / 20000
                     - 0.5) < 0.02,
         "the randomness lives entirely in the FIRST measurement, the second "
         "just echoes it"),
        ("[0.6, 0.8] measured twice: about 36% '00'",
         lambda: abs(_counts_n(measure_twice([0.6, 0.8], 20000), '00') / 20000
                     - 0.36) < 0.02, _MHINT),
        ("[0.6, 0.8] measured twice: about 64% '11'",
         lambda: abs(_counts_n(measure_twice([0.6, 0.8], 20000), '11') / 20000
                     - 0.64) < 0.02, _MHINT),
        ("|0> measured twice: '00' every single time",
         lambda: _counts_n(measure_twice(_KET0, 2000), '00') == 2000, _MHINT),
    ]
    _run(tests, "Exercise 11.3")


# ----------------------------------------------------------------------
def check11_4(perp, confusion_probability):
    """Exercise 11.4 - orthogonal states are perfectly distinguishable."""

    def perp_ok(psi):
        p = _vec(perp(psi))
        return (np.isclose(np.abs(np.vdot(p, _vec(psi))), 0)
                and np.isclose(np.vdot(p, p).real, 1))

    def conf(a, b, expect, tol):
        return abs(float(confusion_probability(a, b, 20000)) - expect) < tol

    tests = [
        ("perp([1, 0]) is orthogonal to [1, 0] and normalized",
         lambda: perp_ok(_KET0),
         "perp of [alpha, beta] is [-conj(beta), conj(alpha)], one NumPy line"),
        ("perp handles complex states: perp([1, i]/sqrt2) is really orthogonal",
         lambda: perp_ok(_CIRC_R),
         "without the conj(...) the 'perpendicular' state is NOT orthogonal for "
         "complex amplitudes, the same dagger story as Exercise 11.1"),
        ("confusion_probability(|0>, |1>) is 0, orthogonal, never confused",
         lambda: conf(_KET0, _KET1, 0.0, 0.01),
         "measure psi_b in the basis [psi_a, perp(psi_a)] with measure_in_basis "
         "from Exercise 11.2 and return the '0'-fraction, get_counts omits "
         "outcomes that never occurred, so use counts.get('0', 0)"),
        ("confusion_probability(|+>, |->) is 0, orthogonal in every wardrobe",
         lambda: conf(_PLUS, _MINUS, 0.0, 0.01), None),
        ("confusion_probability(|0>, |+>) is about 1/2",
         lambda: conf(_KET0, _PLUS, 0.5, 0.02),
         "theory says the confusion is |<psi_a|psi_b>|^2 = 1/2 here"),
        ("confusion_probability(|0>, [0.6, 0.8]) is about 0.36",
         lambda: conf(_KET0, [0.6, 0.8], 0.36, 0.02), None),
        ("complex pair: confusion_probability([1,i]/sqrt2, [1,-i]/sqrt2) is 0",
         lambda: conf(_CIRC_R, _CIRC_L, 0.0, 0.01),
         "these two ARE orthogonal, if your number is 1, a conjugate went "
         "missing in perp or in the basis rows (the Exercise 11.1 trap again)"),
    ]
    _run(tests, "Exercise 11.4")


# ----------------------------------------------------------------------
def check11_5(same_state_experimentally):
    """Exercise 11.5 - global phase is invisible, relative phase is not."""
    _GHINT = ("compare the '0'-fractions of the two states in the STANDARD basis "
              "AND in the HADAMARD basis (reuse measure_in_basis); return True "
              "only when both bases agree within tolerance (about 0.03)")
    tests = [
        ("-i|0> and |0> test as the SAME state (global phase -i)",
         lambda: bool(same_state_experimentally(-1j * _KET0, _KET0, 20000)),
         _GHINT),
        ("|1> and -|1> test as the SAME state (global phase -1)",
         lambda: bool(same_state_experimentally(_KET1, -_KET1, 20000)), _GHINT),
        ("|+> and |-> test as DIFFERENT states (relative phase!)",
         lambda: not same_state_experimentally(_PLUS, _MINUS, 20000),
         "in the standard basis these two look identical (50/50), did you "
         "remember to ALSO compare the Hadamard-basis statistics?"),
        ("(1/sqrt2)[-1, 1] and (1/sqrt2)[1, -1] test as the SAME state "
         "(a global -1 on |->)",
         lambda: bool(same_state_experimentally(-1 * _MINUS, _MINUS, 20000)),
         _GHINT),
        ("|0> and |1> test as DIFFERENT states",
         lambda: not same_state_experimentally(_KET0, _KET1, 20000),
         "the standard basis alone already separates these, frac0 is 1 vs 0"),
    ]
    _run(tests, "Exercise 11.5")


# ----------------------------------------------------------------------
def check11_6(fingerprint):
    """Exercise 11.6 (finale) - the three-basis phase detector."""
    _FHINT = ("return the tuple of three '0'-fractions from measure_in_basis in "
              "the standard basis, the Hadamard basis, and the circular basis "
              "{[1, i]/sqrt2, [1, -i]/sqrt2}, in that order")

    def fp(psi):
        return np.asarray(fingerprint(psi, 20000), dtype=float).ravel()

    def close(psi, expect, tol=0.03):
        return np.all(np.abs(fp(psi) - np.asarray(expect, dtype=float)) < tol)

    tests = [
        ("fingerprint(|0>) is about (1, 0.5, 0.5), certain only in its own basis",
         lambda: close(_KET0, [1, 0.5, 0.5]), _FHINT),
        ("fingerprint(|+>) is about (0.5, 1, 0.5)",
         lambda: close(_PLUS, [0.5, 1, 0.5]), _FHINT),
        ("fingerprint([1, i]/sqrt2) is about (0.5, 0.5, 1), only the circular "
         "basis is sure of it",
         lambda: close(_CIRC_R, [0.5, 0.5, 1]), _FHINT),
        ("global phase is invisible: fingerprint(-i|0>) matches fingerprint(|0>) "
         "in EVERY basis",
         lambda: np.all(np.abs(fp(-1j * _KET0) - fp(_KET0)) < 0.04),
         "nothing physical changed, so every component must agree, a global "
         "phase leaves no trace in any basis"),
        ("relative phase is physical: [1, i]/sqrt2 vs [1, -i]/sqrt2 differ "
         "sharply in the circular basis",
         lambda: abs(fp(_CIRC_R)[2] - fp(_CIRC_L)[2]) > 0.5,
         "these two PASS Exercise 11.5's two-basis test, it is the third "
         "(circular) component that tells them apart"),
    ]
    _run(tests, "Exercise 11.6 (finale)")
