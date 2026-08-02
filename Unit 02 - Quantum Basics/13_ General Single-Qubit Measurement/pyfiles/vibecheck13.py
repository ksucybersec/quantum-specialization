"""
Auto-checkers ("the referee") for Vibe Coding 13 - General Single-Qubit Measurement.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though Exercise 13.6's student code builds circuits and runs them on a
local AerSimulator. Student state returns are normalized with np.asarray(...),
matrices with a 2x2 reshape, numeric returns with complex(...) / float(...);
counts dictionaries may use str or int keys and may omit outcomes that never
occurred.
"""
import numpy as np

_S2 = 1 / np.sqrt(2)
_KET0 = np.array([1, 0], dtype=complex)
_KET1 = np.array([0, 1], dtype=complex)
_PLUS = np.array([_S2, _S2], dtype=complex)
_MINUS = np.array([_S2, -_S2], dtype=complex)
_CIRC_R = np.array([_S2, 1j * _S2], dtype=complex)    # [1,  i]/sqrt(2)
_CIRC_L = np.array([_S2, -1j * _S2], dtype=complex)   # [1, -i]/sqrt(2)
# Quiz 1.1's complex orthonormal pair:
_QB0 = np.array([1j * np.sqrt(3) / np.sqrt(5), np.sqrt(2) / np.sqrt(5)], dtype=complex)
_QB1 = np.array([np.sqrt(2) / np.sqrt(5), 1j * np.sqrt(3) / np.sqrt(5)], dtype=complex)
# The lesson's Section-13.3 example state (1/sqrt3)|0> + (sqrt2/sqrt3)|1>:
_PSI_LESSON = np.array([1, np.sqrt(2)], dtype=complex) / np.sqrt(3)
# The Measurement Postulate section's complex example [i/2, (i+sqrt2)/2]:
_PSI_POST = np.array([1j / 2, (1j + np.sqrt(2)) / 2], dtype=complex)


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


def _mat(x):
    """Normalize an operator / density-matrix return to a 2x2 complex array."""
    return np.asarray(x, dtype=complex).reshape(2, 2)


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
def check13_1(projector):
    """Exercise 13.1 - the projection operator |b><b|."""
    _PHINT = ("U_b = |b><b| is the OUTER product: np.outer(b, np.conj(b)), "
              "a 2x2 matrix, not a number; the KET (first argument) keeps its "
              "amplitudes, the BRA (second argument) gets the conjugate")

    tests = [
        ("projector([1, 0]) is [[1, 0], [0, 0]], section 13.3's U_|0>",
         lambda: np.allclose(_mat(projector([1, 0])), [[1, 0], [0, 0]]),
         _PHINT),
        ("projector(|+>) is the all-0.5 matrix, the lesson's |+><+| example",
         lambda: np.allclose(_mat(projector(_PLUS)), 0.5 * np.ones((2, 2))),
         _PHINT),
        ("Quiz 1.1's complex b = [i*sqrt(3), sqrt(2)]/sqrt(5): P @ P = P "
         "(projecting twice IS projecting once, section 13.3)",
         lambda: np.allclose(_mat(projector(_QB0)) @ _mat(projector(_QB0)),
                             _mat(projector(_QB0))),
         "U_b^2 = |b><b|b><b| = |b><b| for a normalized b, if this fails, "
         "the operator you built is not |b><b| at all"),
        ("...and P is Hermitian (P equals its own conjugate transpose)",
         lambda: np.allclose(_mat(projector(_QB0)),
                             _mat(projector(_QB0)).conj().T),
         "|b><b| always equals its own dagger, check the outer-product order"),
        ("...and P has trace 1",
         lambda: np.isclose(np.trace(_mat(projector(_QB0))).real, 1)
                 and np.isclose(np.trace(_mat(projector(_QB0))).imag, 0),
         "trace(|b><b|) = <b|b> = 1 for a normalized b"),
        ("the conjugate trap: for that complex b, P[0, 1] = +i*sqrt(6)/5",
         lambda: np.isclose(complex(_mat(projector(_QB0))[0, 1]),
                            1j * np.sqrt(6) / 5),
         "the ket keeps its i, the bra gets conjugated: np.outer(b, b.conj()). "
         "np.outer(b.conj(), b) builds a perfectly nice projector, onto the "
         "WRONG state (the conjugate of b): its off-diagonal i flips sign"),
    ]
    _run(tests, "Exercise 13.1")


# ----------------------------------------------------------------------
def check13_2(measure_probability, post_measurement_state):
    """Exercise 13.2 - the measurement postulate: probabilities + post-states."""
    _MHINT = ("p = <psi|U_b|psi> = np.vdot(psi, projector(b) @ psi), np.vdot "
              "conjugates its FIRST argument (the bra); take .real and return "
              "a plain float")

    def phase_free_match(psi, b, target):
        r = _vec(post_measurement_state(psi, b))
        return np.isclose(np.abs(np.vdot(target, r)), 1)

    tests = [
        ("p(|0>) for the section-13.3 state (1/sqrt3)|0> + (sqrt2/sqrt3)|1> "
         "is 1/3",
         lambda: np.isclose(float(measure_probability(_PSI_LESSON, _KET0)),
                            1 / 3),
         _MHINT + ", the answer is |1/sqrt3|^2 = 1/3, not 1/sqrt3 = 0.577"),
        ("p(|1>) for the same state is 2/3",
         lambda: np.isclose(float(measure_probability(_PSI_LESSON, _KET1)),
                            2 / 3), _MHINT),
        ("the two probabilities sum to 1, completeness in action",
         lambda: np.isclose(float(measure_probability(_PSI_LESSON, _KET0))
                            + float(measure_probability(_PSI_LESSON, _KET1)),
                            1),
         "sum over outcomes of <psi|U_b|psi> = <psi|I|psi> = 1 (section 13.3)"),
        ("the postulate section's worked example [i/2, (i+sqrt2)/2]: "
         "p(|0>) = 1/4",
         lambda: np.isclose(float(measure_probability(_PSI_POST, _KET0)), 0.25),
         "p(0) = |i/2|^2 = 1/4, moduli of complex amplitudes, then square"),
        ("post_measurement_state of that state for outcome |0> IS |0>, up to "
         "a global phase",
         lambda: phase_free_match(_PSI_POST, _KET0, _KET0),
         "the lesson: post-measurement states 'only differ in a global phase' "
         "from |0>, here it is i|0>, and the referee accepts ANY global "
         "phase (it compares |<0|result>|, which must be 1)"),
        ("...and that post-measurement state is normalized",
         lambda: np.isclose(
             np.vdot(_vec(post_measurement_state(_PSI_POST, _KET0)),
                     _vec(post_measurement_state(_PSI_POST, _KET0))).real, 1),
         "divide U_b|psi> by sqrt(p), not by p, the square root matters"),
        ("post_measurement_state of the section-13.3 state for outcome |1> is "
         "|1> up to a global phase",
         lambda: phase_free_match(_PSI_LESSON, _KET1, _KET1),
         "U_1|psi> = (sqrt2/sqrt3)|1>; dividing by sqrt(2/3) leaves exactly |1>"),
    ]
    _run(tests, "Exercise 13.2")


# ----------------------------------------------------------------------
def check13_3(is_projective_measurement):
    """Exercise 13.3 - idempotence + completeness = a legal measurement."""
    _LHINT = ("build both projectors, then require U @ U = U for each "
              "(np.allclose) AND U0 + U1 = np.eye(2), completeness")

    tests = [
        ("the standard basis {|0>, |1>} is a legal projective measurement",
         lambda: bool(is_projective_measurement([_KET0, _KET1])), _LHINT),
        ("the Hadamard basis {|+>, |->} is legal too",
         lambda: bool(is_projective_measurement([_PLUS, _MINUS])), _LHINT),
        ("Quiz 1.1's complex pair {[i*sqrt3, sqrt2]/sqrt5, [sqrt2, i*sqrt3]/sqrt5} "
         "is legal",
         lambda: bool(is_projective_measurement([_QB0, _QB1])),
         "this complex pair IS orthonormal, if you got False, a conjugate "
         "went missing inside projector(...) (Exercise 13.1's trap, again)"),
        ("{|0>, |+>} is NOT legal, even though each projector alone is fine",
         lambda: not is_projective_measurement([_KET0, _PLUS]),
         "completeness fails: |0><0| + |+><+| != I, each projector is "
         "idempotent, but the pair is not an orthonormal basis, so its "
         "probabilities would not sum to 1"),
        ("{[1, 0], [0, 2]} is NOT legal, [0, 2] is not normalized",
         lambda: not is_projective_measurement([[1, 0], [0, 2]]),
         "the 'projector' of [0, 2] has trace 4 and U @ U = 4U != U, "
         "idempotence catches unnormalized vectors"),
    ]
    _run(tests, "Exercise 13.3")


# ----------------------------------------------------------------------
def check13_4(density_matrix):
    """Exercise 13.4 - the density matrix of a mixture."""
    _DHINT = ("rho = sum over i of probs[i] * projector(states[i]), WEIGHT "
              "each projector by its probability before summing")
    # Quiz 2.1.3's three-state mixture: 1/4 |->, 1/5 |0>, 11/20 |+>
    _MIX3_S = [_MINUS, _KET0, _PLUS]
    _MIX3_P = [0.25, 0.2, 0.55]

    tests = [
        ("a 'mixture' of just |0> with probability 1: rho = [[1, 0], [0, 0]]",
         lambda: np.allclose(_mat(density_matrix([_KET0], [1])),
                             [[1, 0], [0, 0]]),
         _DHINT + ", for one state with probability 1 that is just "
                  "projector(psi)"),
        ("Quiz 2.1.1: (1/3)|+> and (2/3)|->  ->  [[1/2, -1/6], [-1/6, 1/2]]",
         lambda: np.allclose(_mat(density_matrix([_PLUS, _MINUS],
                                                 [1 / 3, 2 / 3])),
                             [[0.5, -1 / 6], [-1 / 6, 0.5]]),
         "an UNWEIGHTED average of the two projectors gives [[0.5, 0], "
         "[0, 0.5]] here, the p_i are not decoration"),
        ("Quiz 2.1.2: (1/5)|0> and (4/5)|+>  ->  [[0.6, 0.4], [0.4, 0.4]]",
         lambda: np.allclose(_mat(density_matrix([_KET0, _PLUS],
                                                 [1 / 5, 4 / 5])),
                             [[0.6, 0.4], [0.4, 0.4]]),
         _DHINT),
        ("Quiz 2.1.3's three-state mixture: trace(rho) = 1",
         lambda: np.isclose(np.trace(_mat(density_matrix(_MIX3_S,
                                                         _MIX3_P))).real, 1),
         "the p_i sum to 1 and every projector has trace 1, so trace(rho) "
         "must be exactly 1"),
        ("...and that rho is Hermitian",
         lambda: np.allclose(_mat(density_matrix(_MIX3_S, _MIX3_P)),
                             _mat(density_matrix(_MIX3_S, _MIX3_P)).conj().T),
         "a real-weighted sum of Hermitian projectors is Hermitian, check "
         "the outer-product order inside projector"),
        ("Quiz 2.1.5: the source e^(i*pi/4)|1>  ->  exactly [[0, 0], [0, 1]], "
         "the global phase VANISHES in rho",
         lambda: np.allclose(_mat(density_matrix(
             [np.exp(1j * np.pi / 4) * _KET1], [1])), [[0, 0], [0, 1]]),
         "|psi><psi| multiplies e^(i*pi/4) by its own conjugate, the phase "
         "cancels. Exercise 11.5 measured that global phase is invisible; "
         "the density matrix erases it by construction"),
    ]
    _run(tests, "Exercise 13.4")


# ----------------------------------------------------------------------
def check13_5(outcome_probability):
    """Exercise 13.5 - outcome probabilities from rho alone: <b|rho|b>."""
    _OHINT = ("<b|rho|b> = np.vdot(b, rho @ b), np.vdot conjugates its first "
              "argument (the bra); return the .real part as a float")
    # rho for (1/5)|0> + (4/5)|+> and for (1/3)|+> + (2/3)|->:
    _RHO_A = np.array([[0.6, 0.4], [0.4, 0.4]], dtype=complex)
    _RHO_B = np.array([[0.5, -1 / 6], [-1 / 6, 0.5]], dtype=complex)
    _RHO_PURE = np.outer(_PSI_LESSON, np.conj(_PSI_LESSON))
    _RHO_R = np.outer(_CIRC_R, np.conj(_CIRC_R))   # a source that always emits [1, i]/sqrt2

    tests = [
        ("the (1/5)|0> + (4/5)|+> mixture: p(|0>) = 0.6",
         lambda: np.isclose(float(outcome_probability(_RHO_A, _KET0)), 0.6),
         _OHINT + ", by hand: 1/5 * 1 + 4/5 * 1/2 = 0.6"),
        ("same mixture: p(|+>) = 0.9",
         lambda: np.isclose(float(outcome_probability(_RHO_A, _PLUS)), 0.9),
         "1/5 * 1/2 + 4/5 * 1 = 0.9, the mixture weights each state's own "
         "collapse probability"),
        ("a PURE rho = |psi><psi| for the section-13.3 state: p(|0>) = 1/3, "
         "Exercise 13.2's number, recovered from rho alone",
         lambda: np.isclose(float(outcome_probability(_RHO_PURE, _KET0)),
                            1 / 3),
         "for a pure state <b|rho|b> = |<b|psi>|^2, the two formalisms must "
         "agree"),
        ("the (1/3)|+> + (2/3)|-> mixture: p(|0>) = 1/2",
         lambda: np.isclose(float(outcome_probability(_RHO_B, _KET0)), 0.5),
         "<0|rho|0> is just rho's top-left entry: 1/2"),
        ("same mixture: p(|+>) = 1/3",
         lambda: np.isclose(float(outcome_probability(_RHO_B, _PLUS)), 1 / 3),
         "1/3 * 1 + 2/3 * 0 = 1/3, the |-> part NEVER collapses to |+>"),
        ("the conjugate trap: a source that always emits R = [1, i]/sqrt2 "
         "collapses to R with probability 1",
         lambda: np.isclose(float(outcome_probability(_RHO_R, _CIRC_R)), 1),
         "the bra <b| carries the conjugate, np.vdot(b, rho @ b); plain "
         "np.dot(b, rho @ b) reports this CERTAIN outcome as probability 0"),
        ("...and it NEVER collapses to the orthogonal [1, -i]/sqrt2",
         lambda: np.isclose(float(outcome_probability(_RHO_R, _CIRC_L)), 0),
         "orthogonal to everything the source emits -> probability 0"),
    ]
    _run(tests, "Exercise 13.5")


# ----------------------------------------------------------------------
def check13_6(mixed_state_counts):
    """Exercise 13.6 (finale) - the mixture, run shot-by-shot on the machine."""
    _FHINT = ("allocate int(round(p_i * shots)) shots to each state (give any "
              "rounding remainder to the LAST state so the total is exactly "
              "`shots`), run each state through initialize -> measure -> "
              "AerSimulator, and merge the counts dictionaries with "
              "counts.get(key, 0), get_counts omits outcomes that never "
              "occurred")

    def total(counts):
        return sum(counts.values())

    tests = [
        ("the one-state 'mixture' [|1>], [1]: the counts total is EXACTLY the "
         "number of shots",
         lambda: total(mixed_state_counts([_KET1], [1], 2000)) == 2000,
         _FHINT),
        ("...and '0' (essentially) never appears, the source only ever emits "
         "|1>",
         lambda: _counts_frac0(mixed_state_counts([_KET1], [1], 2000),
                               2000) < 0.01,
         "initialize |1>, measure: every shot answers '1'"),
        ("(1/5)|0> + (4/5)|+> at 20000 shots: the '0'-fraction is about 0.6, "
         "exactly Exercise 13.5's <0|rho|0>",
         lambda: abs(_counts_frac0(
             mixed_state_counts([_KET0, _PLUS], [1 / 5, 4 / 5], 20000),
             20000) - 0.6) < 0.02,
         "a uniform 50/50 shot split over the two states gives 0.75, the "
         "allocation must follow probs: 1/5 of the shots on |0> (all '0'), "
         "4/5 on |+> (half '0'), so 0.2 + 0.4 = 0.6"),
        ("(1/3)|+> + (2/3)|-> at 20000 shots: the '0'-fraction is about 0.5",
         lambda: abs(_counts_frac0(
             mixed_state_counts([_PLUS, _MINUS], [1 / 3, 2 / 3], 20000),
             20000) - 0.5) < 0.02, _FHINT),
        ("...and those counts also total exactly 20000, even though "
         "20000/3 does not divide evenly",
         lambda: total(mixed_state_counts([_PLUS, _MINUS], [1 / 3, 2 / 3],
                                          20000)) == 20000,
         "int(round(20000/3)) + int(round(2*20000/3)) = 6667 + 13333 = 20000 "
         "only if the rounding remainder lands on the last state"),
        ("a one-state mixture of [0.6, 0.8]: '0'-fraction about 0.36, module "
         "10's measure_qubit, reproduced as a trivial mixture",
         lambda: abs(_counts_frac0(
             mixed_state_counts([[0.6, 0.8]], [1], 20000), 20000)
             - 0.36) < 0.02,
         "with one state and probability 1 this IS module 10's measure_qubit: "
         "P('0') = |0.6|^2 = 0.36, not 0.6"),
    ]
    _run(tests, "Exercise 13.6 (finale)")
