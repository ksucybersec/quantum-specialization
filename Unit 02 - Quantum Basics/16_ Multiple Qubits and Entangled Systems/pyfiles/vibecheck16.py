"""
Auto-checkers ("the referee") for Vibe Coding 16 - Multiple Qubits and Entangled Systems.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds circuits and runs them on a
local AerSimulator. Counts dictionaries may use str or int keys and may omit
outcomes that never occurred (Aer's get_counts really does omit them);
probability dictionaries are read just as leniently, though Exercise 16.1
asks for all four keys. Probabilities are compared exactly (or to shot-noise
tolerance for circuit results); post-measurement STATES are compared up to a
GLOBAL phase via |<a|b>| = 1, in this module the physics lives in
probabilities, post-states and correlations, and a global phase is not
physical.
"""
import numpy as np

_S2 = 1 / np.sqrt(2)
# the worked example of sections 16.2-16.3: 1/2|00> + (1/2 + i/2)|10> - i/2|11>
_EX = np.array([0.5, 0, 0.5 + 0.5j, -0.5j], dtype=complex)
# the four Bell states
_PHI_P = np.array([_S2, 0, 0, _S2], dtype=complex)       # (|00> + |11>)/sqrt2
_PHI_M = np.array([_S2, 0, 0, -_S2], dtype=complex)      # (|00> - |11>)/sqrt2
_PSI_P = np.array([0, _S2, _S2, 0], dtype=complex)       # (|01> + |10>)/sqrt2
_PSI_M = np.array([0, _S2, -_S2, 0], dtype=complex)      # (|01> - |10>)/sqrt2
_QIII = np.array([_S2, 0, 0, -1j * _S2], dtype=complex)  # Quiz 16.1(iii)
_PLUSPLUS = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)  # |+>|+>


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


def _p(d, key):
    """Probability for outcome `key` ('00'...'11') from a student dict,
    tolerates int keys and (leniently) missing zero entries."""
    if key in d:
        return float(d[key])
    ik = int(key, 2)
    if ik in d:
        return float(d[ik])
    return 0.0


def _n(counts, key):
    """Shot count for outcome `key` (a bit-string), tolerates int keys and
    the missing keys of get_counts (outcomes that never occurred)."""
    if key in counts:
        return int(counts[key])
    ik = int(key, 2)
    if ik in counts:
        return int(counts[ik])
    return 0


def _same_state(a, b):
    """Phase-tolerant state comparison: both normalized and |<a|b>| = 1."""
    a, b = _vec(a), _vec(b)
    if not (np.isclose(np.linalg.norm(a), 1) and np.isclose(np.linalg.norm(b), 1)):
        return False
    return bool(np.isclose(abs(np.vdot(a, b)), 1))


# ----------------------------------------------------------------------
def check16_1(joint_probabilities):
    """Exercise 16.1 - the four probabilities from the four amplitudes."""
    _JHINT = ("normalize psi (divide by np.linalg.norm), square the MODULI "
              "with np.abs(psi) ** 2, and return a dict with the four keys "
              "'00', '01', '10', '11' in index order")

    def probs(psi):
        return joint_probabilities(psi)

    tests = [
        ("worked example: P['00'] = 1/4 (section 16.2)",
         lambda: np.isclose(_p(probs(_EX), '00'), 0.25), _JHINT),
        ("worked example: P['10'] = 1/2, |1/2 + i/2|^2 = 1/4 + 1/4",
         lambda: np.isclose(_p(probs(_EX), '10'), 0.5),
         "the modulus of a COMPLEX amplitude squares BOTH parts: use "
         "np.abs(psi) ** 2, never psi.real ** 2, squaring only the real part "
         "gives 1/4 here (and the four probabilities then sum to 3/4, not 1)"),
        ("worked example: P['01'] = 0 and P['11'] = 1/4",
         lambda: np.isclose(_p(probs(_EX), '01'), 0.0)
         and np.isclose(_p(probs(_EX), '11'), 0.25),
         "the '01' amplitude is exactly 0, a zero probability is still an "
         "entry of the dict"),
        ("Quiz 16.1(i): (1/2)(|00> - |01> + |10> - |11>), all four outcomes "
         "1/4: minus signs leave no trace in probabilities",
         lambda: all(np.isclose(_p(probs([0.5, -0.5, 0.5, -0.5]), k), 0.25)
                     for k in ('00', '01', '10', '11')), None),
        ("Quiz 16.1(iii): (|00> - i|11>)/sqrt2, half '00', half '11': the "
         "purely imaginary amplitude carries probability 1/2",
         lambda: np.isclose(_p(probs(_QIII), '00'), 0.5)
         and np.isclose(_p(probs(_QIII), '11'), 0.5)
         and np.isclose(_p(probs(_QIII), '01'), 0.0),
         "|-i/sqrt2|^2 = 1/2, again: modulus, not real part"),
        ("the four probabilities sum to 1 (section 16.1's normalization)",
         lambda: np.isclose(sum(_p(probs(_EX), k)
                                for k in ('00', '01', '10', '11')), 1.0),
         "if your sum is 3/4, one complex amplitude lost its imaginary part "
         "on the way to a probability"),
        ("an unnormalized input [1, 1, 1, 1] is normalized defensively: "
         "all four come out 1/4",
         lambda: all(np.isclose(_p(probs([1, 1, 1, 1]), k), 0.25)
                     for k in ('00', '01', '10', '11')),
         "divide psi by np.linalg.norm(psi) before squaring"),
    ]
    _run(tests, "Exercise 16.1")


# ----------------------------------------------------------------------
def check16_2(measure_both):
    """Exercise 16.2 - measure both qubits; count keys read as |ab> labels."""
    SHOTS = 20000
    _MHINT = ("QuantumCircuit(2, 2) -> qc.initialize(psi, [0, 1]) -> "
              "qc.measure([0, 1], [0, 1]) -> run on AerSimulator() with the "
              "given shots -> return get_counts()")

    def dist(psi):
        c = measure_both(psi, SHOTS)
        n = {k: _n(c, k) for k in ('00', '01', '10', '11')}
        if sum(n.values()) != SHOTS:
            return None
        return {k: v / SHOTS for k, v in n.items()}

    def d_ok(psi, key, expect, tol=0.02):
        d = dist(psi)
        return d is not None and abs(d[key] - expect) < tol

    def d_zero(psi, key):
        d = dist(psi)
        return d is not None and d[key] == 0

    tests = [
        ("the counts add up to the number of shots",
         lambda: dist(_EX) is not None, _MHINT),
        ("worked example: about 25% of shots read '00' (P[00] = 1/4, "
         "section 16.2)",
         lambda: d_ok(_EX, '00', 0.25), _MHINT),
        ("worked example: about 50% read '10', |1/2 + i/2|^2 = 1/2",
         lambda: d_ok(_EX, '10', 0.5),
         "if '10' and '01' look swapped, the qubit order in initialize is "
         "flipped: qc.initialize(psi, [0, 1]), exactly this order makes the "
         "count strings read as the lesson's |ab> labels"),
        ("worked example: the '01' key NEVER appears, its amplitude is "
         "exactly 0, and get_counts omits outcomes that never occurred",
         lambda: d_zero(_EX, '01'), None),
        ("worked example: about 25% read '11'",
         lambda: d_ok(_EX, '11', 0.25), None),
        ("Quiz 16.1(iii): (|00> - i|11>)/sqrt2 -> only '00' and '11', about "
         "half each",
         lambda: d_ok(_QIII, '00', 0.5) and d_ok(_QIII, '11', 0.5)
         and d_zero(_QIII, '01') and d_zero(_QIII, '10'), None),
        ("|01> in, only '01' out, the count string reads exactly as the "
         "ket label",
         lambda: d_ok([0, 1, 0, 0], '01', 1.0, tol=0.001),
         "if every shot read '10' instead, the qubit order in initialize is "
         "flipped, [0, 1], not [1, 0]"),
    ]
    _run(tests, "Exercise 16.2")


# ----------------------------------------------------------------------
def check16_3(partial_measure_first):
    """Exercise 16.3 - partial measurement on paper: probabilities plus the
    renormalized post-states (section 16.3)."""
    _PHINT = ("return (p0, p1, post0, post1): p0 = |a00|^2 + |a01|^2, post0 = "
              "[a00, a01, 0, 0] / sqrt(p0) (None if p0 ~ 0), and p1, post1 "
              "likewise from the |1x> terms (section 16.3)")
    _POST1 = np.array([0, 0, (0.5 + 0.5j) / np.sqrt(0.75),
                       -0.5j / np.sqrt(0.75)], dtype=complex)

    def parts(psi):
        p0, p1, post0, post1 = partial_measure_first(psi)
        return float(p0), float(p1), post0, post1

    tests = [
        ("worked example: P[0 on the first qubit] = 1/4",
         lambda: np.isclose(parts(_EX)[0], 0.25), _PHINT),
        ("worked example: P[1] = 3/4, |1/2 + i/2|^2 contributes 1/2: both "
         "parts of a complex amplitude count",
         lambda: np.isclose(parts(_EX)[1], 0.75),
         "p1 = |a10|^2 + |a11|^2 with np.abs(...) ** 2, real parts alone "
         "give 1/2, not 3/4"),
        ("the two probabilities sum to 1",
         lambda: np.isclose(parts(_EX)[0] + parts(_EX)[1], 1.0), None),
        ("outcome 0 collapses the worked example to |00>, the lesson's own "
         "example",
         lambda: _same_state(parts(_EX)[2], [1, 0, 0, 0]),
         "keep the surviving |0x> terms, zero the |1x> terms, divide by "
         "sqrt(p0), the comparison is phase-tolerant (|<a|b>| = 1), so any "
         "global phase is fine"),
        ("outcome 1 leaves ((1/2 + i/2)|10> - i/2|11>) / sqrt(3/4), the "
         "survivors, renormalized",
         lambda: _same_state(parts(_EX)[3], _POST1),
         "divide the surviving amplitudes by np.sqrt(p1), not by p1, the "
         "survivors must come out BIGGER, with norm exactly 1"),
        ("both post-states are normalized (norm 1)",
         lambda: np.isclose(np.linalg.norm(_vec(parts(_EX)[2])), 1)
         and np.isclose(np.linalg.norm(_vec(parts(_EX)[3])), 1),
         "sqrt(p), not p, in the denominator (section 16.3's normalization)"),
        ("Bell (|00> + |11>)/sqrt2: p0 = p1 = 1/2, post0 = |00>, post1 = |11> "
         ", measuring Earth's qubit decided Jupiter's (section 16.6)",
         lambda: np.isclose(parts(_PHI_P)[0], 0.5)
         and np.isclose(parts(_PHI_P)[1], 0.5)
         and _same_state(parts(_PHI_P)[2], [1, 0, 0, 0])
         and _same_state(parts(_PHI_P)[3], [0, 0, 0, 1]),
         "the SECOND qubit's fate is sealed in both post-states, though only "
         "the first was measured, that is the whole point of section 16.6"),
        ("[0.6, 0.8, 0, 0]: p1 = 0 and post1 is None, a branch that cannot "
         "happen has no post-state",
         lambda: np.isclose(parts([0.6, 0.8, 0, 0])[0], 1.0)
         and np.isclose(parts([0.6, 0.8, 0, 0])[1], 0.0)
         and parts([0.6, 0.8, 0, 0])[3] is None,
         "return None for the post-state of a ~zero-probability branch, "
         "there is nothing to renormalize (sqrt(0) division)"),
    ]
    _run(tests, "Exercise 16.3")


# ----------------------------------------------------------------------
def check16_4(measure_first):
    """Exercise 16.4 - partial measurement on the machine: the lesson's FIRST
    qubit is qiskit's QUBIT 1."""
    SHOTS = 20000
    _FHINT = ("QuantumCircuit(2, 1) -> qc.initialize(psi, [0, 1]) -> "
              "qc.measure(1, 0), the lesson's FIRST qubit is qiskit's QUBIT 1 "
              ", then run with the given shots and return get_counts(): "
              "keys '0'/'1'")

    def frac0(psi):
        c = measure_first(psi, SHOTS)
        n0, n1 = _n(c, '0'), _n(c, '1')
        if n0 + n1 != SHOTS:
            return None
        return n0 / SHOTS

    def f_ok(psi, expect, tol=0.02):
        f = frac0(psi)
        return f is not None and abs(f - expect) < tol

    tests = [
        ("the counts add up to the number of shots",
         lambda: frac0(_EX) is not None, _FHINT),
        ("worked example: P['0'] = 1/4 (section 16.3)",
         lambda: f_ok(_EX, 0.25),
         "got about 0.75? Then you measured qiskit's qubit 0, that is the "
         "lesson's SECOND qubit (P[second = 0] = |a00|^2 + |a10|^2 = 3/4). "
         "The lesson's first qubit is the LEFT letter of |ab>, and qiskit "
         "counts from the RIGHT of the ket: measure qubit 1, qc.measure(1, 0)"),
        ("worked example: P['1'] = 3/4, Exercise 16.3's number, as shot "
         "statistics",
         lambda: f_ok(_EX, 0.25) and frac0(_EX) is not None
         and abs((1 - frac0(_EX)) - 0.75) < 0.02, None),
        ("Bell (|00> + |11>)/sqrt2: half '0', half '1', section 16.6's "
         "measurement on Earth",
         lambda: f_ok(_PHI_P, 0.5), None),
        ("|01> in: the first qubit is ALWAYS '0'",
         lambda: f_ok([0, 1, 0, 0], 1.0, tol=0.001),
         "every shot came back '1'? You measured the second qubit, count "
         "from the RIGHT of the ket: in |01> the first qubit (qiskit's "
         "qubit 1) is 0 and the second (qiskit's qubit 0) is 1"),
        ("|10> in: the first qubit is ALWAYS '1'",
         lambda: f_ok([0, 0, 1, 0], 0.0, tol=0.001), None),
    ]
    _run(tests, "Exercise 16.4")


# ----------------------------------------------------------------------
def check16_5(is_product_state):
    """Exercise 16.5 - product or entangled: section 16.5's argument as a
    determinant/rank-1 test."""
    _DHINT = ("reshape psi to M = [[a00, a01], [a10, a11]] and test the "
              "determinant: product iff |a00*a11 - a01*a10| ~ 0 (section "
              "16.5's contradiction, mechanized)")

    def yes(psi):
        return bool(is_product_state(psi))

    _PROD164 = np.kron([_S2, _S2], [0.5j, np.sqrt(3) / 2])  # section 16.4's example

    tests = [
        ("|01> = |0> ⊗ |1> is a product",
         lambda: yes([0, 1, 0, 0]), _DHINT),
        ("section 16.4's worked product (|0> + |1>)/sqrt2 ⊗ (i/2|0> + "
         "sqrt3/2|1>) is a product",
         lambda: yes(_PROD164), _DHINT),
        ("a generic product [0.6, 0.8i] ⊗ [0.8, -0.6] is a product",
         lambda: yes(np.kron([0.6, 0.8j], [0.8, -0.6])), None),
        ("|+>|+> = (1/2)[1, 1, 1, 1] is a product, all four amplitudes equal",
         lambda: yes(_PLUSPLUS),
         "a00*a11 = a01*a10 = 1/4 here: the determinant is 0 and section "
         "16.5's contradiction never gets started, this one factors"),
        ("the Bell state (|00> + |11>)/sqrt2 is NOT a product, section "
         "16.5's contradiction",
         lambda: not yes(_PHI_P),
         "a00*a11 = 1/2 but a01*a10 = 0, exactly the contradiction section "
         "16.5 derives; the determinant a00*a11 - a01*a10 sees it instantly"),
        ("(|01> + |10>)/sqrt2 is NOT a product, zero amplitudes do NOT mean "
         "product",
         lambda: not yes(_PSI_P),
         "don't test the pattern of zeros: [0, 1, 1, 0]/sqrt2 has two zero "
         "amplitudes and is still entangled, test the determinant "
         "a00*a11 - a01*a10, which is -1/2 here"),
        ("(|00> - |11>)/sqrt2 and (|01> - |10>)/sqrt2 are NOT products either "
         ", all four Bell states are entangled",
         lambda: not yes(_PHI_M) and not yes(_PSI_M), None),
        ("Quiz 16.2's (1/2)(|00> + |01> + |10> - |11>) is ENTANGLED, the "
         "|0>|+> + |1>|-> surprise",
         lambda: not yes([0.5, 0.5, 0.5, -0.5]),
         "every term of (|0>|+> + |1>|->)/sqrt2 looks product-shaped, but "
         "a00*a11 - a01*a10 = -1/2: no pair of single-qubit states can "
         "produce it, one sign away from |+>|+>, a world apart"),
        ("normalization is irrelevant to the question: the unnormalized "
         "[1, 1] ⊗ [1, 2] still factors",
         lambda: yes(np.kron([1, 1], [1, 2])),
         "a true product has determinant exactly 0 at any overall scale"),
    ]
    _run(tests, "Exercise 16.5")


# ----------------------------------------------------------------------
def check16_6(agreement):
    """Exercise 16.6 (finale) - the Einstein correlation: how often do the
    two measured bits agree?"""
    SHOTS = 20000
    _AHINT = ("measure BOTH qubits (the Exercise 16.2 recipe) and return "
              "(counts '00' + counts '11') / shots, use .get, because "
              "get_counts omits outcomes that never occurred")

    def agr(psi):
        return float(agreement(psi, SHOTS))

    tests = [
        ("(|00> + |11>)/sqrt2: agreement 1.0, Earth and Jupiter match on "
         "every single shot (section 16.6)",
         lambda: abs(agr(_PHI_P) - 1.0) < 0.01,
         "'agree' means '00' PLUS '11': counting only '00' gives 0.5 here. " +
         _AHINT),
        ("(|00> - |11>)/sqrt2: STILL agreement 1.0, the minus sign doesn't "
         "dent the correlation (so where IS it? see the 🧪)",
         lambda: abs(agr(_PHI_M) - 1.0) < 0.01, None),
        ("(|01> + |10>)/sqrt2: agreement 0.0, the bits NEVER agree: perfect "
         "anti-correlation",
         lambda: abs(agr(_PSI_P) - 0.0) < 0.01, None),
        ("|+>|+> = (1/2)[1, 1, 1, 1]: agreement ~ 1/2, a PRODUCT "
         "superposition matches only by coincidence",
         lambda: abs(agr(_PLUSPLUS) - 0.5) < 0.02,
         "each single qubit of |+>|+> is a fair coin, just like the Bell "
         "pair's, the difference is the CORRELATION, and it should be ~0.5 "
         "here"),
        ("the worked example of section 16.2: agreement ~ P[00] + P[11] = 1/2",
         lambda: abs(agr(_EX) - 0.5) < 0.02, None),
        ("|00>: agreement exactly 1.0, and the return value is a FRACTION "
         "in [0, 1], not a raw count",
         lambda: agr([1, 0, 0, 0]) == 1.0,
         "return (n00 + n11) / shots, divide by shots"),
    ]
    _run(tests, "Exercise 16.6 (finale)")
