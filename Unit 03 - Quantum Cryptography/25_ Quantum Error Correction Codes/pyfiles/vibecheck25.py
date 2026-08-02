"""
Auto-checkers ("the referee") for Vibe Coding 25 - Quantum Error Correction
Codes. Students run these to verify their AI-generated code. Each checker
prints pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds three- and five-qubit circuits
with ancilla measurements and runs them on a local AerSimulator. Statevectors
are digested with np.asarray(..., dtype=complex).ravel() (which swallows the
statevector objects Aer returns); syndromes are compared as exact two-character
strings but a returned int ('10' as 10), tuple or list of bits is normalized
first; fractions go through float(...).

One convention runs through every test (the notebook's ⚠️ banner): the lesson
writes the code block as |q1 q2 q3> with the DATA qubit first, so the lesson's
q1 is the MOST significant bit of the statevector index, qiskit's QUBIT 2 in a
three-qubit register. The encoded state a|000> + b|111> therefore has its two
amplitudes at indices 0 and 7, and the decoded state a|000> + b|100> at indices
0 and 4. The syndrome string is 's1 s2' with s1 = q1 XOR q2 and s2 = q2 XOR q3,
in the lesson's own numbering, so a bit flip on qubit 1 reads '10' (section
25.4's worked example), qubit 2 reads '11' and qubit 3 reads '01'.

Statistical tolerance for the shot-based finale (25.6) is +-0.02 at 20,000
shots, tightened to +-0.008 for the small-epsilon test where the true value is
sin^2(0.1) = 0.00997 and shot noise is one part in 1400.
"""
import numpy as np

_S2 = 1 / np.sqrt(2)

# the single-qubit matrices of section 25.7
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_ZX = _Z @ _X                    # = i*Y, section 25.7's "both errors at once"

# the four data states every code exercise is tested on: two basis states, a
# lopsided real one (amplitudes vs probabilities), and a complex one (phase)
_PSI = [np.array(p, dtype=complex) for p in
        ([1, 0], [0, 1], [0.6, 0.8], [_S2, 1j * _S2])]

# section 25.4's syndrome table, in the LESSON's qubit numbering
_TABLE = {None: '00', 1: '10', 2: '11', 3: '01'}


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


def _syn(x):
    """Normalize a syndrome to a two-character string of '0'/'1'. Tolerates
    '10', the int 10, (1, 0), ['1', '0'] and numpy integers alike, so a
    perfectly good answer is never failed on its packaging."""
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, (bytes, bytearray)):
        return x.decode().strip()
    if isinstance(x, (list, tuple, np.ndarray)):
        return ''.join(str(int(round(float(b)))) for b in np.asarray(x).ravel())
    return format(int(x), '02d')


def _frac(x):
    """Normalize a returned fraction to a plain float."""
    return float(np.asarray(x, dtype=float).ravel()[0])


def _encoded(psi):
    """a|000> + b|111> as the eight amplitudes qiskit produces for this
    module's circuit: index 0 and index 7."""
    v = np.zeros(8, dtype=complex)
    v[0], v[7] = psi[0], psi[1]
    return v


def _decoded(psi):
    """a|000> + b|100>: the data qubit (the lesson's q1 = qiskit's qubit 2, the
    MOST significant bit) carries psi again, its two partners are back in |0>."""
    v = np.zeros(8, dtype=complex)
    v[0], v[4] = psi[0], psi[1]
    return v


# ----------------------------------------------------------------------
def check25_1(encode_bitflip):
    """Exercise 25.1 - the 3-qubit bit-flip encoding (section 25.4):
    |psi> = a|0> + b|1>  ->  a|000> + b|111>, via two CNOTs."""
    _EHINT = ("QuantumCircuit(3) -> qc.initialize(psi, 2) (the lesson's q1 is "
              "qiskit's QUBIT 2) -> qc.cx(2, 1) -> qc.cx(2, 0) -> return "
              "get_statevector(qc)")
    _CLONE = ("this is NOT three copies of psi, no-cloning forbids that "
              "(section 25.3). Two CNOTs ENTANGLE one qubit with two fresh "
              "|0>'s; they never duplicate it, and the result has exactly two "
              "non-zero amplitudes, not eight")
    _ENDIAN = ("the data qubit is the FIRST symbol of |q1 q2 q3>, which is the "
               "MOST significant bit of the index, qiskit's qubit 2. "
               "initialize on qubit 2, then cx(2, 1) and cx(2, 0)")

    def en(psi):
        return _vec(encode_bitflip(psi))

    tests = [
        ("|0> encodes to |000>, all eight amplitudes, and only index 0 is "
         "non-zero",
         lambda: np.allclose(en(_PSI[0]), _encoded(_PSI[0])), _EHINT),
        ("|1> encodes to |111>, the amplitude sits at index 7, the LAST one",
         lambda: np.allclose(en(_PSI[1]), _encoded(_PSI[1])), _ENDIAN),
        ("the encoded state has eight amplitudes: three qubits, one logical "
         "qubit (section 25.4)",
         lambda: en(_PSI[2]).shape == (8,), _EHINT),
        ("[0.6, 0.8] encodes to 0.6|000> + 0.8|111>, 0.6 at index 0, 0.8 at "
         "index 7, and ZERO everywhere else: this is NOT three copies of psi "
         "(section 25.3), it is one entangled logical qubit",
         lambda: np.allclose(en(_PSI[2]), _encoded(_PSI[2])), _CLONE),
        ("NO-CLONING TRAP: the answer is not the product state psi (x) psi (x) "
         "psi, which would have EIGHT non-zero amplitudes (0.216 at |000>, "
         "0.288 at |001>, ...)",
         lambda: not np.allclose(
             en(_PSI[2]), np.kron(np.kron(_PSI[2], _PSI[2]), _PSI[2])), _CLONE),
        ("...and the six 'impossible' amplitudes are exactly zero: only |000> "
         "and |111> survive the encoding",
         lambda: np.allclose(np.delete(en(_PSI[2]), [0, 7]), 0), _CLONE),
        ("the complex amplitude survives: [1/sqrt2, i/sqrt2] keeps its i at "
         "index 7, the phase is part of the protected information",
         lambda: np.allclose(en(_PSI[3]), _encoded(_PSI[3])),
         "return the statevector itself, not probabilities or absolute "
         "values, a|000> + b|111> keeps a and b, phases included"),
        ("the encoded state is normalized (the encoder is unitary)",
         lambda: np.isclose(np.linalg.norm(en(_PSI[2])), 1.0),
         "two CNOTs and nothing else, no measurement, no renormalization"),
    ]
    _run(tests, "Exercise 25.1")


# ----------------------------------------------------------------------
def check25_2(syndrome):
    """Exercise 25.2 - the error syndrome (section 25.4): two parity checks,
    (1,2) and (2,3), written onto two ancillas and measured."""
    _SHINT = ("QuantumCircuit(5, 2): encode on qubits 2,1,0 -> X on the faulty "
              "qubit (LESSON[e], with LESSON = {1: 2, 2: 1, 3: 0}) -> four "
              "CNOTs: cx(2, 3), cx(1, 3) for s1 and cx(1, 4), cx(0, 4) for s2 "
              "-> measure ONLY the ancillas -> return 's1 s2'")
    _ORDER = ("qiskit prints a counts key with the HIGHEST-numbered clbit "
              "FIRST, so measuring s1 into clbit 0 and s2 into clbit 1 gives a "
              "key that reads 's2 s1', reverse it (key[::-1]). Section 25.4's "
              "worked example fixes the convention: an error on qubit 1 is "
              "'10', not '01'")
    _DATA = ("measure the ANCILLAS, never the three code qubits. The whole "
             "point of section 25.4 is that the ancillas are unentangled from "
             "the logical qubit, so reading them reveals the error WITHOUT "
             "collapsing alpha and beta, measuring the data qubits destroys "
             "the state you are trying to protect (section 25.3)")

    def sy(psi, e):
        return _syn(syndrome(psi, e))

    def every_psi(e):
        return [sy(p, e) for p in _PSI]

    tests = [
        ("no error at all: syndrome '00', both parity checks agree",
         lambda: sy(_PSI[2], None) == '00', _SHINT),
        ("a bit flip on qubit 1 gives '10', section 25.4's own worked "
         "example: qubit 1 differs from qubit 2, qubits 2 and 3 agree",
         lambda: sy(_PSI[2], 1) == '10', _ORDER),
        ("a bit flip on qubit 2 gives '11', the middle qubit disagrees with "
         "BOTH of its neighbours",
         lambda: sy(_PSI[2], 2) == '11', _ORDER),
        ("a bit flip on qubit 3 gives '01', only the (2,3) check fires",
         lambda: sy(_PSI[2], 3) == '01', _ORDER),
        ("the four syndromes are four DIFFERENT strings, that is what makes "
         "them a diagnosis (section 25.4)",
         lambda: len({sy(_PSI[2], e) for e in (None, 1, 2, 3)}) == 4, _ORDER),
        ("the syndrome is a two-character string of 0s and 1s (two parity "
         "checks, two ancillas)",
         lambda: all(len(sy(_PSI[2], e)) == 2 and set(sy(_PSI[2], e)) <= {'0', '1'}
                     for e in (None, 1, 2, 3)),
         "return the two measured ancilla bits as a string like '10', one "
         "character per parity check"),
        ("ALPHA-BETA TRAP: the syndrome is the SAME for |0>, |1>, [0.6, 0.8] "
         "and [1/sqrt2, i/sqrt2], the syndrome depends on the error, never on "
         "alpha and beta; that is the whole trick (section 25.4)",
         lambda: all(len(set(every_psi(e))) == 1 for e in (None, 1, 2, 3)),
         _DATA),
        ("...and it is still the right table for every one of those states",
         lambda: all(all(s == _TABLE[e] for s in every_psi(e))
                     for e in (None, 1, 2, 3)), _DATA),
    ]
    _run(tests, "Exercise 25.2")


# ----------------------------------------------------------------------
def check25_3(correct_and_decode):
    """Exercise 25.3 - correct, then decode (section 25.4). The returned
    8-amplitude state is a|000> + b|100>: psi is back on the data qubit (the
    lesson's q1 = qiskit's qubit 2 = the MSB, so index 4) and both partners
    are back in |0>."""
    _CHINT = ("encode -> inject the X error -> read the syndrome (Exercise "
              "25.2) -> apply the corrective X to the qubit it names -> undo "
              "the two encoding CNOTs, cx(2, 1) and cx(2, 0) -> return the "
              "statevector. Expected layout: alpha at index 0, beta at index 4")
    _NOFIX = ("the corrective X is missing (or lands on the wrong qubit): "
              "decoding a state that still carries the error does not undo it, "
              "it SMEARS it, for psi = [0.6, 0.8] and an error on qubit 1 you "
              "get amplitudes at indices 3 and 7 instead of 0 and 4. Map the "
              "syndrome to the qubit with {'00': None, '10': 1, '11': 2, "
              "'01': 3} (section 25.4)")
    _LAYOUT = ("the decoded state is a|000> + b|100>: the data qubit is the "
               "lesson's q1 = qiskit's qubit 2 = the MOST significant bit, so "
               "beta belongs at index 4 (not index 1)")

    def cd(psi, e):
        return _vec(correct_and_decode(psi, e))

    tests = [
        ("no error: encode and decode is a round trip, [0.6, 0.8] comes back "
         "as 0.6 at index 0 and 0.8 at index 4",
         lambda: np.allclose(cd(_PSI[2], None), _decoded(_PSI[2])), _CHINT),
        ("error on qubit 1 ('10'): corrected and decoded exactly",
         lambda: np.allclose(cd(_PSI[2], 1), _decoded(_PSI[2])), _NOFIX),
        ("error on qubit 2 ('11'): corrected and decoded exactly",
         lambda: np.allclose(cd(_PSI[2], 2), _decoded(_PSI[2])), _NOFIX),
        ("error on qubit 3 ('01'): corrected and decoded exactly",
         lambda: np.allclose(cd(_PSI[2], 3), _decoded(_PSI[2])), _NOFIX),
        ("the recovery works for EVERY data state and EVERY single-qubit "
         "error, 16 combinations, all exact",
         lambda: all(np.allclose(cd(p, e), _decoded(p))
                     for p in _PSI for e in (None, 1, 2, 3)), _NOFIX),
        ("the COMPLEX phase survives the whole round trip: [1/sqrt2, i/sqrt2] "
         "with an error on qubit 2 comes back with its i intact, nothing "
         "measured alpha or beta (section 25.3)",
         lambda: np.allclose(cd(_PSI[3], 2), _decoded(_PSI[3])),
         "no measurement anywhere near the data qubits; only the ancillas are "
         "read, and the correction is a plain X gate"),
        ("the two partner qubits really are back in |0>: only indices 0 and 4 "
         "are non-zero, so the logical qubit has been dis-entangled",
         lambda: np.allclose(np.delete(cd(_PSI[2], 3), [0, 4]), 0), _LAYOUT),
        ("the recovered state is normalized",
         lambda: np.isclose(np.linalg.norm(cd(_PSI[3], 1)), 1.0), _CHINT),
    ]
    _run(tests, "Exercise 25.3")


# ----------------------------------------------------------------------
def check25_4(phase_flip_syndrome):
    """Exercise 25.4 - the 3-qubit phase-flip code (section 25.5): the bit-flip
    code conjugated by H on all three qubits, because H Z H = X."""
    _PHINT = ("encode as in 25.1 -> H on all three code qubits -> Z on the "
              "faulty one (LESSON[e]) -> H on all three again -> the SAME four "
              "parity CNOTs and ancilla measurement as 25.2 -> return 's1 s2'")
    _HZH = ("H turns a Z error into an X error, the phase-flip code is the "
            "bit-flip code in the Hadamard basis (section 25.5). H Z H = X "
            "exactly, so the syndrome table cannot change; if yours does, one "
            "of the two H layers is missing or lands on the wrong qubits")

    def ps(psi, e):
        return _syn(phase_flip_syndrome(psi, e))

    tests = [
        ("no error: '00', the H's cancel and nothing has flipped",
         lambda: ps(_PSI[2], None) == '00', _PHINT),
        ("a PHASE flip on qubit 1 gives '10', the same string the bit-flip "
         "code gave for a bit flip on qubit 1 (section 25.5)",
         lambda: ps(_PSI[2], 1) == '10', _HZH),
        ("a phase flip on qubit 2 gives '11'",
         lambda: ps(_PSI[2], 2) == '11', _HZH),
        ("a phase flip on qubit 3 gives '01'",
         lambda: ps(_PSI[2], 3) == '01', _HZH),
        ("the whole table matches Exercise 25.2's, error for error: '00', "
         "'10', '11', '01', a Z error in the Hadamard basis IS an X error",
         lambda: all(ps(_PSI[2], e) == _TABLE[e] for e in (None, 1, 2, 3)),
         _HZH),
        ("the syndrome is independent of alpha and beta here too, |0>, |1>, "
         "[0.6, 0.8] and [1/sqrt2, i/sqrt2] all report the same string",
         lambda: all(len({ps(p, e) for p in _PSI}) == 1
                     for e in (None, 1, 2, 3)),
         "measure the ANCILLAS only; the phase-flip code protects alpha and "
         "beta exactly as the bit-flip code did (section 25.5)"),
        ("the answer is a two-character string of 0s and 1s",
         lambda: all(len(ps(_PSI[1], e)) == 2
                     and set(ps(_PSI[1], e)) <= {'0', '1'}
                     for e in (None, 1, 2, 3)), _PHINT),
    ]
    _run(tests, "Exercise 25.4")


# ----------------------------------------------------------------------
def check25_5(pauli_decomposition):
    """Exercise 25.5 - any 2x2 error is a combination of I, X, Z and ZX
    (section 25.7). Returns (c_I, c_X, c_Z, c_ZX)."""
    _TYPO = ("the identity coefficient is tr(U)/2 = (u11 + u22)/2, not "
             "(u11 + u12)/2 -- a common slip that silently breaks the "
             "reconstruction. Use (u11 + u22)/2 and the reconstruction below "
             "is exact")
    _FOUR = ("return FOUR complex numbers in the order (c_I, c_X, c_Z, c_ZX) = "
             "((u11+u22)/2, (u12+u21)/2, (u11-u22)/2, (u12-u21)/2)")

    def pd(U):
        return _vec(pauli_decomposition(np.asarray(U, dtype=complex)))

    def rebuild(U):
        c = pd(U)
        return c[0] * _I + c[1] * _X + c[2] * _Z + c[3] * _ZX

    rng = np.random.default_rng(2507)
    _RAND = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
             for _ in range(6)]

    tests = [
        ("four coefficients come back, one per basis matrix",
         lambda: pd(_X).shape == (4,), _FOUR),
        ("X -> (0, 1, 0, 0): a pure bit-flip error is pure X (section 25.2)",
         lambda: np.allclose(pd(_X), [0, 1, 0, 0]), _FOUR),
        ("Z -> (0, 0, 1, 0): a pure phase-flip error is pure Z",
         lambda: np.allclose(pd(_Z), [0, 0, 1, 0]), _FOUR),
        ("I -> (1, 0, 0, 0): 'no error' is a legal error too",
         lambda: np.allclose(pd(_I), [1, 0, 0, 0]), _TYPO),
        ("ZX -> (0, 0, 0, 1), and Y -> (0, 0, 0, -i): section 25.7's "
         "ZX = i*Y, both flips at once",
         lambda: np.allclose(pd(_ZX), [0, 0, 0, 1])
         and np.allclose(pd(_Y), [0, 0, 0, -1j]),
         "keep everything complex (dtype=complex), or the -i is silently "
         "discarded"),
        ("COMMON-SLIP TRAP: c_I is tr(U)/2, for U = [[1, 2], [3, 4]] that is 2.5, "
         "and the reconstruction c_I*I + c_X*X + c_Z*Z + c_ZX*ZX returns U "
         "exactly",
         lambda: np.isclose(pd([[1, 2], [3, 4]])[0], 2.5)
         and np.allclose(rebuild([[1, 2], [3, 4]]),
                         np.array([[1, 2], [3, 4]], dtype=complex)), _TYPO),
        ("RECONSTRUCTION: six random COMPLEX 2x2 matrices, rebuilt from your "
         "four coefficients, come back exactly, {I, X, Z, ZX} really do span "
         "every possible single-qubit error (section 25.7)",
         lambda: all(np.allclose(rebuild(U), U) for U in _RAND), _TYPO),
        ("a rotation error rebuilds too: ry(0.3) = cos(0.15)*I - sin(0.15)*ZX, "
         "no X and no Z at all",
         lambda: np.allclose(pd([[np.cos(0.15), -np.sin(0.15)],
                                 [np.sin(0.15), np.cos(0.15)]]),
                             [np.cos(0.15), 0, 0, -np.sin(0.15)]),
         "a small rotation is mostly identity plus a little ZX, that is "
         "Exercise 25.6's error, decomposed"),
        ("H -> (0, 1/sqrt2, 1/sqrt2, 0): half bit-flip, half phase-flip",
         lambda: np.allclose(pd(_H), [0, _S2, _S2, 0]), _FOUR),
    ]
    _run(tests, "Exercise 25.5")


# ----------------------------------------------------------------------
def check25_6(tiny_error_experiment):
    """Exercise 25.6 (finale) - a continuous error, discretized by the syndrome
    measurement (section 25.7). Returns the fraction of shots reporting '10'
    after an ry(epsilon) 'partial bit flip' on qubit 1; the law is
    sin^2(epsilon/2)."""
    _THINT = ("encode [0.6, 0.8] as in 25.1, apply qc.ry(epsilon, 2) to the "
              "lesson's qubit 1, run the SAME parity-check circuit as 25.2, "
              "and return counts-of-'10' / shots (remember the key reversal)")
    _LAW = ("the probability of the error syndrome is sin^2(epsilon/2), not "
            "sin^2(epsilon): qiskit's ry(theta) rotates by theta/2 in "
            "amplitude, ry(epsilon) = cos(eps/2) I + sin(eps/2) XZ, and the "
            "syndrome measurement collapses that superposition (section 25.7)")
    _FRACTION = ("return a FRACTION between 0 and 1, counts of the error "
                 "syndrome divided by shots, not the raw count and not a "
                 "counts dict")

    def te(eps, shots=20000):
        return _frac(tiny_error_experiment(eps, shots))

    tests = [
        ("epsilon = 0 is no error at all: the syndrome fires 0% of the time",
         lambda: abs(te(0.0) - 0.0) < 0.005, _THINT),
        ("epsilon = pi is a FULL bit flip: the syndrome fires 100% of the "
         "time, ry(pi) is X up to a phase",
         lambda: abs(te(np.pi) - 1.0) < 0.005, _LAW),
        ("epsilon = pi/2: the syndrome fires about half the time (0.5 +- 0.02) "
         ", the error is half a flip, and the measurement decides which half "
         "you get",
         lambda: abs(te(np.pi / 2) - 0.5) < 0.02, _LAW),
        ("a TINY error, epsilon = 0.2: the syndrome fires with probability "
         "sin^2(0.1) = 0.00997, about 1 shot in 100, not 1 in 10",
         lambda: abs(te(0.2) - np.sin(0.1) ** 2) < 0.008, _LAW),
        ("the sin^2(epsilon/2) law holds across the range: 0.5, 1.0, 2.0 and "
         "2.5 radians all land within 0.02 of the curve",
         lambda: all(abs(te(e) - np.sin(e / 2) ** 2) < 0.02
                     for e in (0.5, 1.0, 2.0, 2.5)), _LAW),
        ("the answer is a fraction in [0, 1], not a count and not a dict",
         lambda: 0.0 <= te(1.0) <= 1.0, _FRACTION),
        ("shots are honoured: 4000 shots at epsilon = pi/3 still lands within "
         "0.03 of sin^2(pi/6) = 0.25",
         lambda: abs(te(np.pi / 3, 4000) - 0.25) < 0.03,
         "pass `shots` through to the simulator run and divide by the SAME "
         "number you asked for"),
        ("monotone in epsilon on [0, pi]: a bigger rotation is a bigger "
         "chance of the error syndrome, never a smaller one",
         lambda: (lambda s: all(s[i + 1] >= s[i] - 0.02
                                for i in range(len(s) - 1)))(
             [te(e, 8000) for e in np.linspace(0, np.pi, 7)]), _LAW),
    ]
    _run(tests, "Exercise 25.6")
