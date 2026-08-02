"""
Auto-checkers ("the referee") for Vibe Coding 22 - The Three-Stage Quantum
Key Distribution Protocol. Students run these to verify their AI-generated
code. Each checker prints pass/fail per test with hints, never raises on
student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds circuits and runs them on a
local AerSimulator. Angles are floats in DEGREES throughout, matching the
lesson's rotation U_theta (which on a circuit is ry(2*theta), radians inside).
Student numeric returns are normalized with float(...); bit sequences with
list(...) / np.asarray(...); counts dictionaries may use str or int keys and
may omit outcomes that never occurred. check22_4 computes the agreement census
itself from the returned transcript, so any correct protocol implementation
passes regardless of how it is organized internally.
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


def _bits(x):
    """Normalize a bit sequence to a flat int array, deliberately NO mod-2,
    so any out-of-alphabet value survives normalization long enough for a
    dedicated test to catch it and name the crime."""
    with np.errstate(invalid="ignore"):
        return np.rint(np.asarray(x, dtype=float)).astype(int).ravel()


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
def check22_1(rotation_sequence_frac0):
    """Exercise 22.1 - rotation sequences: angle addition and commutation."""
    _RHINT = ("QuantumCircuit(1, 1) -> for each theta in angles_deg, in "
              "order: qc.ry(2 * np.deg2rad(theta), 0) -> measure(0, 0) -> "
              "transpile + run on AerSimulator() with the given shots and "
              "return counts.get('0', 0) / shots as a float, P('0') = "
              "cos^2(sum of the angles)")
    cache = {}

    def f(angles):
        key = tuple(angles)
        if key not in cache:
            cache[key] = float(rotation_sequence_frac0(list(angles), 20000))
        return cache[key]

    tests = [
        ("returns a probability: 0 <= fraction <= 1",
         lambda: 0 <= f([45]) <= 1, _RHINT),
        ("[] (no locks at all): '0' every single time, the empty sequence "
         "is the identity",
         lambda: abs(f([]) - 1.0) < 0.005, _RHINT),
        ("[45]: about half '0', one lock, cos^2(45°)",
         lambda: abs(f([45]) - 0.5) < 0.02, _RHINT),
        ("[90]: '0' NEVER, cos^2(90°) = 0, the factor-of-2 sentinel",
         lambda: abs(f([90])) < 0.005,
         "0.5 here is the classic factor-of-2 fingerprint (NB20 Exercise "
         "20.1's trap, back for more): the lesson's U_theta is qiskit's "
         "ry(2θ) (ry(2θ)|0> = [cos θ, sin θ]) so the angle must be DOUBLED "
         "before ry; ry(θ) alone applies the HALF rotation, turning the 90° "
         "lock (|0> -> |1>) into the 45° lock (|0> -> |+>). And a wildly "
         "different number usually means the degrees never met np.deg2rad, "
         "a raw 90 handed to ry is read as 90 RADIANS"),
        ("[30, 15]: about 0.5, two locks compose by ANGLE ADDITION, "
         "cos^2(45°)",
         lambda: abs(f([30, 15]) - 0.5) < 0.02, _RHINT),
        ("[15, 30]: about 0.5 too, same two locks, other order: rotations "
         "COMMUTE",
         lambda: abs(f([15, 30]) - 0.5) < 0.02,
         "ry(2α) then ry(2β) is ry(2(α+β)): same-axis rotations commute, "
         "which is exactly what lets the protocol's two padlocks come off "
         "in either order, if these two runs disagree, the gates are not "
         "all reaching the circuit"),
        ("[30, -30]: '0' every single time, lock on, lock off",
         lambda: abs(f([30, -30]) - 1.0) < 0.005,
         "the inverse of ry(2θ) is ry(−2θ): a rotation is undone by the "
         "OPPOSITE rotation, this pair is the protocol's 'unlock', "
         "rehearsed on its own before Exercise 22.2 chains four of them"),
        ("[10, 20, 30]: about 0.25, three locks, one sum: cos^2(60°)",
         lambda: abs(f([10, 20, 30]) - 0.25) < 0.02, _RHINT),
    ]
    _run(tests, "Exercise 22.1")


# ----------------------------------------------------------------------
def check22_2(three_stage_roundtrip):
    """Exercise 22.2 - the four-stage roundtrip is the identity."""
    _DHINT = ("QuantumCircuit(1, 1): qc.x(0) if bit == 1; then the four "
              "stages as four ry gates, qc.ry(2 * np.deg2rad(a), 0), "
              "qc.ry(2 * np.deg2rad(b), 0), qc.ry(-2 * np.deg2rad(a), 0), "
              "qc.ry(-2 * np.deg2rad(b), 0), NEGATIVE angles for the two "
              "unlocks; measure, transpile + run on AerSimulator() with the "
              "given shots, and return the fraction of shots whose outcome "
              "('0' -> 0, '1' -> 1) equals `bit`, as a float")
    cache = {}

    def r(bit, a, b):
        key = (bit, a, b)
        if key not in cache:
            cache[key] = float(three_stage_roundtrip(bit, a, b, 20000))
        return cache[key]

    tests = [
        ("returns a probability: 0 <= fraction <= 1",
         lambda: 0 <= r(0, 30, 75) <= 1, _DHINT),
        ("(0, 30°, 75°): Bob recovers the bit every single time",
         lambda: abs(r(0, 30, 75) - 1.0) < 0.005,
         "the roundtrip R(−b)R(−a)R(b)R(a) is the IDENTITY, exactly 1.0, "
         "no statistics about it. A number like 0.25 or 0.75 here is the "
         "sign-error fingerprint: U† of a rotation is the OPPOSITE rotation "
         " (ry(−2θ)) and an 'unlock' applied with +2a is just a second "
         "lock, so the box comes home still locked"),
        ("(1, 30°, 75°): certainty for bit 1 too",
         lambda: abs(r(1, 30, 75) - 1.0) < 0.005,
         "bit 1 must be prepared with qc.x(0) BEFORE Alice's first rotation "
         ", if the bit-0 tests pass and the bit-1 tests fail, the |bit> "
         "preparation never made it into the circuit"),
        ("(0, 17.3°, 111.9°): ugly angles on purpose, still certainty",
         lambda: abs(r(0, 17.3, 111.9) - 1.0) < 0.005, _DHINT),
        ("(1, 289.5°, 42.0°): still certainty",
         lambda: abs(r(1, 289.5, 42.0) - 1.0) < 0.005, _DHINT),
        ("(0, 45°, 45°): identical locks come off just as cleanly",
         lambda: abs(r(0, 45, 45) - 1.0) < 0.005, _DHINT),
        ("(1, 0°, 0°): no locks at all, the degenerate roundtrip",
         lambda: abs(r(1, 0, 0) - 1.0) < 0.005, _DHINT),
    ]
    _run(tests, "Exercise 22.2")


# ----------------------------------------------------------------------
def check22_3(intercept_stage1_error):
    """Exercise 22.3 - Eve against one lock: Bob's error = sin^2(2a)/2."""
    _EHINT = ("QuantumCircuit(1, 2): prepare |bit> (x if 1); Alice's lock "
              "ry(2 * np.deg2rad(a), 0); Eve measures MID-CIRCUIT into "
              "clbit 0, qc.measure(0, 0), NO reset (the collapse IS the "
              "resend); then ry(2b), ry(-2a), ry(-2b) (negative unlocks) "
              "and Bob measures into clbit 1. With two clbits the counts "
              "keys read 'b1 b0', so Bob's bit is the FIRST character "
              "key[0]. Return the fraction of shots where Bob's bit != bit")
    cache = {}

    def e(bit, a, b):
        key = (bit, a, b)
        if key not in cache:
            cache[key] = float(intercept_stage1_error(bit, a, b, 20000))
        return cache[key]

    tests = [
        ("returns a probability: 0 <= error <= 1",
         lambda: 0 <= e(0, 45, 63) <= 1, _EHINT),
        ("(0, a=0°, b=63°): error 0.0, Eve is INVISIBLE when Alice's lock "
         "did nothing",
         lambda: abs(e(0, 0, 63)) < 0.005,
         "a = 0 is the uncomfortable row: an unrotated qubit's own basis IS "
         "the standard basis, so Eve reads the bit and leaves no trace, "
         "compare NB20's right-basis Eve. If this reads large, the bug is "
         "in the four protocol gates (sign errors!), not in Eve"),
        ("(0, a=22.5°, b=63°): error about 0.25, sin^2(45°)/2",
         lambda: abs(e(0, 22.5, 63) - 0.25) < 0.02,
         "sin^2(2·22.5°)/2 = 1/4. Reading ≈ 0.146 instead is a fingerprint "
         "with TWO known culprits: Bob's bit taken from key[1], that "
         "character is EVE's clbit 0 (2-clbit counts keys read 'b1 b0', so "
         "Bob's clbit 1 is the FIRST character key[0]), or a reset sneaked "
         "in after Eve's measurement (the collapsed qubit flying on IS the "
         "resend: no reset, ever)"),
        ("(1, a=22.5°, b=63°): about 0.25, Eve's damage never depends on "
         "the bit",
         lambda: abs(e(1, 22.5, 63) - 0.25) < 0.02, _EHINT),
        ("(0, a=30°, b=63°): about 0.375, sin^2(60°)/2, the curve rising",
         lambda: abs(e(0, 30, 63) - 0.375) < 0.02, _EHINT),
        ("(0, a=45°, b=63°): about 0.5, Alice's best lock, Eve's maximal "
         "damage",
         lambda: abs(e(0, 45, 63) - 0.5) < 0.02,
         "a = 45° maximizes sin^2(2a)/2: worse than BB84's wrong-basis Eve "
         "ever managed on a sifted bit, the flying state is |+>-like and "
         "Eve's standard-basis measurement wrecks it completely"),
        ("(1, a=45°, b=63°): about 0.5",
         lambda: abs(e(1, 45, 63) - 0.5) < 0.02, _EHINT),
        ("(0, a=45°, b=17°): about 0.5, theta_b really does not matter "
         "for a stage-1 attack",
         lambda: abs(e(0, 45, 17) - 0.5) < 0.02,
         "theta_b cancels COMPLETELY: everything after Eve's measurement is "
         "ry(2b), ry(−2a), ry(−2b), net ry(−2a); Bob's lock goes on and "
         "comes off without ever meeting a measurement. If changing b moves "
         "your error, the four-gate bookkeeping after Eve is off"),
    ]
    _run(tests, "Exercise 22.3")


# ----------------------------------------------------------------------
_PKEYS = ('alice_bits', 'bob_bits')


def check22_4(three_stage_protocol):
    """Exercise 22.4 - the full protocol with fresh random locks per bit."""
    _PHINT = ("return the dict {'alice_bits': ..., 'bob_bits': ...}, "
              "EXACTLY those two keys, each a list of length n with ints "
              "0/1; one fresh shots=1 circuit per bit, with a freshly drawn "
              "np.random bit AND fresh secret angles a, b uniform in "
              "[0°, 360°) for every single bit")
    cache = {}

    def raw(tag, eve):
        if tag not in cache:
            cache[tag] = three_stage_protocol(600, eve)
        return cache[tag]

    def tr(tag, eve):
        d = raw(tag, eve)
        return _bits(d['alice_bits']), _bits(d['bob_bits'])

    def keys_ok():
        d = raw('F', False)
        return (isinstance(d, dict) and set(d.keys()) == set(_PKEYS)
                and all(len(list(d[k])) == 600 for k in _PKEYS))

    def alphabets_ok():
        abit, bbit = tr('F', False)
        return (set(np.unique(abit)) <= {0, 1}
                and set(np.unique(bbit)) <= {0, 1})

    def no_eve_exact():
        abit, bbit = tr('F', False)
        return int(np.sum(abit != bbit)) == 0

    def fresh_runs():
        a1, _ = tr('F', False)
        a2, _ = tr('F2', False)
        return not np.array_equal(a1, a2)

    def eve_rate():
        abit, bbit = tr('E', True)
        return abs(float((abit != bbit).mean()) - 0.25) < 0.05

    tests = [
        ("three_stage_protocol(600, False) returns a dict with exactly the "
         "keys 'alice_bits' and 'bob_bits', each of length 600",
         keys_ok, _PHINT),
        ("bits are ints 0/1, the protocol's whole alphabet",
         alphabets_ok,
         "Bob's bit is int(key[0]) of the counts key, the FIRST character "
         "when Eve's clbit makes it a 2-bit key, the only character when "
         "eve=False and the circuit has a single clbit"),
        ("eve=False: bob_bits equals alice_bits EXACTLY, 600 bits, zero "
         "mismatches, no sifting, nothing discarded",
         no_eve_exact,
         "the roundtrip is the identity for ANY angles (Exercise 22.2), so "
         "every bit must arrive: any mismatch without Eve is a circuit bug "
         ", check the two NEGATIVE unlock angles, the factor of 2 + "
         "np.deg2rad, and which character of the counts key you call Bob's"),
        ("two eve=False runs differ in alice_bits, fresh randomness every "
         "session",
         fresh_runs,
         "each call must flip new coins, draw new angles, and run new "
         "circuits: two identical 600-bit keys have probability 2^-600, a "
         "repeated key means cached randomness, and a reused key is exactly "
         "what module 19's VENONA attack punishes"),
        ("eve=True: mismatch fraction 0.25 ± 0.05, the intercept fingerprint, "
         "averaged over the random locks",
         eve_rate,
         "over uniform random angles Eve's damage sin^2(2a)/2 averages to "
         "exactly 1/4, BB84's detectability with NO sifting losses. An "
         "error rate anywhere else in [0, 0.5] is the FROZEN-angles "
         "fingerprint: a single shots=n run (or angles drawn once outside "
         "the loop) locks in ONE a for the whole session, and Eve's damage "
         "is then sin^2(2a)/2 for that a alone, every bit needs its own "
         "shots=1 circuit with a fresh np.random bit AND fresh angles from "
         "the full [0°, 360°)"),
    ]
    _run(tests, "Exercise 22.4")


# ----------------------------------------------------------------------
def check22_5(stage_attack_errors):
    """Exercise 22.5 - no weak stage: 1/4 at every crossing."""
    _SHINT = ("for each stage k in {1, 2, 3}: n single-shot circuits, each "
              "with a fresh np.random bit and fresh uniform angles a, b in "
              "[0°, 360°); QuantumCircuit(1, 2): prepare |bit>, apply the "
              "first k of the four gates [ry(2a), ry(2b), ry(-2a), "
              "ry(-2b)], Eve measures into clbit 0 (no reset), apply the "
              "REMAINING 4 - k gates, Bob measures into clbit 1 (his bit = "
              "FIRST character of the counts key); return the tuple of the "
              "three error fractions")
    cache = {}

    def rates():
        if 'r' not in cache:
            cache['r'] = np.asarray(stage_attack_errors(3000),
                                    dtype=float).ravel()
        return cache['r']

    tests = [
        ("returns three numbers, one Bob-error rate per attacked stage",
         lambda: rates().size == 3, _SHINT),
        ("stage-1 attack (flight state U_a|bit>): error 0.25 ± 0.04",
         lambda: abs(rates()[0] - 0.25) < 0.04,
         "over a uniform random a, Eve's damage sin^2(2a)/2 averages to "
         "exactly 1/4, Exercise 22.3's curve, integrated over Alice's "
         "coin; a value far off usually means the angles are not freshly "
         "drawn per circuit"),
        ("stage-2 attack (flight state U_bU_a|bit>): 0.25 ± 0.04, two "
         "locks are not safer than one",
         lambda: abs(rates()[1] - 0.25) < 0.04,
         "after a stage-2 measurement BOTH unlocks (ry(-2a) AND ry(-2b)) "
         "must still be applied: an off-by-one in 'which gates remain' "
         "makes exactly one stage read wrong"),
        ("stage-3 attack (flight state U_b|bit>): 0.25 ± 0.04, one lock "
         "left is already enough",
         lambda: abs(rates()[2] - 0.25) < 0.04,
         "the net secret between the encoding and Eve is b alone, and ONE "
         "fresh uniform secret already gives the full 1/4; a stage reading "
         "0.0 means Eve was placed after the FOURTH gate, that is not a "
         "flight state, the protocol is already over"),
        ("no weak stage: the three rates agree to within statistics "
         "(spread < 0.06)",
         lambda: float(rates().max() - rates().min()) < 0.06,
         "1/4, 1/4, 1/4, at every crossing at least one fresh secret "
         "rotation shields the qubit; a stage that stands out has an "
         "off-by-one in its gate bookkeeping"),
    ]
    _run(tests, "Exercise 22.5")


# ----------------------------------------------------------------------
_STD_B = [_KET0, _KET1]
_HAD_B = [_PLUS, _MINUS]
_CIRC_B = [_CIRC_R, _CIRC_L]


def check22_6(three_stage_then_measure, three_stage_fingerprint):
    """Exercise 22.6 (finale) - the double lock carries quantum states."""
    _FHINT = ("initialize(psi, 0) -> the four protocol rotations ry(2a), "
              "ry(2b), ry(-2a), ry(-2b) (degrees doubled + np.deg2rad, "
              "NEGATIVE unlocks) -> qc.unitary(U, [0]) with U = "
              "np.array([np.conj(b0), np.conj(b1)]), the conjugated basis "
              "vectors as ROWS (NB11 Exercise 11.2's machine) -> measure -> "
              "AerSimulator(); the fingerprint is the '0'-fraction in the "
              "standard, Hadamard, circular bases, in that order")

    def fp(psi, a, b):
        return np.asarray(three_stage_fingerprint(psi, a, b, 20000),
                          dtype=float).ravel()

    def close(psi, a, b, expect, tol=0.03):
        v = fp(psi, a, b)
        return v.size == 3 and bool(
            np.all(np.abs(v - np.asarray(expect, dtype=float)) < tol))

    def totals():
        c = three_stage_then_measure(_PLUS, 0, 0, _HAD_B, 1000)
        return _counts_n(c, 0) + _counts_n(c, 1) == 1000

    tests = [
        ("counts for |+> (locks at 0°, 0°, Hadamard basis) add up to the "
         "number of shots",
         totals, _FHINT),
        ("|+> with locks at (0°, 0°), Hadamard basis: '0' every single time",
         lambda: _counts_n(three_stage_then_measure(_PLUS, 0, 0, _HAD_B,
                                                    1000), 0) == 1000,
         "with both angles 0 the four locks are the identity and the "
         "Hadamard basis reads |+> with certainty, if this fails, the "
         "basis unitary (conjugated basis rows) never made it into the "
         "circuit, or the code IGNORES the basis argument and measures in "
         "the standard basis no matter what is passed in"),
        ("[1, i]/√2 with locks at (33°, 71°), circular basis: '0' every "
         "time, the conjugate test, inside the protocol",
         lambda: abs(_counts_frac0(three_stage_then_measure(
             _CIRC_R, 33, 71, _CIRC_B, 20000), 20000) - 1.0) < 0.01,
         "did you CONJUGATE the basis vectors when building U's rows? U = "
         "np.array([np.conj(b0), np.conj(b1)]), skip the conjugate and "
         "this complex basis reads 0 instead of 1: NB11's trap, alive and "
         "well between the protocol's rotations and the detector"),
        ("fingerprint(|0>, 33°, 71°) is about (1, 0.5, 0.5), NB11's |0>, "
         "unsmudged by the double lock",
         lambda: close(_KET0, 33, 71, [1, 0.5, 0.5]), _FHINT),
        ("fingerprint(|+>, 33°, 71°) is about (0.5, 1, 0.5)",
         lambda: close(_PLUS, 33, 71, [0.5, 1, 0.5]),
         "the protocol's output must BE |+> again, a Hadamard component "
         "below 1 means the roundtrip is not the identity (check the two "
         "NEGATIVE unlock angles), or the basis argument is being ignored"),
        ("fingerprint([1, i]/√2, 33°, 71°) is about (0.5, 0.5, 1), the "
         "circular component survives the trip",
         lambda: close(_CIRC_R, 33, 71, [0.5, 0.5, 1]),
         "only the CIRCULAR basis is sure of this state, and only if its "
         "rows were conjugated: U = np.array([np.conj(b0), np.conj(b1)]), "
         "without the conj this component reads 0, a maximally wrong "
         "fingerprint"),
        ("fingerprint([0.6, 0.8], 33°, 71°) is about (0.36, 0.98, 0.5)",
         lambda: close([0.6, 0.8], 33, 71, [0.36, 0.98, 0.5]),
         "NB11's fingerprint of [0.6, 0.8], intact: (0.36, 0.98, 0.5), "
         "the double lock moves the STATE itself, amplitudes and relative "
         "phase, not a decoded classical bit"),
    ]
    _run(tests, "Exercise 22.6 (finale)")
