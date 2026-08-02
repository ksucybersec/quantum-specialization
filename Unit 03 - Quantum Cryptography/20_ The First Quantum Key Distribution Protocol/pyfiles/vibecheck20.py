"""
Auto-checkers ("the referee") for Vibe Coding 20 - BB84, the First Quantum
Key Distribution Protocol. Students run these to verify their AI-generated
code. Each checker prints pass/fail per test with hints, never raises on
student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds circuits and runs them on a
local AerSimulator (every exercise except 20.5, which is deliberately
classical: the per-bit physics is measured on circuits in 20.3-20.4, and the
detection game on top is classical probability). Bases are the strings '+'
(rectilinear) and 'x' (diagonal) throughout, matching the lesson's ✚/✖.
Student numeric returns are normalized with float(...) / int(...); bit and
basis sequences with list(...) / np.asarray(...); counts dictionaries may use
str or int keys and may omit outcomes that never occurred. check20_4 computes
the sifting itself from the returned transcript, so any correct protocol
implementation passes regardless of how it is organized internally.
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
def check20_1(polarized_qubit_counts):
    """Exercise 20.1 - polarization-as-qubit: ry(2*theta) and Malus's law."""
    _PHINT = ("QuantumCircuit(1, 1) -> qc.ry(2 * np.deg2rad(angle_deg), 0) -> "
              "measure(0, 0) -> transpile + run on AerSimulator() with the "
              "given shots and return get_counts()")

    def frac(angle, shots):
        return _counts_frac0(polarized_qubit_counts(angle, shots), shots)

    def totals():
        c = polarized_qubit_counts(30, 2000)
        return _counts_n(c, 0) + _counts_n(c, 1) == 2000

    tests = [
        ("counts for 30 degrees add up to the number of shots",
         totals, _PHINT),
        ("0 degrees: '0' every single time, rectilinear bit 0 IS |0>",
         lambda: frac(0, 2000) == 1.0, _PHINT),
        ("90 degrees: '1' every single time, cos^2(90°) = 0, no leakage",
         lambda: frac(90, 20000) == 0.0,
         "0.5 here is the classic factor-of-2 fingerprint: ry(2θ)|0> = "
         "[cos θ, sin θ], so the polarization angle must be DOUBLED before "
         "ry, ry(θ) alone prepares the HALF-angle state, turning the 90° "
         "photon |1> into the 45° photon |+> and certainty into a coin flip"),
        ("45 degrees: about half '0', the |+> state",
         lambda: abs(frac(45, 20000) - 0.5) < 0.02, _PHINT),
        ("135 degrees: about half '0', |-> is ALSO a coin flip in the "
         "standard basis",
         lambda: abs(frac(135, 20000) - 0.5) < 0.02,
         "cos^2(135°) = 1/2: measured in the WRONG (standard) basis, both "
         "diagonal states are perfect coin flips, that coin flip is BB84's "
         "armor (§20.5), so the referee insists on it"),
        ("30 degrees: about 75% '0', cos^2(30°) = 3/4, Malus's law one "
         "photon at a time",
         lambda: abs(frac(30, 20000) - 0.75) < 0.02,
         "did the angle get converted with np.deg2rad before ry? a raw 90 "
         "handed to ry is read as 90 RADIANS, and the 0°/90° tests above "
         "flag the nonsense that follows"),
    ]
    _run(tests, "Exercise 20.1")


# ----------------------------------------------------------------------
def check20_2(bb84_decode_fraction):
    """Exercise 20.2 - encode/decode: same basis certain, cross basis 50/50."""
    _DHINT = ("QuantumCircuit(1, 1): Alice, qc.ry(2 * np.deg2rad(angle), 0) "
              "with angle from {('+', 0): 0, ('+', 1): 90, ('x', 0): 45, "
              "('x', 1): 135}; Bob, qc.h(0) ONLY if meas_basis == 'x', "
              "AFTER the preparation; measure, transpile + run on "
              "AerSimulator(), and return the fraction of shots whose "
              "outcome ('0'->0, '1'->1) equals Alice's bit")
    _HSIDE = ("the H is Bob's basis ROTATION, it belongs between the "
              "channel and his detector (NB11 Ex 11.2's U-trick, "
              "special-cased to the Hadamard basis): h maps |+> -> |0> and "
              "|-> -> |1>, so a diagonal photon decodes with certainty; put "
              "the h on Alice's side (or drop it) and the same-basis "
              "certainty of §20.5 dies")

    def f(bit, pb, mb):
        return float(bb84_decode_fraction(bit, pb, mb, 20000))

    tests = [
        ("(0, '+', '+') decodes right 100% of the time, right basis, "
         "certainty",
         lambda: abs(f(0, '+', '+') - 1.0) < 0.005, _DHINT),
        ("(1, '+', '+') decodes right 100% of the time",
         lambda: abs(f(1, '+', '+') - 1.0) < 0.005, _DHINT),
        ("(0, 'x', 'x') decodes right 100% of the time, h maps |+> back "
         "to |0>",
         lambda: abs(f(0, 'x', 'x') - 1.0) < 0.005, _HSIDE),
        ("(1, 'x', 'x') decodes right 100% of the time, h maps |-> to |1>",
         lambda: abs(f(1, 'x', 'x') - 1.0) < 0.005, _HSIDE),
        ("(0, '+', 'x'): about 50%, wrong basis, §20.5's 'random result'",
         lambda: abs(f(0, '+', 'x') - 0.5) < 0.02,
         "|0> in the Hadamard basis is a perfect coin flip, if this reads "
         "1.0, Bob's h never made it into the circuit and he is silently "
         "measuring in Alice's basis"),
        ("(1, '+', 'x'): about 50%",
         lambda: abs(f(1, '+', 'x') - 0.5) < 0.02, _DHINT),
        ("(0, 'x', '+'): about 50%, the diagonal photon from Exercise 20.1, "
         "coin-flipping again",
         lambda: abs(f(0, 'x', '+') - 0.5) < 0.02, _DHINT),
        ("(1, 'x', '+'): about 50%",
         lambda: abs(f(1, 'x', '+') - 0.5) < 0.02, _DHINT),
    ]
    _run(tests, "Exercise 20.2")


# ----------------------------------------------------------------------
def check20_3(intercept_error_rate):
    """Exercise 20.3 - intercept-resend, dissected per configuration."""
    _EHINT = ("prep with ry(2 * np.deg2rad(angle), 0); Eve (if eve_basis is "
              "not None): h if her basis is 'x', measure into clbit 0, h "
              "again if 'x', the sandwich; NO reset, the collapse IS the "
              "resend; Bob: h if ab_basis == 'x', measure into the LAST "
              "clbit. QuantumCircuit(1, 2) with Eve, QuantumCircuit(1, 1) "
              "without. With 2 clbits the counts keys read 'b1 b0', so "
              "Bob's bit is the FIRST character, the only character with "
              "1 clbit")

    def r(bit, ab, eve):
        return float(intercept_error_rate(bit, ab, eve, 20000))

    tests = [
        ("returns a probability: 0 <= rate <= 1 with and without Eve",
         lambda: 0 <= r(0, '+', None) <= 1 and 0 <= r(0, '+', 'x') <= 1,
         _EHINT),
        ("(0, '+', None): error rate 0.0, no Eve, right basis, quiet "
         "channel",
         lambda: abs(r(0, '+', None)) < 0.005,
         "with no eavesdropper a sifted bit is NEVER wrong (§20.7's "
         "baseline). A rate near 1.0 or 0.5 here usually means the wrong "
         "character of the counts key: Bob's bit is the FIRST character of "
         "a 2-clbit key and the ONLY character of a 1-clbit key, code that "
         "always reads key[1] crashes or lies on the no-Eve circuit"),
        ("(1, 'x', None): error rate 0.0, the diagonal channel is just as "
         "quiet",
         lambda: abs(r(1, 'x', None)) < 0.005, _EHINT),
        ("(0, '+', '+'): error rate 0.0, Eve in the RIGHT basis is "
         "invisible",
         lambda: abs(r(0, '+', '+')) < 0.005,
         "a measurement in the state's own basis does not disturb it: Eve "
         "reads the bit, the photon flies on unchanged, and nobody will "
         "ever know, that is exactly why detection is statistical"),
        ("(1, 'x', 'x'): error rate 0.0, right-basis Eve, diagonal edition",
         lambda: abs(r(1, 'x', 'x')) < 0.005,
         "Eve's 'x'-basis measurement must be SANDWICHED, h before AND "
         "after her mid-circuit measure. Forget the second h and she "
         "re-encodes the photon in the wrong basis even when she measured "
         "correctly: an Eve who should be invisible suddenly flips half of "
         "Bob's bits"),
        ("(0, '+', 'x'): about 0.5, wrong-basis Eve wrecks half the "
         "sifted bits",
         lambda: abs(r(0, '+', 'x') - 0.5) < 0.02,
         "Eve's wrong-basis measurement collapses the photon into HER "
         "basis; re-measured in the Alice/Bob basis, either collapsed state "
         "is a coin flip (§20.7), if you read 0.0 here, the circuit is "
         "ignoring eve_basis"),
        ("(1, '+', 'x'): about 0.5, same disturbance, other bit",
         lambda: abs(r(1, '+', 'x') - 0.5) < 0.02, _EHINT),
        ("(0, 'x', '+'): about 0.5, Eve's luck depends only on her basis, "
         "never the bit",
         lambda: abs(r(0, 'x', '+') - 0.5) < 0.02, _EHINT),
        ("(1, 'x', '+'): about 0.5",
         lambda: abs(r(1, 'x', '+') - 0.5) < 0.02, _EHINT),
    ]
    _run(tests, "Exercise 20.3")


# ----------------------------------------------------------------------
_PHKEYS = ('alice_bits', 'alice_bases', 'bob_bases', 'bob_bits')


def check20_4(bb84_protocol):
    """Exercise 20.4 - the assembled protocol: sifting and the error census."""
    _PHINT = ("return the dict {'alice_bits': ..., 'alice_bases': ..., "
              "'bob_bases': ..., 'bob_bits': ...}, EXACTLY those four keys, "
              "each a list of length n: bits are ints 0/1, bases the strings "
              "'+'/'x'; one fresh shots=1 circuit per photon")
    cache = {}

    def raw(tag, eve):
        if tag not in cache:
            cache[tag] = bb84_protocol(600, eve)
        return cache[tag]

    def tr(tag, eve):
        d = raw(tag, eve)
        return (_bits(d['alice_bits']),
                np.asarray(list(d['alice_bases']), dtype=str),
                np.asarray(list(d['bob_bases']), dtype=str),
                _bits(d['bob_bits']))

    def keys_ok():
        d = raw('F', False)
        return (isinstance(d, dict) and set(d.keys()) == set(_PHKEYS)
                and all(len(list(d[k])) == 600 for k in _PHKEYS))

    def alphabets_ok():
        abit, abas, bbas, bbit = tr('F', False)
        return (set(np.unique(abit)) <= {0, 1}
                and set(np.unique(bbit)) <= {0, 1}
                and set(abas) <= {'+', 'x'} and set(bbas) <= {'+', 'x'})

    def fresh_coins():
        _, abas, bbas, _ = tr('F', False)
        return len(set(abas)) == 2 and len(set(bbas)) == 2

    def sift_frac():
        _, abas, bbas, _ = tr('F', False)
        return abs(float((abas == bbas).mean()) - 0.5) < 0.06

    def no_eve_clean():
        abit, abas, bbas, bbit = tr('F', False)
        m = abas == bbas
        return int(np.sum(abit[m] != bbit[m])) == 0

    def garbage_half():
        abit, abas, bbas, bbit = tr('F', False)
        m = abas != bbas
        return abs(float((abit[m] != bbit[m]).mean()) - 0.5) < 0.06

    def eve_rate():
        abit, abas, bbas, bbit = tr('E', True)
        m = abas == bbas
        return abs(float((abit[m] != bbit[m]).mean()) - 0.25) < 0.05

    def fresh_runs():
        a1 = _bits(raw('F', False)['alice_bits'])
        a2 = _bits(raw('F2', False)['alice_bits'])
        return not np.array_equal(a1, a2)

    tests = [
        ("bb84_protocol(600, False) returns a dict with exactly the four "
         "transcript keys, each of length 600",
         keys_ok, _PHINT),
        ("bits are 0/1 ints and bases are '+'/'x' strings, the protocol's "
         "alphabets",
         alphabets_ok, _PHINT),
        ("the coins are fresh per photon: both basis lists contain both "
         "'+' and 'x'",
         fresh_coins,
         "a single shots=n run of ONE circuit freezes Alice's and Bob's "
         "coins for the whole session, every photon identical. Each photon "
         "must be its own shots=1 circuit run with newly drawn np.random "
         "bit and bases (that per-photon fresh randomness IS the protocol's "
         "timeline, §20.5)"),
        ("about half the positions are sifted: basis-match fraction "
         "0.5 ± 0.06",
         sift_frac,
         "Bob guesses Alice's basis right half the time, so §20.6's sifting "
         "keeps ~n/2 bits, his basis draw must be independent of hers"),
        ("eve=False: on sifted positions Bob's bits equal Alice's EXACTLY, "
         "zero mismatches",
         no_eve_clean,
         "with no eavesdropper, a matched basis means a certain bit "
         "(Exercise 20.2), ANY sifted error without Eve is a circuit bug: "
         "check the ry factor of 2, Bob's h placement, and which character "
         "of the counts key you call Bob's bit"),
        ("eve=False: on basis-MISmatched positions, about half the bits "
         "disagree, the discarded half really was garbage",
         garbage_half,
         "wrong-basis results are coin flips (Exercise 20.2's 0.5), so "
         "~50% of the unsifted bits should disagree, 0% here means Bob's "
         "measurement basis never actually differs from Alice's"),
        ("eve=True: sifted mismatch fraction 0.25 ± 0.05, the intercept-"
         "resend fingerprint",
         eve_rate,
         "Eve guesses wrong half the time and each wrong guess flips half "
         "the sifted bits: 1/2 × 1/2 = 1/4 (§20.7, and your Exercise 20.3 "
         "🧪). Eve's basis must be re-drawn per photon, and her sandwich "
         "needs both h's"),
        ("two eve=False runs differ in alice_bits, fresh randomness every "
         "session",
         fresh_runs,
         "each call must flip new coins and run new circuits: two identical "
         "600-bit keys have probability 2^-600, a repeated key means "
         "cached randomness, and a reused key is exactly what module 19's "
         "VENONA attack punishes"),
    ]
    _run(tests, "Exercise 20.4")


# ----------------------------------------------------------------------
def check20_5(detection_miss_rate):
    """Exercise 20.5 - detection statistics: Eve survives m bits with (3/4)^m."""
    _MHINT = ("simulate `trials` rounds: each of the m compared bits errs "
              "independently with probability 1/4 (e.g. "
              "np.random.random((trials, m)) < 0.25); return the fraction "
              "of rounds with NO error, as a float, no qiskit here: the "
              "1/4 was measured on circuits in Exercises 20.3-20.4")

    def miss(m):
        return float(detection_miss_rate(m, 20000))

    tests = [
        ("m=1: miss rate about 0.75, Eve escapes one compared bit with "
         "probability 3/4",
         lambda: abs(miss(1) - 0.75) < 0.02,
         "0.5 here means the per-bit error probability was set to the "
         "lesson's headline 1/2, but that 1/2 is CONDITIONAL (given Eve "
         "chose the wrong basis for that bit). The unconditional "
         "per-compared-bit error rate is 1/2 × 1/2 = 1/4, the number your "
         "own Exercise 20.3 🧪 measured, so Eve escapes each compared bit "
         "with probability 3/4"),
        ("m=4: about 0.3164, (3/4)^4",
         lambda: abs(miss(4) - 0.3164) < 0.02, _MHINT),
        ("m=8: about 0.1001, (3/4)^8",
         lambda: abs(miss(8) - 0.1001) < 0.01, _MHINT),
        ("m=16: about 0.0100, sixteen bits already catch Eve 99% of the "
         "time",
         lambda: abs(miss(16) - 0.0100) < 0.005,
         "(3/4)^16 ≈ 0.01: §20.7's 'falls exponentially' made concrete, "
         "if your value is way off, check that each round draws m FRESH "
         "independent bits"),
        ("monotone death: miss(1) > miss(4) > miss(8) > miss(16)",
         lambda: miss(1) > miss(4) > miss(8) > miss(16),
         "every extra compared bit can only hurt Eve, a miss rate that "
         "does not fall with m means the m bits are not independent draws "
         "(or m is being ignored)"),
    ]
    _run(tests, "Exercise 20.5")


# ----------------------------------------------------------------------
_RECT = [_KET0, _KET1]                       # rectilinear ensemble {|0>, |1>}
_DIAG = [_PLUS, _MINUS]                      # diagonal ensemble {|+>, |->}
_CIRC = [_CIRC_R, _CIRC_L]                   # circular ensemble (conjugate trap)
_MIXED = [_KET0, _PLUS]                      # distinguishable contrast {|0>, |+>}
_STD_B = [_KET0, _KET1]
_HAD_B = [_PLUS, _MINUS]
_T30 = np.deg2rad(30)
_TILT30_B = [np.array([np.cos(_T30), np.sin(_T30)]),
             np.array([-np.sin(_T30), np.cos(_T30)])]
# ensemble_frac0(MIXED, TILT30) = (cos^2 30° + (1 + sin 60°)/2) / 2
_MIX30 = 0.5 * (0.75 + 0.5 * (1 + np.sin(np.deg2rad(60))))   # ≈ 0.8415


def check20_6(ensemble_frac0, density_matrix):
    """Exercise 20.6 (finale) - identical density matrices, basis-blind Eve."""
    _FHINT = ("for each state: QuantumCircuit(1, 1), initialize(psi, 0), "
              "qc.unitary(U, [0]) with U = np.array([np.conj(b0), "
              "np.conj(b1)]), the conjugated basis vectors as ROWS (NB11 "
              "Ex 11.2's trick), then measure; split the shots equally "
              "among the states, merge the counts, and return the aggregate "
              "'0'-fraction as a float")

    def ef(states, basis):
        return float(ensemble_frac0(states, basis, 20000))

    def dm(states):
        return np.asarray(density_matrix(states), dtype=complex)

    tests = [
        ("rectilinear ensemble, standard basis: about 0.5",
         lambda: abs(ef(_RECT, _STD_B) - 0.5) < 0.02, _FHINT),
        ("diagonal ensemble, standard basis: about 0.5, reads exactly like "
         "the rectilinear one",
         lambda: abs(ef(_DIAG, _STD_B) - 0.5) < 0.02, _FHINT),
        ("rectilinear ensemble, Hadamard basis: about 0.5, switching basis "
         "buys Eve nothing",
         lambda: abs(ef(_RECT, _HAD_B) - 0.5) < 0.02, _FHINT),
        ("diagonal ensemble, Hadamard basis: about 0.5, certainty per "
         "state, coin flip per ensemble",
         lambda: abs(ef(_DIAG, _HAD_B) - 0.5) < 0.02,
         "|+> answers '0' for sure and |-> answers '1' for sure, but the "
         "ensemble sends each half the time, so the AGGREGATE is still "
         "50/50: identical density matrices mean identical statistics in "
         "EVERY basis (§20.8)"),
        ("both ensembles in a 30°-tilted basis: about 0.5 and 0.5, six "
         "attempts, six coin flips, Eve is blind",
         lambda: (abs(ef(_RECT, _TILT30_B) - 0.5) < 0.02
                  and abs(ef(_DIAG, _TILT30_B) - 0.5) < 0.02), _FHINT),
        ("control ensemble {|0>, |+>} in the standard basis: about 0.75, "
         "the instrument itself is not blind",
         lambda: abs(ef(_MIXED, _STD_B) - 0.75) < 0.02,
         "this ensemble has density matrix [[.75, .25], [.25, .25]] ≠ I/2, "
         "so it IS partially distinguishable, if it reads 0.5, your "
         "measurement machinery is broken, not Eve's eyes"),
        ("control ensemble {|0>, |+>} in the 30°-tilted basis: about 0.84, "
         "the basis argument really steers the measurement",
         lambda: abs(ef(_MIXED, _TILT30_B) - _MIX30) < 0.02,
         "cos^2(30°)/... this number only comes out if U (built from the "
         "conjugated basis rows) actually makes it into the circuit, code "
         "that ignores `basis` and always measures in the standard basis "
         "reads 0.75 here"),
        ("density_matrix(rect ensemble) = I/2",
         lambda: np.allclose(dm(_RECT), np.eye(2) / 2, atol=1e-9),
         "rho = (1/len) * sum of np.outer(psi, np.conj(psi)), the average "
         "of the projectors |psi><psi|, pure NumPy: a density matrix is "
         "exactly the object no measurement can return"),
        ("density_matrix(diag ensemble) = I/2 too, and equals the "
         "rectilinear one: §20.8's theorem",
         lambda: (np.allclose(dm(_DIAG), np.eye(2) / 2, atol=1e-9)
                  and np.allclose(dm(_RECT), dm(_DIAG), atol=1e-9)),
         "(1/2)|+><+| + (1/2)|-><-| = I/2 = (1/2)|0><0| + (1/2)|1><1|: "
         "identical density matrices, hence indistinguishable ensembles, "
         "this equality IS the security of BB84"),
        ("density_matrix({|0>, |+>}) = [[.75, .25], [.25, .25]], the "
         "distinguishable control, on paper",
         lambda: np.allclose(dm(_MIXED),
                             [[0.75, 0.25], [0.25, 0.25]], atol=1e-9),
         "off-diagonal 0.25s are the |+> projector's coherences surviving "
         "the average, exactly what makes this ensemble readable in a "
         "tilted basis"),
        ("density_matrix(circular ensemble {[1, i]/√2, [1, -i]/√2}) = I/2, "
         "the conjugate test",
         lambda: np.allclose(dm(_CIRC), np.eye(2) / 2, atol=1e-9),
         "|psi><psi| needs the bra: np.outer(psi, np.conj(psi)), drop the "
         "conjugate and this ensemble averages to [[.5, 0], [0, -.5]], "
         "trace 0: your 'density matrix' isn't even Hermitian-positive, "
         "let alone a state"),
    ]
    _run(tests, "Exercise 20.6 (finale)")
