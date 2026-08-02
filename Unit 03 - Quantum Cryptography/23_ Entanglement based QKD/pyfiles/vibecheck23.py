"""
Auto-checkers ("the referee") for Vibe Coding 23 - Entanglement-Based QKD:
the EPR protocol and E91. Students run these to verify their AI-generated
code. Each checker prints pass/fail per test with hints, never raises on
student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds circuits and runs them on a
local AerSimulator (every exercise: this module's quantum layer is entangled
pairs, and every number the referee checks was measured on circuits). Bases
are the strings '+' (rectilinear, dial angle 0°) and 'x' (diagonal, 45°)
throughout, matching the lesson's ✚/✖. Student numeric returns are normalized
with float(...) / int(...); bit and basis sequences with list(...) /
np.asarray(...); counts dictionaries may use str or int keys, may omit
outcomes that never occurred, and may carry 2-bit keys ('q1 q0') or 3-bit
keys ('c2 c1 c0', an Eve clbit prepended), Alice and Bob always live in the
LAST two characters. check23_3 computes the sifting and the error census
itself from the returned transcript, so any correct protocol implementation
passes regardless of how it is organized internally.
"""
import numpy as np

_S2 = 1 / np.sqrt(2)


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


def _pair_counts(counts):
    """Aggregate a counts dict onto the last two clbit characters ('q1 q0').
    Tolerates str or int keys, spaces inside keys, missing outcomes, and
    2-bit OR 3-bit keys alike, an extra Eve clbit only PREPENDS a character
    ('c2 c1 c0'), so Alice (q0) and Bob (q1) always sit in the last two."""
    out = {'00': 0, '01': 0, '10': 0, '11': 0}
    for k, v in dict(counts).items():
        s = str(k).replace(' ', '')
        if len(s) < 2:
            s = s.zfill(2)
        s = s[-2:]
        out[s] = out.get(s, 0) + int(v)
    return out


# ----------------------------------------------------------------------
def check23_1(bell_pair_counts):
    """Exercise 23.1 - the Bell pair as hardware: agree always ('phi'),
    anti-agree always ('psi'), value a fresh coin every shot."""
    _BHINT = ("QuantumCircuit(2, 2) -> qc.h(0) then qc.cx(0, 1) (control 0, "
              "target 1) -> qc.x(1) ONLY for kind='psi', after the cx -> "
              "measure qubit 0 into clbit 0 and qubit 1 into clbit 1 -> "
              "transpile + run on AerSimulator() with the given shots and "
              "return get_counts() (keys read 'q1 q0')")

    def pc(kind, shots):
        return _pair_counts(bell_pair_counts(kind, shots))

    def totals():
        c = pc('phi', 2000)
        return c['00'] + c['01'] + c['10'] + c['11'] == 2000

    def phi_no_cross():
        c = pc('phi', 20000)
        return c['01'] + c['10'] == 0

    def phi_halves():
        c = pc('phi', 20000)
        return (abs(c['00'] / 20000 - 0.5) < 0.02
                and abs(c['11'] / 20000 - 0.5) < 0.02)

    def psi_no_agree():
        c = pc('psi', 20000)
        return c['00'] + c['11'] == 0

    def psi_halves():
        c = pc('psi', 20000)
        return (abs(c['01'] / 20000 - 0.5) < 0.02
                and abs(c['10'] / 20000 - 0.5) < 0.02)

    tests = [
        ("counts for 'phi' add up to the number of shots",
         totals, _BHINT),
        ("'phi': '01' and '10' NEVER appear, the two bits agree on every "
         "single shot",
         phi_no_cross,
         "cross terms leaking in are the reversed-cx fingerprint: it must "
         "be qc.cx(0, 1) (control 0 FIRST) right after qc.h(0), so "
         "Alice's h-coin is copied onto Bob's wire; with cx(1, 0) (or no "
         "cx at all) the coin is Alice's alone, Bob's qubit never hears "
         "about it, and the two readers stop agreeing"),
        ("'phi': '00' and '11' each about half, WHICH value they share is "
         "a fresh fair coin",
         phi_halves, _BHINT),
        ("'psi': '00' and '11' NEVER appear, perfect ANTI-agreement",
         psi_no_agree,
         "the x(1) goes AFTER the cx and flips only Bob's half: "
         "(|00>+|11>)/√2 becomes (|01>+|10>)/√2, the lesson's other Bell "
         "pair, Alice and Bob get OPPOSITE bit strings"),
        ("'psi': '01' and '10' each about half, same coin, opposite "
         "readers",
         psi_halves, _BHINT),
    ]
    _run(tests, "Exercise 23.1")


# ----------------------------------------------------------------------
def check23_2(epr_agreement):
    """Exercise 23.2 - rotated-basis agreement: 1 at any shared angle,
    cos^2(theta_a - theta_b) otherwise."""
    _AHINT = ("Bell pair (qc.h(0), qc.cx(0, 1)); then "
              "qc.ry(-2 * np.deg2rad(theta_a_deg), 0) AND "
              "qc.ry(-2 * np.deg2rad(theta_b_deg), 1), BOTH qubits, SAME "
              "sign; measure 0->0 and 1->1, run on AerSimulator(), and "
              "return (counts.get('00', 0) + counts.get('11', 0)) / shots")

    def a(ta, tb):
        return float(epr_agreement(ta, tb, 20000))

    tests = [
        ("(0, 0): agreement exactly 1.0, the raw Bell pair of "
         "Exercise 23.1",
         lambda: abs(a(0, 0) - 1.0) < 0.005, _AHINT),
        ("(45, 45): agreement 1.0, same angle, ANY angle: the pair is "
         "rotationally loyal",
         lambda: abs(a(45, 45) - 1.0) < 0.005,
         "0.5 here means only ONE qubit got rotated: a lone 45° dial is a "
         "basis MISmatch against an unrotated partner, BOTH qubits need "
         "their ry(-2·deg2rad(θ)), one angle per party"),
        ("(22.5, 22.5): agreement 1.0, loyal even in a basis nobody named "
         "in advance",
         lambda: abs(a(22.5, 22.5) - 1.0) < 0.005,
         "both qubits must rotate the SAME way, a mixed sign (+2θ on one "
         "qubit, -2θ on the other) turns loyalty into cos²(θa+θb): (0, 30) "
         "still reads 0.75 (which is why it can't catch this), but "
         "(22.5, 22.5) reads cos²45° = 0.5 instead of 1.0, this test is "
         "the referee's tell"),
        ("(0, 45): agreement about 0.5, the two protocol bases sit at the "
         "coin-flip separation",
         lambda: abs(a(0, 45) - 0.5) < 0.02, _AHINT),
        ("(0, 30): agreement about 0.75, cos²(30°), the dial between the "
         "extremes",
         lambda: abs(a(0, 30) - 0.75) < 0.02, _AHINT),
        ("(30, 0): about 0.75 too, only the DIFFERENCE of the angles "
         "matters",
         lambda: abs(a(30, 0) - 0.75) < 0.02, _AHINT),
    ]
    _run(tests, "Exercise 23.2")


# ----------------------------------------------------------------------
_PKEYS = ('alice_bits', 'alice_bases', 'bob_bases', 'bob_bits')


def check23_3(epr_protocol):
    """Exercise 23.3 - the EPR protocol: sifting, exact agreement, and the
    intercept-resend fingerprint."""
    _PHINT = ("return the dict {'alice_bits': ..., 'alice_bases': ..., "
              "'bob_bases': ..., 'bob_bits': ...}, EXACTLY those four keys, "
              "each a list of length n: bits are ints 0/1, bases the strings "
              "'+'/'x'; one fresh shots=1 circuit per Bell pair")
    _CHINT = ("with Eve the circuit has 3 clbits and the counts key reads "
              "'c2 c1 c0': Alice (clbit 0) is the LAST character, key[-1], "
              "and Bob (clbit 1) is key[-2], read from the END and both "
              "circuit shapes work; Eve's record key[0] PREPENDS itself, and "
              "code that indexes from the front silently promotes Eve's bit "
              "to Alice's column")
    cache = {}

    def raw(tag, eve):
        if tag not in cache:
            cache[tag] = epr_protocol(600, eve)
        return cache[tag]

    def tr(tag, eve):
        d = raw(tag, eve)
        return (_bits(d['alice_bits']),
                np.asarray(list(d['alice_bases']), dtype=str),
                np.asarray(list(d['bob_bases']), dtype=str),
                _bits(d['bob_bits']))

    def keys_ok():
        d = raw('F', False)
        return (isinstance(d, dict) and set(d.keys()) == set(_PKEYS)
                and all(len(list(d[k])) == 600 for k in _PKEYS))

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

    def eve_unsifted():
        abit, abas, bbas, bbit = tr('E', True)
        m = abas != bbas
        return abs(float((abit[m] != bbit[m]).mean()) - 0.5) < 0.07

    def fresh_runs():
        a1 = _bits(raw('F', False)['alice_bits'])
        a2 = _bits(raw('F2', False)['alice_bits'])
        return not np.array_equal(a1, a2)

    tests = [
        ("epr_protocol(600, False) returns a dict with exactly the four "
         "transcript keys, each of length 600",
         keys_ok, _PHINT),
        ("bits are 0/1 ints and bases are '+'/'x' strings, the protocol's "
         "alphabets",
         alphabets_ok, _PHINT),
        ("the coins are fresh per pair: both basis lists contain both "
         "'+' and 'x'",
         fresh_coins,
         "a single shots=n run of ONE circuit freezes Alice's and Bob's "
         "coins for the whole session, every pair identical (NB20's trap, "
         "back for more). Each Bell pair must be its own shots=1 circuit "
         "with newly drawn np.random bases, that per-pair fresh randomness "
         "IS what stops a third party from predicting the sifted positions"),
        ("about half the positions are sifted: basis-match fraction "
         "0.5 ± 0.06",
         sift_frac,
         "Bob's coin is independent of Alice's, so their bases match half "
         "the time, §23.2's sifting keeps ~n/2 bits"),
        ("eve=False: on sifted positions Bob's bits equal Alice's EXACTLY, "
         "zero mismatches",
         no_eve_clean,
         "a shared basis means certain agreement (Exercise 23.2's 1.0), "
         "ANY sifted error without Eve is a circuit bug: check that both "
         "qubits get ry(-2·deg2rad(θ)) with the SAME sign, and that Alice "
         "is key[-1] and Bob key[-2] of the counts key"),
        ("eve=False: on basis-MISmatched positions, about half the bits "
         "disagree, the discarded half really was garbage",
         garbage_half,
         "mismatched dials sit 45° apart, and cos²(45°) = 1/2 (Exercise "
         "23.2), 0% disagreement here means Bob's measurement angle never "
         "actually differs from Alice's"),
        ("eve=True: sifted mismatch fraction 0.25 ± 0.05, the intercept-"
         "resend fingerprint",
         eve_rate,
         "Eve's sandwich on Bob's qubit, ry(-2·deg2rad(θe), 1), "
         "measure(1, 2), ry(+2·deg2rad(θe), 1), NO reset, with a fresh "
         "'+'/'x' coin per pair guesses wrong half the time, and each wrong "
         "guess flips half the sifted bits: 1/2 × 1/2 = 1/4, the same "
         "fingerprint BB84 showed in NB20"),
        ("eve=True: on basis-MISmatched positions about half disagree, "
         "Eve doesn't clean up the garbage either",
         eve_unsifted,
         "a 0.25 here is the clbit-order tell: the 'alice_bits' column is "
         "actually Eve's clbit c2 (key[0] of the 3-character key), Alice "
         "lives at key[-1], Bob at key[-2], counted from the END"),
        ("two eve=False runs differ in alice_bits, fresh randomness every "
         "session",
         fresh_runs,
         "each call must flip new coins and run new circuits: two identical "
         "600-bit transcripts have probability ~2^-600, a repeated key "
         "means cached randomness, and a reused key is exactly what module "
         "19's VENONA attack punishes"),
    ]
    _run(tests, "Exercise 23.3")


# ----------------------------------------------------------------------
def check23_4(chsh_correlation):
    """Exercise 23.4 - correlation E = P(agree) - P(disagree) =
    cos(2(theta_a - theta_b))."""
    _EHINT = ("same circuit as Exercise 23.2: Bell pair + "
              "ry(-2·deg2rad(θ)) on EACH qubit, but score it SIGNED: "
              "N_agree = counts '00'+'11', N_disagree = counts '01'+'10', "
              "return (N_agree - N_disagree) / shots, a float in [-1, 1]")

    def e(ta, tb):
        return float(chsh_correlation(ta, tb, 20000))

    tests = [
        ("(0, 0): E = +1.0, perfect agreement, maximal correlation",
         lambda: abs(e(0, 0) - 1.0) < 0.03, _EHINT),
        ("(0, 90): E = -1.0, perfect ANTI-agreement counts negatively",
         lambda: abs(e(0, 90) + 1.0) < 0.03,
         "rotating Bob's dial a full 90° swaps his outcome labels: every "
         "shot disagrees, and a SIGNED score must say -1, not 0, "
         "anti-loyalty is still loyalty, and E is the number that knows it"),
        ("(0, 45): E = 0.0, the coin-flip separation carries no "
         "correlation at all",
         lambda: abs(e(0, 45)) < 0.03, _EHINT),
        ("(0, 22.5): E = +0.7071, cos(45°), the first CHSH sample point",
         lambda: abs(e(0, 22.5) - _S2) < 0.03,
         "0.854 here is AGREEMENT, not correlation, Exercise 23.2's "
         "cos²(22.5°) in disguise. E = 2·agreement - 1: correlation is a "
         "SIGNED coin; did you subtract the disagreements?"),
        ("(0, 67.5): E = -0.7071, the one negative CHSH sample point",
         lambda: abs(e(0, 67.5) + _S2) < 0.03, _EHINT),
        ("(45, 22.5): E = +0.7071",
         lambda: abs(e(45, 22.5) - _S2) < 0.03, _EHINT),
        ("(45, 67.5): E = +0.7071, only the angle DIFFERENCE enters: "
         "cos(2·(-22.5°))",
         lambda: abs(e(45, 67.5) - _S2) < 0.03, _EHINT),
    ]
    _run(tests, "Exercise 23.4")


# ----------------------------------------------------------------------
def check23_5(chsh_S):
    """Exercise 23.5 - the CHSH witness: 2√2 for the Bell pair, √2 for
    plain |00> in the same harness."""
    _SHINT = ("S = E(a,b) - E(a,b') + E(a',b) + E(a',b') at a=0°, a'=45°, "
              "b=22.5°, b'=67.5°, exactly ONE minus sign, on the (a, b') = "
              "(0°, 67.5°) term: that E is the only NEGATIVE one, so "
              "subtracting it ADDS its magnitude and the four 0.707s stack "
              "to 2√2; put the minus anywhere else and terms cancel instead")
    _CHINT = ("entangled=False must omit ONLY the h and cx, plain |00> "
              "through the SAME rotations, measurements, and "
              "(N_agree - N_disagree)/shots formula; term by term E becomes "
              "cos2θa·cos2θb and the four terms sum to √2 ≈ 1.414")
    cache = {}

    def S(ent):
        if ent not in cache:
            cache[ent] = float(chsh_S(20000, entangled=ent))
        return cache[ent]

    tests = [
        ("entangled=True: S = 2.828 ± 0.06, the Bell pair scores 2√2",
         lambda: abs(S(True) - 2 * np.sqrt(2)) < 0.06, _SHINT),
        ("entangled=True: S > 2, the classical bound is VIOLATED, ~100σ "
         "beyond luck at these shots",
         lambda: S(True) > 2,
         _SHINT),
        ("entangled=False: S = 1.414 ± 0.06, plain |00> scores √2 in the "
         "very same harness",
         lambda: abs(S(False) - np.sqrt(2)) < 0.06, _CHINT),
        ("entangled=False: S ≤ 2, separable qubits respect Bell's "
         "inequality",
         lambda: S(False) <= 2,
         "if the unentangled state beats 2, the harness changed along with "
         "the state, the contrast only proves something when the ONLY "
         "difference is the missing h and cx"),
    ]
    _run(tests, "Exercise 23.5")


# ----------------------------------------------------------------------
def check23_6(e91_alarm):
    """Exercise 23.6 (finale) - the E91 alarm: Eve's measurement kills the
    CHSH violation."""
    _NHINT = ("eve=False is Exercise 23.5's entangled witness: four "
              "correlations at a=0°, a'=45°, b=22.5°, b'=67.5°, "
              "S = E(a,b) - E(a,b') + E(a',b) + E(a',b'), one minus sign, "
              "on the (a, b') term")
    _VHINT = ("an S still near 2.83 with eve=True means Eve never made it "
              "into the circuit: her sandwich, ry(-2·deg2rad(θe), 1), "
              "measure(1, 2) mid-circuit, ry(+2·deg2rad(θe), 1), no reset, "
              "must sit on BOB's qubit between the cx and the measurement "
              "rotations, with the shots split half at θe=0° and half at "
              "45° (her fresh fair coin, batched)")
    cache = {}

    def S(eve):
        if eve not in cache:
            cache[eve] = float(e91_alarm(20000, eve))
        return cache[eve]

    tests = [
        ("eve=False: S = 2.828 ± 0.06, untouched channel, full violation",
         lambda: abs(S(False) - 2 * np.sqrt(2)) < 0.06, _NHINT),
        ("eve=False: S > 2, the alarm reads 'quantum and untouched'",
         lambda: S(False) > 2, _NHINT),
        ("eve=True: S = 1.414 ± 0.06, Eve's measurement disentangles "
         "every pair she touches",
         lambda: abs(S(True) - np.sqrt(2)) < 0.06, _VHINT),
        ("eve=True: S < 2, the violation is GONE: Eve detected by qubits "
         "she never used as key material",
         lambda: S(True) < 2,
         "this is E91's whole payoff (§23.3): intercept-resend leaves only "
         "classical correlations, and classical correlations cannot beat "
         "2, if your S with Eve still does, her collapse isn't happening "
         "before the CHSH measurement rotations"),
    ]
    _run(tests, "Exercise 23.6 (finale)")
