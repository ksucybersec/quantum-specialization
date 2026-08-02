"""
Auto-checkers ("the referee") for Vibe Coding 24 - The Goldenberg-Vaidman
Protocol. Students run these to verify their AI-generated code. Each checker
prints pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds circuits and runs them on a
local AerSimulator. The path-qubit convention holds throughout: |a> (upper
arm) = |0>, |b> (lower arm) = |1>, so psi0 = |+>, psi1 = |->, a beamsplitter
is the h gate, and Bob's recombiner + detectors S1/S2 are h + measure.
Student numeric returns are normalized with float(...); tuple returns as
float pairs; bit sequences with list(...) / np.asarray(...). check24_4
computes agreement itself from the returned transcript, so any correct
protocol implementation passes regardless of how it is organized internally;
check24_6 reads the scoreboard dict with .get, so a missing protocol line
fails only its own tests.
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


def _pair(t):
    """Normalize a student (a, b) return to a pair of floats."""
    return float(t[0]), float(t[1])


# ----------------------------------------------------------------------
def check24_1(mz_transmit):
    """Exercise 24.1 - the Mach-Zehnder interferometer as a two-gate circuit."""
    _MHINT = ("QuantumCircuit(1, 1): qc.x(0) if bit == 1 (FIRST, the photon "
              "enters the arm named by the bit), then qc.h(0), Alice's "
              "beamsplitter; qc.h(0) once more ONLY if both_beamsplitters, "
              "Bob's recombiner; measure(0, 0); transpile + run on "
              "AerSimulator() with the given shots and return the fraction "
              "of outcomes ('0'->0, '1'->1) equal to Alice's bit, as a float")

    def f(bit, both):
        return float(mz_transmit(bit, both, 20000))

    tests = [
        ("returns a probability: 0 <= fraction <= 1 with and without Bob's "
         "beamsplitter",
         lambda: 0 <= f(0, True) <= 1 and 0 <= f(0, False) <= 1, _MHINT),
        ("(0, True): fraction 1.0, send psi0 and S1 fires, every single time",
         lambda: abs(f(0, True) - 1.0) < 0.005,
         "h then h = I, the Mach-Zehnder identity: with BOTH beamsplitters "
         "in place Bob reads Alice's bit with certainty. A 0.5 here means "
         "Bob's recombining h never made it into the circuit"),
        ("(1, True): fraction 1.0, send psi1 and S2 fires, every single time",
         lambda: abs(f(1, True) - 1.0) < 0.005,
         "the bit goes into the circuit BEFORE the beamsplitter, Alice "
         "encodes, THEN splits: x first, h second. Put the x AFTER the h and "
         "it acts on |+>, and x|+> = |+>, so 'bit 1' silently never enters "
         "the interferometer and Bob reads 0 where 1 was promised"),
        ("(0, False): about 0.5, one beamsplitter only: no interference, "
         "no message",
         lambda: abs(f(0, False) - 0.5) < 0.02,
         "without Bob's recombiner the photon is still split across both "
         "arms, and the detectors answer the which-path question with a "
         "coin. If this reads 1.0, the second h is being applied regardless "
         "of both_beamsplitters"),
        ("(1, False): about 0.5, psi1 is just as unreadable without "
         "recombination",
         lambda: abs(f(1, False) - 0.5) < 0.02, _MHINT),
    ]
    _run(tests, "Exercise 24.1")


# ----------------------------------------------------------------------
def check24_2(whole_state_eve):
    """Exercise 24.2 - whole-state Eve: orthogonal states are clonable."""
    _WHINT = ("QuantumCircuit(1, 2): Alice, x if bit == 1, then h; Eve's "
              "full readout, h (her recombiner), measure(0, 0), then h "
              "AGAIN (re-encode her outcome as psi_outcome); Bob, h, "
              "measure(0, 1). With 2 clbits the counts keys read 'b1 b0': "
              "Bob's bit is key[0], Eve's is key[1]. Return "
              "(eve_knowledge, bob_error) as floats")

    def pair(bit):
        return _pair(whole_state_eve(bit, 20000))

    tests = [
        ("returns a pair of probabilities: both entries in [0, 1] for "
         "both bits",
         lambda: all(0 <= v <= 1 for v in pair(0) + pair(1)), _WHINT),
        ("bit 0: eve_knowledge 1.0, Eve owns a Bob-decoder and psi0 ⊥ psi1",
         lambda: abs(pair(0)[0] - 1.0) < 0.005,
         "orthogonal states are perfectly distinguishable: Eve's h + "
         "measure IS Bob's decoder, so her outcome equals Alice's bit every "
         "time. A 0.5 here usually means the wrong key character, Eve's "
         "bit is key[1] of the 'b1 b0' counts key, Bob's is key[0]"),
        ("bit 1: eve_knowledge 1.0, the other orthogonal state, read just "
         "as perfectly",
         lambda: abs(pair(1)[0] - 1.0) < 0.005, _WHINT),
        ("bit 0: bob_error 0.0, Eve re-prepares perfectly and leaves no "
         "trace",
         lambda: abs(pair(0)[1]) < 0.005,
         "Eve must put the photon BACK into two arms, her h AFTER the "
         "measure rebuilds psi_outcome; without that re-encoding h she "
         "hands Bob a collapsed which-path state and his interferometer "
         "outputs a coin: knowledge still 1.0, but bob_error 0.5 where "
         "silence was promised"),
        ("bit 1: bob_error 0.0, the perfect crime, both bits",
         lambda: abs(pair(1)[1]) < 0.005,
         "three h's follow Alice's: Eve's decoder h, Eve's re-encoder h, "
         "Bob's decoder h, if bob_error reads 0.5, the re-encoder is the "
         "one missing"),
    ]
    _run(tests, "Exercise 24.2")


# ----------------------------------------------------------------------
def check24_3(single_arm_eve):
    """Exercise 24.3 - single-arm Eve: zero information, maximum disturbance."""
    _AHINT = ("QuantumCircuit(1, 2): Alice (x if bit == 1, then h; Eve) a "
              "BARE mid-circuit measure(0, 0): no h before, no h after, no "
              "reset (presence in an arm IS the standard basis of the path "
              "qubit); Bob, h, measure(0, 1). Counts keys read 'b1 b0': "
              "Bob = key[0], Eve = key[1]. Return "
              "(eve_found_in_b_fraction, bob_error) as floats")

    def pair(bit):
        return _pair(single_arm_eve(bit, 20000))

    tests = [
        ("returns a pair of probabilities: both entries in [0, 1] for "
         "both bits",
         lambda: all(0 <= v <= 1 for v in pair(0) + pair(1)), _AHINT),
        ("bit 0: Eve finds the photon in arm b about half the time",
         lambda: abs(pair(0)[0] - 0.5) < 0.02,
         "psi0 = (|a> + |b>)/sqrt(2): equal |amplitudes|^2 in both arms, so "
         "the presence question answers 'yes' half the time, a 0.0 here "
         "means Eve's measurement got h'ed into the psi basis (she does not "
         "HAVE the second arm a beamsplitter needs) or her outcome is being "
         "read from the wrong key character (Eve is key[1])"),
        ("bit 1: Eve finds the photon in arm b about half the time TOO, "
         "identical statistics, zero information",
         lambda: abs(pair(1)[0] - 0.5) < 0.02,
         "a 1.0 here is the fingerprint of h's around Eve's measurement, "
         "that is Exercise 24.2's whole-state Eve, physically impossible "
         "when she holds ONE arm: a basis rotation (beamsplitter) needs "
         "both. The bare measure asks only 'is the photon in arm b?', and "
         "psi1's minus sign changes no |amplitude|^2 (|-b|^2 = |b|^2, NB11 "
         "Ex 11.5): the answer is a coin for BOTH bits"),
        ("bit 0: bob_error about 0.5, her look destroyed the interference",
         lambda: abs(pair(0)[1] - 0.5) < 0.02,
         "the presence measurement collapses the photon into ONE arm, and a "
         "one-armed photon carries no phase for Bob's recombiner to read: "
         "his error hits 1/2. A 0.0 here means Eve's mid-circuit "
         "measurement is missing (or a reset snuck in after it, the "
         "collapsed qubit flying on to Bob IS the resend)"),
        ("bit 1: bob_error about 0.5, maximum disturbance, both bits",
         lambda: abs(pair(1)[1] - 0.5) < 0.02, _AHINT),
    ]
    _run(tests, "Exercise 24.3")


# ----------------------------------------------------------------------
_GVKEYS = ('alice_bits', 'bob_bits')


def check24_4(gv_protocol):
    """Exercise 24.4 - the assembled GV protocol: no sifting, loudest alarm."""
    _PHINT = ("return the dict {'alice_bits': ..., 'bob_bits': ...}, "
              "EXACTLY those two keys, each a list of n ints 0/1; one fresh "
              "np.random bit and one fresh shots=1 circuit per photon "
              "(Exercise 24.1's two-gate interferometer, with Exercise "
              "24.3's bare mid-circuit measurement inserted when eve=True)")
    cache = {}

    def raw(tag, eve):
        if tag not in cache:
            cache[tag] = gv_protocol(600, eve)
        return cache[tag]

    def tr(tag, eve):
        d = raw(tag, eve)
        return _bits(d['alice_bits']), _bits(d['bob_bits'])

    def keys_ok():
        d = raw('F', False)
        return (isinstance(d, dict) and set(d.keys()) == set(_GVKEYS)
                and all(len(list(d[k])) == 600 for k in _GVKEYS))

    def alphabets_ok():
        a, b = tr('F', False)
        return set(np.unique(a)) <= {0, 1} and set(np.unique(b)) <= {0, 1}

    def fresh_coins():
        a, _ = tr('F', False)
        return len(set(a.tolist())) == 2

    def no_eve_exact():
        a, b = tr('F', False)
        return int(np.sum(a != b)) == 0

    def eve_rate():
        a, b = tr('E', True)
        return abs(float((a != b).mean()) - 0.5) < 0.05

    def fresh_runs():
        a1, _ = tr('F', False)
        a2, _ = tr('F2', False)
        return not np.array_equal(a1, a2)

    tests = [
        ("gv_protocol(600, False) returns a dict with exactly the keys "
         "'alice_bits' and 'bob_bits', each of length 600",
         keys_ok, _PHINT),
        ("bits are 0/1 ints, psi0 and psi1, one per photon, nothing else",
         alphabets_ok, _PHINT),
        ("the coins are fresh per photon: alice_bits contains both 0 and 1",
         fresh_coins,
         "a single shots=n run of ONE circuit freezes Alice's bit for the "
         "whole session, every photon identical, a key of 600 copies of "
         "one coin. Each photon must be its own shots=1 circuit run with a "
         "newly drawn np.random bit (that per-photon fresh randomness IS "
         "the protocol's timeline)"),
        ("eve=False: bob_bits equal alice_bits EXACTLY, no bases, no "
         "sifting, every photon a key bit",
         no_eve_exact,
         "with no eavesdropper the Mach-Zehnder identity h·h = I makes "
         "every bit certain (Exercise 24.1), ANY disagreement is a circuit "
         "bug: check the x-before-h order, Bob's recombining h, and which "
         "character of the counts key you call Bob's bit (key[0] when "
         "there are two clbits, the only character with one)"),
        ("eve=True: mismatch fraction 0.5 ± 0.05, the loudest "
         "eavesdropping fingerprint in the course",
         eve_rate,
         "the single-arm Eve of Exercise 24.3 wrecks HALF of all key bits "
         "(vs BB84's 1/4 and B92's 1/3). Each photon needs its OWN bare "
         "mid-circuit measurement in its own shots=1 circuit, one shared "
         "circuit would collapse once for all shots, with no h's around "
         "it and no reset after it"),
        ("two eve=False runs differ in alice_bits, fresh randomness every "
         "session",
         fresh_runs,
         "each call must flip new coins and run new circuits: two "
         "identical 600-bit keys have probability 2^-600, a repeated key "
         "means cached randomness, and a reused key is exactly what module "
         "19's VENONA attack punishes"),
    ]
    _run(tests, "Exercise 24.4")


# ----------------------------------------------------------------------
def check24_5(timing_attack):
    """Exercise 24.5 - the fake-packet attack: what the timing secret buys."""
    _THINT = ("eve_knows_timing=True → EXACTLY Exercise 24.2's whole-state "
              "circuit (h, measure(0, 0), re-encoding h); False → EXACTLY "
              "Exercise 24.3's single-arm circuit (bare measure(0, 0), no "
              "h's, no reset). Both: Alice = x-if-bit then h; Bob = h then "
              "measure(0, 1); Bob = key[0], Eve = key[1]. Return "
              "(eve_knowledge, bob_error) as floats, in the False branch "
              "eve_knowledge scores her presence outcome against the bit")

    def pair(bit, knows):
        return _pair(timing_attack(bit, knows, 20000))

    tests = [
        ("returns a pair of probabilities in [0, 1] for both branches",
         lambda: all(0 <= v <= 1 for v in pair(0, True) + pair(0, False)),
         _THINT),
        ("(0, True): eve_knowledge 1.0, knowing t_s reassembles both arms "
         "for her",
         lambda: abs(pair(0, True)[0] - 1.0) < 0.005,
         "the True branch IS Exercise 24.2's whole-state circuit: decoder "
         "h, measure, re-encoder h. A 0.5 here (with 0.5 error) is the "
         "fingerprint of SWAPPED branches, the timing-savvy Eve is being "
         "given the single-arm circuit"),
        ("(0, True): bob_error 0.0, the perfect crime, resurrected",
         lambda: abs(pair(0, True)[1]) < 0.005,
         "a 0.5 here with knowledge 1.0 means the re-encoding h is missing "
         "from the True branch (Exercise 24.2's trap, again)"),
        ("(1, True): (1.0, 0.0), perfect on both bits",
         lambda: (abs(pair(1, True)[0] - 1.0) < 0.005
                  and abs(pair(1, True)[1]) < 0.005), _THINT),
        ("(0, False): about (0.5, 0.5), random t_s demotes her to the "
         "one-armed coin",
         lambda: (abs(pair(0, False)[0] - 0.5) < 0.02
                  and abs(pair(0, False)[1] - 0.5) < 0.02),
         "the False branch IS Exercise 24.3's single-arm circuit, and "
         "eve_knowledge honestly scores her presence outcome against the "
         "bit: a coin, the best she can do. A (1.0, 0.0) here means the "
         "branches are swapped"),
        ("(1, False): about (0.5, 0.5), blind and destructive on both bits",
         lambda: (abs(pair(1, False)[0] - 0.5) < 0.02
                  and abs(pair(1, False)[1] - 0.5) < 0.02), _THINT),
    ]
    _run(tests, "Exercise 24.5")


# ----------------------------------------------------------------------
def check24_6(protocol_scoreboard):
    """Exercise 24.6 (finale) - four protocols, one Eve, one scoreboard."""
    _SBHINT = ("return the dict {'bb84': (key_rate, eve_error), 'b92': "
               "(...), 'three_stage': (...), 'gv': (...)}, EXACTLY those "
               "four keys, each value a (key_rate, eve_error) pair of "
               "floats measured from n-photon single-shot runs: key_rate "
               "from a run WITHOUT Eve, eve_error on the usable bits of a "
               "run WITH the intercept-resend Eve")
    cache = {}

    def sb():
        if 'd' not in cache:
            cache['d'] = protocol_scoreboard(800)
        return cache['d']

    def val(name, idx):
        return float(sb().get(name)[idx])

    tests = [
        ("protocol_scoreboard(800) returns a dict",
         lambda: isinstance(sb(), dict), _SBHINT),
        ("'bb84' key_rate about 0.5, sifting keeps the matched-basis half",
         lambda: abs(val('bb84', 0) - 0.5) < 0.05, _SBHINT),
        ("'bb84' eve_error about 0.25, the intercept-resend fingerprint, "
         "on SIFTED bits",
         lambda: abs(val('bb84', 1) - 0.25) < 0.05,
         "the 1/4 lives on the SIFTED bits only. A reading near 0.375 is "
         "the all-bits census: half the positions are basis-mismatched "
         "garbage erring at 1/2, and averaging them in gives "
         "1/2·1/4 + 1/2·1/2 = 3/8, sift first (keep only matched "
         "Alice/Bob bases), then count errors"),
        ("'b92' key_rate about 0.25, only the conclusive quarter survives",
         lambda: abs(val('b92', 0) - 0.25) < 0.05,
         "B92's usable bits are Bob's outcome-1 shots: '1' in the standard "
         "basis convicts |+> (bit 1), '1' in the Hadamard basis (|->) "
         "convicts |0> (bit 0), a quarter of the traffic without Eve. " +
         _SBHINT),
        ("'b92' eve_error about 1/3, the leaner protocol's alarm",
         lambda: abs(val('b92', 1) - 1 / 3) < 0.05,
         "intercept-resend Eve (h-measure-h sandwich in a random basis, no "
         "reset) puts errors on ONE THIRD of the conclusive bits, score "
         "only the conclusive ones. " + _SBHINT),
        ("'three_stage' key_rate 1.0, no sifting, every photon a key bit",
         lambda: abs(val('three_stage', 0) - 1.0) < 0.05, _SBHINT),
        ("'three_stage' eve_error about 0.25, random rotations average "
         "her out",
         lambda: abs(val('three_stage', 1) - 0.25) < 0.05,
         "Eve's standard-basis intercept on the once-rotated state errs at "
         "sin^2(a)/2, which averages to 1/4 over the random angle a, the "
         "circuit is x-if-bit, ry(a), [Eve's bare measure], ry(b), ry(-a), "
         "ry(-b), measure. " + _SBHINT),
        ("'gv' key_rate 1.0, no bases, no sifting (reuse gv_protocol)",
         lambda: abs(val('gv', 0) - 1.0) < 0.05, _SBHINT),
        ("'gv' eve_error about 0.5, the loudest alarm on the board",
         lambda: abs(val('gv', 1) - 0.5) < 0.05,
         "the single-arm Eve of Exercise 24.3 wrecks half of ALL bits, if "
         "this reads near 0, her bare mid-circuit measurement is missing "
         "(or has h's around it, which is Exercise 24.2's impossible "
         "access). " + _SBHINT),
    ]
    _run(tests, "Exercise 24.6 (finale)")
