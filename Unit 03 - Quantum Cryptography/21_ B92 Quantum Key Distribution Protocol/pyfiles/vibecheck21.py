"""
Auto-checkers ("the referee") for Vibe Coding 21 - B92 Quantum Key
Distribution. Students run these to verify their AI-generated code. Each
checker prints pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds circuits and runs them on a
local AerSimulator. Tuple returns are normalized with tuple()/float(...);
dict returns are read with .get so a missing key earns a hint instead of a
crash. The protocol-level functions (Exercises 21.4-21.6) run hundreds of
single-shot circuits per call, so each checker calls them sparingly and
reuses the results across its tests.
"""
import numpy as np

_S2 = 1 / np.sqrt(2)
_KET0 = np.array([1, 0], dtype=complex)
_KET1 = np.array([0, 1], dtype=complex)
_PLUS = np.array([_S2, _S2], dtype=complex)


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


def _pair(x):
    """Normalize a (conclusive_rate, error_rate) return to two floats.
    Accepts tuples, lists, and NumPy sequences alike."""
    t = tuple(x)
    return float(t[0]), float(t[1])


def _memo(cache, key, fn):
    """Call fn once per key and reuse the result, the protocol functions run
    hundreds of single-shot circuits, so the referee runs them sparingly."""
    if key not in cache:
        cache[key] = fn()
    return cache[key]


# ----------------------------------------------------------------------
def check21_1(conclusive_fraction):
    """Exercise 21.1 - each B92 state in each basis: which detector can fire."""
    _CHINT = ("QuantumCircuit(1, 1): bit 1 -> ry(2 * np.deg2rad(45), 0), bit 0 "
              "-> nothing (|0> IS the 0-degree photon); bob_basis 'x' -> h "
              "before the measure; measure(0, 0); transpile + run on "
              "AerSimulator() and return counts.get('1', 0) / shots, outcome "
              "'1' is the CONCLUSIVE outcome in both bases")

    def frac(bit, basis, shots=20000):
        return float(conclusive_fraction(bit, basis, shots))

    tests = [
        ("returns a probability: 0 <= fraction <= 1 for both states",
         lambda: 0 <= frac(0, 'x', 2000) <= 1 and 0 <= frac(1, '+', 2000) <= 1,
         _CHINT),
        ("(0, '+') = 0.000 exactly, a → photon can NEVER read ↑",
         lambda: abs(frac(0, '+')) < 0.005,
         "|0> measured in the '+' basis reads '0' on every shot. If you got "
         "1.0 here, your code treats outcome '0' as conclusive, the design "
         "is the other way around: '1' is the outcome that is IMPOSSIBLE for "
         "one of the two B92 states, and that impossibility is exactly what "
         "makes it conclusive (§21.3)"),
        ("(1, 'x') = 0.000 exactly, an ↗ photon can NEVER read ↖",
         lambda: abs(frac(1, 'x')) < 0.005,
         "if this reads about 0.15 instead of 0, the factor of 2 went "
         "missing: ry(theta) rotates the polarization by theta/2, so the "
         "45-degree photon needs ry(2 * np.deg2rad(45)), with "
         "ry(np.deg2rad(45)) Alice sends a 22.5-degree photon and the "
         "protocol's load-bearing zero breaks (NB20 Exercise 20.1's trap)"),
        ("(0, 'x') is about 0.5, → reads ↖ half the time: conclusive bit 0",
         lambda: abs(frac(0, 'x') - 0.5) < 0.02,
         "the 'x' decode is h then measure: h maps |−> to |1>, and ↖ IS |−> "
         ", so counts.get('1', 0) / shots is the ↖ fraction, and the → "
         "photon lands there exactly half the time"),
        ("(1, '+') is about 0.5, ↗ reads ↑ half the time: conclusive bit 1",
         lambda: abs(frac(1, '+') - 0.5) < 0.02,
         "|+> measured directly in the '+' basis gives '1' (that IS ↑) with "
         "probability 1/2, if you see about 0.15, the ry factor of 2 is "
         "missing and Alice is sending a 22.5-degree photon instead of ↗"),
    ]
    _run(tests, "Exercise 21.1")


# ----------------------------------------------------------------------
def check21_2(b92_qubit):
    """Exercise 21.2 - Bob's fair basis coin: conclusive is rare and correct."""
    _QHINT = ("split the shots: half with the '+' decode (measure directly), "
              "half with the 'x' decode (h then measure), statistically "
              "identical to a per-shot coin; outcome '1' is conclusive and "
              "decodes as bit 1 in '+', bit 0 in 'x'; conclusive_rate = "
              "conclusive / ALL shots, error_rate = wrong conclusive bits / "
              "CONCLUSIVE shots (0.0 if none are conclusive)")
    cache = {}

    def q(bit):
        return _memo(cache, bit, lambda: _pair(b92_qubit(bit, 20000)))

    tests = [
        ("returns a (conclusive_rate, error_rate) pair of floats in [0, 1]",
         lambda: all(0 <= v <= 1 for v in q(0) + q(1)), _QHINT),
        ("b92_qubit(0, 20000): conclusive rate about 0.25",
         lambda: abs(q(0)[0] - 0.25) < 0.02,
         "per photon: only ONE of Bob's bases can fire for each state ('x' "
         "for bit 0), he picks it with probability 1/2, and its conclusive "
         "outcome fires with probability 1/2, 1/4 overall. A rate near 0.75 "
         "means outcome '0' was counted as conclusive; near 0.5 means only "
         "one basis was ever run"),
        ("b92_qubit(0, 20000): error rate 0.0, conclusive means CORRECT",
         lambda: abs(q(0)[1]) < 0.005,
         "with no Eve, every conclusive bit equals Alice's bit (§21.4), and "
         "check the denominator: errors divide by the CONCLUSIVE count, not "
         "all shots. Both read 0.0 today, but a shots denominator would "
         "quietly report Eve's 1/3 as 1/8 in Exercise 21.3"),
        ("b92_qubit(1, 20000): conclusive rate about 0.25",
         lambda: abs(q(1)[0] - 0.25) < 0.02,
         "bit 1 mirrors bit 0: the ↗ photon is conclusive only via ↑ in the "
         "'+' basis, if bit 1's rate is far from bit 0's, check the ry "
         "factor of 2 (about 0.15 is the 22.5-degree fingerprint)"),
        ("b92_qubit(1, 20000): error rate 0.0",
         lambda: abs(q(1)[1]) < 0.005,
         "a conclusive '1' in the 'x' half decodes as bit 0, if bit 1 shows "
         "errors, the decode map ( '+' -> 1, 'x' -> 0 ) is flipped"),
    ]
    _run(tests, "Exercise 21.2")


# ----------------------------------------------------------------------
def check21_3(b92_intercept):
    """Exercise 21.3 - intercept-resend per configuration: forged certainty."""
    _IHINT = ("QuantumCircuit(1, 2): Alice (bit 1 -> ry(2 * np.deg2rad(45), 0)); "
              "Eve mid-circuit in eve_basis ('x': h, measure(0, 0), h again, "
              "BOTH h's; '+': just measure(0, 0); never reset); Bob (bob_basis "
              "'x' -> h) then measure(0, 1); counts keys read 'b1 b0', so "
              "Bob's bit is the FIRST character; conclusive = Bob reads '1'; "
              "error over CONCLUSIVE shots only")
    cache = {}

    def cfg(bit, eb, bb):
        return _memo(cache, (bit, eb, bb),
                     lambda: _pair(b92_intercept(bit, eb, bb, 20000)))

    tests = [
        ("returns a (conclusive_rate, error_rate) pair of floats in [0, 1]",
         lambda: all(0 <= v <= 1 for v in cfg(0, '+', 'x')), _IHINT),
        ("(0, '+', '+') -> conclusive 0.000, right-basis Eve passes → on "
         "untouched; Bob's ↑ stays impossible",
         lambda: abs(cfg(0, '+', '+')[0]) < 0.005, _IHINT),
        ("(1, 'x', 'x') -> conclusive 0.000, the other silent configuration",
         lambda: abs(cfg(1, 'x', 'x')[0]) < 0.005,
         "if this reads about 0.5, Eve's 'x' sandwich is missing its second "
         "h: h, measure, h, the first h rotates her basis into place, the "
         "second rotates her collapsed state BACK, so the ↗ photon she "
         "measured travels on to Bob as ↗ and not as a standard-basis state"),
        ("(0, '+', 'x') -> (0.5, 0.0), Eve in the right basis is invisible",
         lambda: abs(cfg(0, '+', 'x')[0] - 0.5) < 0.02
                 and abs(cfg(0, '+', 'x')[1]) < 0.01, _IHINT),
        ("(1, 'x', '+') -> (0.5, 0.0)",
         lambda: abs(cfg(1, 'x', '+')[0] - 0.5) < 0.02
                 and abs(cfg(1, 'x', '+')[1]) < 0.01,
         "a conclusive rate of 0.0 here usually means the wrong key "
         "character: with two clbits, get_counts keys read 'b1 b0', Bob's "
         "clbit 1 is the FIRST character key[0]; key[1] is Eve's private "
         "record, not Bob's detector"),
        ("(0, 'x', 'x') -> (0.5, 0.0), wrong-basis Eve, yet Bob's conclusive "
         "detector still fires only correctly",
         lambda: abs(cfg(0, 'x', 'x')[0] - 0.5) < 0.02
                 and abs(cfg(0, 'x', 'x')[1]) < 0.01,
         "Eve's ✖ measurement collapses → to ↗ (never conclusive in ✖) or ↖ "
         "(always conclusive, and correct: ↖ decodes as bit 0), half of all "
         "shots conclusive, zero errors, exactly as if she weren't there"),
        ("(1, '+', '+') -> (0.5, 0.0)",
         lambda: abs(cfg(1, '+', '+')[0] - 0.5) < 0.02
                 and abs(cfg(1, '+', '+')[1]) < 0.01,
         "if the conclusive rate is 0.0 here, look for a reset after Eve's "
         "measurement, there must be none: the collapsed qubit travelling "
         "on to Bob IS the resend"),
        ("(0, 'x', '+') -> (0.5, 1.0), THE FORGERY: every conclusive shot "
         "is wrong",
         lambda: abs(cfg(0, 'x', '+')[0] - 0.5) < 0.02
                 and abs(cfg(0, 'x', '+')[1] - 1.0) < 0.01,
         "Eve's ✖ collapse turns → into ↗ or ↖, and EITHER fires Bob's "
         "'impossible' ↑ half the time, conclusive bit 1, but Alice sent 0: "
         "false certainty, 100% error. If your error reads about 0.5 instead "
         "of 1.0, you normalized by ALL shots, divide by the CONCLUSIVE "
         "count only"),
        ("(1, '+', 'x') -> (0.5, 1.0), the mirror forgery",
         lambda: abs(cfg(1, '+', 'x')[0] - 0.5) < 0.02
                 and abs(cfg(1, '+', 'x')[1] - 1.0) < 0.01,
         "Eve's ✚ collapse of ↗ makes Bob's ↖ detector fire half the time, "
         "conclusive bit 0 against Alice's bit 1, every single time; the "
         "impossibility Eve destroyed is the one Bob's certainty relied on"),
    ]
    _run(tests, "Exercise 21.3")


# ----------------------------------------------------------------------
def check21_4(b92_protocol):
    """Exercise 21.4 - the full protocol: both fingerprints at n = 800."""
    _PHINT = ("return {'alice_bits': [...], 'bob_bases': [...], 'bob_bits': "
              "[...]}, three lists of length n; per photon: fresh np.random "
              "coins, one shots=1 circuit, Bob's outcome = FIRST character of "
              "the counts key; '1' decodes as bit 1 in '+' / bit 0 in 'x', "
              "'0' -> None (inconclusive)")
    KEYS = {'alice_bits', 'bob_bases', 'bob_bits'}
    cache = {}

    def run(tag, eve):
        return _memo(cache, tag, lambda: b92_protocol(800, eve))

    def L(r, k):
        return list(r.get(k))

    def lists(r):
        return L(r, 'alice_bits'), L(r, 'bob_bases'), L(r, 'bob_bits')

    def conc_idx(r):
        return [i for i, b in enumerate(L(r, 'bob_bits')) if b is not None]

    def agreement_exact():
        r = run('A', False)
        a, _, b = lists(r)
        idx = conc_idx(r)
        return len(idx) > 0 and all(int(b[i]) == int(a[i]) for i in idx)

    def eve_error():
        r = run('E', True)
        a, _, b = lists(r)
        idx = conc_idx(r)
        if not idx:
            return False
        err = sum(int(b[i]) != int(a[i]) for i in idx) / len(idx)
        # n=800 -> only ~300 conclusive samples feed this ratio, so a +/-0.05
        # tolerance false-fails a fully correct implementation ~7% of the time
        # (measured via 300k-trial Monte Carlo); +/-0.07 brings that under ~1%
        # while still catching a genuinely wrong (e.g. 1/8-normalized) error rate
        return abs(err - 1 / 3) < 0.07

    def inconclusive_balance():
        r = run('A', False)
        a, _, b = lists(r)
        inc = [int(a[i]) for i, bb in enumerate(b) if bb is None]
        return len(inc) > 0 and abs(np.mean(inc) - 0.5) < 0.06

    tests = [
        ("returns a dict with EXACTLY the keys 'alice_bits', 'bob_bases', "
         "'bob_bits'",
         lambda: set(run('A', False).keys()) == KEYS,
         "no 'alice_bases' and no Eve keys: Alice has no basis coin in B92, "
         "she owns two states, not four, and Eve's per-photon basis (when "
         "eve=True) stays internal to the function; that asymmetry with BB84 "
         "is the point"),
        ("all three lists have length n = 800, one entry per photon",
         lambda: all(len(x) == 800 for x in lists(run('A', False))), _PHINT),
        ("alphabets: alice_bits are 0/1, bob_bases are '+'/'x', bob_bits are "
         "0/1/None",
         lambda: (set(map(int, L(run('A', False), 'alice_bits'))) <= {0, 1}
                  and set(map(str, L(run('A', False), 'bob_bases'))) <= {'+', 'x'}
                  and all(b is None or int(b) in (0, 1)
                          for b in L(run('A', False), 'bob_bits'))),
         "inconclusive photons must be recorded as None, NOT 0, a 0 is a "
         "conclusive key bit, None is an absence; bases are the strings '+' "
         "and 'x', bits plain ints"),
        ("eve=False: conclusive fraction about 0.25",
         lambda: abs(len(conc_idx(run('A', False))) / 800 - 0.25) < 0.04,
         "each photon is conclusive with probability 1/4 (Exercise 21.2). A "
         "fraction near 1.0 means inconclusive photons were written as 0 "
         "instead of None, silently claiming a key bit for three quarters "
         "of the traffic; near 0.75 means outcome '0' was read as conclusive"),
        ("eve=False: EVERY conclusive bit equals Alice's bit, conclusive "
         "means correct, exactly",
         agreement_exact,
         "with no Eve the conclusive positions must agree with alice_bits "
         "with NO exceptions (§21.4): '1' in basis '+' decodes as bit 1, '1' "
         "in basis 'x' as bit 0, a single mismatch means the decode map is "
         "flipped or the wrong counts-key character was read"),
        ("two eve=False runs draw fresh coins, alice_bits AND bob_bases "
         "both differ",
         lambda: (L(run('A', False), 'alice_bits') != L(run('B', False), 'alice_bits')
                  and L(run('A', False), 'bob_bases') != L(run('B', False), 'bob_bases')),
         "draw every coin with np.random INSIDE the per-photon loop, fresh "
         "on every call, coins hoisted out of the loop (or cached between "
         "calls) freeze the protocol into replaying one transcript (NB20 "
         "Exercise 20.4's trap)"),
        ("eve=True: conclusive fraction about 0.375, Eve INFLATES the "
         "conclusive rate",
         lambda: abs(len(conc_idx(run('E', True))) / 800 - 0.375) < 0.04,
         "Eve's fingerprint number two: her collapses make Bob's 'impossible' "
         "detectors fire, lifting P(conclusive) from 1/4 to 3/8, if your "
         "rate stayed at 1/4, the eve flag never reaches the circuit"),
        ("eve=True: error among conclusive bits about 1/3",
         lambda: eve_error(),
         "compare bob_bits to alice_bits at the CONCLUSIVE positions of the "
         "same run and divide by the conclusive count, Exercise 21.3's "
         "aggregate: error mass 1/8 over conclusive mass 3/8 = 1/3; dividing "
         "by n instead reads ~1/8"),
        ("eve=False: Alice's bits at the INCONCLUSIVE positions are ~50/50, "
         "the sifting announcement leaks nothing",
         inconclusive_balance,
         "P(inconclusive | bit 0) = P(inconclusive | bit 1) = 3/4, so "
         "inconclusiveness carries no information about the bit, Bob can "
         "announce his conclusive indices in the clear (§21.4)"),
    ]
    _run(tests, "Exercise 21.4")


# ----------------------------------------------------------------------
def check21_5(eve_signatures):
    """Exercise 21.5 - both fingerprints side by side, one evidence triple."""
    _SHINT = ("reuse b92_protocol from Exercise 21.4: one eve=False run and "
              "one eve=True run of n photons; return {'conclusive_no_eve': "
              "..., 'conclusive_eve': ..., 'error_eve': ...}, error_eve "
              "compares the eve=True run's conclusive bob_bits against ITS "
              "OWN alice_bits, over its conclusive count")
    KEYS = {'conclusive_no_eve', 'conclusive_eve', 'error_eve'}
    cache = {}

    def sig():
        return _memo(cache, 's', lambda: eve_signatures(2000))

    def val(k):
        return float(sig().get(k))

    tests = [
        ("returns a dict with EXACTLY the keys 'conclusive_no_eve', "
         "'conclusive_eve', 'error_eve'",
         lambda: set(sig().keys()) == KEYS,
         "the evidence triple, nothing else: the two conclusive fractions "
         "and the with-Eve error rate among conclusive bits"),
        ("conclusive_no_eve is about 0.25",
         lambda: abs(val('conclusive_no_eve') - 0.25) < 0.03, _SHINT),
        ("conclusive_eve is about 0.375, fingerprint two, no bit comparison "
         "needed",
         lambda: abs(val('conclusive_eve') - 0.375) < 0.03,
         "Eve inflates the conclusive rate itself (1/4 -> 3/8): Bob can grow "
         "suspicious from his own traffic statistics before a single bit is "
         "compared, BB84 has no analog (its sift rate is Eve-independent)"),
        ("error_eve is about 1/3, fingerprint one",
         lambda: abs(val('error_eve') - 1 / 3) < 0.04,
         "compute the error against ALICE's bits at the conclusive positions "
         "of the SAME eve=True run, a comparison across two different runs "
         "is meaningless (the coins differ), and the denominator is the "
         "conclusive count, not n"),
        ("the fingerprints separate: conclusive_eve - conclusive_no_eve > 0.06",
         lambda: val('conclusive_eve') - val('conclusive_no_eve') > 0.06,
         "if the two conclusive fractions match, the eve flag is not "
         "reaching b92_protocol, the whole point of the triple is the gap"),
    ]
    _run(tests, "Exercise 21.5")


# ----------------------------------------------------------------------
def check21_6(partial_eve):
    """Exercise 21.6 (finale) - the cautious eavesdropper, f at a time."""
    _FHINT = ("like b92_protocol(n, True), but per photon Eve intercepts only "
              "when np.random.random() < f, a fresh classical coin per "
              "photon; return (conclusive / n, wrong_conclusive / conclusive) "
              "with error 0.0 if nothing is conclusive; error compares "
              "conclusive bits to Alice's bits of the same run")
    cache = {}

    def pe(f):
        return _memo(cache, f, lambda: _pair(partial_eve(4000, f)))

    tests = [
        ("returns a (conclusive_rate, error_rate) pair of floats in [0, 1]",
         lambda: all(0 <= v <= 1 for v in pe(0.5)), _FHINT),
        ("f = 0.0 -> conclusive about 0.25 and error 0.0, no interception "
         "is plain B92",
         lambda: abs(pe(0.0)[0] - 0.25) < 0.03 and pe(0.0)[1] < 0.01,
         "if f = 0.0 still shows Eve's numbers (0.375, 1/3), the intercept "
         "coin is ignoring f, np.random.random() < f must gate her "
         "sandwich photon by photon, and at f = 0 it never fires"),
        ("f = 1.0 -> conclusive about 0.375, full interception reproduces "
         "Exercise 21.4's Eve",
         lambda: abs(pe(1.0)[0] - 0.375) < 0.03, _FHINT),
        ("f = 1.0 -> error about 1/3",
         lambda: abs(pe(1.0)[1] - 1 / 3) < 0.05,
         "at f = 1 every photon is intercepted: error f/(2+f) = 1/3 among "
         "conclusive bits, if you read about 1/8, the error was normalized "
         "by all n instead of the conclusive count"),
        ("f = 0.5 -> conclusive about 0.3125, the diluted fingerprint "
         "1/4 + f/8",
         lambda: abs(pe(0.5)[0] - 0.3125) < 0.03,
         "mixture algebra: (1-f)/4 from untouched photons + f * 3/8 from "
         "intercepted ones = 1/4 + f/8 = 0.3125 at f = 0.5, a flat 0.25 or "
         "0.375 means the f coin is stuck"),
        ("f = 0.5 -> error about 0.2, f/(2 + f)",
         lambda: abs(pe(0.5)[1] - 0.2) < 0.04,
         "error mass f/8 over conclusive mass 1/4 + f/8 gives f/(2+f): "
         "0.2 at f = 0.5, Eve's corruption dilutes exactly in proportion "
         "to how much she intercepted"),
        ("both fingerprints grow with f: conclusive and error strictly "
         "ordered across f = 0, 0.5, 1",
         lambda: (pe(0.0)[0] < pe(0.5)[0] < pe(1.0)[0]
                  and pe(0.0)[1] < pe(0.5)[1] < pe(1.0)[1]),
         "a more aggressive Eve leaves more evidence on BOTH channels, if "
         "either sequence is flat, the intercept probability is not actually "
         "following f"),
    ]
    _run(tests, "Exercise 21.6 (finale)")
