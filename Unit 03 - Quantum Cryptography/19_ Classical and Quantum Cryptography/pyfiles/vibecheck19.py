"""
Auto-checkers ("the referee") for Vibe Coding 19 - Classical and Quantum
Cryptography. Students run these to verify their AI-generated code. Each
checker prints pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade (from Exercise 19.3 on) builds circuits
and runs them on a local AerSimulator. Exercises 19.1-19.2 are deliberately
classical and need nothing but Python and NumPy on both sides. Student state
returns are normalized with np.asarray(...), numeric returns with float(...) /
int(...); bit sequences are normalized WITHOUT a silent mod-2 (so a stray 2,
the +-instead-of-XOR fingerprint, survives long enough to be caught and
named); counts dictionaries may use str or int keys and may omit outcomes that
never occurred.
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


def _bits(x):
    """Normalize a bit sequence to a flat int array. Deliberately NO mod-2:
    a stray 2 (the +-instead-of-XOR fingerprint) must survive normalization
    so a dedicated test can catch it and name the crime."""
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
def check19_1(otp_encrypt, otp_decrypt):
    """Exercise 19.1 - one-time pad: perfect secrecy, and the reuse leak."""
    p8 = [1, 1, 0, 0, 1, 0, 1, 0]
    k8 = [0, 1, 0, 1, 1, 1, 0, 0]
    p1 = [1, 0, 1, 1, 0, 1]
    p2 = [0, 0, 1, 0, 1, 1]
    kre = [1, 1, 0, 1, 0, 0]

    def reuse_leak():
        c1 = _bits(otp_encrypt(p1, kre))
        c2 = _bits(otp_encrypt(p2, kre))
        return np.array_equal(np.bitwise_xor(c1 % 2, c2 % 2),
                              np.bitwise_xor(np.array(p1), np.array(p2)))

    tests = [
        ("otp_encrypt([1,0,1,1], [0,1,1,0]) = [1,1,0,1], the Vernam cipher, "
         "bit by bit",
         lambda: np.array_equal(_bits(otp_encrypt([1, 0, 1, 1], [0, 1, 1, 0])),
                                [1, 1, 0, 1]),
         "cipher bit = plaintext bit XOR key bit, np.bitwise_xor(p, k), or "
         "(p + k) % 2"),
        ("every cipher bit is 0 or 1, the pad outputs BITS",
         lambda: set(np.unique(_bits(otp_encrypt([1, 1, 1, 0],
                                                 [1, 1, 0, 0])))) <= {0, 1},
         "found a 2 in your cipher, XOR is addition MOD 2: use np.bitwise_xor "
         "or (p + k) % 2. Plain + is not encryption: a '2' tells the "
         "eavesdropper both the plaintext bit and the key bit were 1"),
        ("roundtrip: otp_decrypt(otp_encrypt(p, k), k) == p, the message "
         "comes back",
         lambda: np.array_equal(
             _bits(otp_decrypt(_bits(otp_encrypt(p8, k8)), k8)), p8),
         "XOR with the same key twice is the identity, decryption must undo "
         "encryption exactly, or the pad destroys the very message it protects"),
        ("otp_encrypt and otp_decrypt are the SAME operation (XOR is "
         "self-inverse)",
         lambda: np.array_equal(_bits(otp_encrypt(p8, k8)),
                                _bits(otp_decrypt(p8, k8))),
         "the one-time pad has no separate decryption algorithm: applying the "
         "key is its own inverse, that symmetry is the whole design"),
        ("all-zero key: cipher == plaintext, a lazy key encrypts nothing",
         lambda: np.array_equal(_bits(otp_encrypt(p8, [0] * 8)), p8),
         "XOR with 0 is the identity, so a key of zeros ships the plaintext in "
         "the clear, this is WHY perfect secrecy demands a RANDOM, uniform key"),
        ("key reuse leaks: xor(c1, c2) == xor(p1, p2), the key drops out "
         "(VENONA)",
         reuse_leak,
         "this is a FEATURE of XOR to witness, not a bug to fix: encrypt two "
         "plaintexts with the SAME key and c1 XOR c2 = p1 XOR p2, the key "
         "cancels, and Shannon's perfect secrecy dies the moment a pad is "
         "used twice"),
    ]
    _run(tests, "Exercise 19.1")


# ----------------------------------------------------------------------
def check19_2(factor, trapdoor_recover):
    """Exercise 19.2 - factoring vs the trapdoor: RSA's security asymmetry."""
    _FHINT = ("trial division: test candidate divisors d = 2, 3, 4, ... up to "
              "sqrt(n); the FIRST divisor found is the smallest prime factor "
              "p, and q = n // d. Return (p, q, trials) with p <= q, smallest "
              "factor FIRST, or the trapdoor bookkeeping downstream breaks")

    def f(n):
        r = factor(n)
        return int(r[0]), int(r[1]), int(r[2])

    def pq(n, p, q):
        got = f(n)
        return got[0] == p and got[1] == q

    tests = [
        ("factor(15) = (3, 5, ...), smallest factor first, p * q == n",
         lambda: pq(15, 3, 5), _FHINT),
        ("factor(3127) = (53, 59, ...), a toy RSA modulus, cracked by "
         "exhaustive search",
         lambda: pq(3127, 53, 59), _FHINT),
        ("factor(10403) = (101, 103, ...)",
         lambda: pq(10403, 101, 103), _FHINT),
        ("factor(62615533) = (7907, 7919, ...), a bigger lock, same "
         "exhaustive search",
         lambda: pq(62615533, 7907, 7919), _FHINT),
        ("trials for factor(3127) is a plausible trial-division count "
         "(23 to 53 candidates)",
         lambda: 53 // 2 - 3 <= f(3127)[2] <= 53,
         "count every candidate divisor you TEST (2, 3, 4, ..., or 2 then "
         "odds only; both styles pass), not just the failures, this count IS "
         "the 'hard problem' side of public-key security, so the referee "
         "needs it to reflect the real search effort"),
        ("the search grows with the smallest factor: trials(62615533) > "
         "trials(10403) > trials(15)",
         lambda: f(62615533)[2] > f(10403)[2] > f(15)[2],
         "trial division's work tracks the SMALLEST prime factor, not n, if "
         "your trials count doesn't grow with it, the 'hard' side of RSA's "
         "hard-problem-vs-trapdoor asymmetry isn't being measured at all"),
        ("trapdoor_recover(62615533, 7907) = 7919, one division, zero search",
         lambda: int(trapdoor_recover(62615533, 7907)) == 7919,
         "q = n // p: knowing p collapses the whole exhaustive search to a "
         "single integer division, that asymmetry IS the trapdoor of §19.2, "
         "and Shor's algorithm is dangerous precisely because it grants "
         "everyone the fast side"),
        ("trapdoor_recover(3127, 53) = 59",
         lambda: int(trapdoor_recover(3127, 53)) == 59, None),
    ]
    _run(tests, "Exercise 19.2")


# ----------------------------------------------------------------------
def check19_3(clone_with_cnot):
    """Exercise 19.3 - the CNOT 'cloner': correlation, not copies."""
    _CHINT = ("QuantumCircuit(2, 2) -> initialize(psi, 0) (qubit 1 stays |0>, "
              "the blank template of §19.4) -> cx(0, 1) -> measure qubit 0 -> "
              "clbit 0 and qubit 1 -> clbit 1 -> transpile + run on "
              "AerSimulator() and return get_counts() (2-bit keys like '00')")
    plus = [_S2, _S2]

    def frac(psi, outcome, shots):
        return _counts_n(clone_with_cnot(psi, shots), outcome) / shots

    def smoking_gun():
        c = clone_with_cnot(plus, 20000)
        return _counts_n(c, '01') + _counts_n(c, '10') == 0

    tests = [
        ("|0> in, 2000 shots: '00' every single time, basis states DO copy",
         lambda: _counts_n(clone_with_cnot([1, 0], 2000), '00') == 2000,
         _CHINT),
        ("|1> in: '11' every single time, the CNOT writes |1> onto the blank "
         "template",
         lambda: _counts_n(clone_with_cnot([0, 1], 2000), '11') == 2000,
         _CHINT),
        ("|+> in, 20000 shots: about half the shots give '00'",
         lambda: abs(frac(plus, '00', 20000) - 0.5) < 0.02, _CHINT),
        ("|+> in: '01' and '10' NEVER appear, the smoking gun",
         smoking_gun,
         "what the CNOT built is alpha|00> + beta|11>: an ENTANGLED pair whose "
         "halves always agree, that is correlation, not cloning; two truly "
         "independent copies of |+> would show all four outcomes at 25% each"),
        ("[0.6, 0.8] in: about 36% '00'",
         lambda: abs(frac([0.6, 0.8], '00', 20000) - 0.36) < 0.02,
         "if you see '00' on every shot for EVERY psi, your cx points the "
         "wrong way, cx(1, 0) with psi on qubit 0 'clones' the blank "
         "template instead of the qubit you meant to copy; control goes "
         "first: cx(0, 1)"),
        ("[0.6, 0.8] in: about 64% '11'",
         lambda: abs(frac([0.6, 0.8], '11', 20000) - 0.64) < 0.02, _CHINT),
    ]
    _run(tests, "Exercise 19.3")


# ----------------------------------------------------------------------
def check19_4(cnot_clone_state, true_clone_state, clone_fidelity):
    """Exercise 19.4 - the no-cloning linearity proof, amplitude by amplitude."""
    _SHINT = ("no measurement in this circuit: initialize(psi, 0), cx(0, 1), "
              "then qc.save_statevector(); transpile + run on "
              "AerSimulator(method='statevector') and return "
              "np.asarray(result.get_statevector()), 4 complex amplitudes")
    plus = [_S2, _S2]
    circ = [_S2, 1j * _S2]

    def state_is(psi, expect):
        got = _vec(cnot_clone_state(psi))
        # phase-safe comparison: fidelity |<expected|got>|^2 must be 1
        return abs(abs(np.vdot(_vec(expect), got)) ** 2 - 1) < 1e-6

    def fid_is(psi, expect):
        return abs(float(clone_fidelity(psi)) - expect) < 1e-6

    tests = [
        ("cnot_clone_state(|0>) = [1, 0, 0, 0], C(|00>) = |00>, the lesson's "
         "first template line",
         lambda: state_is([1, 0], [1, 0, 0, 0]), _SHINT),
        ("cnot_clone_state(|1>) = [0, 0, 0, 1], C(|10>) = |11>",
         lambda: state_is([0, 1], [0, 0, 0, 1]), _SHINT),
        ("cnot_clone_state([0.6, 0.8]) = [0.6, 0, 0, 0.8], linearity's "
         "verdict: alpha|00> + beta|11>",
         lambda: state_is([0.6, 0.8], [0.6, 0, 0, 0.8]),
         "the middle two amplitudes must be ZERO, if yours aren't, you "
         "computed a product of copies by hand instead of RUNNING the "
         "initialize + cx circuit; linearity forbids the circuit from ever "
         "producing the alpha*beta cross terms"),
        ("cnot_clone_state handles complex amplitudes: [1, i]/sqrt2 -> "
         "[1, 0, 0, i]/sqrt2",
         lambda: state_is(circ, [_S2, 0, 0, 1j * _S2]),
         "initialize takes complex amplitudes just fine, and the phase must "
         "ride along on the |11> amplitude, exactly where linearity puts it"),
        ("true_clone_state([0.6, 0.8]) = [0.36, 0.48, 0.48, 0.64], "
         "[alpha^2, alpha*beta, alpha*beta, beta^2]",
         lambda: np.allclose(_vec(true_clone_state([0.6, 0.8])),
                             [0.36, 0.48, 0.48, 0.64], atol=1e-6),
         "np.kron(psi, psi): the state a perfect cloner WOULD hand you, the "
         "theorem says no circuit can build it, which is exactly why this one "
         "function is pure NumPy"),
        ("clone_fidelity(|0>) = 1 and clone_fidelity(|1>) = 1, basis states "
         "clone perfectly",
         lambda: fid_is([1, 0], 1.0) and fid_is([0, 1], 1.0),
         "these are the two cases where the linearity proof's mismatch "
         "vanishes (alpha or beta is 0), exactly the states Exercise 19.3 "
         "watched copy correctly"),
        ("clone_fidelity(|+>) = 0.5, the most superposed state is the least "
         "clonable",
         lambda: fid_is(plus, 0.5),
         "fidelity = |<true|cnot>|^2 with np.vdot (the bra carries the "
         "conjugate); if you always get 1, you are comparing a state with "
         "itself, the whole point is that the CNOT output and the true "
         "clone are DIFFERENT states for any superposition"),
        ("clone_fidelity([0.6, 0.8]) = 0.529984",
         lambda: fid_is([0.6, 0.8], 0.529984),
         "(0.36*0.6 + 0.64*0.8)^2 = 0.728^2, the overlap of "
         "[alpha^2, ab, ab, beta^2] with [alpha, 0, 0, beta]; anything else "
         "means one of the two states (or the vdot) is off"),
        ("clone_fidelity([1, i]/sqrt2) = 0.25, complex amplitudes, same "
         "theorem",
         lambda: fid_is(circ, 0.25),
         "np.vdot conjugates its FIRST argument (the bra's dagger), the "
         "Exercise 11.1 lesson; keep the true clone as the bra and the CNOT "
         "output as the ket"),
        ("the theorem as an inequality: clone_fidelity([0.6, 0.8]) < 1 while "
         "clone_fidelity(|0>) = 1",
         lambda: float(clone_fidelity([0.6, 0.8])) < 1 - 1e-6
                 and abs(float(clone_fidelity([1, 0])) - 1) < 1e-6,
         "cloning works EXACTLY on basis states and fails on every "
         "superposition, that strict inequality IS the no-cloning theorem, "
         "and it is what an eavesdropper runs into in Exercise 19.5"),
    ]
    _run(tests, "Exercise 19.4")


# ----------------------------------------------------------------------
def check19_5(intercept_resend_error_rate):
    """Exercise 19.5 - intercept-resend: wrong-basis measurement leaves marks."""
    _EHINT = ("Alice: h on |0> makes |+>. Eve (only if eve=True): measure(0, 0) "
              "mid-circuit, the collapse IS the resend, do NOT reset. Bob: h "
              "then measure into the LAST clbit. QuantumCircuit(1, 2) with "
              "eve, QuantumCircuit(1, 1) without. Return the fraction of "
              "shots where BOB's bit is 1, with 2 clbits the get_counts keys "
              "read 'b1 b0', so Bob's bit (clbit 1) is the FIRST character")

    def rate(eve, shots):
        return float(intercept_resend_error_rate(eve, shots))

    tests = [
        ("returns a probability: 0 <= rate <= 1 for both eve settings",
         lambda: 0 <= rate(False, 2000) <= 1 and 0 <= rate(True, 2000) <= 1,
         _EHINT),
        ("eve=False: error rate 0.0, |+> measured in its own basis is "
         "deterministic",
         lambda: abs(rate(False, 20000)) < 0.01,
         "with no eavesdropper there is NO disturbance: Bob must read '0' on "
         "every shot. A rate near 1.0 (or 0.5) here usually means you read "
         "the wrong character of the counts key, Bob's bit is the FIRST "
         "character of a 2-clbit key, and the only character of a 1-clbit key"),
        ("eve=True: error rate about 0.5 at 20000 shots",
         lambda: abs(rate(True, 20000) - 0.5) < 0.02,
         "Eve's standard-basis measurement collapses |+> to |0> or |1>, and "
         "EITHER of those is 50/50 in Bob's Hadamard basis, a wrong-basis "
         "measurement disturbs the qubit (§19.3.2 fact 2). Do NOT reset the "
         "qubit after Eve's measurement: the collapsed qubit travelling on to "
         "Bob is the physics"),
        ("the eavesdropper is detectable: rate(eve=True) - rate(eve=False) "
         "> 0.4",
         lambda: rate(True, 20000) - rate(False, 20000) > 0.4,
         "if your two rates match, the circuit is ignoring eve, Eve's "
         "mid-circuit measurement (and nothing else) must separate them; "
         "this visible gap is precisely how BB84 will catch an "
         "intercept-resend attack in module 20"),
    ]
    _run(tests, "Exercise 19.5")


# ----------------------------------------------------------------------
def check19_6(quantum_key, quantum_secure_send):
    """Exercise 19.6 (finale) - a quantum key feeding a classical padlock."""
    _KHINT = ("one-qubit circuit: h then measure; transpile + run on "
              "AerSimulator() with shots=nbits and memory=True, then "
              "[int(b) for b in result.get_memory()], memory=True keeps the "
              "per-shot outcome list that get_counts would collapse")
    P32 = [1, 0, 1, 1, 0, 0, 1, 0] * 4

    def send(p):
        return quantum_secure_send(p)

    def cipher_is_xor():
        d = send(P32)
        return np.array_equal(_bits(d['cipher']),
                              np.bitwise_xor(np.array(P32), _bits(d['key']) % 2))

    tests = [
        ("quantum_key(400) has length 400, one measured qubit per key bit",
         lambda: len(_bits(quantum_key(400))) == 400, _KHINT),
        ("quantum_key(7) has length 7, odd sizes work too",
         lambda: len(_bits(quantum_key(7))) == 7, _KHINT),
        ("every key bit is 0 or 1",
         lambda: set(np.unique(_bits(quantum_key(64)))) <= {0, 1}, _KHINT),
        ("quantum_key(400) ones-fraction is in (0.38, 0.62), a fair quantum "
         "coin",
         lambda: 0.38 < _bits(quantum_key(400)).mean() < 0.62,
         "measuring |+> gives 1 with probability exactly 1/2, if your "
         "fraction sits far from it, the key qubit is BIASED (did h on |0> "
         "actually make it into the circuit?), and a biased key hands the "
         "eavesdropper statistics: it breaks the 'uniform' condition of "
         "§19.1's perfect secrecy"),
        ("two quantum_key(64) calls differ, fresh randomness, not a cached "
         "constant",
         lambda: not np.array_equal(_bits(quantum_key(64)),
                                    _bits(quantum_key(64))),
         "each call must run the circuit again and return NEW measurement "
         "outcomes, a constant key is a reused key, and Exercise 19.1 showed "
         "exactly what key reuse does to perfect secrecy"),
        ("quantum_secure_send roundtrip: recovered == plaintext (32 bits)",
         lambda: np.array_equal(_bits(send(P32)['recovered']), P32),
         "recovered = otp_decrypt(cipher, key): XOR twice with the same key "
         "is the identity, return {'key': ..., 'cipher': ..., "
         "'recovered': ...}, reusing Exercise 19.1's functions"),
        ("the cipher really is plaintext XOR key",
         cipher_is_xor,
         "cipher = otp_encrypt(plain_bits, key) with key = "
         "quantum_key(len(plain_bits)), the quantum part only DELIVERS the "
         "key; the encryption itself is 19.1's classical pad, which is the "
         "whole point of 'quantum key distribution'"),
        ("key length matches message length: len(key) == 32",
         lambda: len(_bits(send(P32)['key'])) == 32,
         "perfect secrecy needs a key AS LONG AS the message (§19.1), one "
         "fresh quantum bit per plaintext bit, no stretching, no recycling"),
        ("two sends of the same plaintext draw different keys, the pad stays "
         "ONE-time",
         lambda: not np.array_equal(_bits(send(P32)['key']),
                                    _bits(send(P32)['key'])),
         "every send must generate a fresh quantum key: reuse the pad and "
         "c1 XOR c2 = p1 XOR p2 leaks (Exercise 19.1's VENONA attack), the "
         "one-time pad is named after its own failure mode"),
    ]
    _run(tests, "Exercise 19.6 (finale)")
