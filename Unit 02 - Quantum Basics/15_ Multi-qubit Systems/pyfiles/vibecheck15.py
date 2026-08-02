"""
Auto-checkers ("the referee") for Vibe Coding 15 - Multi-qubit Systems.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds circuits and runs them on a
local AerSimulator. Student state returns are normalized with np.asarray(...)
(which digests Aer statevector objects); counts dictionaries may use str or
int keys and may omit outcomes that never occurred. Multi-qubit counts keys
are read exactly like the lesson's ket labels: first qubit leftmost. State
comparisons are EXACT (np.allclose, global-phase-strict) on purpose: WHICH
amplitude sits at WHICH index is this module's curriculum.
"""
import numpy as np

_S2 = 1 / np.sqrt(2)

# the Bell basis of section 15.5, in the lesson's index convention |ab> -> 2a+b
_PHI_P = np.array([_S2, 0, 0, _S2], dtype=complex)
_PHI_M = np.array([_S2, 0, 0, -_S2], dtype=complex)
_PSI_P = np.array([0, _S2, _S2, 0], dtype=complex)
_PSI_M = np.array([0, _S2, -_S2, 0], dtype=complex)
_BELLS = (_PHI_P, _PHI_M, _PSI_P, _PSI_M)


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


def _kron(states):
    """The reference tensor product: first state leftmost, the most
    significant bit of the index (section 15.4)."""
    joint = np.asarray(states[0], dtype=complex).ravel()
    for s in states[1:]:
        joint = np.kron(joint, np.asarray(s, dtype=complex).ravel())
    return joint


def _counts(c, n):
    """Normalize a counts dict to n-character binary string keys and int
    values. Tolerates int keys and stray spaces; outcomes that never
    occurred may simply be absent (get_counts omits them)."""
    out = {}
    for k, v in dict(c).items():
        if not isinstance(k, str):
            k = format(int(k), 'b')
        k = k.replace(' ', '').zfill(n)
        out[k] = out.get(k, 0) + int(v)
    return out


# ----------------------------------------------------------------------
def check15_1(kron_state):
    """Exercise 15.1 - the tensor product builds the register."""
    _KHINT = ("chain with np.kron: start from states[0] and fold each later "
              "state in with joint = np.kron(joint, next), np.kron(first, "
              "second), in that order")
    _Q1C = ([1 / np.sqrt(3), 1j * np.sqrt(2) / np.sqrt(3)], [1, 0],
            [_S2, _S2])

    def out(states):
        return _vec(kron_state([list(s) for s in states]))

    tests = [
        ("Quiz 1a: |0> (x) |+> -> [1/sqrt2, 1/sqrt2, 0, 0], weight on |00> "
         "and |01> only",
         lambda: np.allclose(out(([1, 0], [_S2, _S2])), [_S2, _S2, 0, 0]),
         _KHINT),
        ("the section 15.5 worked example: |+> (x) |1> -> "
         "[0, 1/sqrt2, 0, 1/sqrt2]",
         lambda: np.allclose(out(([_S2, _S2], [0, 1])), [0, _S2, 0, _S2]),
         "only |01> and |11> carry weight, the SECOND ket slot is |1> for "
         "sure, the first is the superposition"),
        ("ORDER TRAP: kron_state([[1,0],[0,1]]) = |01> = [0, 1, 0, 0], "
         "NOT [0, 0, 1, 0]",
         lambda: np.allclose(out(([1, 0], [0, 1])), [0, 1, 0, 0]),
         "np.kron(first, second), the FIRST qubit is the leftmost ket and "
         "the most significant bit (section 15.4); a 1 landing at index 2 "
         "means the chain was kron'ed in reverse"),
        ("Quiz 1e: (-|0>) (x) |1> -> [0, -1, 0, 0], the sign rides along",
         lambda: np.allclose(out(([-1, 0], [0, 1])), [0, -1, 0, 0]), None),
        ("three qubits -> 2 x 2 x 2 = 8 amplitudes (Quiz 1c, section 15.2)",
         lambda: out(_Q1C).shape == (8,),
         "each extra qubit DOUBLES the length: np.kron of a 4-vector with a "
         "2-vector is an 8-vector"),
        ("Quiz 1c: index 0 (|000>) carries (1/sqrt3)(1)(1/sqrt2) = 1/sqrt6",
         lambda: np.isclose(out(_Q1C)[0], 1 / np.sqrt(6)), None),
        ("Quiz 1c: index 4 (|100>) carries the i: (i sqrt2/sqrt3)(1/sqrt2) "
         "= i/sqrt3",
         lambda: np.isclose(out(_Q1C)[4], 1j / np.sqrt(3)),
         "index 4 = binary 100: the FIRST qubit's |1> branch, complex "
         "amplitudes multiply straight through the tensor product"),
        ("one qubit is the base case: kron_state([[0.6, 0.8]]) is just "
         "[0.6, 0.8]",
         lambda: np.allclose(out(([0.6, 0.8],)), [0.6, 0.8]), None),
    ]
    _run(tests, "Exercise 15.1")


# ----------------------------------------------------------------------
def check15_2(label_to_index, basis_state):
    """Exercise 15.2 - 2^n labels, one index each."""
    _LHINT = ("the label IS the binary expansion of its index (section "
              "15.4): int(label, 2), leftmost character most significant")

    def idx(label):
        return int(label_to_index(label))

    def one_hot(label, n, i):
        v = _vec(basis_state(label))
        e = np.zeros(n)
        e[i] = 1
        return v.shape == (n,) and np.allclose(v, e)

    tests = [
        ("label_to_index('01') == 1",
         lambda: idx('01') == 1, _LHINT),
        ("label_to_index('10') == 2, first character = most significant bit",
         lambda: idx('10') == 2,
         "'10' is binary for 2; if you got 1, the string was read backwards"),
        ("label_to_index('11') == 3",
         lambda: idx('11') == 3, None),
        ("label_to_index('01101101') == 109, the lesson's qubyte "
         "(section 15.2)",
         lambda: idx('01101101') == 109,
         "64 + 32 + 8 + 4 + 1 = 109: int(label, 2) does this in one call"),
        ("basis_state('01') == [0, 1, 0, 0]",
         lambda: one_hot('01', 4, 1),
         "np.zeros(2**len(label), dtype=complex), then place a single 1 at "
         "index label_to_index(label)"),
        ("basis_state('101'): 8 amplitudes, the 1 at index 5",
         lambda: one_hot('101', 8, 5), None),
        ("basis_state('110'): the 1 at index 6",
         lambda: one_hot('110', 8, 6), None),
        ("basis_state('00000000') has 256 amplitudes, the qubyte lives in "
         "256 dimensions, yet it's just 8 physical qubits (section 15.2)",
         lambda: one_hot('00000000', 256, 0),
         "the vector length is 2**len(label), not len(label)"),
    ]
    _run(tests, "Exercise 15.2")


# ----------------------------------------------------------------------
def check15_3(prepare_register):
    """Exercise 15.3 - the same register, prepared on the machine."""
    _QHINT = ("qiskit counts qubits from the RIGHT of the ket: your first "
              "ket slot is qubit n-1, initialize states[k] on qubit n-1-k")
    rng = np.random.default_rng(1515)
    _R3 = []
    for _ in range(3):
        v = rng.normal(size=2) + 1j * rng.normal(size=2)
        _R3.append(v / np.linalg.norm(v))

    def out(states):
        return _vec(prepare_register([np.asarray(s, dtype=complex)
                                      for s in states]))

    tests = [
        ("|0> in the first slot, |1> in the second -> |01> = [0, 1, 0, 0]",
         lambda: np.allclose(out(([1, 0], [0, 1])), [0, 1, 0, 0]),
         _QHINT + "; an output of [0, 0, 1, 0] is the mirrored register |10>"),
        ("the section 15.5 worked example, on the machine: |+> then |1> -> "
         "[0, 1/sqrt2, 0, 1/sqrt2]",
         lambda: np.allclose(out(([_S2, _S2], [0, 1])), [0, _S2, 0, _S2]),
         _QHINT),
        ("|1> then |+> -> [0, 0, 1/sqrt2, 1/sqrt2], swap the slots, move "
         "the weight",
         lambda: np.allclose(out(([0, 1], [_S2, _S2])), [0, 0, _S2, _S2]),
         None),
        ("machine == math on a random complex 3-qubit product state",
         lambda: np.allclose(out(_R3), _kron(_R3)),
         "the referee computes np.kron(states[0], states[1], states[2]), "
         "the circuit must reproduce it amplitude for amplitude"),
        ("...and that register has 2^3 = 8 amplitudes (section 15.2)",
         lambda: out(_R3).shape == (8,), None),
    ]
    _run(tests, "Exercise 15.3")


# ----------------------------------------------------------------------
def check15_4(measure_register):
    """Exercise 15.4 - measuring a register, keys read like ket labels."""
    SHOTS = 20000
    _MHINT = ("n = int(np.log2(len(psi))) qubits -> QuantumCircuit(n, n) -> "
              "qc.initialize(psi, range(n)) -> qc.measure(range(n), "
              "range(n)) -> run on AerSimulator() with the given shots -> "
              "return get_counts()")
    _EX = [0, _S2, 0, _S2]                 # the section 15.5 worked example
    _PHIP = [_S2, 0, 0, _S2]               # Bell |phi+>
    _E5 = [0, 0, 0, 0, 0, 1, 0, 0]         # |101>

    def get(psi, n):
        return _counts(measure_register(list(psi), SHOTS), n)

    def phip_ok():
        c = get(_PHIP, 2)
        return (set(k for k, v in c.items() if v) == {'00', '11'}
                and abs(c.get('00', 0) / SHOTS - 0.5) < 0.02)

    tests = [
        ("the counts add up to the number of shots",
         lambda: sum(get(_EX, 2).values()) == SHOTS, _MHINT),
        ("section 15.5's product state: ONLY the keys '01' and '11' appear "
         ", the first qubit came out 0 or 1, but the SECOND is always 1",
         lambda: set(k for k, v in get(_EX, 2).items() if v) == {'01', '11'},
         "read the keys left to right like the lesson's kets: the second "
         "qubit is |1> every single shot, the first is 50/50, if '10' "
         "shows up, the bit order is mirrored"),
        ("...and '01' and '11' split about 50/50, the first qubit is the "
         "coin",
         lambda: abs(get(_EX, 2).get('01', 0) / SHOTS - 0.5) < 0.02,
         "P('01') = |psi_1|^2 = 1/2 and P('11') = |psi_3|^2 = 1/2"),
        ("Bell |phi+>: only '00' and '11', about half each, the two qubits "
         "AGREE every shot (module 16 will have much to say about this)",
         phip_ok,
         "amplitudes sit on |00> and |11> only: no shot can ever read "
         "'01' or '10'"),
        ("a basis state is deterministic: |101> -> every shot reads '101'",
         lambda: get(_E5, 3).get('101', 0) == SHOTS,
         "8 amplitudes -> 3 qubits; the single 1 sits at index 5 = binary "
         "101"),
    ]
    _run(tests, "Exercise 15.4")


# ----------------------------------------------------------------------
def check15_5(to_bell_basis):
    """Exercise 15.5 - the Bell wardrobe (section 15.5 + Quiz 2)."""
    _BHINT = ("each coefficient is a bra-ket inner product: np.vdot(bell, "
              "psi) with the Bell vector FIRST, returned in the order "
              "(c_phi+, c_phi-, c_psi+, c_psi-)")
    rng = np.random.default_rng(5151)
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    _RC = v / np.linalg.norm(v)
    _PM = 0.5 * np.array([1, -1, 1, -1], dtype=complex)   # |+>|-> (Quiz 2b)

    def out(psi):
        c = _vec(to_bell_basis(np.array(psi, dtype=complex)))
        return c

    def recon(psi):
        c = out(psi)
        return sum(c[k] * _BELLS[k] for k in range(4))

    tests = [
        ("Quiz 2a: |00> -> (1/sqrt2, 1/sqrt2, 0, 0), TWO Bell coats, "
         "not one",
         lambda: np.allclose(out([1, 0, 0, 0]), [_S2, _S2, 0, 0]), _BHINT),
        ("|01> -> (0, 0, 1/sqrt2, 1/sqrt2), all the weight in the psi pair",
         lambda: np.allclose(out([0, 1, 0, 0]), [0, 0, _S2, _S2]),
         "check the ORDER of the return tuple: (c_phi+, c_phi-, c_psi+, "
         "c_psi-), phi- is slot 2, psi+ is slot 3"),
        ("Quiz 2b: |+>|-> -> (0, 1/sqrt2, 0, -1/sqrt2), the minus sign "
         "is load-bearing",
         lambda: np.allclose(out(_PM), [0, _S2, 0, -_S2]),
         "|+>|-> = (1/2)[1, -1, 1, -1]: c_phi- = (psi_0 - psi_3)/sqrt2 = "
         "1/sqrt2 and c_psi- = (psi_1 - psi_2)/sqrt2 = -1/sqrt2"),
        ("|phi+> itself -> (1, 0, 0, 0): a basis vector in its own basis",
         lambda: np.allclose(out(_PHI_P), [1, 0, 0, 0]), None),
        ("the four coefficients REBUILD a random complex state: "
         "sum of c_k |bell_k> gives back psi",
         lambda: np.allclose(recon(_RC), _RC),
         "if the rebuilt state is the complex CONJUGATE of psi, the "
         "np.vdot arguments are swapped, the bra (the Bell vector) goes "
         "FIRST"),
        ("...and their |c_k|^2 sum to 1, the Bell basis is orthonormal "
         "(section 15.3)",
         lambda: np.isclose(float(sum(abs(c) ** 2 for c in out(_RC))), 1),
         None),
    ]
    _run(tests, "Exercise 15.5")


# ----------------------------------------------------------------------
def check15_6(write_register, state_dim):
    """Exercise 15.6 (finale) - the qubyte, alive."""
    _WHINT = ("character k of the bitstring is qubit n-1-k: put an X on "
              "that qubit for every '1', measure all, return get_counts()")

    def wr(bits, shots):
        return _counts(write_register(bits, shots), len(bits))

    tests = [
        ("write_register('10', 1000) == {'10': 1000}, the X hit the "
         "correct qubit",
         lambda: wr('10', 1000) == {'10': 1000},
         _WHINT + "; {'01': 1000} means the register is mirrored, '10' "
         "puts the X on qubit 1, not qubit 0"),
        ("write_register('001', 500) == {'001': 500}",
         lambda: wr('001', 500) == {'001': 500}, None),
        ("writing a basis state is deterministic: every shot identical, "
         "exactly ONE key in the counts",
         lambda: len([k for k, v in wr('110', 800).items() if v]) == 1,
         "if the counts spread over several keys, a Hadamard (or a stray "
         "initialize) snuck in, writing a '1' takes exactly one X gate"),
        ("the qubyte: write_register('01101101', 2000) == "
         "{'01101101': 2000}, you just wrote the lesson's qubyte into an "
         "8-qubit register and read it back",
         lambda: wr('01101101', 2000) == {'01101101': 2000}, None),
        ("state_dim(n) == 2**n for n = 1..8, 8 qubits: a 256-dimensional "
         "state living in 8 physical objects, the exponential gap "
         "(section 15.2)",
         lambda: all(int(state_dim(n)) == 2 ** n for n in range(1, 9)),
         "empty QuantumCircuit(n) + save_statevector: the length of the "
         "vector Aer returns IS the dimension"),
    ]
    _run(tests, "Exercise 15.6 (finale)")
