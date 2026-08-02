"""qc_support_m39.py: figures, widgets, and toy code for Module 39.

Module 39. Scaling Up: The Deutsch-Jozsa Algorithm.

Begins with ``from qc_support import *`` to reuse the shared palette, gates,
tensor helpers and the figure registry, and so it can be tested headless.

Everything here is an exact, pure-NumPy statevector calculation on small
registers. Bit order is BIG-endian throughout: qubit 0 is the leftmost
character of a basis label, matching the way the lecture writes its kets.
A Boolean function f : {0,1}^n -> {0,1} is stored as a TRUTH TABLE, a tuple
of 2^n bits, indexed by the integer value of the big-endian input string.

Register layout for the (n+1)-qubit Deutsch-Jozsa circuit:

    qubits 0 .. n-1   the top register, holding |x> (the /n slash wire)
    qubit  n          the bottom ancilla, holding |y>, prepared in |->

so a basis index is  x * 2 + y  and the top-register marginal is obtained by
summing the two amplitudes that share an x.

Figures:
  fig_39_1  bipartite arrow diagrams: Example 6.2.1, Exercise 6.2.2, Exercise 6.2.3
  fig_39_2  heatmap of the sign pattern (-1)^<i,j> that is H^{tensor 3}
  fig_39_3  the failed circuit (6.65) and the Deutsch-Jozsa circuit (6.71)
  fig_39_4  probability of the top register collapsing to |0>: constant, balanced, neither
  fig_39_5  the four designer's-error variants, side by side
  fig_39_6  classical worst case 2^{n-1}+1 against the single quantum query

Run headless self-test:  python3 qc_support_m39.py
"""

from qc_support import *

import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ===========================================================================
# TOY ROUTINES
# ===========================================================================

def _bits(x, n):
    """Return the length-n bit string of integer x, most significant bit first."""
    return format(x, f"0{n}b")


def nbits(truth):
    """Number of input bits n of a truth table of length 2^n."""
    n = int(round(math.log2(len(truth))))
    if 2 ** n != len(truth):
        raise ValueError("a truth table must have a power-of-two length")
    return n


# --------------------------------------------------------------------------
# Exercise 6.2.1 -- counting the functions
# --------------------------------------------------------------------------

def count_all_functions(n):
    """How many functions f : {0,1}^n -> {0,1} are there?

    The domain has 2^n points and each one may be sent to either of 2 values
    independently, so the count is 2^(2^n).
    """
    return 2 ** (2 ** n)


def count_balanced(n):
    """How many of them are balanced?

    Balanced means exactly half the inputs go to 0 (hence half to 1), so we are
    choosing which 2^(n-1) of the 2^n inputs go to 1: the binomial coefficient
    C(2^n, 2^(n-1)).
    """
    N = 2 ** n
    return math.comb(N, N // 2)


def count_constant(n):
    """How many are constant? Always exactly two: the all-zero and the all-one."""
    return 2


def count_neither(n):
    """The functions the promise excludes -- neither balanced nor constant."""
    return count_all_functions(n) - count_balanced(n) - count_constant(n)


def classical_worst_case(n):
    """Worst-case classical query count: 2^n / 2 + 1 = 2^(n-1) + 1.

    Once you have seen two different outputs you may stop and answer balanced.
    To be sure the function is constant you must evaluate it on more than half
    the inputs, which is one query past the halfway mark.
    """
    return 2 ** (n - 1) + 1


# --------------------------------------------------------------------------
# Functions used throughout the module
# --------------------------------------------------------------------------

# Example 6.2.1 (equations 6.45 / 6.46): a balanced function on {0,1}^2.
# 00 |-> 1, 01 |-> 1, 10 |-> 0, 11 |-> 0.
EXAMPLE_645 = (1, 1, 0, 0)

# Exercise 6.2.2 (equation 6.47): the other way round.
EXERCISE_622 = (0, 0, 1, 1)

# Exercise 6.2.3: the function that always outputs 1.
EXERCISE_623 = (1, 1, 1, 1)

# The n = 3 catalogue the notebook runs everything on.
CONST0_3 = (0, 0, 0, 0, 0, 0, 0, 0)
CONST1_3 = (1, 1, 1, 1, 1, 1, 1, 1)
BAL_FIRST = (0, 0, 0, 0, 1, 1, 1, 1)     # f(x) = x_0
BAL_MIDDLE = (0, 0, 1, 1, 0, 0, 1, 1)    # f(x) = x_1
BAL_PARITY = (0, 1, 1, 0, 1, 0, 0, 1)    # f(x) = x_0 xor x_1 xor x_2
BAL_LUMPY = (1, 0, 0, 1, 1, 1, 0, 0)     # balanced, but not a linear function
NEITHER_1 = (1, 0, 0, 0, 0, 0, 0, 0)     # one input goes to 1
NEITHER_2 = (1, 1, 0, 0, 0, 0, 0, 0)     # two inputs go to 1
NEITHER_3 = (1, 1, 1, 0, 0, 0, 0, 0)     # three inputs go to 1
NEITHER_7 = (1, 1, 1, 1, 1, 1, 1, 0)     # seven inputs go to 1

CATALOGUE_3 = [
    ("constant 0", CONST0_3),
    ("constant 1", CONST1_3),
    ("balanced f = x0", BAL_FIRST),
    ("balanced f = x1", BAL_MIDDLE),
    ("balanced parity", BAL_PARITY),
    ("balanced lumpy", BAL_LUMPY),
    ("neither, one 1", NEITHER_1),
    ("neither, two 1s", NEITHER_2),
    ("neither, three 1s", NEITHER_3),
    ("neither, seven 1s", NEITHER_7),
]


def classify(truth):
    """Return 'constant', 'balanced' or 'neither' for a truth table."""
    w = sum(truth)
    if w == 0 or w == len(truth):
        return "constant"
    if 2 * w == len(truth):
        return "balanced"
    return "neither"


def make_function(n, kind, seed=0):
    """Build a truth table of the requested kind on {0,1}^n.

    kind is one of 'constant-0', 'constant-1', 'balanced', 'neither'. The
    'neither' case puts a quarter of the inputs onto 1, which is as far from
    balanced as it is from constant. There is no 'neither' function when n = 1,
    since all four one-bit functions are balanced or constant -- that is exactly
    why module 29's Deutsch problem needed no promise beyond the two cases.
    """
    N = 2 ** n
    if kind == "constant-0":
        return (0,) * N
    if kind == "constant-1":
        return (1,) * N
    if kind == "balanced":
        rng = np.random.default_rng(seed)
        ones = set(int(i) for i in rng.permutation(N)[: N // 2])
        return tuple(1 if i in ones else 0 for i in range(N))
    if kind == "neither":
        if N < 4:
            raise ValueError("no function on {0,1}^1 is neither balanced nor constant")
        w = max(1, N // 4)
        rng = np.random.default_rng(seed + 1)
        ones = set(int(i) for i in rng.permutation(N)[:w])
        return tuple(1 if i in ones else 0 for i in range(N))
    raise ValueError(f"unknown kind {kind!r}")


# --------------------------------------------------------------------------
# The U_f block of equation (6.44)
# --------------------------------------------------------------------------

def uf_matrix(truth):
    """The unitary U_f : |x, y> -> |x, y xor f(x)> as a 2^(n+1) x 2^(n+1) matrix.

    Big-endian, top register first, so the basis index of |x, y> is 2*x + y.
    Because xor-ing twice with the same bit is the identity, U_f is its own
    inverse -- the book notes this right after equation (6.44).
    """
    n = nbits(truth)
    dim = 2 ** (n + 1)
    M = np.zeros((dim, dim), dtype=complex)
    for x in range(2 ** n):
        for y in (0, 1):
            M[2 * x + (y ^ truth[x]), 2 * x + y] = 1.0
    return M


def uf_labels(n):
    """Row/column labels of U_f in the book's 'x, y' style."""
    return [f"{_bits(x, n)},{y}" for x in range(2 ** n) for y in (0, 1)]


def format_uf(truth, blank="."):
    """Render U_f the way equation (6.46) does: labelled, zeros omitted."""
    n = nbits(truth)
    M = np.real(uf_matrix(truth)).astype(int)
    labels = uf_labels(n)
    w = max(len(s) for s in labels)
    head = " " * (w + 2) + " ".join(f"{s:>{w}}" for s in labels)
    lines = [head]
    for r, lab in enumerate(labels):
        row = " ".join(f"{(str(M[r, c]) if M[r, c] else blank):>{w}}"
                       for c in range(len(labels)))
        lines.append(f"{lab:>{w}}  {row}")
    return "\n".join(lines)


def uf_is_self_inverse(truth):
    """Check the book's claim that U_f U_f = I."""
    U = uf_matrix(truth)
    return bool(np.allclose(U @ U, np.eye(U.shape[0])))


# --------------------------------------------------------------------------
# The Hadamard derivation, equations (6.48) - (6.64)
# --------------------------------------------------------------------------

def gf2_inner(i, j, n=None):
    """<i, j> of equation (6.54): xor of the pairwise ANDs of the bits.

    Equivalently the parity of the number of positions where both strings carry
    a 1. The n argument is accepted for readability at the call site; the value
    does not depend on it, since leading zeros contribute nothing.
    """
    return bin(i & j).count("1") % 2


def hadamard_entry(i, j, n):
    """The closed form H^{tensor n}[i, j] = 2^{-n/2} (-1)^{<i,j>} of (6.61)."""
    return (2.0 ** (-n / 2)) * ((-1.0) ** gf2_inner(i, j))


def hadamard_closed_form(n):
    """Build H^{tensor n} entry by entry from the closed form, not by tensoring."""
    N = 2 ** n
    return np.array([[hadamard_entry(i, j, n) for j in range(N)]
                     for i in range(N)], dtype=complex)


def sign_matrix(n):
    """The integer matrix of signs (-1)^{<i,j>}, with the 2^{-n/2} stripped off."""
    N = 2 ** n
    return np.array([[(-1) ** gf2_inner(i, j) for j in range(N)]
                     for i in range(N)], dtype=int)


def scalar_coefficient(n):
    """The scalar in front of H^{tensor n}: 1/sqrt(2^n) = 2^{-n/2}, Exercise 6.2.4."""
    return 2.0 ** (-n / 2)


def verify_hadamard_closed_form(n):
    """Does the closed form agree with the honest n-fold Kronecker product?"""
    return bool(np.allclose(hadamard_n(n), hadamard_closed_form(n)))


def verify_scalar_coefficient(n):
    """Check 2^{-n/2} against the largest-magnitude entry of the real product."""
    return bool(abs(abs(hadamard_n(n)[0, 0]) - scalar_coefficient(n)) < 1e-12)


def addition_vs_xor_table():
    """The table behind the book's remark under equation (6.50).

    Returns rows (a, b, a+b, a xor b, (-1)^(a+b), (-1)^(a xor b)). The two signs
    always agree, because (-1)^k only sees the parity of k. What xor buys is that
    the exponent stays inside {0, 1}, which is what lets the pattern generalize
    to n bits and turn into the GF(2) inner product of (6.54). Ordinary addition
    would leave a 2 sitting in an exponent that is supposed to be a bit.
    """
    rows = []
    for a in (0, 1):
        for b in (0, 1):
            rows.append((a, b, a + b, a ^ b, (-1) ** (a + b), (-1) ** (a ^ b)))
    return rows


def exponent_expression(i, j, n):
    """The exponent of (-1) in H^{tensor n}[i,j], written out as in (6.50)."""
    ib, jb = _bits(i, n), _bits(j, n)
    return " + ".join(f"{ib[k]}^{jb[k]}" for k in range(n))


def exponent_expression_xor(i, j, n):
    """The same exponent with the book's exclusive-or joins, as in (6.51)."""
    ib, jb = _bits(i, n), _bits(j, n)
    return " xor ".join(f"{ib[k]}^{jb[k]}" for k in range(n))


def hadamard2_derivation():
    """Row-by-row derivation of H^{tensor 2}, equations (6.50) and (6.51).

    Returns (i_label, j_label, product_exponents, xor_exponent, value).
    """
    rows = []
    for i in range(4):
        for j in range(4):
            rows.append((_bits(i, 2), _bits(j, 2),
                         exponent_expression(i, j, 2),
                         gf2_inner(i, j),
                         int((-1) ** gf2_inner(i, j))))
    return rows


def toggle_check(n):
    """The book's 'only the lower-right corner toggles' remark, checked.

    H^{tensor n} is H^{tensor (n-1)} tensor H: each old entry is copied into a
    2x2 block, and only the (1,1) slot of that block flips sign. Returns True if
    every block of the real matrix behaves that way.
    """
    A = np.real(hadamard_n(n - 1))
    B = np.real(hadamard_n(n))
    s = 1 / math.sqrt(2)
    for i in range(2 ** (n - 1)):
        for j in range(2 ** (n - 1)):
            a = A[i, j]
            blk = B[2 * i:2 * i + 2, 2 * j:2 * j + 2]
            want = s * np.array([[a, a], [a, -a]])
            if not np.allclose(blk, want):
                return False
    return True


def verify_bilinearity(n):
    """Exhaustively check properties (6.56) - (6.59) of the GF(2) inner product.

    (6.56)  <x xor x', y> = <x, y> xor <x', y>
    (6.57)  <x, y xor y'> = <x, y> xor <x, y'>
    (6.58)  <0^n, y> = 0
    (6.59)  <x, 0^n> = 0

    Returns a dict of four booleans. The footnote to (6.54) is worth taking
    seriously: this really is an inner product, but over the two-element field
    Z_2 rather than over the reals or the complexes, on the vector space
    {0,1}^n with pointwise xor as addition.
    """
    N = 2 ** n
    out = {}
    out["6.56 left additive"] = all(
        gf2_inner(x ^ xp, y) == (gf2_inner(x, y) ^ gf2_inner(xp, y))
        for x in range(N) for xp in range(N) for y in range(N))
    out["6.57 right additive"] = all(
        gf2_inner(x, y ^ yp) == (gf2_inner(x, y) ^ gf2_inner(x, yp))
        for x in range(N) for y in range(N) for yp in range(N))
    out["6.58 zero on the left"] = all(gf2_inner(0, y) == 0 for y in range(N))
    out["6.59 zero on the right"] = all(gf2_inner(x, 0) == 0 for x in range(N))
    out["symmetric"] = all(gf2_inner(x, y) == gf2_inner(y, x)
                           for x in range(N) for y in range(N))
    return out


def uniform_superposition(n):
    """The right-hand side of (6.63): 2^{-n/2} sum_x |x>."""
    N = 2 ** n
    return np.ones((N, 1), dtype=complex) / math.sqrt(N)


def verify_uniform_superposition(n):
    """H^{tensor n}|0> is the uniform superposition -- equation (6.63)."""
    return bool(np.allclose(hadamard_n(n) @ ket("0" * n), uniform_superposition(n)))


def hadamard_on_basis(y, n):
    """The right-hand side of (6.64): 2^{-n/2} sum_x (-1)^{<x,y>} |x>."""
    N = 2 ** n
    v = np.array([[(-1.0) ** gf2_inner(x, y)] for x in range(N)], dtype=complex)
    return v / math.sqrt(N)


def verify_hadamard_on_basis(n):
    """Check (6.64) for every basis state |y> of the n-qubit register."""
    return all(np.allclose(hadamard_n(n) @ ket(_bits(y, n)), hadamard_on_basis(y, n))
               for y in range(2 ** n))


# --------------------------------------------------------------------------
# The failed attempt, circuit (6.65)
# --------------------------------------------------------------------------

def failed_trace(truth, x_bits):
    """Circuit (6.65): only the bottom qubit is Hadamarded; the top holds |x>.

    Returns [(label, state), ...] for |phi_0>, |phi_1>, |phi_2> of equations
    (6.67), (6.68) and (6.70).
    """
    n = nbits(truth)
    if len(x_bits) != n:
        raise ValueError("x must have n bits")
    phi0 = tensor(ket(x_bits), KET1)
    phi1 = tensor(np.eye(2 ** n, dtype=complex), H) @ phi0
    phi2 = uf_matrix(truth) @ phi1
    return [("phi_0", phi0), ("phi_1", phi1), ("phi_2", phi2)]


def failed_report(truth):
    """For every input x, what circuit (6.65) leaves behind.

    Returns rows (x, f(x), sign, probability the top register reads x). The
    third column is the phase the book's equation (6.70) predicts, and the
    fourth is 1.0 every time: the top register comes out exactly as it went in.
    """
    n = nbits(truth)
    minus = normalize(KET0 - KET1)
    rows = []
    for x in range(2 ** n):
        xs = _bits(x, n)
        phi2 = failed_trace(truth, xs)[-1][1]
        want = ((-1.0) ** truth[x]) * tensor(ket(xs), minus)
        assert np.allclose(phi2, want)
        sign = int((-1) ** truth[x])
        rows.append((xs, truth[x], sign, float(top_probs(phi2, n)[xs])))
    return rows


def failed_states_are_indistinguishable(truth_a, truth_b, x_bits):
    """Are the two end states of circuit (6.65) the same up to a global phase?

    If they are, no measurement whatsoever can tell f = truth_a from f = truth_b
    on this run. That is the whole complaint about the failed attempt, and it is
    true for every x, at n = 1 exactly as at n = 3.
    """
    a = failed_trace(truth_a, x_bits)[-1][1].ravel()
    b = failed_trace(truth_b, x_bits)[-1][1].ravel()
    return bool(np.allclose(a, b) or np.allclose(a, -b))


# --------------------------------------------------------------------------
# The Deutsch-Jozsa circuit, (6.71) - (6.77), and the designer's-error variants
# --------------------------------------------------------------------------

VARIANTS = ("correct", "no_final_h", "first_qubit_only",
            "ancilla_zero", "ancilla_plus", "hadamard_all")

VARIANT_LABEL = {
    "correct": "the circuit of (6.71)",
    "no_final_h": "no final $H^{\\otimes n}$",
    "first_qubit_only": "test only the first top qubit",
    "ancilla_zero": r"ancilla prepared in $|0\rangle$",
    "ancilla_plus": r"ancilla prepared in $|+\rangle$",
    "hadamard_all": "$H$ on all $n+1$, test all $n+1$",
}


def dj_trace(truth, variant="correct"):
    """Walk circuit (6.71) and return [(label, state), ...] for phi_0 .. phi_3.

    The variants are the designer's-error cases of section 39.8. 'correct' is the
    book's circuit. 'no_final_h' drops the closing Hadamard layer on the top
    register. 'ancilla_zero' prepares the bottom wire in |0> and never Hadamards
    it. 'ancilla_plus' prepares |0> and Hadamards it, giving |+> instead of |->.
    'hadamard_all' closes with n+1 Hadamards instead of n. 'first_qubit_only' is
    not a circuit error at all -- the circuit is correct and the reading of it is
    wrong -- so it traces exactly like 'correct'.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    n = nbits(truth)
    Itop = np.eye(2 ** n, dtype=complex)

    if variant in ("ancilla_zero", "ancilla_plus"):
        phi0 = ket("0" * n + "0")
    else:
        phi0 = ket("0" * n + "1")

    front = tensor(hadamard_n(n), I2 if variant == "ancilla_zero" else H)
    phi1 = front @ phi0
    phi2 = uf_matrix(truth) @ phi1

    if variant == "no_final_h":
        back = np.eye(2 ** (n + 1), dtype=complex)
    elif variant == "hadamard_all":
        back = tensor(hadamard_n(n), H)
    else:
        back = tensor(hadamard_n(n), I2)
    phi3 = back @ phi2

    return [("phi_0", phi0), ("phi_1", phi1), ("phi_2", phi2), ("phi_3", phi3)]


def top_probs(state, n):
    """Marginal distribution over the top n qubits of an (n+1)-qubit state."""
    p = np.abs(np.asarray(state).ravel()) ** 2
    return {_bits(z, n): float(p[2 * z] + p[2 * z + 1]) for z in range(2 ** n)}


def dj_top_probs(truth, variant="correct"):
    """Top-register distribution at the end of the circuit."""
    n = nbits(truth)
    return top_probs(dj_trace(truth, variant)[-1][1], n)


def prob_top_zero(truth, variant="correct"):
    """Probability that the top register collapses to |0...0>, equation (6.78)."""
    n = nbits(truth)
    return dj_top_probs(truth, variant)["0" * n]


def prob_top_zero_closed_form(truth):
    """The closed form of (6.78): the squared mean of (-1)^{f(x)}.

    Amplitude of |0> is 2^{-n} sum_x (-1)^{f(x)} = (N - 2w)/N with w the number
    of inputs sent to 1. Constant gives +-1, balanced gives exactly 0, and
    anything in between gives a number in between -- which is Exercise 6.2.5.
    """
    N = len(truth)
    w = sum(truth)
    return ((N - 2 * w) / N) ** 2


def zero_test_prob(truth, variant="correct"):
    """Probability that the variant's own zero-test passes.

    For most variants that is 'the top register reads all zeros'. For
    'first_qubit_only' it is 'the first top qubit reads zero', and for
    'hadamard_all' it is 'all n+1 qubits read zero', because those two variants
    are defined by what the designer decided to look at.
    """
    n = nbits(truth)
    state = dj_trace(truth, variant)[-1][1]
    if variant == "first_qubit_only":
        p = top_probs(state, n)
        return float(sum(v for k, v in p.items() if k[0] == "0"))
    if variant == "hadamard_all":
        return float(np.abs(np.asarray(state).ravel()[0]) ** 2)
    return float(top_probs(state, n)["0" * n])


def dj_verdict(truth, variant="correct", tol=1e-9):
    """What the designer concludes from the zero-test.

    The book's rule after (6.81): measure the top qubits, and answer 'constant'
    only if you see |0...0>. A probability strictly between 0 and 1 means the
    single run is a coin flip and the rule has no defensible answer, which is
    what 'ambiguous' records.
    """
    p = zero_test_prob(truth, variant)
    if p > 1 - tol:
        return "constant"
    if p < tol:
        return "balanced"
    return f"ambiguous (p = {p:.4f})"


def dj_is_wrong(truth, variant="correct"):
    """Does this variant disagree with the truth about the function?"""
    return dj_verdict(truth, variant) != classify(truth)


def walsh_amplitudes(truth):
    """The amplitude of each |z> in |phi_3>, from equation (6.77).

    2^{-n} sum_x (-1)^{f(x) xor <z,x>}, computed directly from the double sum so
    the notebook can check it against the statevector the circuit produces.
    """
    n = nbits(truth)
    N = 2 ** n
    return np.array([sum((-1.0) ** (truth[x] ^ gf2_inner(z, x))
                         for x in range(N)) / N for z in range(N)])


def verify_double_sum(truth):
    """Check (6.77) against the actual statevector coming out of the circuit."""
    n = nbits(truth)
    state = np.asarray(dj_trace(truth)[-1][1]).ravel()
    amps = walsh_amplitudes(truth)
    # the bottom qubit is in |->, so the |z,0> amplitude is amps[z]/sqrt(2)
    return bool(np.allclose(state[0::2], amps / math.sqrt(2)))


def query_counts(n):
    """(classical worst case, quantum queries) for the promise problem."""
    return classical_worst_case(n), 1


# ===========================================================================
# FIGURES
# ===========================================================================

def _wire(ax, y, x0, x1):
    ax.plot([x0, x1], [y, y], color=PALETTE["black"], lw=1.5, zorder=1)


def _gate(ax, xc, y, label, fill, w=0.62, h=0.56, fs=11):
    ax.add_patch(mpatches.FancyBboxPatch(
        (xc - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02",
        linewidth=1.5, edgecolor=PALETTE["black"], facecolor=fill, zorder=3))
    ax.text(xc, y, label, ha="center", va="center", fontsize=fs,
            color=PALETTE["black"], zorder=4)


def _control(ax, xc, y, filled=True):
    ax.add_patch(plt.Circle((xc, y), 0.10, facecolor=(PALETTE["black"] if filled
                                                      else PALETTE["white"]),
                            edgecolor=PALETTE["black"], lw=1.5, zorder=4))


def _xtarget(ax, xc, y, r=0.17):
    ax.add_patch(plt.Circle((xc, y), r, facecolor=PALETTE["white"],
                            edgecolor=PALETTE["black"], lw=1.5, zorder=4))
    ax.plot([xc - r, xc + r], [y, y], color=PALETTE["black"], lw=1.4, zorder=5)
    ax.plot([xc, xc], [y - r, y + r], color=PALETTE["black"], lw=1.4, zorder=5)


def _slash(ax, xc, y, label="n", d=0.16):
    """The /n slash notation of equation (6.44): one wire standing for n wires."""
    ax.plot([xc - d, xc + d], [y - d, y + d], color=PALETTE["black"],
            lw=1.5, zorder=4)
    ax.text(xc + 0.06, y + d + 0.10, label, ha="left", va="bottom",
            fontsize=9.5, color=PALETTE["black"], zorder=4)


def _meter(ax, xc, y, w=0.58, h=0.5):
    ax.add_patch(mpatches.FancyBboxPatch(
        (xc - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02", linewidth=1.5,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_green"], zorder=3))
    ax.plot([xc - 0.16, xc + 0.14], [y - 0.12, y + 0.14],
            color=PALETTE["black"], lw=1.4, zorder=5)


def _arrow_panel(ax, truth, title):
    """One bipartite arrow diagram: the 2^n inputs on the left, 0 and 1 on the right."""
    n = nbits(truth)
    N = 2 ** n
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, N + 1.6)
    ys = [N - i for i in range(N)]
    for i, y in enumerate(ys):
        ax.plot([2.4], [y], marker="o", ms=8, color=PALETTE["blue"], zorder=3)
        ax.text(2.1, y, _bits(i, n), ha="right", va="center", fontsize=12,
                color=PALETTE["black"])
    y0, y1 = N - 1 + 0.5, 2 - 0.5
    ax.plot([7.4], [y0], marker="o", ms=8, color=PALETTE["orange"], zorder=3)
    ax.plot([7.4], [y1], marker="o", ms=8, color=PALETTE["orange"], zorder=3)
    ax.text(7.7, y0, "0", ha="left", va="center", fontsize=12, color=PALETTE["black"])
    ax.text(7.7, y1, "1", ha="left", va="center", fontsize=12, color=PALETTE["black"])
    for i, y in enumerate(ys):
        tgt = y1 if truth[i] else y0
        col = PALETTE["red"] if truth[i] else PALETTE["green"]
        ax.annotate("", xy=(7.25, tgt), xytext=(2.6, y),
                    arrowprops=dict(arrowstyle="-|>", lw=1.8, color=col,
                                    shrinkA=0, shrinkB=2))
    ax.set_title(title, fontsize=11, color=PALETTE["black"])


def fig_39_1():
    """Bipartite arrow diagrams for Example 6.2.1 and Exercises 6.2.2, 6.2.3."""
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.2))
    _arrow_panel(axes[0], EXAMPLE_645, "Example 6.2.1 (6.45)\nbalanced")
    _arrow_panel(axes[1], EXERCISE_622, "Exercise 6.2.2 (6.47)\nbalanced")
    _arrow_panel(axes[2], EXERCISE_623, "Exercise 6.2.3\nconstant at 1")
    fig.suptitle("Three functions from $\\{0,1\\}^2$ to $\\{0,1\\}$",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.015,
             "How to read: green arrows land on 0, red arrows land on 1. Balanced "
             "means the two colors are used equally often; constant means only one "
             "color appears at all.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return fig


def fig_39_2():
    """Heatmap of the sign pattern (-1)^{<i,j>} that makes up H^{tensor 3}."""
    n = 3
    S = sign_matrix(n)
    N = 2 ** n
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    apply_base_style(ax)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([PALETTE["fill_pink"], PALETTE["fill_blue"]])
    ax.imshow(S, cmap=cmap, vmin=-1, vmax=1)
    for i in range(N):
        for j in range(N):
            ax.text(j, i, "+" if S[i, j] > 0 else "−", ha="center",
                    va="center", fontsize=13, color=PALETTE["black"])
    labels = [_bits(k, n) for k in range(N)]
    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xticklabels(labels, fontsize=9.5, color=PALETTE["black"], rotation=90)
    ax.set_yticklabels(labels, fontsize=9.5, color=PALETTE["black"])
    ax.set_xlabel("column  $\\mathbf{j}$", color=PALETTE["black"])
    ax.set_ylabel("row  $\\mathbf{i}$", color=PALETTE["black"])
    for k in range(N + 1):
        ax.axhline(k - 0.5, color=PALETTE["black"], lw=0.8)
        ax.axvline(k - 0.5, color=PALETTE["black"], lw=0.8)
    fig.suptitle("$H^{\\otimes 3}[\\mathbf{i},\\mathbf{j}] = "
                 "\\frac{1}{2\\sqrt{2}}(-1)^{\\langle \\mathbf{i},\\mathbf{j}\\rangle}$",
                 fontsize=14, color=PALETTE["black"])
    fig.text(0.5, 0.015,
             "How to read: a cell is minus exactly when the two labels share an odd "
             "number of 1s. The whole 8-by-8 matrix is that one parity bit, and the "
             "scalar 1/(2 sqrt 2) out front.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    return fig


def fig_39_3():
    """The failed circuit (6.65) and the Deutsch-Jozsa circuit (6.71)."""
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 7.0))
    for ax in axes:
        apply_base_style(ax)
        ax.axis("off")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 4.4)

    # ---- (a) the failed attempt
    ax = axes[0]
    yt, yb = 3.2, 1.2
    _wire(ax, yt, 1.3, 11.2)
    _wire(ax, yb, 1.3, 11.2)
    ax.text(1.2, yt, r"$|\mathbf{x}\rangle$", ha="right", va="center", fontsize=12)
    ax.text(1.2, yb, r"$|1\rangle$", ha="right", va="center", fontsize=12)
    _slash(ax, 2.2, yt)
    _gate(ax, 4.0, yb, "H", PALETTE["fill_amber"])
    ax.add_patch(mpatches.FancyBboxPatch(
        (5.6, 0.75), 2.0, 2.9, boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_blue"], zorder=2))
    ax.text(6.6, 2.2, "$U_f$", ha="center", va="center", fontsize=15, zorder=4)
    _slash(ax, 8.4, yt)
    _meter(ax, 10.2, yt)
    for x, lab in [(2.9, r"$|\varphi_0\rangle$"), (5.0, r"$|\varphi_1\rangle$"),
                   (8.9, r"$|\varphi_2\rangle$")]:
        ax.text(x, 0.15, lab, ha="center", va="bottom", fontsize=11)
        ax.annotate("", xy=(x, 0.72), xytext=(x, 0.42),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4, color=PALETTE["black"]))
    ax.set_title("(a)  The failed attempt, circuit (6.65): only the bottom wire is "
                 "put into superposition",
                 fontsize=11.5, color=PALETTE["black"], loc="left")

    # ---- (b) the real thing
    ax = axes[1]
    _wire(ax, yt, 1.3, 11.4)
    _wire(ax, yb, 1.3, 11.4)
    ax.text(1.2, yt, r"$|\mathbf{0}\rangle$", ha="right", va="center", fontsize=12)
    ax.text(1.2, yb, r"$|1\rangle$", ha="right", va="center", fontsize=12)
    _slash(ax, 2.0, yt)
    _gate(ax, 3.1, yt, "$H^{\\otimes n}$", PALETTE["fill_amber"], w=1.05, fs=11)
    _gate(ax, 3.1, yb, "H", PALETTE["fill_amber"])
    _slash(ax, 4.2, yt)
    ax.add_patch(mpatches.FancyBboxPatch(
        (5.0, 0.75), 2.0, 2.9, boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_blue"], zorder=2))
    ax.text(6.0, 2.2, "$U_f$", ha="center", va="center", fontsize=15, zorder=4)
    _slash(ax, 7.6, yt)
    _gate(ax, 8.7, yt, "$H^{\\otimes n}$", PALETTE["fill_purple"], w=1.05, fs=11)
    _slash(ax, 9.7, yt)
    _meter(ax, 10.8, yt)
    for x, lab in [(2.4, r"$|\varphi_0\rangle$"), (4.5, r"$|\varphi_1\rangle$"),
                   (7.9, r"$|\varphi_2\rangle$"), (10.1, r"$|\varphi_3\rangle$")]:
        ax.text(x, 0.15, lab, ha="center", va="bottom", fontsize=11)
        ax.annotate("", xy=(x, 0.72), xytext=(x, 0.42),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4, color=PALETTE["black"]))
    ax.set_title("(b)  Deutsch-Jozsa, circuit (6.71): the top register is Hadamarded "
                 "on the way in and again on the way out",
                 fontsize=11.5, color=PALETTE["black"], loc="left")

    fig.suptitle("One Hadamard layer is the whole difference between the two circuits",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: the slashed wire carries n qubits. The purple box in (b) is "
             "the gate (a) is missing, and it is the only reason the measurement says "
             "anything about f.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    return fig


def fig_39_4():
    """Probability of the top register collapsing to |0>, across the catalogue."""
    names = [nm for nm, _ in CATALOGUE_3]
    vals = [prob_top_zero(t) for _, t in CATALOGUE_3]
    kinds = [classify(t) for _, t in CATALOGUE_3]
    colmap = {"constant": PALETTE["fill_green"], "balanced": PALETTE["fill_blue"],
              "neither": PALETTE["fill_pink"]}
    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    apply_base_style(ax)
    ax.bar(range(len(vals)), vals, color=[colmap[k] for k in kinds],
           edgecolor=PALETTE["black"], linewidth=1.2)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.4f}", ha="center", va="bottom", fontsize=9,
                color=PALETTE["black"])
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=9,
                       color=PALETTE["black"])
    ax.set_ylim(0, 1.16)
    ax.set_ylabel(r"$P(\,$top register $= |\mathbf{0}\rangle\,)$",
                  color=PALETTE["black"])
    handles = [mpatches.Patch(facecolor=colmap[k], edgecolor=PALETTE["black"],
                              label=k) for k in ("constant", "balanced", "neither")]
    ax.legend(handles=handles, loc="upper right", fontsize=9)
    fig.suptitle("n = 3: the measurement is a clean yes/no only under the promise",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: green bars sit at exactly 1 and blue bars at exactly 0. "
             "The pink bars are Exercise 6.2.5 -- functions that break the promise land "
             "in between, and one run tells you nothing.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    return fig


def fig_39_5():
    """The designer's-error variants, run on one constant and one balanced function."""
    order = ["correct", "no_final_h", "first_qubit_only", "ancilla_zero",
             "ancilla_plus", "hadamard_all"]
    const, bal = CONST1_3, BAL_MIDDLE
    pc = [zero_test_prob(const, v) for v in order]
    pb = [zero_test_prob(bal, v) for v in order]
    idx = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    apply_base_style(ax)
    ax.bar(idx - 0.19, pc, 0.36, color=PALETTE["fill_green"],
           edgecolor=PALETTE["black"], linewidth=1.2, label="constant at 1")
    ax.bar(idx + 0.19, pb, 0.36, color=PALETTE["fill_blue"],
           edgecolor=PALETTE["black"], linewidth=1.2, label=r"balanced $f = x_1$")
    for i in idx:
        ax.text(i - 0.19, pc[i] + 0.02, f"{pc[i]:.3f}", ha="center", va="bottom",
                fontsize=8.5, color=PALETTE["black"])
        ax.text(i + 0.19, pb[i] + 0.02, f"{pb[i]:.3f}", ha="center", va="bottom",
                fontsize=8.5, color=PALETTE["black"])
        if pc[i] == pb[i] or (pc[i] < 1 - 1e-9) or (pb[i] > 1e-9):
            ax.text(i, 1.20, "broken", ha="center", va="center", fontsize=10,
                    color=PALETTE["red"])
    ax.set_xticks(idx)
    ax.set_xticklabels([VARIANT_LABEL[v] for v in order], rotation=22, ha="right",
                       fontsize=9, color=PALETTE["black"])
    ax.set_ylim(0, 1.32)
    ax.set_ylabel("probability the zero-test passes", color=PALETTE["black"])
    ax.legend(loc="center right", fontsize=9)
    fig.suptitle("Four ways to build the right idea wrong",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: the design works only when the green bar is 1 and the blue "
             "bar is 0. Every other column either answers the same way for both "
             "functions or answers confidently and wrongly.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    return fig


def fig_39_6():
    """Classical worst case against the single quantum query."""
    ns = list(range(1, 13))
    classical = [classical_worst_case(n) for n in ns]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    apply_base_style(ax)
    ax.semilogy(ns, classical, marker="o", ms=7, lw=2.4, color=PALETTE["red"],
                label=r"classical worst case  $2^{n-1}+1$")
    ax.semilogy(ns, [1] * len(ns), marker="s", ms=7, lw=2.4, color=PALETTE["green"],
                label="Deutsch-Jozsa  1")
    for n, c in zip(ns, classical):
        if n in (1, 4, 8, 12):
            ax.annotate(str(c), (n, c), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=9, color=PALETTE["black"])
    ax.set_xlabel("number of input bits  $n$", color=PALETTE["black"])
    ax.set_ylabel("function evaluations", color=PALETTE["black"])
    ax.set_xticks(ns)
    ax.grid(True, which="both", axis="y", color=PALETTE["black"], alpha=0.15)
    ax.legend(fontsize=10, loc="upper left")
    fig.suptitle("One query, for any n, on a promise nobody hands out by accident",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: the vertical axis is logarithmic, so the widening gap is an "
             "exponential one. The catch is not in the graph -- it is in the promise "
             "that the function is balanced or constant and nothing else.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    return fig


register_figure("fig_39_1_arrow_diagrams.png", fig_39_1)
register_figure("fig_39_2_sign_pattern.png", fig_39_2)
register_figure("fig_39_3_circuits.png", fig_39_3)
register_figure("fig_39_4_zero_probability.png", fig_39_4)
register_figure("fig_39_5_broken_variants.png", fig_39_5)
register_figure("fig_39_6_query_cost.png", fig_39_6)


# ===========================================================================
# WIDGETS
# ===========================================================================

def _draw_dj_run(n, kind, seed=0):
    """Bar chart of the top-register distribution for a chosen n and function type."""
    truth = make_function(n, kind, seed)
    probs = dj_top_probs(truth)
    labels = [_bits(z, n) for z in range(2 ** n)]
    vals = [probs[l] for l in labels]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    apply_base_style(ax)
    colors = [PALETTE["fill_green"] if l == "0" * n else PALETTE["fill_blue"]
              for l in labels]
    ax.bar(range(len(labels)), vals, color=colors, edgecolor=PALETTE["black"],
           linewidth=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90 if n > 3 else 0, fontsize=8.5,
                       color=PALETTE["black"])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.set_xlabel("measured top register", color=PALETTE["black"])
    p0 = probs["0" * n]
    ax.set_title(f"n = {n},  {kind},  actually {classify(truth)}\n"
                 f"P(all zeros) = {p0:.4f}   verdict: {dj_verdict(truth)}",
                 fontsize=11, color=PALETTE["black"])
    ax.text(0.5, -0.42,
            "The green bar is the only outcome the algorithm reads as 'constant'.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.4,
            color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_dj_run():
    """Interactive: choose n and a function type, see the top-register distribution."""
    import ipywidgets as W
    from IPython.display import display

    n_sl = W.IntSlider(value=3, min=2, max=5, step=1, description="n:")
    kind_dd = W.Dropdown(options=["constant-0", "constant-1", "balanced", "neither"],
                         value="balanced", description="f is:")
    seed_sl = W.IntSlider(value=0, min=0, max=9, step=1, description="seed:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_dj_run(n_sl.value, kind_dd.value, seed_sl.value)
            show_and_close(fig)

    for w in (n_sl, kind_dd, seed_sl):
        w.observe(update, "value")
    update()
    display(W.VBox([W.HBox([n_sl, kind_dd, seed_sl]), out]))


def _draw_state_trace(step, kind, variant="correct", seed=0):
    """Amplitude bar chart of the three-qubit-plus-ancilla state at phi_step."""
    truth = make_function(3, kind, seed)
    label, state = dj_trace(truth, variant)[step]
    amps = np.asarray(state).ravel().real
    fig, ax = plt.subplots(figsize=(9.4, 4.0))
    apply_base_style(ax)
    colors = [PALETTE["fill_pink"] if a < -1e-12 else PALETTE["fill_blue"]
              for a in amps]
    ax.bar(range(len(amps)), amps, color=colors, edgecolor=PALETTE["black"],
           linewidth=1.0)
    ax.axhline(0, color=PALETTE["black"], lw=1.0)
    ax.set_xticks(range(len(amps)))
    ax.set_xticklabels([f"{_bits(i >> 1, 3)}|{i & 1}" for i in range(len(amps))],
                       rotation=90, fontsize=7.5, color=PALETTE["black"])
    ax.set_ylabel("amplitude", color=PALETTE["black"])
    ax.set_title(f"$|\\varphi_{step}\\rangle$   (top register | ancilla),  "
                 f"f is {kind}, variant = {variant}",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0.5, -0.52,
            "Pink bars are negative amplitudes. Watch them appear at step 2 and cancel "
            "at step 3.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.4,
            color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_state_trace():
    """Interactive: step through |phi_0> .. |phi_3> of the Deutsch-Jozsa circuit."""
    import ipywidgets as W
    from IPython.display import display

    step_sl = W.IntSlider(value=0, min=0, max=3, step=1, description="step:")
    kind_dd = W.Dropdown(options=["constant-0", "constant-1", "balanced", "neither"],
                         value="balanced", description="f is:")
    var_dd = W.Dropdown(options=list(VARIANTS), value="correct", description="variant:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_state_trace(step_sl.value, kind_dd.value, var_dd.value)
            show_and_close(fig)

    for w in (step_sl, kind_dd, var_dd):
        w.observe(update, "value")
    update()
    display(W.VBox([W.HBox([step_sl, kind_dd, var_dd]), out]))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    # ---- Exercise 6.2.1, worked out
    assert count_all_functions(1) == 4 and count_balanced(1) == 2
    assert count_all_functions(2) == 16 and count_balanced(2) == 6
    assert count_all_functions(3) == 256 and count_balanced(3) == 70
    assert count_all_functions(4) == 65536 and count_balanced(4) == 12870
    assert all(count_constant(n) == 2 for n in range(1, 6))
    assert count_neither(1) == 0          # every one-bit function keeps the promise
    assert count_neither(2) == 8
    assert classical_worst_case(1) == 2 and classical_worst_case(3) == 5

    # ---- U_f, and the book's matrix (6.46) reproduced exactly
    BOOK_646 = np.zeros((8, 8), dtype=int)
    for _r, _c in [(1, 0), (0, 1), (3, 2), (2, 3), (4, 4), (5, 5), (6, 6), (7, 7)]:
        BOOK_646[_r, _c] = 1
    assert np.allclose(np.real(uf_matrix(EXAMPLE_645)), BOOK_646)
    assert uf_is_self_inverse(EXAMPLE_645)
    assert uf_is_self_inverse(EXERCISE_622) and uf_is_self_inverse(EXERCISE_623)
    # Exercise 6.2.3: the constant-1 function gives I_4 tensor X
    assert np.allclose(uf_matrix(EXERCISE_623), tensor(np.eye(4, dtype=complex), X))
    # Exercise 6.2.2 is the identity on x = 00, 01 and a swap on x = 10, 11
    _M622 = np.real(uf_matrix(EXERCISE_622)).astype(int)
    assert np.allclose(_M622[:4, :4], np.eye(4, dtype=int))
    assert np.allclose(_M622[4:, 4:], np.kron(np.eye(2, dtype=int),
                                              np.array([[0, 1], [1, 0]])))

    # ---- the Hadamard derivation
    for _n in range(1, 7):
        assert verify_hadamard_closed_form(_n)
        assert verify_scalar_coefficient(_n)
        assert verify_uniform_superposition(_n)
    for _n in range(1, 5):
        assert verify_hadamard_on_basis(_n)
    for _n in range(2, 6):
        assert toggle_check(_n)
    assert np.allclose(sign_matrix(1), np.array([[1, 1], [1, -1]]))
    assert np.allclose(sign_matrix(2), np.array([[1, 1, 1, 1], [1, -1, 1, -1],
                                                 [1, 1, -1, -1], [1, -1, -1, 1]]))
    # equation (6.60), copied out of the book by hand
    BOOK_660 = np.array([
        [1,  1,  1,  1,  1,  1,  1,  1],
        [1, -1,  1, -1,  1, -1,  1, -1],
        [1,  1, -1, -1,  1,  1, -1, -1],
        [1, -1, -1,  1,  1, -1, -1,  1],
        [1,  1,  1,  1, -1, -1, -1, -1],
        [1, -1,  1, -1, -1,  1, -1,  1],
        [1,  1, -1, -1, -1, -1,  1,  1],
        [1, -1, -1,  1, -1,  1,  1, -1]])
    assert np.allclose(sign_matrix(3), BOOK_660)
    assert np.allclose(hadamard_n(3), BOOK_660 / (2 * math.sqrt(2)))
    for _a, _b, _s, _x, _sa, _sx in addition_vs_xor_table():
        assert _sa == _sx and _x in (0, 1)
    assert all(verify_bilinearity(3).values())
    assert abs(scalar_coefficient(3) - 1 / (2 * math.sqrt(2))) < 1e-12

    # ---- the failed attempt of circuit (6.65)
    for _t in (CONST0_3, CONST1_3, BAL_PARITY, NEITHER_3):
        for _x, _fx, _sign, _p in failed_report(_t):
            assert abs(_p - 1.0) < 1e-12          # you get back exactly what you put in
            assert _sign == (-1) ** _fx
    # at n = 1 the failed circuit cannot separate the two constants either
    assert failed_states_are_indistinguishable((0, 0), (1, 1), "0")
    assert failed_states_are_indistinguishable(CONST0_3, CONST1_3, "101")
    assert failed_states_are_indistinguishable(BAL_FIRST, BAL_MIDDLE, "000")

    # ---- the real algorithm
    for _t in (CONST0_3, CONST1_3):
        assert abs(prob_top_zero(_t) - 1.0) < 1e-12
        assert dj_verdict(_t) == "constant"
    for _t in (BAL_FIRST, BAL_MIDDLE, BAL_PARITY, BAL_LUMPY):
        assert prob_top_zero(_t) < 1e-12
        assert dj_verdict(_t) == "balanced"
    for _n in (2, 3, 4, 5):
        for _k in ("constant-0", "constant-1", "balanced"):
            _t = make_function(_n, _k, seed=3)
            assert dj_verdict(_t) == classify(_t)
    for _, _t in CATALOGUE_3:
        assert abs(prob_top_zero(_t) - prob_top_zero_closed_form(_t)) < 1e-12
        assert verify_double_sum(_t)

    # ---- Exercise 6.2.5: neither balanced nor constant
    for _t in (NEITHER_1, NEITHER_2, NEITHER_3, NEITHER_7):
        _p = prob_top_zero(_t)
        assert 0 < _p < 1
        assert dj_verdict(_t).startswith("ambiguous")
    assert abs(prob_top_zero(NEITHER_1) - 0.5625) < 1e-12
    assert abs(prob_top_zero(NEITHER_2) - 0.25) < 1e-12
    assert abs(prob_top_zero(NEITHER_3) - 0.0625) < 1e-12

    # ---- the four designer's-error variants really do fail
    # 1. no final Hadamard layer: uniform, whatever f is
    for _t in (CONST0_3, CONST1_3, BAL_PARITY):
        assert abs(zero_test_prob(_t, "no_final_h") - 1 / 8) < 1e-12
    assert dj_is_wrong(CONST1_3, "no_final_h") and dj_is_wrong(BAL_PARITY, "no_final_h")
    # 2. testing only the first top qubit: f = x_1 is balanced but always passes
    assert abs(zero_test_prob(BAL_MIDDLE, "first_qubit_only") - 1.0) < 1e-12
    assert dj_is_wrong(BAL_MIDDLE, "first_qubit_only")
    assert not dj_is_wrong(BAL_FIRST, "first_qubit_only")   # and sometimes it survives
    # 3. ancilla in |0>: balanced functions pass the test half the time
    assert abs(zero_test_prob(CONST1_3, "ancilla_zero") - 1.0) < 1e-12
    for _t in (BAL_FIRST, BAL_MIDDLE, BAL_PARITY, BAL_LUMPY):
        assert abs(zero_test_prob(_t, "ancilla_zero") - 0.5) < 1e-12
        assert dj_is_wrong(_t, "ancilla_zero")
    #    ancilla in |+>: no phase kickback at all, everything looks constant
    for _t in (CONST0_3, BAL_PARITY, NEITHER_3):
        assert abs(zero_test_prob(_t, "ancilla_plus") - 1.0) < 1e-12
    assert dj_is_wrong(BAL_PARITY, "ancilla_plus")
    # 4. n+1 Hadamards: the top marginal is untouched, but the n+1-bit test never passes
    for _t in (CONST0_3, CONST1_3, BAL_PARITY, NEITHER_3):
        assert np.allclose(list(dj_top_probs(_t, "hadamard_all").values()),
                           list(dj_top_probs(_t, "correct").values()))
        assert zero_test_prob(_t, "hadamard_all") < 1e-12
    assert dj_is_wrong(CONST0_3, "hadamard_all") and dj_is_wrong(CONST1_3, "hadamard_all")

    # ---- figures and widget backing functions
    for _name, _builder in list(FIGURE_MAP.items()):
        if _name.startswith("fig_39_"):
            plt.close(_builder())
    render_all()
    plt.close(_draw_dj_run(3, "balanced"))
    plt.close(_draw_dj_run(4, "neither"))
    plt.close(_draw_state_trace(2, "balanced"))
    plt.close(_draw_state_trace(3, "constant-1", "no_final_h"))
    print("qc_support_m39 self-test OK:",
          sum(1 for k in FIGURE_MAP if k.startswith("fig_39_")), "figures")
