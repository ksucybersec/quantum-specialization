"""qc_support_m41.py: figures, widgets, and toy code for Module 41.

Module 41. Grover's Search from First Principles.

Yanofsky & Mannucci build Grover's algorithm out of two tricks that are each
useless on their own: phase inversion, and inversion about the mean. This file
carries the arithmetic for that derivation -- the failed first circuit (6.102),
the phase-inversion circuit (6.108), the five-number inversion example, the
matrix -I + 2A, and the full algorithm of circuit (6.134). There is no geometry
anywhere in this file, deliberately; module 35 did the geometry.

Begins with ``from qc_support import *`` to reuse the shared palette, gates,
tensor helpers and the figure registry, and so it can be tested headless.

Everything here is exact, pure-NumPy statevector arithmetic on small registers.
Bit order is BIG-endian throughout: qubit 0 is the leftmost character of a basis
label, matching the way the lecture writes its kets, and matching module 36.

Register layout for the search circuits:

    qubits 0 .. n-1   top register     (holds |x>, the string we are hunting)
    qubit  n          bottom register  (holds |y>, the answer wire of U_f)

so a basis index is ``x * 2 + y`` and U_f sends |x, y> to |x, f(x) XOR y>.

Figures:
  fig_41_1  the five numbers 53 38 17 23 79 before and after inversion (Figs 6.1, 6.2)
  fig_41_2  the failed first circuit (6.102), phase inversion (6.108), Grover (6.134)
  fig_41_3  amplitude bars through every step of Example 6.4.2, n = 3, target 101
  fig_41_4  the overcooking curve: success probability against iteration count
  fig_41_5  the four designer's-error variants side by side
  fig_41_6  the two book failures measured: attempt 1 and phase inversion alone

Run headless self-test:  python3 qc_support_m41.py
"""

from qc_support import *

import math
from fractions import Fraction

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ===========================================================================
# TOY ROUTINES
# ===========================================================================

def _bits(x, n):
    """Return the length-n bit string of integer x, most significant bit first."""
    return format(x, f"0{n}b")


def labels(n):
    """Every length-n basis label, in counting order."""
    return [_bits(i, n) for i in range(2 ** n)]


# --------------------------------------------------------------------------
# Section 41.1 -- the classical cost of unordered search
# --------------------------------------------------------------------------

def classical_costs(m):
    """(worst case, average, Grover's promise) query counts for m unordered items.

    The book states it flatly on page 196: classically the worst case takes m
    queries and the average takes m/2, while Grover does the job in sqrt(m).
    """
    return m, m / 2.0, math.sqrt(m)


def classical_table(sizes=(4, 8, 16, 64, 256, 1024, 1 << 20)):
    """Rows of (m, worst, average, sqrt(m), ratio) for a table in the notebook."""
    rows = []
    for m in sizes:
        w, a, g = classical_costs(m)
        rows.append((m, w, a, g, a / g))
    return rows


# --------------------------------------------------------------------------
# Section 41.2 -- f as the unitary matrix U_f
# --------------------------------------------------------------------------

def f_value(x, x0):
    """Equation (6.100): f(x) = 1 exactly when x is the marked string x0.

    Both arguments may be given as bit strings or as integers.
    """
    xi = int(x, 2) if isinstance(x, str) else int(x)
    ti = int(x0, 2) if isinstance(x0, str) else int(x0)
    return 1 if xi == ti else 0


def marked_index(x0):
    """Integer index of the marked string, given as a bit string."""
    return int(x0, 2)


def uf_matrix(n, x0):
    """Equation (6.101) for general n: the permutation matrix of

        U_f : |x, y>  ->  |x, f(x) XOR y>

    on n+1 qubits, where f picks out the single string ``x0``. Basis order is
    00,0  00,1  01,0  01,1  ... exactly as the book prints it.
    """
    N = 2 ** n
    tgt = marked_index(x0)
    M = np.zeros((2 * N, 2 * N), dtype=complex)
    for x in range(N):
        fx = 1 if x == tgt else 0
        for y in (0, 1):
            M[x * 2 + (y ^ fx), x * 2 + y] = 1.0
    return M


def format_uf(n, x0, zero="."):
    """The U_f matrix as the book prints it, with row and column labels.

    Zeros are shown as ``zero`` (the book leaves them blank; a dot keeps the
    columns lined up on a terminal).
    """
    M = np.real(uf_matrix(n, x0))
    heads = [f"{_bits(x, n)},{y}" for x in range(2 ** n) for y in (0, 1)]
    w = max(len(h) for h in heads) + 1
    out = [" " * (w + 2) + "".join(f"{h:>{w}}" for h in heads)]
    for i, h in enumerate(heads):
        row = "".join(f"{('1' if M[i, j] else zero):>{w}}" for j in range(len(heads)))
        out.append(f"{h:>{w}}  " + row)
    return "\n".join(out)


def all_uf_matrices_n2():
    """Exercise 6.4.1: the four functions {0,1}^2 -> {0,1} with exactly one
    x such that f(x) = 1. The book prints the one for "10"; these are all four.
    """
    return {b: uf_matrix(2, b) for b in labels(2)}


def uf_is_unitary(M):
    """A U_f built this way is a permutation matrix, hence its own inverse."""
    return bool(np.allclose(M @ M.conj().T, np.eye(M.shape[0]))) and \
        bool(np.allclose(M @ M, np.eye(M.shape[0])))


# --------------------------------------------------------------------------
# Section 41.3 -- ATTEMPT 1, circuit (6.102): superpose, evaluate, measure
# --------------------------------------------------------------------------

def _kron_top(op_top, n):
    """Embed a 2^n operator on the top register into the (n+1)-qubit space."""
    return np.kron(op_top, np.eye(2, dtype=complex))


def attempt1_trace(n, x0):
    """Circuit (6.102): H^{tensor n} on the top wires, then U_f, then measure.

    Returns [(label, state), ...] for equations (6.104), (6.105) and (6.106).
    """
    phi0 = ket("0" * (n + 1))
    phi1 = _kron_top(hadamard_n(n), n) @ phi0
    phi2 = uf_matrix(n, x0) @ phi1
    return [("phi_0", phi0), ("phi_1", phi1), ("phi_2", phi2)]


def top_probs(state, n):
    """Marginal distribution over the top register: sum the Born probabilities
    of the two basis states that share the same top n bits."""
    p = probabilities(state)
    return {_bits(x, n): float(p[2 * x] + p[2 * x + 1]) for x in range(2 ** n)}


def bottom_probs(state, n):
    """Marginal distribution over the single bottom qubit."""
    p = probabilities(state)
    return {"0": float(sum(p[2 * x] for x in range(2 ** n))),
            "1": float(sum(p[2 * x + 1] for x in range(2 ** n)))}


def attempt1_conditional_top(n, x0):
    """The one consolation prize of attempt 1.

    Measuring the bottom qubit gives |1> with probability 1/2^n. Because the two
    registers are entangled, conditioning on that outcome collapses the top
    register onto the answer. Returns (p_one, conditional top distribution).
    """
    state = attempt1_trace(n, x0)[-1][1]
    p = probabilities(state)
    branch = np.array([p[2 * x + 1] for x in range(2 ** n)])
    p_one = float(branch.sum())
    cond = branch / p_one if p_one > 0 else branch
    return p_one, {_bits(x, n): float(cond[x]) for x in range(2 ** n)}


def attempt1_verdict(n, x0):
    """True when attempt 1 leaves the top register exactly uniform -- which is
    to say, when it has told us nothing at all."""
    probs = top_probs(attempt1_trace(n, x0)[-1][1], n)
    return all(abs(v - 1.0 / 2 ** n) < 1e-12 for v in probs.values())


# --------------------------------------------------------------------------
# Section 41.4 -- TRICK 1, phase inversion, circuit (6.108)
# --------------------------------------------------------------------------

def phase_inversion_trace(n, x0, top="uniform"):
    """Circuit (6.108): the bottom qubit starts in |1> and gets a Hadamard, so
    U_f writes its answer into a phase instead of into a wire.

    ``top`` is either the string "uniform" (the top register is Hadamarded into
    an equal superposition first, which is what the algorithm actually does) or
    a length-n bit string, which is the arbitrary |x> of equations (6.110)ff.

    Returns [(label, state), ...] for (6.110), (6.111) and (6.112)/(6.113).
    """
    if top == "uniform":
        phi0 = _kron_top(hadamard_n(n), n) @ ket("0" * n + "1")
    else:
        phi0 = ket(top + "1")
    phi1 = np.kron(np.eye(2 ** n, dtype=complex), H) @ phi0
    phi2 = uf_matrix(n, x0) @ phi1
    return [("phi_0", phi0), ("phi_1", phi1), ("phi_2", phi2)]


def factor_out_minus(state, n):
    """Given a state of the form |psi> tensor (|0> - |1>)/sqrt2, return |psi>.

    Raises if the state does not factor that way, which is the point: after
    phase inversion it always does, so the bottom qubit can be thrown away.
    """
    amps = np.asarray(state).ravel()
    top = np.array([amps[2 * x] for x in range(2 ** n)]) * math.sqrt(2)
    low = np.array([amps[2 * x + 1] for x in range(2 ** n)]) * math.sqrt(2)
    if not np.allclose(low, -top):
        raise ValueError("state does not factor as |psi> tensor |->")
    return top.reshape(-1, 1)


def phase_inversion_amplitudes(n, x0):
    """The top-register amplitude vector after one phase inversion of the
    uniform superposition. For n = 2 and x0 = "10" this is the book's
    [1/2, 1/2, -1/2, 1/2] on page 198."""
    return np.real(factor_out_minus(phase_inversion_trace(n, x0)[-1][1], n)).ravel()


def phase_inversion_operator(n, x0):
    """Phase inversion with the bottom qubit already factored out: the diagonal
    matrix that sends |x> to (-1)^{f(x)} |x>."""
    d = np.ones(2 ** n)
    d[marked_index(x0)] = -1.0
    return np.diag(d).astype(complex)


def phase_inversion_is_useless(n, x0):
    """The failure of Trick 1, stated as a boolean.

    Returns (amplitudes, probabilities, all_equal). The amplitudes differ in
    sign; the probabilities are all 1/2^n. Changing phase separates the phases
    but not the probabilities, so a measurement learns nothing.
    """
    amps = phase_inversion_amplitudes(n, x0)
    probs = amps ** 2
    return amps, probs, bool(np.allclose(probs, 1.0 / 2 ** n))


# --------------------------------------------------------------------------
# Section 41.5 -- TRICK 2, inversion about the mean (no quantum content)
# --------------------------------------------------------------------------

BOOK_NUMBERS = [53, 38, 17, 23, 79]          # Figure 6.1
EXERCISE_642_NUMBERS = [5, 38, 62, 58, 21, 35]


def mean_of(values):
    """The plain arithmetic average a."""
    return float(np.mean(np.asarray(values, dtype=float)))


def invert_about_mean(values):
    """Equation (6.115): v' = -v + 2a, with a the average of the sequence."""
    v = np.asarray(values, dtype=float)
    return -v + 2 * mean_of(v)


def inversion_report(values):
    """Everything the notebook wants to print about one inversion: the numbers,
    the average, the inverted numbers, and the (unchanged) new average."""
    v = np.asarray(values, dtype=float)
    a = mean_of(v)
    vp = invert_about_mean(v)
    return {"values": v, "average": a, "inverted": vp,
            "new_average": mean_of(vp),
            "distances": a - v, "new_distances": a - vp}


def averaging_matrix(m):
    """Equations (6.116) and (6.122): the m-by-m matrix every entry of which is
    1/m. Multiplying a vector by it replaces every entry with the average."""
    return np.full((m, m), 1.0 / m)


def inversion_matrix(m, sign_slip=False):
    """Equations (6.119) and (6.123): -I + 2A.

    ``sign_slip=True`` returns +I - 2A instead, which is the designer's error of
    section 41.9.4 -- a perfectly unitary matrix that does the wrong thing.
    """
    A = averaging_matrix(m)
    return (np.eye(m) - 2 * A) if sign_slip else (-np.eye(m) + 2 * A)


def check_idempotent(m):
    """Exercise 6.4.3, numerically: A^2 = A."""
    A = averaging_matrix(m)
    return bool(np.allclose(A @ A, A))


def check_unitary(m):
    """Equation (6.124): (-I+2A)(-I+2A) = I - 4A + 4A^2 = I - 4A + 4A = I."""
    M = inversion_matrix(m)
    return bool(np.allclose(M @ M, np.eye(m))) and bool(np.allclose(M, M.T))


def check_inversion_matrix(values):
    """Equation (6.120)/(6.121): (-I + 2A)V = V'."""
    v = np.asarray(values, dtype=float)
    return bool(np.allclose(inversion_matrix(len(v)) @ v, invert_about_mean(v)))


# --------------------------------------------------------------------------
# Section 41.6 -- Example 6.4.1 and Exercise 6.4.4: the two tricks together
# --------------------------------------------------------------------------

def example_641_rounds(rounds=4, start=(10, 10, 10, 10, 10), marked=3):
    """Example 6.4.1 and Exercise 6.4.4 as a table.

    Each round is one phase inversion of ``marked`` followed by one inversion
    about the mean. Returns a list of dicts, one per round, carrying the
    inverted vector, the average, the resulting vector, the book's "separation"
    (marked entry minus the others) and the Born probability of the marked
    entry once the vector is normalised.
    """
    v = np.asarray(start, dtype=float)
    norm2 = float(v @ v)
    out = [{"round": 0, "vector": v.copy(), "phase_inverted": v.copy(),
            "average": mean_of(v), "separation": 0.0,
            "probability": float(v[marked] ** 2 / norm2)}]
    for r in range(1, rounds + 1):
        pi = v.copy()
        pi[marked] = -pi[marked]
        a = mean_of(pi)
        v = -pi + 2 * a
        others = np.delete(v, marked)
        out.append({"round": r, "phase_inverted": pi, "average": a,
                    "vector": v.copy(),
                    "separation": float(v[marked] - others[0]),
                    "probability": float(v[marked] ** 2 / norm2)})
    return out


# --------------------------------------------------------------------------
# Section 41.7-41.8 -- the algorithm itself
# --------------------------------------------------------------------------

def uniform_state(n):
    """Step 2: H^{tensor n} on |0> gives the flat vector of 1/sqrt(2^n)."""
    return np.ones(2 ** n) / math.sqrt(2 ** n)


def grover_step(v, idx, phase=True, diffuse=True, sign_slip=False,
                abs_mean=False, half_mean=False):
    """One pass of Step 3: phase inversion then inversion about the mean.

    The keyword arguments exist so section 41.9 can break the algorithm in each
    of the ways a student actually breaks it:

      phase=False      Step 3a skipped entirely
      diffuse=False    Step 3b skipped entirely
      sign_slip=True   +I - 2A instead of -I + 2A
      abs_mean=True    the mean of the absolute values instead of the signed mean
      half_mean=True   v' = -v + a, the doubling in (6.115) forgotten
    """
    w = np.array(v, dtype=float, copy=True)
    if phase:
        w[idx] = -w[idx]
    if diffuse:
        if abs_mean:
            w = -w + 2 * float(np.mean(np.abs(w)))
        elif half_mean:
            w = -w + float(np.mean(w))
        elif sign_slip:
            w = w - 2 * float(np.mean(w))
        else:
            w = -w + 2 * float(np.mean(w))
    return w


def grover_states(n, x0, iterations, **kw):
    """The state after 0, 1, ... ``iterations`` passes of Step 3."""
    idx = marked_index(x0)
    v = uniform_state(n)
    out = [v.copy()]
    for _ in range(iterations):
        v = grover_step(v, idx, **kw)
        out.append(v.copy())
    return out


def grover_substep_trace(n, x0, iterations):
    """The book's own labelling of Example 6.4.2: phi_1, phi_2, then phi_3a and
    phi_3b once per round. Returns [(label, vector), ...]."""
    idx = marked_index(x0)
    trace = [("phi_1", np.eye(2 ** n)[0]), ("phi_2", uniform_state(n))]
    v = uniform_state(n)
    for r in range(1, iterations + 1):
        a = v.copy()
        a[idx] = -a[idx]
        trace.append((f"phi_3a (round {r})", a.copy()))
        v = -a + 2 * mean_of(a)
        trace.append((f"phi_3b (round {r})", v.copy()))
    return trace


def success_probability(v, x0):
    """Born probability of measuring the marked string."""
    v = np.asarray(v, dtype=float)
    return float(v[marked_index(x0)] ** 2 / (v @ v))


def grover_probability(n, x0, iterations, **kw):
    """Success probability after a given number of passes."""
    return success_probability(grover_states(n, x0, iterations, **kw)[-1], x0)


def optimal_iterations(n, t=1):
    """The honest iteration count, floor((pi/4) sqrt(2^n / t)).

    The book says "sqrt(2^n) times", which is the right order of magnitude and
    the wrong constant; section 41.9.1 shows what the difference costs.
    """
    return int(math.floor(math.pi / 4 * math.sqrt(2 ** n / t)))


def book_iteration_count(n):
    """What the book literally says in Step 3: sqrt(2^n), rounded down."""
    return int(math.floor(math.sqrt(2 ** n)))


def success_curve(n, x0=None, kmax=None, **kw):
    """Success probability against iteration count, for the overcooking plots."""
    if x0 is None:
        x0 = "1" * n
    if kmax is None:
        kmax = 4 * optimal_iterations(n) + 4
    return np.array([grover_probability(n, x0, k, **kw) for k in range(kmax + 1)])


def worst_iteration(n, x0=None, kmax=None):
    """The iteration count at which the algorithm is at its most useless, and
    the probability there, compared against blind guessing."""
    curve = success_curve(n, x0, kmax)
    k = int(np.argmin(curve))
    return k, float(curve[k]), 1.0 / 2 ** n


def first_worse_than_guessing(n, x0=None, kmax=None):
    """The first iteration count strictly past the optimum at which the
    algorithm does worse than picking a string at random."""
    curve = success_curve(n, x0, kmax)
    opt = optimal_iterations(n)
    for k in range(opt + 1, len(curve)):
        if curve[k] < 1.0 / 2 ** n:
            return k, float(curve[k]), 1.0 / 2 ** n
    return None


# --------------------------------------------------------------------------
# Exact fractions, so the book's printed amplitudes can be checked as printed
# --------------------------------------------------------------------------

def exact_units(v, n):
    """Express every amplitude as an exact rational multiple of 1/sqrt(2^n).

    Every number the book prints in Example 6.4.2 is of that shape -- 1/sqrt8,
    5/(2 sqrt8), 11/(4 sqrt8) -- so this turns a float vector back into the
    fractions on the page.
    """
    scale = math.sqrt(2 ** n)
    return [Fraction(float(a) * scale).limit_denominator(10 ** 6) for a in np.asarray(v).ravel()]


def format_units(v, n):
    """A printable one-line rendering of :func:`exact_units`."""
    fr = exact_units(v, n)
    body = ", ".join(str(f) for f in fr)
    return f"[{body}]  (in units of 1/sqrt({2 ** n}))"


def example_642_table(n=3, x0="101", iterations=2):
    """Example 6.4.2 as the book prints it: every state from the uniform
    superposition onward, with amplitudes as exact rational multiples of
    1/sqrt(2^n).

    The state |phi_1> = |0...0> is deliberately left out. Its single amplitude
    is 1, which is not a rational multiple of 1/sqrt(8), so these units simply
    do not apply to it -- a reminder that "amplitude in units of 1/sqrt(N)" is
    a convenience of this particular example and not a law.
    """
    return [(label, format_units(v, n))
            for label, v in grover_substep_trace(n, x0, iterations)
            if label != "phi_1"]


BOOK_642_EXPECTED = {
    "phi_2":              ["1"] * 8,
    "phi_3a (round 1)":   ["1"] * 5 + ["-1"] + ["1"] * 2,
    "phi_3b (round 1)":   ["1/2"] * 5 + ["5/2"] + ["1/2"] * 2,
    "phi_3a (round 2)":   ["1/2"] * 5 + ["-5/2"] + ["1/2"] * 2,
    "phi_3b (round 2)":   ["-1/4"] * 5 + ["11/4"] + ["-1/4"] * 2,
}


def check_example_642():
    """Verify every fraction the book prints for Example 6.4.2 (n = 3, "101").

    Returns [(label, printed, computed, match), ...] covering equations (6.136)
    through (6.146), plus the two decimals of equation (6.146)'s remark.
    """
    trace = dict(grover_substep_trace(3, "101", 2))
    rows = []
    for label, printed in BOOK_642_EXPECTED.items():
        got = [str(f) for f in exact_units(trace[label], 3)]
        rows.append((label, printed, got, got == printed))
    return rows


def check_example_642_decimals():
    """The book's "For the record": 11/(4 sqrt8) = 0.97227, -1/(4 sqrt8) = -0.08839."""
    v = grover_substep_trace(3, "101", 2)[-1][1]
    return (float(v[marked_index("101")]), float(v[0]),
            abs(v[marked_index("101")] - 0.97227) < 5e-6,
            abs(v[0] + 0.08839) < 5e-6)


def check_example_642_averages():
    """Equations (6.138) and (6.143): a = 3/(4 sqrt8), then a = 1/(8 sqrt8)."""
    trace = dict(grover_substep_trace(3, "101", 2))
    a1 = mean_of(trace["phi_3a (round 1)"])
    a2 = mean_of(trace["phi_3a (round 2)"])
    return (Fraction(a1 * math.sqrt(8)).limit_denominator(10 ** 6),
            Fraction(a2 * math.sqrt(8)).limit_denominator(10 ** 6))


def exercise_645(n=4, x0="1101", rounds=4):
    """Exercise 6.4.5: the same analysis for n = 4 picking out "1101".

    Returns [(round, marked_units, other_units, probability), ...] with the
    amplitudes as exact fractions of 1/sqrt(16).
    """
    idx = marked_index(x0)
    out = []
    for k in range(rounds + 1):
        v = grover_states(n, x0, k)[-1]
        fr = exact_units(v, n)
        others = [f for j, f in enumerate(fr) if j != idx]
        out.append((k, fr[idx], others[0], success_probability(v, x0),
                    all(f == others[0] for f in others)))
    return out


# --------------------------------------------------------------------------
# Section 41.9 -- the added designer's-error cases
# --------------------------------------------------------------------------

BROKEN_VARIANTS = {
    "correct":        dict(),
    "no phase":       dict(phase=False),
    "no diffusion":   dict(diffuse=False),
    "sign slip":      dict(sign_slip=True),
    "absolute mean":  dict(abs_mean=True),
    "forgot the 2":   dict(half_mean=True),
}


def broken_run(name, n, x0, iterations):
    """Run one of the broken variants and report what it does."""
    kw = BROKEN_VARIANTS[name]
    states = grover_states(n, x0, iterations, **kw)
    return states, success_probability(states[-1], x0)


def broken_summary(n=3, x0="101", iterations=None):
    """One row per variant: the final success probability and a verdict."""
    if iterations is None:
        iterations = optimal_iterations(n)
    rows = []
    for name in BROKEN_VARIANTS:
        _, p = broken_run(name, n, x0, iterations)
        rows.append((name, p, 1.0 / 2 ** n))
    return rows


def diffusion_fixed_point(n):
    """The uniform state is a fixed point of -I + 2A.

    This is why section 41.9.2's variant does nothing at all: with no phase
    inversion to break the symmetry there is nothing for the mean to reflect.
    """
    s = uniform_state(n)
    return bool(np.allclose(inversion_matrix(2 ** n) @ s, s))


def phase_only_probabilities(n, x0, iterations):
    """Section 41.9.3: iterate phase inversion by itself and watch the
    probabilities refuse to move. Returns the list of full distributions."""
    return [np.asarray(v) ** 2 for v in grover_states(n, x0, iterations, diffuse=False)]


def sign_slip_effect(n, x0, iterations):
    """Section 41.9.4: +I - 2A instead of -I + 2A.

    Returns (final vector, success probability, is_global_phase_of_correct).

    This is the one broken variant that turns out not to be broken. Since
    +I - 2A is literally minus (-I + 2A), every round contributes an overall
    factor of -1, which is a global phase and therefore invisible. The printout
    looks alarming -- every amplitude has the wrong sign -- and the measurement
    statistics are identical to the last decimal. Module 36 met the same trap
    when its phase gate came out negated.
    """
    good = grover_states(n, x0, iterations)[-1]
    bad = grover_states(n, x0, iterations, sign_slip=True)[-1]
    same = bool(np.allclose(bad, good) or np.allclose(bad, -good))
    return bad, success_probability(bad, x0), same


def abs_mean_effect(n, x0, iterations):
    """Section 41.9.4: the mean of the absolute values instead of the signed mean.

    Returns (final vector, success probability, norm). Taking absolute values is
    not a linear operation, so the result is not a matrix at all and cannot be
    unitary; the norm drifting away from 1 is the tell.
    """
    v = grover_states(n, x0, iterations, abs_mean=True)[-1]
    return v, success_probability(v, x0), float(np.linalg.norm(v))


def half_mean_effect(n, x0, iterations):
    """Section 41.9.4: v' = -v + a, with the doubling of (6.115) forgotten.

    Returns (final vector, success probability, norm). -I + A has eigenvalues
    -1 and 0, so it is singular: it destroys the state a little at a time, and
    the norm shrinks toward zero.
    """
    v = grover_states(n, x0, iterations, half_mean=True)[-1]
    return v, success_probability(v, x0), float(np.linalg.norm(v))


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


def _meter(ax, xc, y, w=0.66, h=0.5):
    ax.add_patch(mpatches.FancyBboxPatch(
        (xc - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02",
        linewidth=1.5, edgecolor=PALETTE["black"],
        facecolor=PALETTE["fill_green"], zorder=3))
    ax.plot([xc - w * 0.3, xc + w * 0.28], [y - h * 0.22, y + h * 0.28],
            color=PALETTE["black"], lw=1.3, zorder=4)


def _lollipop(ax, values, mean, title, color):
    """One panel of Figure 6.1 / 6.2: a thick line at the mean, one stem per number."""
    apply_base_style(ax)
    m = len(values)
    xs = np.linspace(1.1, m + 0.1, m)
    span = max(abs(np.asarray(values, dtype=float) - mean).max(), 1.0)
    ax.plot([0.55, m + 0.55], [mean, mean], color=PALETTE["black"], lw=5.0,
            solid_capstyle="butt", zorder=2)
    for x, v in zip(xs, values):
        ax.plot([x, x], [mean, v], color=color, lw=2.4, zorder=3)
        ax.plot([x], [v], marker="o", markersize=8, color=color,
                markeredgecolor=PALETTE["black"], markeredgewidth=1.2, zorder=4)
        off = 0.09 * span if v >= mean else -0.09 * span
        ax.text(x, v + off, f"{v:g}", ha="center",
                va="bottom" if v >= mean else "top",
                fontsize=11, color=PALETTE["black"], zorder=5)
    ax.text(0.42, mean, f"{mean:g}", ha="right", va="center", fontsize=12,
            fontweight="bold", color=PALETTE["black"])
    ax.set_xlim(-0.15, m + 0.75)
    ax.set_ylim(mean - 1.45 * span, mean + 1.45 * span)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=11.5, color=PALETTE["black"])


def fig_41_1():
    """Figures 6.1 and 6.2: five numbers, and the same five inverted about 42."""
    rep = inversion_report(BOOK_NUMBERS)
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 6.4))
    _lollipop(axes[0], [int(v) for v in rep["values"]], rep["average"],
              "Figure 6.1 rebuilt: 53, 38, 17, 23, 79 and their average 42",
              PALETTE["blue"])
    _lollipop(axes[1], [int(v) for v in rep["inverted"]], rep["new_average"],
              "Figure 6.2 rebuilt: after the inversion, 31, 46, 67, 61, 5 "
              "-- same average",
              PALETTE["orange"])
    fig.suptitle("Inversion about the mean, with no quantum mechanics in sight",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.015,
             "How to read: the thick horizontal bar is the average. Every stem "
             "keeps its length and flips to the other side of the bar, so the "
             "average cannot move.",
             ha="center", va="bottom", fontsize=8.8, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.055, 1, 0.95))
    return fig


def fig_41_2():
    """The failed circuit (6.102), phase inversion (6.108), and Grover (6.134)."""
    fig, axes = plt.subplots(3, 1, figsize=(9.4, 9.2),
                             gridspec_kw={"height_ratios": [1.0, 1.0, 1.45]})
    for ax in axes:
        apply_base_style(ax)
        ax.axis("off")
        ax.set_xlim(0, 11)
        ax.set_ylim(0, 4)

    # ---- (a) attempt 1, circuit 6.102
    ax = axes[0]
    ys = [3.0, 1.2]
    for y in ys:
        _wire(ax, y, 1.4, 10.2)
    ax.text(1.3, ys[0], r"$|\mathbf{0}\rangle$", ha="right", va="center", fontsize=12)
    ax.text(1.3, ys[1], r"$|0\rangle$", ha="right", va="center", fontsize=12)
    _gate(ax, 3.0, ys[0], r"$H^{\otimes n}$", PALETTE["fill_amber"], w=1.0)
    ax.add_patch(mpatches.FancyBboxPatch(
        (5.2, 0.7), 1.9, 2.8, boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_blue"], zorder=2))
    ax.text(6.15, 2.1, r"$U_f$", ha="center", va="center", fontsize=13, zorder=4)
    _meter(ax, 9.0, ys[0])
    for x, lbl in [(2.0, r"$|\varphi_0\rangle$"), (4.4, r"$|\varphi_1\rangle$"),
                   (7.9, r"$|\varphi_2\rangle$")]:
        ax.text(x, 0.15, lbl, ha="center", va="bottom", fontsize=10)
    ax.set_title("(a)  Attempt 1, circuit (6.102): superpose, evaluate, measure. "
                 "It returns a uniform random string.",
                 fontsize=11, color=PALETTE["black"], loc="left")

    # ---- (b) phase inversion, circuit 6.108
    ax = axes[1]
    for y in ys:
        _wire(ax, y, 1.4, 10.2)
    ax.text(1.3, ys[0], r"$|\mathbf{x}\rangle$", ha="right", va="center", fontsize=12)
    ax.text(1.3, ys[1], r"$|1\rangle$", ha="right", va="center", fontsize=12)
    _gate(ax, 3.0, ys[1], "H", PALETTE["fill_amber"])
    ax.add_patch(mpatches.FancyBboxPatch(
        (5.2, 0.7), 1.9, 2.8, boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_blue"], zorder=2))
    ax.text(6.15, 2.1, r"$U_f$", ha="center", va="center", fontsize=13, zorder=4)
    _meter(ax, 9.0, ys[0])
    for x, lbl in [(2.0, r"$|\varphi_0\rangle$"), (4.4, r"$|\varphi_1\rangle$"),
                   (7.9, r"$|\varphi_2\rangle$")]:
        ax.text(x, 0.15, lbl, ha="center", va="bottom", fontsize=10)
    ax.set_title("(b)  Trick 1, circuit (6.108): one Hadamard moved to the bottom "
                 "wire. Still a uniform random string.",
                 fontsize=11, color=PALETTE["black"], loc="left")

    # ---- (c) the whole algorithm, circuit 6.134
    ax = axes[2]
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 6.3)
    ys = [4.0, 1.6]
    _wire(ax, ys[0], 1.4, 10.7)
    _wire(ax, ys[1], 5.0, 7.2)
    ax.text(1.3, ys[0], r"$|\mathbf{0}\rangle$", ha="right", va="center", fontsize=12)
    ax.text(4.95, ys[1], r"$|1\rangle$", ha="right", va="center", fontsize=12)
    _gate(ax, 2.5, ys[0], r"$H^{\otimes n}$", PALETTE["fill_amber"], w=1.0)
    ax.add_patch(mpatches.FancyBboxPatch(
        (3.9, 0.85), 6.1, 4.2, boxstyle="round,pad=0.02", linewidth=1.6,
        linestyle=(0, (6, 4)), edgecolor=PALETTE["black"],
        facecolor=PALETTE["white"], zorder=1))
    ax.text(6.95, 5.75, r"repeat $\sqrt{2^n}$ times", ha="center", va="center",
            fontsize=11, color=PALETTE["black"])
    ax.add_patch(mpatches.FancyBboxPatch(
        (4.35, 1.05), 2.95, 3.35, boxstyle="round,pad=0.02", linewidth=1.3,
        linestyle=(0, (2, 2)), edgecolor=PALETTE["black"],
        facecolor=PALETTE["white"], zorder=1))
    ax.text(5.8, 4.62, "phase inversion", ha="center", va="center", fontsize=9.5)
    _gate(ax, 5.65, ys[1], "H", PALETTE["fill_amber"])
    ax.add_patch(mpatches.FancyBboxPatch(
        (6.2, 1.15), 1.0, 3.15, boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_blue"], zorder=2))
    ax.text(6.7, 2.7, r"$U_f$", ha="center", va="center", fontsize=13, zorder=4)
    ax.add_patch(mpatches.FancyBboxPatch(
        (7.55, 3.15), 2.3, 1.25, boxstyle="round,pad=0.02", linewidth=1.3,
        linestyle=(0, (2, 2)), edgecolor=PALETTE["black"],
        facecolor=PALETTE["white"], zorder=1))
    ax.text(8.7, 4.62, "inversion about mean", ha="center", va="center", fontsize=9.5)
    _gate(ax, 8.7, ys[0], r"$-I + 2A$", PALETTE["fill_purple"], w=1.6)
    _meter(ax, 10.6, ys[0])
    for x, lbl in [(2.0, r"$|\varphi_1\rangle$"), (3.4, r"$|\varphi_2\rangle$"),
                   (7.5, r"$|\varphi_{3a}\rangle$"), (9.7, r"$|\varphi_{3b}\rangle$")]:
        ax.text(x, 0.15, lbl, ha="center", va="bottom", fontsize=10)
    ax.set_title("(c)  Circuit (6.134): the same two boxes, wrapped in a loop. "
                 "That loop is the whole algorithm.",
                 fontsize=11, color=PALETTE["black"], loc="left")

    fig.suptitle("Three circuits: two that fail, and the one that works",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.008,
             "How to read: (a) and (b) differ only in where the Hadamard on the "
             "bottom wire goes, and both measure a uniform distribution. Only the "
             "loop in (c) turns a phase into a probability.",
             ha="center", va="bottom", fontsize=8.8, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.045, 1, 0.965))
    return fig


def fig_41_3():
    """Amplitude bars at every labelled step of Example 6.4.2 (n = 3, "101")."""
    trace = grover_substep_trace(3, "101", 2)[1:]     # drop |phi_1> = |000>
    fig, axes = plt.subplots(1, len(trace), figsize=(11.4, 3.8), sharey=True)
    labs = labels(3)
    idx = marked_index("101")
    for ax, (name, v) in zip(axes, trace):
        apply_base_style(ax)
        colors = [PALETTE["red"] if j == idx else
                  (PALETTE["fill_pink"] if v[j] < 0 else PALETTE["fill_blue"])
                  for j in range(8)]
        ax.bar(range(8), v, color=colors, edgecolor=PALETTE["black"], linewidth=1.0)
        ax.axhline(0, color=PALETTE["black"], lw=1.0)
        ax.axhline(mean_of(v), color=PALETTE["green"], lw=1.8, linestyle="--")
        ax.set_xticks(range(8))
        ax.set_xticklabels(labs, rotation=90, fontsize=7.5, color=PALETTE["black"])
        sub = name.split()[0][4:]
        rnd = name[name.find("round"):-1] if "round" in name else "start"
        ax.set_title(f"$|\\varphi_{{{sub}}}\\rangle$\n{rnd}",
                     fontsize=9.4, color=PALETTE["black"])
        ax.set_ylim(-1.15, 1.15)
    axes[0].set_ylabel("amplitude", color=PALETTE["black"])
    fig.suptitle("Example 6.4.2 step by step: n = 3, f picks out 101. "
                 "Final amplitude 11/(4$\\sqrt{8}$) = 0.97227",
                 fontsize=12.5, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: the dashed green line is the average. Phase inversion "
             "drags the average down; reflecting about it throws the marked bar "
             "(red) up and everything else down.",
             ha="center", va="bottom", fontsize=8.8, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    return fig


def fig_41_4():
    """The overcooking curve: success probability against iteration count."""
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    apply_base_style(ax)
    for k, n in enumerate((3, 4, 6)):
        x0 = "101" if n == 3 else ("1101" if n == 4 else "101101")
        kmax = 4 * optimal_iterations(n) + 6
        curve = success_curve(n, x0, kmax)
        ax.plot(range(len(curve)), curve, marker="o", markersize=4.2,
                lw=2.0, color=LINE_COLORS[k], label=f"n = {n}  (N = {2 ** n})")
        opt = optimal_iterations(n)
        ax.plot([opt], [curve[opt]], marker="*", markersize=17,
                color=LINE_COLORS[k], markeredgecolor=PALETTE["black"],
                markeredgewidth=1.0, zorder=5)
        bk = book_iteration_count(n)
        ax.axvline(bk, color=LINE_COLORS[k], lw=1.0, linestyle=":", alpha=0.9)
        ax.axhline(1.0 / 2 ** n, color=LINE_COLORS[k], lw=1.0, linestyle="--",
                   alpha=0.7)
    ax.set_xlabel("number of Grover iterations", color=PALETTE["black"])
    ax.set_ylabel("probability of measuring the marked string",
                  color=PALETTE["black"])
    ax.set_ylim(-0.04, 1.08)
    leg = ax.legend(loc="upper right", fontsize=9.5)
    for t in leg.get_texts():
        t.set_color(PALETTE["black"])
    ax.set_title("Run it too long and it walks back out again",
                 fontsize=12.5, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: the star is the true optimum, floor((pi/4) sqrt(N)); the "
             "dotted vertical is the book's rule sqrt(N); the dashed horizontal is "
             "blind guessing, 1/N. Every curve crosses below it.",
             ha="center", va="bottom", fontsize=8.8, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    return fig


def fig_41_5():
    """The four designer's-error variants, measured against the correct one."""
    n, x0 = 3, "101"
    k = optimal_iterations(n)
    rows = broken_summary(n, x0, k)
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2),
                             gridspec_kw={"width_ratios": [1.05, 1.0]})

    ax = axes[0]
    apply_base_style(ax)
    harmless = ("correct", "sign slip")
    colors = [PALETTE["fill_green"] if nm in harmless else PALETTE["fill_pink"]
              for nm in names]
    ax.bar(range(len(names)), vals, color=colors,
           edgecolor=PALETTE["black"], linewidth=1.3)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom",
                fontsize=9.5, color=PALETTE["black"])
    ax.axhline(1.0 / 2 ** n, color=PALETTE["red"], lw=2.0, linestyle="--")
    ax.text(1.5, 0.30, "blind guessing, 1/8", ha="center", va="bottom",
            fontsize=9, color=PALETTE["black"])
    ax.annotate("", xy=(1.5, 1.0 / 2 ** n), xytext=(1.5, 0.29),
                arrowprops=dict(arrowstyle="-|>", lw=1.4, color=PALETTE["black"]))
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=18, fontsize=9.5, color=PALETTE["black"])
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("probability of the marked string", color=PALETTE["black"])
    ax.set_title(f"n = 3, target 101, {k} iterations", fontsize=11,
                 color=PALETTE["black"])

    ax = axes[1]
    apply_base_style(ax)
    labs = labels(n)
    shown = ["correct", "no phase", "no diffusion", "absolute mean", "forgot the 2"]
    width = 0.17
    for j, name in enumerate(shown):
        states, _ = broken_run(name, n, x0, k)
        v = states[-1]
        p = np.asarray(v) ** 2 / float(np.asarray(v) @ np.asarray(v))
        ax.bar(np.arange(8) + (j - 2) * width, p, width=width,
               color=FILL_COLORS[j % len(FILL_COLORS)],
               edgecolor=PALETTE["black"], linewidth=0.7, label=name)
    ax.set_xticks(range(8))
    ax.set_xticklabels(labs, rotation=90, fontsize=8, color=PALETTE["black"])
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.set_title("the whole distribution, not just the target",
                 fontsize=11, color=PALETTE["black"])
    leg = ax.legend(fontsize=8, loc="upper left")
    for t in leg.get_texts():
        t.set_color(PALETTE["black"])

    fig.suptitle("Five plausible ways to write the algorithm wrong "
                 "(green bars are the ones that still work)",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: dropping either trick pins every probability at 1/8. "
             "The sign slip is a global phase and costs nothing. The last two "
             "are not unitary at all, so the bars are renormalised fictions.",
             ha="center", va="bottom", fontsize=8.8, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    return fig


def fig_41_6():
    """The book's own two failures, measured: attempt 1 and phase inversion."""
    n, x0 = 2, "10"
    top = top_probs(attempt1_trace(n, x0)[-1][1], n)
    amps = phase_inversion_amplitudes(n, x0)
    labs = labels(n)
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8))

    ax = axes[0]
    apply_base_style(ax)
    ax.bar(range(4), [top[l] for l in labs], color=PALETTE["fill_blue"],
           edgecolor=PALETTE["black"], linewidth=1.2)
    for i, l in enumerate(labs):
        ax.text(i, top[l] + 0.012, f"{top[l]:.2f}", ha="center", va="bottom",
                fontsize=9, color=PALETTE["black"])
    ax.set_xticks(range(4))
    ax.set_xticklabels(labs, fontsize=10, color=PALETTE["black"])
    ax.set_ylim(0, 0.42)
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.set_title("(a) attempt 1: top register", fontsize=10.5,
                 color=PALETTE["black"])

    ax = axes[1]
    apply_base_style(ax)
    colors = [PALETTE["fill_pink"] if a < 0 else PALETTE["fill_blue"] for a in amps]
    ax.bar(range(4), amps, color=colors, edgecolor=PALETTE["black"], linewidth=1.2)
    ax.axhline(0, color=PALETTE["black"], lw=1.0)
    for i, a in enumerate(amps):
        ax.text(i, a + (0.03 if a > 0 else -0.03), f"{a:+.2f}", ha="center",
                va="bottom" if a > 0 else "top", fontsize=9,
                color=PALETTE["black"])
    ax.set_xticks(range(4))
    ax.set_xticklabels(labs, fontsize=10, color=PALETTE["black"])
    ax.set_ylim(-0.78, 0.78)
    ax.set_ylabel("amplitude", color=PALETTE["black"])
    ax.set_title("(b) phase inversion: amplitudes", fontsize=10.5,
                 color=PALETTE["black"])

    ax = axes[2]
    apply_base_style(ax)
    ax.bar(range(4), amps ** 2, color=PALETTE["fill_amber"],
           edgecolor=PALETTE["black"], linewidth=1.2)
    for i, a in enumerate(amps ** 2):
        ax.text(i, a + 0.012, f"{a:.2f}", ha="center", va="bottom",
                fontsize=9, color=PALETTE["black"])
    ax.set_xticks(range(4))
    ax.set_xticklabels(labs, fontsize=10, color=PALETTE["black"])
    ax.set_ylim(0, 0.42)
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.set_title("(c) phase inversion: probabilities", fontsize=10.5,
                 color=PALETTE["black"])

    fig.suptitle("n = 2, f picks out 10. Panel (b) knows the answer; "
                 "panel (c) is what the detector sees",
                 fontsize=12.5, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: (a) and (c) are the same flat quarter-each "
             "distribution. Squaring an amplitude throws its sign away, which is "
             "the whole reason Trick 1 needs Trick 2.",
             ha="center", va="bottom", fontsize=8.8, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    return fig


register_figure("fig_41_1_inversion_mean.png", fig_41_1)
register_figure("fig_41_2_circuits.png", fig_41_2)
register_figure("fig_41_3_amplitudes.png", fig_41_3)
register_figure("fig_41_4_overcooking.png", fig_41_4)
register_figure("fig_41_5_broken_variants.png", fig_41_5)
register_figure("fig_41_6_flat_failures.png", fig_41_6)


# ===========================================================================
# WIDGETS
# ===========================================================================

def _draw_iterations(n, x0, k):
    """Amplitude bars and the success probability after k Grover iterations."""
    v = grover_states(n, x0, k)[-1]
    idx = marked_index(x0)
    p = success_probability(v, x0)
    labs = labels(n)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.9),
                                  gridspec_kw={"width_ratios": [2.3, 1.0]})
    apply_base_style(ax)
    colors = [PALETTE["red"] if j == idx else
              (PALETTE["fill_pink"] if v[j] < 0 else PALETTE["fill_blue"])
              for j in range(len(v))]
    ax.bar(range(len(v)), v, color=colors, edgecolor=PALETTE["black"],
           linewidth=0.9)
    ax.axhline(0, color=PALETTE["black"], lw=1.0)
    ax.axhline(mean_of(v), color=PALETTE["green"], lw=1.8, linestyle="--")
    ax.set_ylim(-1.1, 1.1)
    ax.set_ylabel("amplitude", color=PALETTE["black"])
    if n <= 4:
        ax.set_xticks(range(len(v)))
        ax.set_xticklabels(labs, rotation=90, fontsize=7.5,
                           color=PALETTE["black"])
    else:
        ax.set_xlabel("basis state", color=PALETTE["black"])
    opt = optimal_iterations(n)
    ax.set_title(f"n = {n}, target {x0}, {k} iteration(s)   "
                 f"(optimum is {opt})", fontsize=10.5, color=PALETTE["black"])

    apply_base_style(ax2)
    ax2.bar([0], [p], color=(PALETTE["fill_green"] if p > 0.5
                             else PALETTE["fill_pink"]),
            edgecolor=PALETTE["black"], linewidth=1.3, width=0.55)
    ax2.axhline(1.0 / 2 ** n, color=PALETTE["red"], lw=2.0, linestyle="--")
    ax2.text(0, p + 0.02, f"{p:.4f}", ha="center", va="bottom", fontsize=11,
             color=PALETTE["black"])
    ax2.text(0.42, 1.0 / 2 ** n + 0.015, f"guessing {1.0 / 2 ** n:.4f}",
             ha="right", va="bottom", fontsize=8.5, color=PALETTE["black"])
    ax2.set_xticks([])
    ax2.set_ylim(0, 1.14)
    ax2.set_title("P(measure the target)", fontsize=10.5, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_iterations():
    """Interactive: walk the iteration count past the optimum and watch it decay."""
    import ipywidgets as W
    from IPython.display import display

    n_dd = W.Dropdown(options=[2, 3, 4, 5, 6], value=3, description="n:")
    tgt = W.Text(value="101", description="target:")
    k_sl = W.IntSlider(value=2, min=0, max=30, step=1, description="iterations:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            n = n_dd.value
            s = tgt.value.strip()
            if len(s) != n or any(c not in "01" for c in s):
                s = "1" * n
                tgt.value = s
            fig = _draw_iterations(n, s, k_sl.value)
            show_and_close(fig)

    def resize(*_):
        tgt.value = "1" * n_dd.value
        update()

    n_dd.observe(resize, "value")
    tgt.observe(update, "value")
    k_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([n_dd, tgt]), k_sl, out]))


def _draw_toggle(n, x0, k, phase, diffuse):
    """Amplitude bars for a run with either trick switched off."""
    v = grover_states(n, x0, k, phase=phase, diffuse=diffuse)[-1]
    idx = marked_index(x0)
    p = success_probability(v, x0)
    labs = labels(n)
    fig, ax = plt.subplots(figsize=(8.8, 3.9))
    apply_base_style(ax)
    colors = [PALETTE["red"] if j == idx else
              (PALETTE["fill_pink"] if v[j] < 0 else PALETTE["fill_blue"])
              for j in range(len(v))]
    ax.bar(range(len(v)), v, color=colors, edgecolor=PALETTE["black"],
           linewidth=0.9)
    ax.axhline(0, color=PALETTE["black"], lw=1.0)
    ax.axhline(mean_of(v), color=PALETTE["green"], lw=1.8, linestyle="--")
    ax.set_xticks(range(len(v)))
    ax.set_xticklabels(labs, rotation=90, fontsize=7.5, color=PALETTE["black"])
    ax.set_ylim(-1.1, 1.1)
    ax.set_ylabel("amplitude", color=PALETTE["black"])
    which = ("both tricks" if phase and diffuse else
             "phase inversion only" if phase else
             "inversion about the mean only" if diffuse else
             "neither trick")
    ax.set_title(f"{which},  {k} round(s),  P(target) = {p:.4f}   "
                 f"(guessing = {1.0 / 2 ** n:.4f})",
                 fontsize=10.5, color=PALETTE["black"])
    ax.text(0.5, -0.42,
            "Either trick on its own leaves every probability at 1/N. "
            "Only the pair does anything.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.6,
            color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_toggle_tricks():
    """Interactive: switch phase inversion and the diffusion step independently."""
    import ipywidgets as W
    from IPython.display import display

    ph = W.Checkbox(value=True, description="phase inversion")
    df = W.Checkbox(value=True, description="inversion about mean")
    k_sl = W.IntSlider(value=2, min=0, max=12, step=1, description="rounds:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_toggle(3, "101", k_sl.value, ph.value, df.value)
            show_and_close(fig)

    for w in (ph, df, k_sl):
        w.observe(update, "value")
    update()
    display(W.VBox([W.HBox([ph, df]), k_sl, out]))


# ===========================================================================
# SELF-TEST
# ===========================================================================

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    # ---- Section 41.2: U_f -------------------------------------------------
    Uf = uf_matrix(2, "10")
    assert Uf.shape == (8, 8)
    assert uf_is_unitary(Uf)
    # equation (6.101): only the 10,0 <-> 10,1 pair is swapped
    assert Uf[5, 4] == 1 and Uf[4, 5] == 1
    for i in (0, 1, 2, 3, 6, 7):
        assert Uf[i, i] == 1
    assert len(all_uf_matrices_n2()) == 4
    assert all(uf_is_unitary(M) for M in all_uf_matrices_n2().values())

    # ---- Section 41.3: attempt 1 fails -------------------------------------
    for _n in (2, 3, 4):
        _x0 = "1" * _n
        assert attempt1_verdict(_n, _x0)
        _p1, _cond = attempt1_conditional_top(_n, _x0)
        assert abs(_p1 - 1.0 / 2 ** _n) < 1e-12
        assert abs(_cond[_x0] - 1.0) < 1e-12          # the consolation prize

    # ---- Section 41.4: phase inversion also fails --------------------------
    _amps, _probs, _flat = phase_inversion_is_useless(2, "10")
    assert np.allclose(_amps, [0.5, 0.5, -0.5, 0.5])   # page 198
    assert np.allclose(_probs, 0.25) and _flat
    assert np.allclose(phase_inversion_operator(2, "10") @ uniform_state(2).reshape(-1, 1),
                       np.array(_amps).reshape(-1, 1))

    # ---- Section 41.5: inversion about the mean ----------------------------
    _rep = inversion_report(BOOK_NUMBERS)
    assert abs(_rep["average"] - 42) < 1e-12
    assert np.allclose(_rep["inverted"], [31, 46, 67, 61, 5])      # (6.121)
    assert abs(_rep["new_average"] - 42) < 1e-12
    _ex = inversion_report(EXERCISE_642_NUMBERS)                   # Exercise 6.4.2
    assert abs(_ex["average"] - 36.5) < 1e-12
    assert np.allclose(_ex["inverted"], [68, 35, 11, 15, 52, 38])
    assert np.allclose(averaging_matrix(5) @ np.array(BOOK_NUMBERS, dtype=float),
                       np.full(5, 42.0))                           # (6.117)
    assert check_inversion_matrix(BOOK_NUMBERS)                    # (6.120)
    for _m in (2, 4, 5, 8, 16):
        assert check_idempotent(_m)                                # Exercise 6.4.3
        assert check_unitary(_m)                                   # (6.124)
    assert abs(inversion_matrix(5)[0, 0] - (-1 + 2 / 5)) < 1e-12   # (6.119)

    # ---- Section 41.6: Example 6.4.1 and Exercise 6.4.4 --------------------
    _r = example_641_rounds(4)
    assert np.allclose(_r[1]["vector"], [2, 2, 2, 22, 2])          # (6.129)
    assert abs(_r[1]["separation"] - 20) < 1e-12
    assert abs(_r[2]["average"] - (-2.8)) < 1e-12                  # (6.131)
    assert np.allclose(_r[2]["vector"], [-7.6, -7.6, -7.6, 16.4, -7.6])   # (6.133)
    assert abs(_r[2]["separation"] - 24) < 1e-12
    # Exercise 6.4.4: the separation keeps a straight face while the
    # probability collapses -- rounds 3 and 4 are worse, not better.
    assert _r[1]["probability"] > _r[2]["probability"] > _r[3]["probability"]
    assert abs(_r[1]["probability"] - 0.968) < 1e-9
    assert _r[3]["probability"] < 0.02

    # ---- Section 41.8: Example 6.4.2 verified fraction by fraction ---------
    for _label, _printed, _got, _ok in check_example_642():
        assert _ok, (_label, _printed, _got)
    _v101, _vother, _ok1, _ok2 = check_example_642_decimals()
    assert _ok1 and _ok2                                            # 0.97227, -0.08839
    assert check_example_642_averages() == (Fraction(3, 4), Fraction(1, 8))
    assert abs(grover_probability(3, "101", 2) - (11 / (4 * math.sqrt(8))) ** 2) < 1e-12
    assert optimal_iterations(3) == 2 and optimal_iterations(4) == 3

    # ---- Exercise 6.4.5: n = 4, "1101" -------------------------------------
    _e5 = exercise_645()
    assert all(row[4] for row in _e5)               # the other 15 stay equal
    assert _e5[1][1] == Fraction(11, 4) and _e5[1][2] == Fraction(3, 4)
    assert _e5[3][1] == Fraction(251, 64) and _e5[3][2] == Fraction(-13, 64)
    assert abs(_e5[3][3] - (251 / 256) ** 2) < 1e-12
    assert _e5[4][3] < _e5[3][3]                    # four rounds overcooks

    # ---- Section 41.9: the added designer's-error cases --------------------
    # 1. overcooking
    _k, _p, _guess = first_worse_than_guessing(3, "101", 20)
    assert _k == 4 and _p < _guess
    _k6, _p6, _g6 = first_worse_than_guessing(6, "101101", 40)
    assert _p6 < _g6 and _k6 > optimal_iterations(6)
    # 2. diffusion with no phase inversion: a fixed point, nothing happens
    assert diffusion_fixed_point(3)
    _s, _pp = broken_run("no phase", 3, "101", 10)
    assert np.allclose(_s[-1], uniform_state(3))
    assert abs(_pp - 1 / 8) < 1e-12
    # 3. phase inversion with no diffusion: probabilities never move
    for _dist in phase_only_probabilities(3, "101", 6):
        assert np.allclose(_dist, 1 / 8)
    # 4. sign slip is a global phase -- alarming printout, identical statistics
    _bad, _pbad, _same = sign_slip_effect(3, "101", 2)
    assert _same and abs(_pbad - grover_probability(3, "101", 2)) < 1e-12
    for _k in range(5):                             # bad = (-1)^k * good, exactly
        assert np.allclose(grover_states(3, "101", _k, sign_slip=True)[-1],
                           (-1) ** _k * grover_states(3, "101", _k)[-1])
    #    the absolute mean and the forgotten doubling are real breakages
    _ab, _pab, _norm = abs_mean_effect(3, "101", 2)
    assert abs(_norm - 1.0) > 1e-6                  # not even norm preserving
    assert _pab < grover_probability(3, "101", 2)
    _hm, _phm, _hnorm = half_mean_effect(3, "101", 2)
    assert _hnorm < 0.9 and _phm < grover_probability(3, "101", 2)

    # ---- classical accounting ---------------------------------------------
    assert classical_costs(16) == (16, 8.0, 4.0)

    # ---- figures and widget draw functions --------------------------------
    _written = [p for p in render_all() if "fig_41_" in p]
    assert len(_written) == 6, _written
    plt.close(_draw_iterations(3, "101", 2))
    plt.close(_draw_iterations(5, "10110", 7))
    plt.close(_draw_toggle(3, "101", 3, True, False))
    plt.close(_draw_toggle(3, "101", 3, False, True))

    print("qc_support_m41 self-test OK:",
          sum(1 for k in FIGURE_MAP if k.startswith("fig_41_")), "figures")
