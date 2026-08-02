"""qc_support_m40.py: figures, widgets, and toy code for Module 40.

Module 40. Simon's Periodicity Algorithm.

Begins with ``from qc_support import *`` to reuse the shared palette, gates,
tensor helpers and the figure registry, and so it can be tested headless.

Everything here is an exact, pure-NumPy statevector calculation on small
registers, plus exact GF(2) linear algebra on bit strings. Bit order is
BIG-endian throughout: qubit 0 is the leftmost character of a basis label,
matching the way the lecture writes its kets. There is no Qiskit anywhere in
this file, and none is needed.

Register layout for the 2n-wire circuit of Equation (6.86):

    qubits 0 .. n-1        top register    (Hadamarded, then measured)
    qubits n .. 2n-1       bottom register (starts |0^n>, receives f(x))

Figures:
  fig_40_1  the promise as a bipartite arrow diagram (Example 6.3.1, Exercise 6.3.2)
  fig_40_2  the quantum subroutine (6.86) and the hybrid quantum/classical loop
  fig_40_3  the coefficient argument: which z survive, which are annihilated
  fig_40_4  measured top-register distribution, with and without the second H layer
  fig_40_5  the Example 6.3.2 elimination as a matrix, stage by stage
  fig_40_6  how many samples are really needed before the GF(2) system is solvable

Run headless self-test:  python3 qc_support_m40.py
"""

from qc_support import *

import math
import itertools
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter


# ===========================================================================
# TOY ROUTINES -- bit strings, the promise, the black box
# ===========================================================================

ROMAN = ["(i)", "(ii)", "(iii)", "(iv)", "(v)", "(vi)", "(vii)", "(viii)",
         "(ix)", "(x)", "(xi)", "(xii)"]


def _bits(x, n):
    """Return the length-n bit string of integer x, most significant bit first."""
    return format(x, f"0{n}b")


def all_strings(n):
    """Every length-n bit string, in numerical order."""
    return [_bits(i, n) for i in range(2 ** n)]


def bxor(a, b):
    """Bitwise exclusive-or of two equal-length bit strings, as a bit string."""
    if len(a) != len(b):
        raise ValueError("strings must be the same length")
    return "".join("1" if p != q else "0" for p, q in zip(a, b))


def inner(z, x):
    """The GF(2) inner product <z, x> = z_0 x_0 + ... + z_{n-1} x_{n-1} mod 2."""
    return sum(int(p) * int(q) for p, q in zip(z, x)) % 2


# --------------------------------------------------------------------------
# The promise of Equation (6.82)
# --------------------------------------------------------------------------

def promise_constraints(n, c):
    """The 2^n lines the book writes out in Example 6.3.1.

    Returns a list of (x, x_xor_c) pairs, one per input string, in numerical
    order. Each line reads "x XOR c = y; hence f(x) = f(y)".
    """
    return [(x, bxor(x, c)) for x in all_strings(n)]


def promise_pairs(n, c):
    """The distinct unordered pairs {x, x XOR c}. There are 2^{n-1} of them
    when c is not the all-zero string, and 2^n singletons when it is."""
    seen, out = set(), []
    for x in all_strings(n):
        y = bxor(x, c)
        key = tuple(sorted((x, y)))
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def is_valid_simon(f, c):
    """True when f obeys the promise f(x) = f(y) iff x = y XOR c."""
    n = len(next(iter(f)))
    for x in all_strings(n):
        if f[x] != f[bxor(x, c)]:
            return False
    # and nothing else may collide
    for x in all_strings(n):
        for y in all_strings(n):
            if f[x] == f[y] and y not in (x, bxor(x, c)):
                return False
    return True


def period_of(f):
    """Recover c from a function table by brute force. Used to label figures and
    to check the toy functions; the algorithm itself never calls this."""
    n = len(next(iter(f)))
    seen = {}
    for x in all_strings(n):
        if f[x] in seen:
            return bxor(x, seen[f[x]])
        seen[f[x]] = x
    return "0" * n


def make_simon_function(n, c, seed=0):
    """Build a function table obeying the promise for the given period c.

    When c is the all-zero string the result is a random permutation of
    {0,1}^n, which is exactly the one-to-one case the book flags.
    """
    rng = np.random.default_rng(seed)
    pool = [int(v) for v in rng.permutation(2 ** n)]
    xs = all_strings(n)
    if c == "0" * n:
        return {x: _bits(v, n) for x, v in zip(xs, pool)}
    f, k = {}, 0
    for x in xs:
        if x in f:
            continue
        y = _bits(pool[k], n)
        k += 1
        f[x] = y
        f[bxor(x, c)] = y
    return f


# --------------------------------------------------------------------------
# The book's two worked functions
# --------------------------------------------------------------------------

# Example 6.3.1 / Equation (6.94): n = 3, c = 101.
BOOK_C = "101"
BOOK_F = {"000": "100", "001": "001", "010": "101", "011": "111",
          "100": "001", "101": "100", "110": "111", "111": "101"}

# Exercise 6.3.1 asks for the same table of requirements with c = 011.
EXERCISE_631_C = "011"

# Exercise 6.3.2 / Equation (6.99): the second arrow diagram, whose period is 011.
EXERCISE_632_F = {"000": "000", "011": "000",
                  "001": "100", "010": "100",
                  "100": "010", "111": "010",
                  "101": "110", "110": "110"}

# Example 6.3.2: seven measured strings for an n = 7 function.
EXAMPLE_N7_ROWS = ["1010110", "0010001", "1100101", "0011011",
                   "0101001", "0011010", "0110111"]
EXAMPLE_N7_C = "1101010"

# Exercise 6.3.3: eight measured strings for an n = 8 function.
EXERCISE_633_ROWS = ["11110000", "01101001", "10010110", "00111100",
                     "11111111", "11000011", "10001110", "01110001"]
EXERCISE_633_C = "10011001"


# --------------------------------------------------------------------------
# The classical cost
# --------------------------------------------------------------------------

def classical_worst_case(n):
    """2^{n-1} + 1: the point at which a repeat is forced by the pigeonhole."""
    return 2 ** (n - 1) + 1


def classical_search(f, n, order=None):
    """Evaluate f on one input after another, watching for a repeated output.

    Returns (c, evaluations). Equations (6.84) and (6.85): once f(x1) = f(x2)
    we know x1 = x2 XOR c, so c = x1 XOR x2. If no repeat ever shows up, the
    function was one-to-one and c is the all-zero string.
    """
    seen = {}
    xs = all_strings(n) if order is None else list(order)
    for i, x in enumerate(xs, start=1):
        y = f[x]
        if y in seen:
            return bxor(x, seen[y]), i
        seen[y] = x
    return "0" * n, len(xs)


def classical_worst_case_trace(n, c, seed=0):
    """Worst-case-flavoured classical run: shuffle the inputs, count evaluations."""
    f = make_simon_function(n, c, seed=seed)
    rng = np.random.default_rng(seed + 991)
    order = [all_strings(n)[i] for i in rng.permutation(2 ** n)]
    found, evals = classical_search(f, n, order)
    return found, evals


# ===========================================================================
# THE QUANTUM SUBROUTINE
# ===========================================================================

def uf_matrix(f, n):
    """The 2^{2n} x 2^{2n} permutation matrix of Equation (6.83):
    |x, y>  ->  |x, y XOR f(x)>. It is its own inverse."""
    if n > 4:
        raise ValueError("uf_matrix is only built explicitly for n <= 4")
    N = 2 ** (2 * n)
    M = np.zeros((N, N), dtype=complex)
    for x in all_strings(n):
        for y in all_strings(n):
            M[int(x + bxor(y, f[x]), 2), int(x + y, 2)] = 1.0
    return M


def simon_trace(f, n, second_h=True):
    """Walk the circuit of Equation (6.86) and return [(label, state), ...] for
    the four states (6.88) through (6.91).

    Set ``second_h=False`` to drop the closing Hadamard layer -- section 40.6.4's
    designer's error. The state list then ends with the raw |phi_2>.
    """
    Hn = hadamard_n(n)
    Id = np.eye(2 ** n, dtype=complex)
    phi0 = ket("0" * (2 * n))
    phi1 = np.kron(Hn, Id) @ phi0
    phi2 = uf_matrix(f, n) @ phi1
    phi3 = (np.kron(Hn, Id) @ phi2) if second_h else phi2.copy()
    return [(r"\varphi_0", phi0), (r"\varphi_1", phi1),
            (r"\varphi_2", phi2), (r"\varphi_3", phi3)]


def top_probabilities(state, n):
    """Marginal Born distribution over the top register: sum the probabilities of
    every basis state sharing the same first n bits."""
    p = np.abs(np.asarray(state).ravel()) ** 2
    rest = 2 ** n
    out = {_bits(i, n): float(p[i * rest:(i + 1) * rest].sum())
           for i in range(2 ** n)}
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items()}


def measurement_distribution(f, n, second_h=True, exact=None):
    """Distribution of the measured top register.

    For n <= 4 this runs the actual statevector circuit. For larger n it uses
    the analytic answer the derivation proves -- uniform on the orthogonal
    complement of c -- because the 2^{2n} matrix stops being small. The
    self-test checks the two agree at n = 3.
    """
    if exact is None:
        exact = (n <= 4)
    if exact:
        return top_probabilities(simon_trace(f, n, second_h)[-1][1], n)
    c = period_of(f)
    keys = orthogonal_complement(n, c) if second_h else all_strings(n)
    return {z: (1.0 / len(keys) if z in set(keys) else 0.0) for z in all_strings(n)}


def run_sampler(f, n, shots=1, seed=None, second_h=True):
    """Run the quantum subroutine `shots` times and return the measured strings."""
    dist = measurement_distribution(f, n, second_h)
    labels = [k for k in sorted(dist) if dist[k] > 1e-12]
    p = np.array([dist[k] for k in labels])
    p = p / p.sum()
    rng = np.random.default_rng(seed)
    return [labels[i] for i in rng.choice(len(labels), size=shots, p=p)]


def sample_orthogonal(n, c, shots, rng):
    """Draw uniformly from the orthogonal complement of c -- the same
    distribution :func:`run_sampler` produces, but without building a matrix,
    so the statistics of section 40.6.1 can reach n = 9."""
    good = orthogonal_complement(n, c)
    return [good[int(i)] for i in rng.integers(0, len(good), size=shots)]


# --------------------------------------------------------------------------
# The coefficient argument, Equations (6.91) to (6.93)
# --------------------------------------------------------------------------

def phi3_terms(f, n):
    """The 2^{2n} terms of |phi_3> BEFORE anything is combined.

    Returns [(sign, z, x, f(x)), ...] with the outer loop over z and the inner
    loop over x, which is the order the book prints them in.
    """
    return [((-1) ** inner(z, x), z, x, f[x])
            for z in all_strings(n) for x in all_strings(n)]


def format_phi3(f, n, evaluate=False, per_line=4):
    """The book's printed expansion of |phi_3| as a multi-line string.

    ``evaluate=False`` writes the bottom ket symbolically as |f(000)>, matching
    the first printing; ``evaluate=True`` substitutes the actual values, matching
    the second.
    """
    lines = [f"|phi_3> = (1/{2 ** n}) * ("]
    for z in all_strings(n):
        chunk = []
        for x in all_strings(n):
            s = (-1) ** inner(z, x)
            bot = f"|f({x})>" if not evaluate else f"|{f[x]}>"
            chunk.append(f"({'+1' if s > 0 else '-1'})|{z}> (x) {bot}")
        for k in range(0, len(chunk), per_line):
            lines.append("    " + "  + ".join(chunk[k:k + per_line]))
        lines.append("")
    lines[-1] = "  )"
    return "\n".join(lines)


def phi3_collapsed(f, n, drop_zero=True):
    """Collect like terms: dict (z, y) -> integer coefficient, before the 1/2^n.

    The coefficient of |z, y> is the sum of (-1)^{<z,x>} over every x with
    f(x) = y. With the promise in force that sum has exactly two terms, x and
    x XOR c, so it is (-1)^{<z,x>} (1 + (-1)^{<z,c>}), which is 0 or +-2.
    """
    d = {}
    for z in all_strings(n):
        for x in all_strings(n):
            key = (z, f[x])
            d[key] = d.get(key, 0) + (-1) ** inner(z, x)
    return {k: v for k, v in d.items() if (v != 0 or not drop_zero)}


def format_collapsed(f, n):
    """The book's collapsed form: one line per surviving z, its bottom-register
    ket factored out into a signed sum."""
    coll = phi3_collapsed(f, n)
    zs = sorted({z for z, _ in coll})
    ys, seen = [], set()
    for x in all_strings(n):          # book order: values in order of first use
        if f[x] not in seen:
            seen.add(f[x])
            ys.append(f[x])
    lines = [f"|phi_3> = (1/{2 ** n}) * ("]
    for z in zs:
        parts = []
        for y in ys:
            v = coll.get((z, y), 0)
            if v == 0:
                continue
            parts.append(("+ " if v > 0 else "- ") + f"|{y}>")
        mag = abs(next(v for (zz, _), v in coll.items() if zz == z))
        body = " ".join(parts)
        if body.startswith("+ "):
            body = body[2:]
        lines.append(f"    (+{mag})|{z}> (x) ( {body} )")
    lines.append("  )")
    return "\n".join(lines)


def coefficient_breakdown(f, n, x="000"):
    """For a fixed x, the two contributions to each |z, f(x)> ket and their sum.

    Returns [(z, sign_from_x, sign_from_x_xor_c, total, <z,c>), ...] -- this is
    Equation (6.92) written out one z at a time.
    """
    c = period_of(f)
    xc = bxor(x, c)
    out = []
    for z in all_strings(n):
        a = (-1) ** inner(z, x)
        b = (-1) ** inner(z, xc)
        out.append((z, a, b, a + b, inner(z, c)))
    return out



def measurable_from_circuit(f, n):
    """The strings a correctly built circuit can actually return, read off the
    statevector rather than from any knowledge of c."""
    dist = measurement_distribution(f, n)
    return [z for z in all_strings(n) if dist[z] > 1e-12]


def collapsed_rows(f, n):
    """The surviving branches of |phi_3> as printable rows: (z, ["+2|001>", ...])."""
    coll = phi3_collapsed(f, n)
    out = []
    for z in sorted({zz for zz, _ in coll}):
        terms = [f"{coll[(z, y)]:+d}|{y}>"
                 for y in sorted({y for zz, y in coll if zz == z})]
        out.append((z, terms))
    return out


def orthogonal_complement(n, c):
    """Every z with <z, c> = 0 -- the strings the algorithm can ever measure."""
    return [z for z in all_strings(n) if inner(z, c) == 0]


def annihilated_strings(n, c):
    """Every z with <z, c> = 1 -- the strings whose amplitude cancels to zero."""
    return [z for z in all_strings(n) if inner(z, c) == 1]


def hadamard_sign_matrix(n):
    """The integer sign pattern of H^{tensor n}: entry (z, x) is (-1)^{<z,x>}."""
    return np.array([[(-1) ** inner(z, x) for x in all_strings(n)]
                     for z in all_strings(n)], dtype=int)


def hadamard_pattern_check(n):
    """True when the (-1)^{<z,x>} pattern really is H^{tensor n} up to the
    normalisation -- the book's remark that the coefficients of |phi_3| follow
    the exact pattern of H^{tensor 3}."""
    return np.allclose(hadamard_n(n) * math.sqrt(2 ** n),
                       hadamard_sign_matrix(n).astype(float))


# ===========================================================================
# THE CLASSICAL HALF: GF(2) LINEAR ALGEBRA
# ===========================================================================

def format_equations(rows, labels=None):
    """Print a system the way the book does: (i) <1010110, c> = 0."""
    labels = ROMAN if labels is None else labels
    return "\n".join(f"  {labels[i]:>6s} <{r}, c> = 0" for i, r in enumerate(rows))


def gf2_eliminate(rows, n):
    """Gaussian elimination over GF(2), in the book's column-by-column order.

    For each column left to right: take the first equation not yet used as a
    pivot that has a 1 in that column, and add it (exclusive-or) to every other
    equation with a 1 there. Columns with no available pivot are skipped.

    Returns (stages, final_rows, pivots) where each stage is a dict with keys
    ``column`` (1-based), ``pivot`` (row index), ``targets`` (row indices) and
    ``rows`` (the whole system after that stage). Stages that change nothing are
    not recorded, which is why the printed trace lines up with the book's.
    """
    rows = list(rows)
    stages, pivots, used = [], {}, set()
    for col in range(n):
        pr = None
        for i, r in enumerate(rows):
            if i not in used and r[col] == "1":
                pr = i
                break
        if pr is None:
            continue
        targets = [i for i, r in enumerate(rows) if i != pr and r[col] == "1"]
        for i in targets:
            rows[i] = bxor(rows[i], rows[pr])
        used.add(pr)
        pivots[col] = pr
        if targets:
            stages.append({"column": col + 1, "pivot": pr,
                           "targets": list(targets), "rows": list(rows)})
    return stages, rows, pivots


def describe_stage(stage, labels=None):
    """The sentence the book writes above each printed system."""
    labels = ROMAN if labels is None else labels
    tgt = ", ".join(labels[i] for i in stage["targets"])
    return (f"To clear column {stage['column']}, add equation "
            f"{labels[stage['pivot']]} to {tgt}.")


def interpret_equations(rows, n):
    """Turn each reduced row into the book's readable form, c1 (+) c6 = 0."""
    out = []
    for r in rows:
        idx = [i + 1 for i, ch in enumerate(r) if ch == "1"]
        if not idx:
            out.append("(no constraint)")
        else:
            out.append(" (+) ".join(f"c{i}" for i in idx) + " = 0")
    return out


def _rref(rows, n):
    """Reduced row echelon form over GF(2). Returns (matrix, pivot columns)."""
    m = [[int(ch) for ch in r] for r in rows]
    pivots, r = [], 0
    for col in range(n):
        if r >= len(m):
            break
        piv = next((i for i in range(r, len(m)) if m[i][col]), None)
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        for i in range(len(m)):
            if i != r and m[i][col]:
                m[i] = [a ^ b for a, b in zip(m[i], m[r])]
        pivots.append(col)
        r += 1
    return m, pivots


def gf2_rank(rows, n):
    """Rank over GF(2) of a list of bit strings."""
    return 0 if not rows else len(_rref(list(rows), n)[1])


def gf2_nullspace(rows, n):
    """Basis for {c : <r, c> = 0 for every row r}, as a list of bit strings."""
    if not rows:
        return [_bits(1 << (n - 1 - i), n) for i in range(n)]
    m, pivots = _rref(list(rows), n)
    free = [c for c in range(n) if c not in pivots]
    basis = []
    for fc in free:
        v = [0] * n
        v[fc] = 1
        for r, pc in enumerate(pivots):
            v[pc] = m[r][fc]
        basis.append("".join(str(b) for b in v))
    return basis


def all_solutions(rows, n, nonzero_only=True):
    """Every c consistent with the measured strings."""
    basis = gf2_nullspace(rows, n)
    sols = set()
    for k in range(2 ** len(basis)):
        v = "0" * n
        for j, b in enumerate(basis):
            if (k >> j) & 1:
                v = bxor(v, b)
        sols.add(v)
    if nonzero_only:
        sols.discard("0" * n)
    return sorted(sols)


def solve_for_c(rows, n):
    """The honest solver. Returns the unique nonzero c when the measured strings
    pin one down, and None when they do not."""
    sols = all_solutions(rows, n)
    return sols[0] if len(sols) == 1 else None


def naive_solve(rows, n):
    """The designer's-error solver of sections 40.6.1 and 40.6.3: assume the
    period exists and is nonzero, then report the first candidate you find,
    without ever asking whether it was the only one."""
    sols = all_solutions(rows, n)
    return sols[0] if sols else None


def solvable(rows, n):
    """True when the collected equations determine a unique nonzero period."""
    return gf2_rank(rows, n) == n - 1


def diagnose(rows, n):
    """What the collected equations actually support. The honest solver returns
    None in two very different situations, and a designer needs to tell them
    apart: not enough equations yet, versus enough equations to prove the
    function was one-to-one."""
    r = gf2_rank(rows, n)
    if r == n:
        return "one-to-one: the only solution is c = 0^n, so f has no period"
    if r == n - 1:
        return "solved: exactly one nonzero c is consistent"
    return (f"underdetermined: rank {r}, need {n - 1}; "
            f"{2 ** (n - r) - 1} nonzero candidates remain")


# --------------------------------------------------------------------------
# Failure analysis -- how many samples are actually needed
# --------------------------------------------------------------------------

def samples_until_solvable(n, c, rng, cap=None):
    """Draw measured strings one at a time until the system has rank n-1.
    Returns (count, strings)."""
    cap = cap or (8 * n + 32)
    zs = []
    while len(zs) < cap:
        zs.extend(sample_orthogonal(n, c, 1, rng))
        if gf2_rank(zs, n) == n - 1:
            return len(zs), zs
    return cap, zs


def samples_needed_distribution(n, c=None, trials=2000, seed=11):
    """Counter of how many runs of the quantum subroutine were needed before the
    GF(2) system became solvable, over `trials` independent repetitions."""
    c = c or ("1" * n)
    rng = np.random.default_rng(seed)
    return Counter(samples_until_solvable(n, c, rng)[0] for _ in range(trials))


def failure_exactly_n_samples(n, c, trials=2000, seed=5):
    """Stop after exactly n runs, as a naive reading of 'n function evaluations'
    suggests. Returns the fraction of trials in which the system is still
    underdetermined."""
    rng = np.random.default_rng(seed)
    bad = 0
    for _ in range(trials):
        zs = sample_orthogonal(n, c, n, rng)
        if gf2_rank(zs, n) < n - 1:
            bad += 1
    return bad / trials


def find_underdetermined_run(n, c, seeds=range(4000), avoid_zero=True):
    """A concrete, reproducible run in which n measured strings are linearly
    dependent and the naive solver therefore reports the wrong period.

    ``avoid_zero`` keeps the all-zero string out of the sample, so this failure
    stays cleanly separate from the one in :func:`failure_zero_string`.
    """
    for s in seeds:
        rng = np.random.default_rng(s)
        zs = sample_orthogonal(n, c, n, rng)
        if avoid_zero and "0" * n in zs:
            continue
        if gf2_rank(zs, n) < n - 1:
            guess = naive_solve(zs, n)
            if guess != c:
                return {"seed": s, "zs": zs, "rank": gf2_rank(zs, n),
                        "candidates": all_solutions(zs, n),
                        "naive_answer": guess, "true_c": c,
                        "honest_answer": solve_for_c(zs, n),
                        "diagnosis": diagnose(zs, n)}
    raise RuntimeError("no underdetermined run found in that seed range")


def failure_zero_string(n, c, seed=3):
    """The all-zero string is always measurable and always carries no
    information. Returns a run containing it, with the ranks either way."""
    good = [z for z in orthogonal_complement(n, c) if z != "0" * n]
    rng = np.random.default_rng(seed)
    picks = [good[int(i)] for i in rng.integers(0, len(good), size=n - 2)]
    zs = ["0" * n] + picks
    return {"zs": zs,
            "count": len(zs),
            "rank_with_zero": gf2_rank(zs, n),
            "rank_without_zero": gf2_rank([z for z in zs if z != "0" * n], n),
            "needed": n - 1,
            "prob_of_zero_per_run": 1.0 / 2 ** (n - 1),
            "solved": solve_for_c(zs, n)}


def failure_one_to_one(n, seed=2, draws=None):
    """The c = 0^n case. The function is one-to-one, every string is measurable,
    and a solver that assumes a nonzero period invents one."""
    draws = draws or (n - 1)
    f = make_simon_function(n, "0" * n, seed=seed)
    zs = run_sampler(f, n, shots=draws, seed=seed + 17)
    full = run_sampler(f, n, shots=6 * n, seed=seed + 29)
    return {"f": f,
            "true_c": "0" * n,
            "zs": zs,
            "rank": gf2_rank(zs, n),
            "naive_answer": naive_solve(zs, n),
            "honest_answer": solve_for_c(zs, n),
            "rank_after_many": gf2_rank(full, n),
            "candidates_after_many": all_solutions(full, n),
            "diagnosis_short": diagnose(zs, n),
            "diagnosis_long": diagnose(full, n),
            "checks_out": all(inner(z, naive_solve(zs, n) or "0" * n) == 0
                              for z in zs)}


def failure_no_second_hadamard(f, n, shots=12, seed=4):
    """Measure |phi_2> directly. The top register is still the uniform
    superposition over all 2^n strings; nothing has interfered."""
    c = period_of(f)
    zs = run_sampler(f, n, shots=shots, seed=seed, second_h=False)
    short = zs[:n]
    return {"dist": measurement_distribution(f, n, second_h=False),
            "zs": zs,
            "violating": [z for z in zs if inner(z, c) == 1],
            "rank": gf2_rank(zs, n),
            "honest_answer": solve_for_c(zs, n),
            "naive_answer": naive_solve(zs, n),
            "diagnosis": diagnose(zs, n),
            "short_zs": short,
            "short_answer": naive_solve(short, n),
            "short_diagnosis": diagnose(short, n),
            "true_c": c}


# ===========================================================================
# FIGURES
# ===========================================================================

def _wire(ax, y, x0, x1, lw=1.5):
    ax.plot([x0, x1], [y, y], color=PALETTE["black"], lw=lw, zorder=1)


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


def _slash(ax, xc, y, label="n"):
    """The /n tick that marks a bundle of n wires."""
    ax.plot([xc - 0.10, xc + 0.10], [y - 0.14, y + 0.14],
            color=PALETTE["black"], lw=1.4, zorder=3)
    ax.text(xc + 0.14, y + 0.20, label, fontsize=8.5, color=PALETTE["black"])


def _arrow_panel(ax, f, title):
    """One bipartite arrow diagram, in the style of Equation (6.94)."""
    n = len(next(iter(f)))
    xs = all_strings(n)
    c = period_of(f)
    ys = {s: (len(xs) - 1 - i) for i, s in enumerate(xs)}
    pair_color = {}
    for k, (a, b) in enumerate(promise_pairs(n, c)):
        col = LINE_COLORS[k % len(LINE_COLORS)]
        pair_color[a] = col
        pair_color[b] = col
    ax.set_xlim(-0.6, 4.2)
    ax.set_ylim(-0.9, len(xs) - 0.3)
    ax.axis("off")
    for s in xs:
        ax.plot(0.0, ys[s], "o", color=PALETTE["black"], ms=5, zorder=4)
        ax.text(-0.15, ys[s], s, ha="right", va="center", fontsize=9.5,
                color=PALETTE["black"])
        ax.plot(3.4, ys[s], "o", color=PALETTE["black"], ms=5, zorder=4)
        ax.text(3.55, ys[s], s, ha="left", va="center", fontsize=9.5,
                color=PALETTE["black"])
    for s in xs:
        ax.annotate("", xy=(3.34, ys[f[s]]), xytext=(0.08, ys[s]),
                    arrowprops=dict(arrowstyle="-|>", lw=1.7,
                                    color=pair_color[s], shrinkA=0, shrinkB=0))
    ax.set_title(title, fontsize=11, color=PALETTE["black"])


def fig_40_1():
    """The promise as a bipartite arrow diagram, for both of the book's functions."""
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 5.6))
    _arrow_panel(axes[0], BOOK_F,
                 "(a)  Example 6.3.1 / Eq. (6.94):  c = 101")
    _arrow_panel(axes[1], EXERCISE_632_F,
                 "(b)  Exercise 6.3.2 / Eq. (6.99):  c = 011")
    for ax in axes:
        apply_base_style(ax)
    fig.suptitle("Two inputs share every output, and the two inputs always "
                 "differ by the same string c", fontsize=12.5,
                 color=PALETTE["black"])
    fig.text(0.5, 0.015,
             "How to read: arrows of the same color leave the pair {x, x XOR c} "
             "and land on one common value. Exactly four values are hit, each "
             "twice; the function is two-to-one.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    return fig


def fig_40_2():
    """The quantum subroutine (6.86), and the hybrid loop it sits inside."""
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 7.0),
                             gridspec_kw={"height_ratios": [1.1, 1.0]})
    for ax in axes:
        apply_base_style(ax)
        ax.axis("off")

    # ---- (a) the circuit of Equation (6.86)
    ax = axes[0]
    ax.set_xlim(0, 11)
    ax.set_ylim(-0.6, 4.4)
    ytop, ybot = 3.2, 1.2
    _wire(ax, ytop, 1.2, 10.2)
    _wire(ax, ybot, 1.2, 10.2)
    ax.text(1.1, ytop, r"$|\mathbf{0}\rangle$", ha="right", va="center", fontsize=12)
    ax.text(1.1, ybot, r"$|\mathbf{0}\rangle$", ha="right", va="center", fontsize=12)
    ax.text(0.35, ytop, "top", ha="center", va="center", fontsize=9)
    ax.text(0.35, ybot, "bottom", ha="center", va="center", fontsize=9)
    for xc in (1.9, 3.6, 6.9, 8.6):
        _slash(ax, xc, ytop)
    for xc in (1.9, 6.9):
        _slash(ax, xc, ybot)
    _gate(ax, 2.8, ytop, r"$H^{\otimes n}$", PALETTE["fill_amber"], w=1.05, h=0.7, fs=11)
    ax.add_patch(mpatches.FancyBboxPatch(
        (4.4, 0.7), 2.0, 3.0, boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_blue"], zorder=2))
    ax.text(5.4, 2.2, r"$U_f$", ha="center", va="center", fontsize=15, zorder=4)
    _gate(ax, 7.8, ytop, r"$H^{\otimes n}$", PALETTE["fill_amber"], w=1.05, h=0.7, fs=11)
    _gate(ax, 9.5, ytop, "M", PALETTE["fill_green"], w=0.7, h=0.62)
    for xc, lbl in [(2.15, r"$|\varphi_0\rangle$"), (3.95, r"$|\varphi_1\rangle$"),
                    (7.0, r"$|\varphi_2\rangle$"), (8.75, r"$|\varphi_3\rangle$")]:
        ax.annotate("", xy=(xc, 0.62), xytext=(xc, 0.12),
                    arrowprops=dict(arrowstyle="-|>", lw=1.6, color=PALETTE["black"]))
        ax.text(xc, -0.45, lbl, ha="center", va="bottom", fontsize=10)
    ax.text(10.4, ybot, "never measured", ha="left", va="center", fontsize=8.6)
    ax.set_title("(a)  The quantum subroutine, Equation (6.86): "
                 r"$(H^{\otimes n} \otimes I)\, U_f\, (H^{\otimes n} \otimes I)"
                 r"\,|\mathbf{0},\mathbf{0}\rangle$",
                 fontsize=11.5, color=PALETTE["black"], loc="left")

    # ---- (b) the hybrid loop
    ax = axes[1]
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.0)
    boxes = [(0.5, "quantum\nsampler", "one run of (a)\nreturns one z",
              PALETTE["fill_blue"]),
             (4.0, "collect\nequations", r"$\langle z_i, c\rangle = 0$",
              PALETTE["fill_amber"]),
             (7.5, "classical\nGF(2) solve", "Gaussian elimination\nreturns c",
              PALETTE["fill_green"])]
    for x0, head, body, fill in boxes:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x0, 1.5), 3.0, 1.9, boxstyle="round,pad=0.05", linewidth=1.8,
            edgecolor=PALETTE["black"], facecolor=fill, zorder=2))
        ax.text(x0 + 1.5, 2.85, head, ha="center", va="center", fontsize=11,
                color=PALETTE["black"], zorder=4)
        ax.text(x0 + 1.5, 2.0, body, ha="center", va="center", fontsize=9,
                color=PALETTE["black"], zorder=4)
    for x0 in (3.5, 7.0):
        ax.annotate("", xy=(x0 + 0.5, 2.45), xytext=(x0, 2.45),
                    arrowprops=dict(arrowstyle="-|>", lw=2.2, color=PALETTE["black"]))
    ax.plot([9.0, 9.0], [1.5, 1.05], color=PALETTE["red"], lw=2.0, zorder=3)
    ax.plot([2.0, 9.0], [1.05, 1.05], color=PALETTE["red"], lw=2.0, zorder=3)
    ax.annotate("", xy=(2.0, 1.48), xytext=(2.0, 1.05),
                arrowprops=dict(arrowstyle="-|>", lw=2.0, color=PALETTE["red"]))
    ax.text(5.5, 0.55, "rank still below n-1?  run the quantum part again",
            ha="center", va="center", fontsize=10, color=PALETTE["red"])
    ax.set_title("(b)  Simon's algorithm is a hybrid: the quantum part is a sampler, "
                 "not a solver", fontsize=11.5, color=PALETTE["black"], loc="left")
    fig.text(0.5, 0.005,
             "How to read: no single run of the circuit ever tells you c. Each run "
             "returns one linear equation about c, and a classical program does the "
             "actual solving.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def fig_40_3():
    """Equation (6.92): the two contributions to each z, and their sum."""
    n, c = 3, BOOK_C
    rows = coefficient_breakdown(BOOK_F, n, x="000")
    zs = [r[0] for r in rows]
    a = [r[1] for r in rows]
    b = [r[2] for r in rows]
    tot = [r[3] for r in rows]
    idx = np.arange(len(zs))

    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.2),
                             gridspec_kw={"height_ratios": [1.0, 1.0]})
    ax = axes[0]
    apply_base_style(ax)
    ax.bar(idx - 0.19, a, width=0.36, color=PALETTE["fill_blue"],
           edgecolor=PALETTE["black"], lw=1.1, label=r"from $x=000$")
    ax.bar(idx + 0.19, b, width=0.36, color=PALETTE["fill_pink"],
           edgecolor=PALETTE["black"], lw=1.1, label=r"from $x \oplus c=101$")
    ax.axhline(0, color=PALETTE["black"], lw=1.0)
    ax.set_xticks(idx)
    ax.set_xticklabels(zs, fontsize=10, color=PALETTE["black"])
    ax.set_ylim(-1.6, 2.7)
    ax.set_yticks([-1, 0, 1])
    ax.set_ylabel("contribution", color=PALETTE["black"])
    ax.legend(fontsize=9, loc="upper center", ncol=2, framealpha=1.0)
    ax.set_title(r"The two terms that land on $|z\rangle \otimes |f(000)\rangle$",
                 fontsize=11.5, color=PALETTE["black"])

    ax = axes[1]
    apply_base_style(ax)
    colors = [PALETTE["fill_green"] if t != 0 else PALETTE["fill_pink"] for t in tot]
    ax.bar(idx, tot, width=0.55, color=colors, edgecolor=PALETTE["black"], lw=1.2)
    for i, (t, ip) in enumerate(zip(tot, [r[4] for r in rows])):
        ax.text(i, (0.18 if t >= 0 else -0.34) + t, f"<z,c>={ip}",
                ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    ax.axhline(0, color=PALETTE["black"], lw=1.0)
    ax.set_xticks(idx)
    ax.set_xticklabels(zs, fontsize=10, color=PALETTE["black"])
    ax.set_ylim(-2.6, 3.1)
    ax.set_xlabel("measured string z", color=PALETTE["black"])
    ax.set_ylabel("sum", color=PALETTE["black"])
    ax.set_title("Their sum: green survives, pink is annihilated",
                 fontsize=11.5, color=PALETTE["black"])
    fig.suptitle("Only the strings orthogonal to c = 101 survive the interference",
                 fontsize=12.5, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: the coefficient is "
             r"$(-1)^{\langle z,x\rangle}(1+(-1)^{\langle z,c\rangle})$. "
             "The bracket is 2 or 0, and nothing in between.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    return fig


def fig_40_4():
    """Measured top-register distribution, with and without the second H layer."""
    n = 3
    good = measurement_distribution(BOOK_F, n, second_h=True)
    bad = measurement_distribution(BOOK_F, n, second_h=False)
    labels = all_strings(n)
    comp = set(orthogonal_complement(n, BOOK_C))
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0), sharey=True)
    for ax, data, title in [(axes[0], good, r"with the closing $H^{\otimes 3}$"),
                            (axes[1], bad, r"without it (measuring $|\varphi_2\rangle$)")]:
        apply_base_style(ax)
        vals = [data[l] for l in labels]
        colors = [PALETTE["fill_green"] if l in comp else PALETTE["fill_pink"]
                  for l in labels]
        ax.bar(range(len(labels)), vals, color=colors,
               edgecolor=PALETTE["black"], linewidth=1.2)
        for i, v in enumerate(vals):
            if v > 1e-9:
                ax.text(i, v + 0.008, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=8.4, color=PALETTE["black"])
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, fontsize=9,
                           color=PALETTE["black"])
        ax.set_ylim(0, 0.34)
        ax.set_xlabel("measured top register", color=PALETTE["black"])
        ax.set_title(title, fontsize=11, color=PALETTE["black"])
    axes[0].set_ylabel("probability", color=PALETTE["black"])
    fig.suptitle("Example 6.3.1 with c = 101: green is orthogonal to c, pink is not",
                 fontsize=12.5, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: the left panel is the algorithm. The right panel is what "
             "you get if you forget the second Hadamard layer -- every string, "
             "including the ones that carry a false equation.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    return fig


def fig_40_6():
    """How many runs are really needed before the GF(2) system is solvable."""
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.9))
    for ax, n in zip(axes, (3, 5, 8)):
        apply_base_style(ax)
        dist = samples_needed_distribution(n, "1" * n, trials=3000, seed=11 + n)
        ks = sorted(dist)
        vals = [dist[k] / sum(dist.values()) for k in ks]
        colors = [PALETTE["fill_pink"] if k <= n else PALETTE["fill_blue"] for k in ks]
        ax.bar(ks, vals, color=colors, edgecolor=PALETTE["black"], lw=1.0)
        ax.axvline(n, color=PALETTE["red"], lw=2.0, ls="--")
        ax.text(n + 0.15, max(vals) * 0.92, f"n = {n}", fontsize=9.5,
                color=PALETTE["red"])
        mean = sum(k * v for k, v in zip(ks, vals))
        ax.set_title(f"n = {n},  mean {mean:.2f} runs", fontsize=10.5,
                     color=PALETTE["black"])
        ax.set_xlabel("runs of the circuit", color=PALETTE["black"])
        ax.set_xticks([k for k in ks if k % 2 == (n - 1) % 2 or len(ks) < 8])
    axes[0].set_ylabel("fraction of trials", color=PALETTE["black"])
    fig.suptitle("The quantum part has to be run more than n times, and the count "
                 "is a random variable", fontsize=12.5, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: the dashed line is n. Everything at or left of it is a "
             "run that happened to be lucky; the mass to the right is the cost the "
             "clean statement 'n evaluations' hides.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.09, 1, 0.92))
    return fig


def fig_40_5():
    """The Example 6.3.2 elimination, drawn as a matrix at every stage."""
    n = 7
    stages, final, _ = gf2_eliminate(EXAMPLE_N7_ROWS, n)
    frames = [("start", EXAMPLE_N7_ROWS)]
    frames += [(f"col {s['column']}", s["rows"]) for s in stages]
    ncols = len(frames)
    fig, axes = plt.subplots(1, ncols, figsize=(1.62 * ncols + 0.8, 3.5))
    for ax, (title, rows) in zip(np.atleast_1d(axes), frames):
        apply_base_style(ax)
        M = np.array([[int(ch) for ch in r] for r in rows])
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.add_patch(mpatches.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    facecolor=(PALETTE["fill_amber"] if M[i, j] else PALETTE["white"]),
                    edgecolor=PALETTE["black"], lw=0.7))
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xticks(range(n))
        ax.set_xticklabels([str(k + 1) for k in range(n)], fontsize=7)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(ROMAN[:len(rows)], fontsize=7)
        ax.set_title(title, fontsize=10, color=PALETTE["black"])
    fig.suptitle("Example 6.3.2: seven measured strings reduced column by column, "
                 f"leaving c = {EXAMPLE_N7_C}", fontsize=12,
                 color=PALETTE["black"])
    fig.text(0.5, 0.01,
             "How to read: an amber cell is a 1. Each panel clears one column by "
             "adding a pivot equation to every other equation that has a 1 there. "
             "The last panel has one empty row -- that equation was redundant.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    return fig


register_figure("fig_40_1_promise_arrows.png", fig_40_1)
register_figure("fig_40_2_circuit.png", fig_40_2)
register_figure("fig_40_3_orthogonal.png", fig_40_3)
register_figure("fig_40_4_measured.png", fig_40_4)
register_figure("fig_40_5_elimination.png", fig_40_5)
register_figure("fig_40_6_samples_needed.png", fig_40_6)


# ===========================================================================
# WIDGETS
# ===========================================================================

def _draw_period_explorer(n, c, seed=0):
    """Which strings are measurable for this (n, c), and how the solve proceeds."""
    good = orthogonal_complement(n, c)
    bad = annihilated_strings(n, c)
    rng = np.random.default_rng(seed)
    zs = samples_until_solvable(n, c, rng)[1] if c != "0" * n else \
        [_bits(int(i), n) for i in rng.integers(0, 2 ** n, size=n)]
    stages, final, _ = gf2_eliminate(zs, n)
    found = solve_for_c(zs, n)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2),
                             gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    apply_base_style(ax)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    per_row = max(4, int(math.ceil(math.sqrt(2 ** n))))
    for k, s in enumerate(all_strings(n)):
        r, cc = divmod(k, per_row)
        x0 = 0.02 + cc * (0.96 / per_row)
        y0 = 0.86 - r * (0.86 / max(1, math.ceil(2 ** n / per_row)))
        fill = PALETTE["fill_green"] if inner(s, c) == 0 else PALETTE["fill_pink"]
        ax.add_patch(mpatches.Rectangle((x0, y0 - 0.06), 0.92 / per_row, 0.075,
                                        facecolor=fill,
                                        edgecolor=PALETTE["black"], lw=1.0))
        ax.text(x0 + 0.46 / per_row, y0 - 0.022, s, ha="center", va="center",
                fontsize=max(6, 11 - n), color=PALETTE["black"])
    ax.set_title(f"n = {n},  c = {c}\n{len(good)} measurable (green), "
                 f"{len(bad)} annihilated (pink)",
                 fontsize=11, color=PALETTE["black"])

    ax = axes[1]
    apply_base_style(ax)
    rows = final
    M = np.array([[int(ch) for ch in r] for r in rows])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.add_patch(mpatches.Rectangle(
                (j - 0.5, i - 0.5), 1, 1,
                facecolor=(PALETTE["fill_amber"] if M[i, j] else PALETTE["white"]),
                edgecolor=PALETTE["black"], lw=0.8))
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(range(n))
    ax.set_xticklabels([str(k + 1) for k in range(n)], fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(ROMAN[:len(rows)], fontsize=8)
    ax.set_title(f"{len(zs)} sampled strings, reduced in {len(stages)} stages\n"
                 f"solver returns: {found}", fontsize=10.5, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_period_explorer():
    """Interactive: choose n and c, see which strings can be measured and watch
    the GF(2) elimination land on the period."""
    import ipywidgets as W
    from IPython.display import display

    n_sl = W.IntSlider(value=3, min=2, max=5, step=1, description="n:")
    c_dd = W.Dropdown(options=all_strings(3), value="101", description="c:")
    seed_sl = W.IntSlider(value=0, min=0, max=30, step=1, description="seed:")
    out = W.Output()

    def resync(*_):
        opts = all_strings(n_sl.value)
        c_dd.options = opts
        c_dd.value = opts[-1]

    def update(*_):
        with out:
            out.clear_output(wait=True)
            if len(c_dd.value) != n_sl.value:
                return
            fig = _draw_period_explorer(n_sl.value, c_dd.value, seed_sl.value)
            show_and_close(fig)

    n_sl.observe(resync, "value")
    for w in (n_sl, c_dd, seed_sl):
        w.observe(update, "value")
    update()
    display(W.VBox([W.HBox([n_sl, c_dd, seed_sl]), out]))


def _draw_sampler_run(n, c, ndraws, seed):
    """Draw `ndraws` measured strings and report whether the solve succeeds."""
    rng = np.random.default_rng(seed)
    zs = sample_orthogonal(n, c, ndraws, rng)
    rank = gf2_rank(zs, n)
    honest = solve_for_c(zs, n)
    naive = naive_solve(zs, n)
    cands = all_solutions(zs, n)

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    apply_base_style(ax)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.text(0.2, 5.6, f"n = {n},  true c = {c},  {ndraws} runs of the circuit",
            fontsize=11.5, color=PALETTE["black"])
    for k, z in enumerate(zs[:14]):
        ax.text(0.4, 5.0 - 0.33 * k, f"{ROMAN[min(k, len(ROMAN) - 1)]:>6s}  "
                                     f"<{z}, c> = 0", fontsize=9.5,
                family="monospace", color=PALETTE["black"])
    ok = (honest == c)
    ax.add_patch(mpatches.FancyBboxPatch(
        (5.0, 1.4), 4.6, 3.4, boxstyle="round,pad=0.06", linewidth=1.8,
        edgecolor=PALETTE["black"],
        facecolor=PALETTE["fill_green"] if ok else PALETTE["fill_pink"]))
    ax.text(7.3, 4.35, "rank = %d   (need %d)" % (rank, n - 1), ha="center",
            fontsize=11, color=PALETTE["black"])
    ax.text(7.3, 3.6, ("SOLVED" if ok else "UNDERDETERMINED"), ha="center",
            fontsize=14, color=PALETTE["black"])
    ax.text(7.3, 2.9, f"honest solver: {honest}", ha="center", fontsize=10.5,
            color=PALETTE["black"])
    ax.text(7.3, 2.3, f"naive solver:  {naive}", ha="center", fontsize=10.5,
            color=PALETTE["black"])
    ax.text(7.3, 1.7, f"candidates left: {len(cands)}", ha="center", fontsize=10,
            color=PALETTE["black"])
    ax.text(5.0, 0.5, "The naive solver reports the first candidate it finds even "
                      "when several remain.\nThat is how a wrong period gets "
                      "published.", ha="center", va="center", fontsize=8.8,
            color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_sampler_run():
    """Interactive: run the sampler a chosen number of times and watch the
    classical solve succeed or fail."""
    import ipywidgets as W
    from IPython.display import display

    n_sl = W.IntSlider(value=4, min=3, max=6, step=1, description="n:")
    d_sl = W.IntSlider(value=4, min=1, max=14, step=1, description="runs:")
    seed_sl = W.IntSlider(value=0, min=0, max=60, step=1, description="seed:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            c = "1" * (n_sl.value - 1) + "1"
            fig = _draw_sampler_run(n_sl.value, c[:n_sl.value], d_sl.value,
                                    seed_sl.value)
            show_and_close(fig)

    for w in (n_sl, d_sl, seed_sl):
        w.observe(update, "value")
    update()
    display(W.VBox([W.HBox([n_sl, d_sl, seed_sl]), out]))


# ===========================================================================
# SELF-TEST
# ===========================================================================

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    # --- the promise and the book's two functions -------------------------
    assert bxor("000", "101") == "101" and bxor("011", "101") == "110"
    assert [b for _, b in promise_constraints(3, "101")] == \
        ["101", "100", "111", "110", "001", "000", "011", "010"]
    assert is_valid_simon(BOOK_F, "101")
    assert period_of(BOOK_F) == "101"
    assert is_valid_simon(EXERCISE_632_F, "011")
    assert period_of(EXERCISE_632_F) == EXERCISE_631_C == "011"
    assert len(promise_pairs(3, "101")) == 4
    assert len(promise_pairs(3, "000")) == 8
    assert is_valid_simon(make_simon_function(4, "0000", seed=1), "0000")
    for _c in all_strings(4)[1:]:
        assert period_of(make_simon_function(4, _c, seed=3)) == _c

    # --- classical cost ---------------------------------------------------
    assert classical_worst_case(3) == 5 and classical_worst_case(7) == 65
    assert classical_search(BOOK_F, 3)[0] == "101"
    assert classical_search(make_simon_function(4, "0000", seed=1), 4) == ("0000", 16)

    # --- U_f and the state trace -----------------------------------------
    Uf = uf_matrix(BOOK_F, 3)
    assert np.allclose(Uf @ Uf, np.eye(64))                       # self-inverse
    assert np.allclose(Uf @ ket("000" + "000"), ket("000" + "100"))
    tr = dict(simon_trace(BOOK_F, 3))
    assert abs(np.vdot(tr[r"\varphi_1"], tr[r"\varphi_1"]) - 1) < 1e-12
    # |phi_2> holds exactly the eight kets |x, f(x)>, each with amplitude 1/sqrt(8)
    amps2 = np.asarray(tr[r"\varphi_2"]).ravel()
    for _x in all_strings(3):
        assert abs(amps2[int(_x + BOOK_F[_x], 2)] - 1 / math.sqrt(8)) < 1e-12
    assert sum(1 for a in amps2 if abs(a) > 1e-12) == 8

    # --- the coefficient argument ----------------------------------------
    assert hadamard_pattern_check(3)
    assert len(phi3_terms(BOOK_F, 3)) == 64
    coll = phi3_collapsed(BOOK_F, 3)
    assert set(z for z, _ in coll) == {"000", "010", "101", "111"}
    assert all(abs(v) == 2 for v in coll.values())
    assert len(coll) == 16
    assert sorted(orthogonal_complement(3, "101")) == ["000", "010", "101", "111"]
    assert measurable_from_circuit(BOOK_F, 3) == ["000", "010", "101", "111"]
    assert measurable_from_circuit(EXERCISE_632_F, 3) == ["000", "011", "100", "111"]
    assert collapsed_rows(BOOK_F, 3)[0][0] == "000"
    assert len(collapsed_rows(BOOK_F, 3)) == 4
    assert sorted(annihilated_strings(3, "101")) == ["001", "011", "100", "110"]
    for _z, _a, _b, _t, _ip in coefficient_breakdown(BOOK_F, 3):
        assert (_t == 0) == (_ip == 1)

    # --- the measured distribution ---------------------------------------
    dist = measurement_distribution(BOOK_F, 3)
    assert all(abs(dist[z] - 0.25) < 1e-12 for z in orthogonal_complement(3, "101"))
    assert all(dist[z] < 1e-12 for z in annihilated_strings(3, "101"))
    assert np.allclose([measurement_distribution(BOOK_F, 3, exact=False)[z]
                        for z in all_strings(3)],
                       [dist[z] for z in all_strings(3)])
    raw = measurement_distribution(BOOK_F, 3, second_h=False)
    assert all(abs(v - 0.125) < 1e-12 for v in raw.values())

    # --- GF(2): the book's Example 6.3.2 trace, step for step -------------
    st, fin, piv = gf2_eliminate(EXAMPLE_N7_ROWS, 7)
    assert [s["column"] for s in st] == [1, 2, 3, 4, 5, 7]
    assert st[0]["rows"] == ["1010110", "0010001", "0110011", "0011011",
                             "0101001", "0011010", "0110111"]
    assert st[1]["rows"] == ["1010110", "0010001", "0110011", "0011011",
                             "0011010", "0011010", "0000100"]
    assert st[2]["rows"] == ["1000111", "0010001", "0100010", "0001010",
                             "0001011", "0001011", "0000100"]
    assert st[4]["rows"] == ["1000011", "0010001", "0100010", "0001010",
                             "0000001", "0000001", "0000100"]
    assert fin == ["1000010", "0010000", "0100010", "0001010",
                   "0000001", "0000000", "0000100"]
    assert interpret_equations(fin, 7)[0] == "c1 (+) c6 = 0"
    assert interpret_equations(fin, 7)[5] == "(no constraint)"
    assert solve_for_c(EXAMPLE_N7_ROWS, 7) == EXAMPLE_N7_C == "1101010"
    assert gf2_rank(EXAMPLE_N7_ROWS, 7) == 6
    # Exercise 6.3.3 is itself an instance of section 40.6.1: eight equations,
    # rank only five, so the book's stated answer is one of seven candidates.
    assert gf2_rank(EXERCISE_633_ROWS, 8) == 5
    assert EXERCISE_633_C in all_solutions(EXERCISE_633_ROWS, 8)
    assert len(all_solutions(EXERCISE_633_ROWS, 8)) == 7
    assert solve_for_c(EXERCISE_633_ROWS, 8) is None
    assert all_solutions(["000"], 3) == ["001", "010", "011", "100", "101", "110", "111"]

    # --- failure 1: n samples are not enough ------------------------------
    assert failure_exactly_n_samples(3, "101", trials=1500, seed=5) > 0.15
    for _n, _c in ((3, "101"), (4, "1011"), (5, "10110")):
        und = find_underdetermined_run(_n, _c)
        assert und["rank"] < _n - 1 and und["naive_answer"] != _c
        assert und["honest_answer"] is None
        assert len(und["candidates"]) > 1
        assert "0" * _n not in und["zs"]
        assert und["diagnosis"].startswith("underdetermined")
    assert diagnose(["101", "010"], 3).startswith("solved")
    assert diagnose(["101", "010", "001"], 3).startswith("one-to-one")

    # --- failure 2: the all-zero equation ---------------------------------
    fz = failure_zero_string(4, "1011")
    assert fz["zs"][0] == "0000"
    assert fz["rank_with_zero"] == fz["rank_without_zero"]
    assert fz["rank_with_zero"] < fz["needed"]
    assert fz["solved"] is None

    # --- failure 3: forgetting c = 0^n ------------------------------------
    f11 = failure_one_to_one(4, seed=2)
    assert f11["true_c"] == "0000"
    assert f11["naive_answer"] not in (None, "0000")     # a period out of nowhere
    assert f11["checks_out"]                             # and it passes every test
    assert f11["rank_after_many"] == 4
    assert f11["candidates_after_many"] == []            # honest solver: nothing

    # --- failure 4: no second Hadamard layer ------------------------------
    nh = failure_no_second_hadamard(BOOK_F, 3, shots=12, seed=4)
    assert len(nh["violating"]) > 0
    assert nh["rank"] == 3                               # over-determined by junk
    assert nh["honest_answer"] is None
    assert nh["naive_answer"] is None
    assert nh["short_answer"] == "011" != nh["true_c"]    # confidently wrong

    # --- figures and widget backends --------------------------------------
    for name, builder in list(FIGURE_MAP.items()):
        if name.startswith("fig_40_"):
            plt.close(builder())
    written = [p for p in render_all() if "fig_40_" in p]
    plt.close(_draw_period_explorer(3, "101", 0))
    plt.close(_draw_period_explorer(4, "1011", 2))
    plt.close(_draw_sampler_run(4, "1111", 4, 0))

    print("qc_support_m40 self-test OK:",
          sum(1 for k in FIGURE_MAP if k.startswith("fig_40_")), "figures")
