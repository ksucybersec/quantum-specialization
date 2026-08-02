"""qc_support_m42.py: figures, widgets, and toy code for Module 42.

Module 42. Shor's Factoring Algorithm.

Begins with ``from qc_support import *`` to reuse the shared palette, gates,
tensor helpers, number-theory helpers (``order``, ``continued_fraction``,
``convergents``) and the figure registry, and so it can be tested headless.

Everything here is exact integer arithmetic or exact pure-NumPy statevector
arithmetic on small registers. Bit order is BIG-endian throughout: qubit 0 is
the leftmost character of a basis label, matching the way the lecture writes
its kets.

Register layout for circuit (6.166):

    top register     m = 2n qubits, prepared in |0..0> and Hadamarded;
                     this is the register the inverse Fourier transform and
                     the final measurement act on
    bottom register  n = ceil(log2 N) qubits, receives a^x Mod N

The joint state |phi_2> is built honestly as a 2^m-by-2^n array only when that
is small (N = 15, m = 8 gives 256 x 16 = 4096 amplitudes). For N = 371 with
m = 18 the joint state has 2^18 * 2^9 = 134 million amplitudes and is NOT
built; the collapsed top register alone is a 2^18 vector, which is fine, and
anything larger is computed from the closed-form amplitude expression.

Figures:
  fig_42_1  circuit (6.166) and the footnote variant (6.189)
  fig_42_2  the bar graph of f_{13,15}                          (book Fig. 6.3)
  fig_42_3  the bar graph of f_{24,371}                         (book Fig. 6.4)
  fig_42_4  the collapsed progressions after the bottom measurement
                                                          (book Figs. 6.5, 6.6)
  fig_42_5  the action of DFT-dagger: period r -> 2^m/r, offset eliminated
                                                              (book Fig. 6.7)
  fig_42_6  every a for N = 15 and N = 247, colored by which branch it takes
  fig_42_7  the modular-exponentiation circuit                      (6.212)

Run headless self-test:  python3 qc_support_m42.py
"""

from qc_support import *

import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ===========================================================================
# TOY ROUTINES -- 1. modular arithmetic
# ===========================================================================

def mod_reduce(value, N):
    """Return (quotient, remainder) of value / N, the way Example 6.5.1 reads."""
    return divmod(int(value), int(N))


def congruent(u, v, N):
    """Equation (6.148): u = v Mod N iff N divides u - v."""
    u, v, N = int(u), int(v), int(N)
    return (u % N) == (v % N), u % N, v % N, (u - v) % N == 0


EXAMPLE_651 = [(7, 15), (99, 15), (199, 15),
               (5317, 371), (23374, 371), (1446, 371)]

EXERCISE_651 = [(244443, 247), (18154, 247), (226006, 247)]

EXAMPLE_652 = [(17, 2, 15), (126, 1479816, 15), (534, 1479, 15),
               (2091, 236, 371), (3350, 2237, 371), (3325575, 2765365, 371)]

EXERCISE_652 = [(1977, 1, 247), (16183, 15442, 247), (2439593, 238082, 247)]


def worked_reductions(pairs):
    """Work a list of (value, N) pairs into (value, N, quotient, remainder)."""
    return [(v, N) + mod_reduce(v, N) for v, N in pairs]


def worked_congruences(triples):
    """Work a list of (u, v, N) triples into (u, v, N, u%N, v%N, holds)."""
    out = []
    for u, v, N in triples:
        holds, ru, rv, _ = congruent(u, v, N)
        out.append((u, v, N, ru, rv, holds))
    return out


# ===========================================================================
# TOY ROUTINES -- 2. the function f_{a,N}(x) = a^x Mod N
# ===========================================================================

def f_table(a, N, xmax=12):
    """Values of f_{a,N}(x) = a^x Mod N for x = 0 .. xmax, by the iterative
    trick of Equation (6.157): a^x Mod N = ((a^{x-1} Mod N) * a) Mod N.

    Never forms a^x. That is the whole point of Example 6.5.4: for N = 371 the
    intermediate a^x runs off the end of any fixed-width integer long before x
    reaches 2^m.
    """
    a, N = int(a), int(N)
    out, y = [1 % N], 1 % N
    for _ in range(1, xmax + 1):
        y = (y * a) % N
        out.append(y)
    return out


def f_table_naive(a, N, xmax=12):
    """The same values computed the forbidden way: form a^x first, then reduce.

    Returned as (x, a^x, digits of a^x, a^x Mod N) so the blow-up is visible.
    """
    a, N = int(a), int(N)
    out = []
    for x in range(xmax + 1):
        big = a ** x
        out.append((x, big, len(str(big)), big % N))
    return out


def naive_digit_count(a, x):
    """Number of decimal digits of a^x, computed WITHOUT forming a^x."""
    if x == 0:
        return 1
    return int(math.floor(x * math.log10(a))) + 1


def lucky_exit(a, N):
    """Step 2's early exit. Returns (g, is_lucky) where g = GCD(a, N)."""
    g = math.gcd(int(a), int(N))
    return g, g != 1


def period(a, N):
    """The period r of f_{a,N}: smallest r >= 1 with a^r = 1 Mod N (6.161)."""
    return order(int(a), int(N))


def period_check(a, N, r):
    """Verify Equations (6.161)-(6.163): a^r = 1 and f(r+s) = f(s)."""
    a, N, r = int(a), int(N), int(r)
    tab = f_table(a, N, 2 * r + 3)
    return (pow(a, r, N) == 1,
            all(tab[r + s] == tab[s] for s in range(r + 3)))


# ===========================================================================
# TOY ROUTINES -- 3. register sizes and the quantum state
# ===========================================================================

def register_sizes(N):
    """Equation (6.164): n = ceil(log2 N) bottom qubits, m = 2n top qubits."""
    N = int(N)
    n = max(1, math.ceil(math.log2(N)))
    return n, 2 * n


def phi2_joint(a, N, m=None):
    """The honest joint state |phi_2> of Equation (6.170) as a 2^m x 2^n array.

    Entry [x, y] is the amplitude of |x, y>. Only call this for small N: the
    array has 2^(m+n) complex entries. N = 15 with m = 8 gives 4096 and is fine;
    N = 371 with m = 18 gives 134 million and is not.
    """
    n, m_default = register_sizes(N)
    m = m_default if m is None else int(m)
    M, D = 2 ** m, 2 ** n
    if M * D > 2 ** 22:
        raise ValueError("joint state too large; use phi3_vector or the closed form")
    psi = np.zeros((M, D), dtype=complex)
    amp = 1.0 / math.sqrt(M)
    for x in range(M):
        psi[x, pow(int(a), x, int(N))] += amp
    return psi


def phi2_terms(a, N, m=None, first=5, last=2):
    """The first and last few terms of |phi_2> as ``|x, a^x Mod N>`` strings.

    This is how Examples 6.5.6 and 6.5.7 are written out, and it works for any
    size because it never forms the whole state.
    """
    n, m_default = register_sizes(N)
    m = m_default if m is None else int(m)
    M = 2 ** m
    head = [f"|{x}, {pow(int(a), x, int(N))}>" for x in range(first)]
    tail = [f"|{M - k}, {pow(int(a), M - k, int(N))}>"
            for k in range(last, 0, -1)]
    return head, tail, M


def bottom_probabilities(a, N, m=None):
    """Marginal distribution over the bottom register of |phi_2>.

    Computed by counting, not by building the joint state, so it works at any m.
    """
    n, m_default = register_sizes(N)
    m = m_default if m is None else int(m)
    M = 2 ** m
    r = period(a, N)
    counts = {}
    for t in range(r):
        y = pow(int(a), t, int(N))
        counts[y] = counts.get(y, 0) + len(range(t, M, r))
    return {y: c / M for y, c in sorted(counts.items())}


def measured_positions(a, N, m=None, y=None):
    """The set of x with a^x Mod N = y: an arithmetic progression t0, t0+r, ...

    Returns (t0, r, positions_array, floor(2^m / r)).
    """
    n, m_default = register_sizes(N)
    m = m_default if m is None else int(m)
    M = 2 ** m
    r = period(a, N)
    t0 = None
    for t in range(r):
        if pow(int(a), t, int(N)) == int(y):
            t0 = t
            break
    if t0 is None:
        raise ValueError(f"{y} is not in the orbit of {a} modulo {N}")
    return t0, r, np.arange(t0, M, r), M // r


def phi3_vector(t0, r, m):
    """|phi_3> of Equation (6.178) restricted to the top register: a uniform
    superposition over x = t0, t0+r, t0+2r, ... below 2^m."""
    M = 2 ** int(m)
    v = np.zeros(M, dtype=complex)
    v[int(t0)::int(r)] = 1.0
    return v / np.linalg.norm(v)


def phi3_state_for(a, N, m=None, y=None):
    """Convenience: collapse the bottom register onto y and return |phi_3>."""
    t0, r, _, _ = measured_positions(a, N, m, y)
    n, m_default = register_sizes(N)
    m = m_default if m is None else int(m)
    return phi3_vector(t0, r, m)


def phi3_from_joint(a, N, m, y):
    """The same |phi_3>, obtained honestly by collapsing the joint |phi_2>.

    Only usable where phi2_joint is; the self-test checks the two agree.
    """
    psi = phi2_joint(a, N, m)
    col = psi[:, int(y)].copy()
    return col / np.linalg.norm(col)


# ===========================================================================
# TOY ROUTINES -- 4. the discrete Fourier transform
# ===========================================================================

def vandermonde(nodes):
    """The Vandermonde matrix V(x_0, ..., x_{n-1}) of Equation (6.182)."""
    nodes = np.asarray(nodes, dtype=complex)
    n = len(nodes)
    return np.array([[nodes[k] ** j for j in range(n)] for k in range(n)])


def roots_of_unity(M):
    """omega^0, omega^1, ..., omega^{M-1} with omega = exp(2 pi i / M)."""
    w = np.exp(2j * np.pi / int(M))
    return np.array([w ** k for k in range(int(M))])


def dft_matrix(M):
    """Equations (6.184)-(6.185): DFT = V(omega^0..omega^{M-1}) / sqrt(M),
    entrywise DFT[j,k] = omega^{jk} / sqrt(M)."""
    M = int(M)
    return vandermonde(roots_of_unity(M)) / math.sqrt(M)


def dft_dagger_matrix(M):
    """Equation (6.186): DFT^dagger[j,k] = conj(omega^{kj}) / sqrt(M)
    = omega^{-jk} / sqrt(M)."""
    M = int(M)
    j = np.arange(M).reshape(-1, 1)
    k = np.arange(M).reshape(1, -1)
    return np.exp(-2j * np.pi * j * k / M) / math.sqrt(M)


def dft_unitarity_report(M):
    """Check Equations (6.187)-(6.188) numerically AND term by term.

    Returns a dict with the largest deviation of DFT * DFT^dagger from the
    identity, the value of a diagonal entry, and the value of one off-diagonal
    entry together with the geometric-series prediction for it.
    """
    M = int(M)
    D, Dd = dft_matrix(M), dft_dagger_matrix(M)
    prod = D @ Dd
    w = np.exp(2j * np.pi / M)
    j, k = 0, 1
    geometric = sum(w ** (-i * (k - j)) for i in range(M)) / M
    return {
        "M": M,
        "max_deviation": float(np.max(np.abs(prod - np.eye(M)))),
        "diagonal_entry": complex(prod[0, 0]),
        "offdiagonal_entry": complex(prod[j, k]),
        "geometric_series_sum": complex(geometric),
    }


def apply_dft_dagger(vec):
    """Apply DFT^dagger to a length-2^m vector.

    For small M the explicit matrix of Equation (6.186) is used. For large M
    the identical calculation is done by FFT: numpy's ``fft`` computes
    sum_k v[k] exp(-2 pi i jk / M), which is exactly sqrt(M) * DFT^dagger v.
    The self-test checks the two routes agree.
    """
    v = np.asarray(vec, dtype=complex).ravel()
    M = len(v)
    if M <= 512:
        return dft_dagger_matrix(M) @ v
    return np.fft.fft(v) / math.sqrt(M)


def peaks(vec, tol=1e-9):
    """The (index, probability) pairs of a state vector above ``tol``."""
    p = np.abs(np.asarray(vec).ravel()) ** 2
    return [(int(j), float(p[j])) for j in np.nonzero(p > tol)[0]]


def dft_closed_form(t0, r, m):
    """The closed form of DFT^dagger |phi_3> when r divides 2^m.

    Summing the geometric series gives amplitude omega^{-j t0} / sqrt(r) at
    j = lambda * 2^m / r and exactly zero everywhere else. Returns
    [(j, amplitude), ...] over the r peaks.
    """
    M = 2 ** int(m)
    r, t0 = int(r), int(t0)
    if M % r:
        raise ValueError("closed form assumes r divides 2^m")
    w = np.exp(2j * np.pi / M)
    step = M // r
    return [(lam * step, complex(w ** (-(lam * step) * t0) / math.sqrt(r)))
            for lam in range(r)]


def offset_invariance(r, m):
    """Run DFT^dagger on the progression for every offset t0 = 0 .. r-1.

    Returns [(t0, [(j, prob)], [(j, phase)])]. The probabilities are identical
    across offsets; only the phases move. That is what "it eliminates the
    offset" means, and it is the reason Shor's algorithm works at all.
    """
    out = []
    for t0 in range(int(r)):
        v = apply_dft_dagger(phi3_vector(t0, r, m))
        pk = peaks(v)
        ph = [(j, float(np.angle(v[j]))) for j, _ in pk]
        out.append((t0, pk, ph))
    return out


# ===========================================================================
# TOY ROUTINES -- 5. reading the period off the measured x
# ===========================================================================

def lambda_over_r(x, m):
    """Equation (6.192): x / 2^m in lowest terms, as (lambda, r)."""
    M = 2 ** int(m)
    g = math.gcd(int(x), M)
    return int(x) // g, M // g


def read_period(x, m, a, N):
    """Recover a period from a measured x by continued fractions.

    Returns a dict with the continued-fraction expansion of x/2^m, every
    convergent, which convergent denominators are legal candidates (0 < k < N),
    which of those actually satisfy a^k = 1 Mod N, and the first accepted one.
    The last check is the one Step 4 depends on and the one designers skip.
    """
    M = 2 ** int(m)
    x = int(x)
    cf = continued_fraction(x, M)
    cvs = convergents(cf)
    rows = []
    accepted = None
    for h, k in cvs:
        legal = 0 < k < int(N)
        ok = legal and pow(int(a), int(k), int(N)) == 1
        rows.append({"num": int(h), "den": int(k), "legal": legal, "verifies": ok})
        if ok and accepted is None:
            accepted = int(k)
    return {"x": x, "m": int(m), "M": M, "x_over_M": x / M,
            "reduced": lambda_over_r(x, m), "cf": [int(q) for q in cf],
            "convergents": rows, "accepted": accepted}


def success_probability(a, N, m, y=None):
    """Probability that one shot of the quantum part yields a usable period.

    Builds |phi_3> for the measured bottom value (default a^0 = 1), applies
    DFT^dagger, and sums the probability of every x whose continued-fraction
    expansion produces a denominator k < N with a^k = 1 Mod N.
    """
    r = period(a, N)
    t0 = 0 if y is None else measured_positions(a, N, m, y)[0]
    v = apply_dft_dagger(phi3_vector(t0, r, m))
    p = np.abs(v) ** 2
    total = 0.0
    for j in np.nonzero(p > 1e-12)[0]:
        if read_period(int(j), m, a, N)["accepted"] is not None:
            total += float(p[j])
    return total


# ===========================================================================
# TOY ROUTINES -- 6. from the period to the factors, and the retry branches
# ===========================================================================

BRANCHES = {
    "gcd_exit":  "GCD(a, N) != 1 -- lucky early exit, factor found classically",
    "odd":       "r is odd -- a^{r/2} is not an integer, throw this a away",
    "minus_one": "a^{r/2} = -1 Mod N -- the right-hand factor is 0, GCD returns N",
    "factored":  "even r, a^{r/2} != -1 -- the difference of squares gives factors",
}


def factors_from_period(a, N, r=None):
    """Equations (6.193)-(6.199) with both retry conditions of Step 4 in place.

    Returns a dict with the branch taken, a^{r/2} Mod N where it exists, both
    GCDs, and the nontrivial factors actually recovered.
    """
    a, N = int(a), int(N)
    g = math.gcd(a, N)
    if g != 1:
        return {"a": a, "N": N, "branch": "gcd_exit", "r": None,
                "half": None, "gcd_plus": g, "gcd_minus": None,
                "factors": sorted({g, N // g}), "why": BRANCHES["gcd_exit"]}
    r = period(a, N) if r is None else int(r)
    if r % 2:
        return {"a": a, "N": N, "branch": "odd", "r": r, "half": None,
                "gcd_plus": None, "gcd_minus": None, "factors": [],
                "why": BRANCHES["odd"]}
    half = pow(a, r // 2, N)
    gp, gm = math.gcd(half + 1, N), math.gcd(half - 1, N)
    if half == N - 1:
        return {"a": a, "N": N, "branch": "minus_one", "r": r, "half": half,
                "gcd_plus": gp, "gcd_minus": gm, "factors": [],
                "why": BRANCHES["minus_one"]}
    facs = sorted({d for d in (gp, gm) if 1 < d < N})
    return {"a": a, "N": N, "branch": "factored", "r": r, "half": half,
            "gcd_plus": gp, "gcd_minus": gm, "factors": facs,
            "why": BRANCHES["factored"]}


def is_prime(N):
    """Trial division. Step 1 uses AKS; at these sizes this is honest enough."""
    N = int(N)
    if N < 2:
        return False
    d = 2
    while d * d <= N:
        if N % d == 0:
            return False
        d += 1
    return True


def prime_power(N):
    """Return (p, k) if N = p^k with k >= 1, else None. Step 1 rejects these."""
    N = int(N)
    for p in range(2, N + 1):
        if not is_prime(p):
            continue
        k, v = 0, N
        while v % p == 0:
            v //= p
            k += 1
        if k and v == 1:
            return p, k
    return None


def step1_check(N):
    """Step 1 of the algorithm: reject primes and prime powers up front."""
    N = int(N)
    if N < 4:
        return False, f"N = {N} is too small to factor"
    if is_prime(N):
        return False, f"N = {N} is prime -- declare it and exit"
    pk = prime_power(N)
    if pk:
        return False, f"N = {N} = {pk[0]}^{pk[1]} is a prime power -- declare it and exit"
    return True, f"N = {N} is composite and not a prime power -- proceed"


def classify_a(N):
    """Which branch every a with 1 < a < N takes. Returns {a: branch}."""
    return {a: factors_from_period(a, N)["branch"] for a in range(2, int(N))}


def branch_counts(N):
    """Counts and fractions of each branch over all a with 1 < a < N."""
    cls = classify_a(N)
    tot = len(cls)
    counts = {b: sum(1 for v in cls.values() if v == b) for b in BRANCHES}
    coprime = tot - counts["gcd_exit"]
    return {"N": int(N), "total_a": tot, "coprime_a": coprime,
            "counts": counts,
            "retry_fraction_among_coprime":
                (counts["odd"] + counts["minus_one"]) / coprime if coprime else 0.0}


def shor_pipeline(N, a, m=None, y=None):
    """Walk the whole algorithm for one (N, a) and report which branch it took.

    Steps 1 and 2 are classical. Step 3 uses the quantum machinery above where
    the register is small enough to simulate, and the exact period otherwise.
    Steps 4 and 5 are classical again.
    """
    N, a = int(N), int(a)
    ok1, msg1 = step1_check(N)
    rec = {"N": N, "a": a, "step1_ok": ok1, "step1": msg1}
    if not ok1:
        rec.update({"branch": "step1_reject", "factors": [], "r": None,
                    "why": msg1})
        return rec
    g, lucky = lucky_exit(a, N)
    rec["gcd_a_N"] = g
    if lucky:
        rec.update(factors_from_period(a, N))
        rec["m"] = None
        rec["measured_x"] = None
        return rec
    n, m_default = register_sizes(N)
    m = m_default if m is None else int(m)
    r = period(a, N)
    rec["n"], rec["m"] = n, m
    rec["table"] = f_table(a, N, min(2 * r + 1, 24))
    if 2 ** m <= 2 ** 18:
        y_meas = 1 if y is None else int(y)
        t0, rr, pos, nterms = measured_positions(a, N, m, y_meas)
        v = apply_dft_dagger(phi3_vector(t0, rr, m))
        p = np.abs(v) ** 2
        best = [int(j) for j in np.argsort(p)[::-1][:2 * r + 4]]
        x_used, r_read = None, None
        for j in best:
            got = read_period(j, m, a, N)["accepted"]
            if got:
                x_used, r_read = j, got
                break
        rec.update({"measured_y": y_meas, "offset": t0, "n_terms": nterms,
                    "measured_x": x_used, "period_read": r_read,
                    "shot_success_probability": success_probability(a, N, m, y_meas)})
    else:
        rec.update({"measured_x": None, "period_read": r,
                    "shot_success_probability": None})
    rec.update(factors_from_period(a, N, r))
    return rec


# ===========================================================================
# TOY ROUTINES -- 7. the appendix: U_{f_{a,N}} out of gates
# ===========================================================================

def mod_exp_gate_trace(a, x, N, nbits=None):
    """Equations (6.205)-(6.211): the inductive definition of a^x Mod N.

    Writes x in binary, then for j = 0 .. nbits-1 multiplies the running value
    by a^{2^j} Mod N exactly when bit x_j is 1. Returns
    [(j, x_j, a^{2^j} Mod N, y_j), ...] and the final value.
    """
    a, x, N = int(a), int(x), int(N)
    nbits = max(1, x.bit_length()) if nbits is None else int(nbits)
    rows, y = [], 1 % N
    for j in range(nbits):
        xj = (x >> j) & 1
        sq = pow(a, 2 ** j, N)
        if xj:
            y = (y * sq) % N
        rows.append((j, xj, sq, y))
    return rows, y


def gate_count_estimate(N):
    """How many controlled-U_{a^{2^j}} blocks circuit (6.212) needs, and the
    quoted complexity of Equations (6.203) and (6.204)."""
    n, m = register_sizes(N)
    quantum = n ** 2 * math.log(max(n, 2)) * math.log(math.log(max(n, 3)))
    classical = math.exp(1.9 * n ** (1 / 3) * math.log(max(n, 2)) ** (2 / 3))
    return {"N": int(N), "n": n, "m": m, "controlled_blocks": m,
            "shor_steps": quantum, "classical_steps": classical}


# ===========================================================================
# TOY ROUTINES -- 8. the failure demonstrations
# ===========================================================================

def demo_odd_period(N, howmany=6):
    """Book retry branch 1: every a whose period comes out odd."""
    out = []
    for a in range(2, int(N)):
        rec = factors_from_period(a, N)
        if rec["branch"] == "odd":
            out.append((a, rec["r"], rec["r"] / 2))
        if len(out) >= howmany:
            break
    return out


def demo_minus_one(N, howmany=6):
    """Book retry branch 2: every a with a^{r/2} = -1 Mod N."""
    out = []
    for a in range(2, int(N)):
        rec = factors_from_period(a, N)
        if rec["branch"] == "minus_one":
            out.append((a, rec["r"], rec["half"], rec["gcd_plus"], rec["gcd_minus"]))
        if len(out) >= howmany:
            break
    return out


def demo_gcd_exit(N, howmany=6):
    """Book retry branch 3: the lucky exit, plus how unlikely it is."""
    hits = [(a, math.gcd(a, int(N))) for a in range(2, int(N))
            if math.gcd(a, int(N)) != 1]
    n = len(hits)
    return hits[:howmany], n, n / (int(N) - 2)


def demo_too_few_top_qubits(a, N, ms):
    """Designer's error 1: set m below 2n and watch the period stop resolving.

    Returns [(m, 2^m, 2^m >= N^2, P(usable period))]. At m = 2n the value has
    saturated at phi(r)/r; well below it the reading fails outright.
    """
    return [(int(mm), 2 ** int(mm), 2 ** int(mm) >= int(N) ** 2,
             success_probability(a, N, int(mm))) for mm in ms]


def demo_power_blowup(a, N, xs, m=None):
    """Designer's error 2: form a^x before reducing mod N.

    Returns [(x, digits of a^x, a^x Mod N)] for the listed x, plus the digit
    count of a^{2^m - 1}, the largest exponent the circuit actually needs.
    """
    n, m_default = register_sizes(N)
    m = m_default if m is None else int(m)
    rows = [(int(x), naive_digit_count(a, int(x)), pow(int(a), int(x), int(N)))
            for x in xs]
    worst = 2 ** m - 1
    return rows, worst, naive_digit_count(a, worst)


def demo_prime_input(N):
    """Designer's error 3: skip Step 1 and feed the algorithm a prime.

    Returns (step1 verdict, per-a branch records, whether any a ever factors).
    Every a either has odd order or squares to -1, because a prime modulus has
    no nontrivial square root of 1. The loop of Steps 2-4 never terminates.
    """
    ok, msg = step1_check(N)
    recs = [factors_from_period(a, N) for a in range(2, int(N))]
    any_ok = any(rec["branch"] == "factored" and rec["factors"] for rec in recs)
    return ok, msg, recs, any_ok


def demo_first_convergent(x, m, a, N):
    """Designer's error 4: take the first convergent and never check a^r = 1.

    Returns (naive answer, naive verification, verified answer, the full table).
    """
    info = read_period(x, m, a, N)
    naive = info["reduced"][1]
    naive_ok = pow(int(a), int(naive), int(N)) == 1 if naive else False
    return naive, naive_ok, info["accepted"], info


# ===========================================================================
# CONSTANTS THE NOTEBOOK PRINTS
# ===========================================================================

N15, A15 = 15, 13          # Examples 6.5.3, 6.5.6, 6.5.8, 6.5.10
N371, A371 = 371, 24       # Examples 6.5.4, 6.5.7, 6.5.9, 6.5.12
N247 = 247                 # the exercises; 247 = 13 * 19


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


def _meter(ax, xc, y, w=0.62, h=0.56):
    ax.add_patch(mpatches.FancyBboxPatch(
        (xc - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02", linewidth=1.5,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_green"], zorder=3))
    th = np.linspace(math.pi * 0.15, math.pi * 0.85, 40)
    ax.plot(xc + 0.19 * np.cos(th), y - 0.10 + 0.19 * np.sin(th),
            color=PALETTE["black"], lw=1.2, zorder=5)
    ax.plot([xc, xc + 0.16], [y - 0.10, y + 0.16], color=PALETTE["black"],
            lw=1.2, zorder=5)


def _slash(ax, xc, y, label):
    ax.plot([xc - 0.10, xc + 0.10], [y - 0.16, y + 0.16],
            color=PALETTE["black"], lw=1.4, zorder=4)
    ax.text(xc + 0.16, y + 0.24, label, fontsize=8.5, color=PALETTE["black"])


def fig_42_1():
    """Circuit (6.166), the states it names, and the footnote variant (6.189)."""
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 6.6),
                             gridspec_kw={"height_ratios": [1.35, 1.0]})
    for ax in axes:
        apply_base_style(ax)
        ax.axis("off")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 5)

    # ---- (a) circuit 6.166
    ax = axes[0]
    yt, yb = 3.9, 1.9
    _wire(ax, yt, 1.3, 11.2)
    _wire(ax, yb, 1.3, 8.1)
    ax.text(1.15, yt, r"$|\mathbf{0}\rangle$", ha="right", va="center", fontsize=12)
    ax.text(1.15, yb, r"$|\mathbf{0}\rangle$", ha="right", va="center", fontsize=12)
    _slash(ax, 1.8, yt, r"$m$")
    _slash(ax, 1.8, yb, r"$n$")
    _gate(ax, 2.8, yt, r"$H^{\otimes m}$", PALETTE["fill_amber"], w=1.3, fs=11)
    _slash(ax, 3.8, yt, r"$m$")
    ax.add_patch(mpatches.FancyBboxPatch(
        (4.5, 1.2), 1.9, 3.4, boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_blue"], zorder=2))
    ax.text(5.45, 2.9, r"$U_{f_{a,N}}$", ha="center", va="center",
            fontsize=13, zorder=4)
    _slash(ax, 6.9, yt, r"$m$")
    _slash(ax, 6.9, yb, r"$n$")
    _meter(ax, 7.7, yb)
    _gate(ax, 9.0, yt, r"$QFT^{\dagger}$", PALETTE["fill_purple"], w=1.5, fs=11)
    _slash(ax, 10.1, yt, r"$m$")
    _meter(ax, 10.8, yt)
    for xc, lbl in [(2.2, r"$|\varphi_0\rangle$"), (4.2, r"$|\varphi_1\rangle$"),
                    (6.7, r"$|\varphi_2\rangle$"), (8.2, r"$|\varphi_3\rangle$"),
                    (10.3, r"$|\varphi_4\rangle$")]:
        ax.annotate("", xy=(xc, 0.95), xytext=(xc, 0.45),
                    arrowprops=dict(arrowstyle="-|>", lw=1.6,
                                    color=PALETTE["black"]))
        ax.text(xc, 0.15, lbl, ha="center", va="center", fontsize=11)
    ax.text(0.35, 3.9, "top\nregister", ha="center", va="center", fontsize=8.5)
    ax.text(0.35, 1.9, "bottom\nregister", ha="center", va="center", fontsize=8.5)
    ax.set_title(r"(a)  Circuit (6.166):  $m = 2n$ top qubits, $n$ bottom qubits",
                 fontsize=12, color=PALETTE["black"], loc="left")

    # ---- (b) the footnote variant 6.189
    ax = axes[1]
    yt, yb = 3.3, 1.4
    _wire(ax, yt, 1.3, 11.2)
    _wire(ax, yb, 1.3, 9.6)
    ax.text(1.15, yt, r"$|\mathbf{0}\rangle$", ha="right", va="center", fontsize=12)
    ax.text(1.15, yb, r"$|\mathbf{0}\rangle$", ha="right", va="center", fontsize=12)
    _slash(ax, 1.8, yt, r"$m$")
    _slash(ax, 1.8, yb, r"$n$")
    _gate(ax, 2.9, yt, r"$QFT$", PALETTE["fill_purple"], w=1.3, fs=11)
    ax.add_patch(mpatches.FancyBboxPatch(
        (4.4, 0.8), 1.9, 3.1, boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_blue"], zorder=2))
    ax.text(5.35, 2.35, r"$U_{f_{a,N}}$", ha="center", va="center",
            fontsize=13, zorder=4)
    _gate(ax, 8.4, yt, r"$QFT^{\dagger}$", PALETTE["fill_purple"], w=1.5, fs=11)
    _slash(ax, 9.7, yt, r"$m$")
    _meter(ax, 10.6, yt)
    ax.text(6.0, 0.25,
            r"Translation $\mapsto$ Calculation $\mapsto$ Reverse Translation",
            ha="center", va="center", fontsize=11, color=PALETTE["black"])
    ax.set_title("(b)  Variant (6.189): QFT at the front, no intermediate "
                 "measurement of the bottom register",
                 fontsize=12, color=PALETTE["black"], loc="left")

    fig.suptitle("Shor's circuit, and the variant its own footnote prefers",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: the only quantum work is in the two shaded boxes. "
             "Everything else is state preparation and a measurement.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    return fig


def fig_42_2():
    """Book Figure 6.3: the first few outputs of f_{13,15}."""
    xmax = 15
    vals = f_table(A15, N15, xmax)
    r = period(A15, N15)
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    apply_base_style(ax)
    colors = [FILL_COLORS[x % r] for x in range(xmax + 1)]
    ax.bar(range(xmax + 1), vals, color=colors,
           edgecolor=PALETTE["black"], linewidth=1.2)
    for x, v in enumerate(vals):
        ax.text(x, v + 0.25, str(v), ha="center", va="bottom", fontsize=8.5,
                color=PALETTE["black"])
    for b in range(r, xmax + 1, r):
        ax.axvline(b - 0.5, color=PALETTE["red"], lw=1.6, linestyle=(0, (5, 3)))
    ax.set_xticks(range(xmax + 1))
    ax.set_xlabel("x", color=PALETTE["black"])
    ax.set_ylabel(r"$13^x$ Mod 15", color=PALETTE["black"])
    ax.set_ylim(0, 15.5)
    fig.suptitle(r"$f_{13,15}(x) = 13^x$ Mod 15 repeats with period $r = 4$",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: the four colors are the four residues 1, 13, 4, 7. "
             "Every dashed line starts the pattern over. The period, not the "
             "values, is what the algorithm is after.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return fig


def fig_42_3():
    """Book Figure 6.4: the output of f_{24,371}, three periods of it."""
    r = period(A371, N371)
    xmax = 3 * r - 1
    vals = f_table(A371, N371, xmax)
    fig, ax = plt.subplots(figsize=(10.0, 3.9))
    apply_base_style(ax)
    ax.bar(range(xmax + 1), vals, color=PALETTE["fill_blue"],
           edgecolor=PALETTE["blue"], linewidth=0.5, width=0.85)
    for b in (r, 2 * r):
        ax.axvline(b - 0.5, color=PALETTE["red"], lw=1.8, linestyle=(0, (5, 3)))
        ax.text(b - 0.5, 395, f"x = {b}", ha="center", va="bottom",
                fontsize=9, color=PALETTE["black"])
    ax.set_xlim(-1, xmax + 1)
    ax.set_ylim(0, 420)
    ax.set_xticks(range(0, xmax + 1, 13))
    ax.set_xlabel("x", color=PALETTE["black"])
    ax.set_ylabel(r"$24^x$ Mod 371", color=PALETTE["black"])
    fig.suptitle(r"$f_{24,371}(x) = 24^x$ Mod 371 repeats with period $r = 78$",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: three periods are drawn, and the block between the "
             "dashed lines is a pixel-for-pixel copy of the block before it. "
             "The values look like noise; the repetition does not.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return fig


def fig_42_4():
    """Book Figures 6.5 and 6.6: what survives the bottom-register measurement."""
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 6.4))
    for ax in axes:
        apply_base_style(ax)

    # ---- (a) f_{13,15} after measuring 7
    ax = axes[0]
    t0, r, pos, nterms = measured_positions(A15, N15, 8, 7)
    xmax = 15
    vals = [7 if (x - t0) % r == 0 else 0 for x in range(xmax + 1)]
    ax.bar(range(xmax + 1), vals, color=PALETTE["fill_pink"],
           edgecolor=PALETTE["black"], linewidth=1.2)
    ax.set_xticks(range(xmax + 1))
    ax.set_ylim(0, 9)
    ax.set_xlabel("x", color=PALETTE["black"])
    ax.set_ylabel("surviving value", color=PALETTE["black"])
    ax.set_title(f"(a)  $f_{{13,15}}$ after a measurement of 7:  offset "
                 f"$t_0 = {t0}$, period $r = {r}$, "
                 rf"$\lfloor 2^8/r \rfloor = {nterms}$ terms in all",
                 fontsize=11, color=PALETTE["black"], loc="left")

    # ---- (b) f_{24,371} after measuring 222
    ax = axes[1]
    t0b, rb, posb, ntermsb = measured_positions(A371, N371, 18, 222)
    xmaxb = 560
    xs = [x for x in range(xmaxb + 1) if (x - t0b) % rb == 0]
    ax.bar(xs, [222] * len(xs), color=PALETTE["fill_purple"],
           edgecolor=PALETTE["purple"], linewidth=1.2, width=3.0)
    ax.set_xlim(-5, xmaxb + 5)
    ax.set_ylim(0, 260)
    ax.set_xticks(range(0, xmaxb + 1, 78))
    ax.set_xlabel("x", color=PALETTE["black"])
    ax.set_ylabel("surviving value", color=PALETTE["black"])
    ax.set_title(f"(b)  $f_{{24,371}}$ after a measurement of 222:  offset "
                 f"$t_0 = {t0b}$, period $r = {rb}$, "
                 rf"$\lfloor 2^{{18}}/r \rfloor = {ntermsb}$ terms in all",
                 fontsize=11, color=PALETTE["black"], loc="left")

    fig.suptitle("Measuring the bottom register leaves an arithmetic progression "
                 "in the top one", fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: only the x that produce the measured value survive. "
             "They are spaced exactly r apart, and they start at the offset "
             r"$t_0$, which nobody knows.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    return fig


def fig_42_5():
    """Book Figure 6.7 with the real numbers: r -> 2^m/r, and no offset."""
    m, r, t0 = 8, 4, 3
    M = 2 ** m
    before = phi3_vector(t0, r, m)
    after = apply_dft_dagger(before)
    pb = np.abs(before) ** 2
    pa = np.abs(after) ** 2

    fig, axes = plt.subplots(3, 1, figsize=(10.0, 8.0))
    for ax in axes:
        apply_base_style(ax)

    ax = axes[0]
    ax.bar(range(M), pb, color=PALETTE["fill_blue"], edgecolor=PALETTE["blue"],
           linewidth=0.4, width=1.0)
    ax.set_xlim(-2, M + 1)
    ax.set_ylim(0, 0.027)
    ax.set_xticks(range(0, M + 1, 16))
    ax.set_xlabel("x", color=PALETTE["black"])
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.annotate(f"{len(peaks(before))} bars, spacing r = {r}\n"
                f"(too fine to resolve at this scale)",
                xy=(t0 + r / 2, 0.0165), xytext=(34, 0.0225),
                fontsize=9.5, color=PALETTE["black"], va="center",
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color=PALETTE["red"]))
    ax.set_title(rf"(a)  before: $|\varphi_3\rangle$ for N = 15, a = 13, "
                 rf"m = 8, bottom register measured as 7 "
                 rf"(offset $t_0 = {t0}$)",
                 fontsize=11, color=PALETTE["black"], loc="left")

    ax = axes[1]
    ax.bar(range(M), pa, color=PALETTE["fill_pink"], edgecolor=PALETTE["red"],
           linewidth=0.6, width=1.6)
    ax.set_xlim(-2, M + 1)
    ax.set_xticks(range(0, M + 1, 16))
    ax.set_xlabel("x", color=PALETTE["black"])
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.annotate("", xy=(M // r, 0.30), xytext=(0, 0.30),
                arrowprops=dict(arrowstyle="<|-|>", lw=1.6, color=PALETTE["blue"]))
    ax.text(M // (2 * r), 0.315, rf"spacing $2^m/r$ = {M // r}", ha="center",
            va="bottom", fontsize=9.5, color=PALETTE["black"])
    for j, p in peaks(after):
        ax.text(j, p + 0.012, str(j), ha="center", va="bottom", fontsize=9,
                color=PALETTE["black"])
    ax.set_ylim(0, 0.40)
    ax.set_title(r"(b)  after $DFT^{\dagger}$: four spikes, at the multiples of "
                 r"$2^m/r$, and nothing anywhere else",
                 fontsize=11, color=PALETTE["black"], loc="left")

    ax = axes[2]
    inv = offset_invariance(r, m)
    width = 0.2
    for i, (t, pk, ph) in enumerate(inv):
        js = [j for j, _ in pk]
        ps = [p for _, p in pk]
        ax.bar([j / (M // r) + (i - 1.5) * width for j in js], ps, width=width,
               color=FILL_COLORS[i], edgecolor=PALETTE["black"], linewidth=1.0,
               label=rf"$t_0 = {t}$")
    ax.set_xticks(range(r))
    ax.set_xticklabels([str(lam * (M // r)) for lam in range(r)])
    ax.set_ylim(0, 0.34)
    ax.set_xlabel("measured x", color=PALETTE["black"])
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.legend(fontsize=9, ncol=4, loc="upper center")
    ax.set_title("(c)  the same four spikes for every offset: the outcome "
                 "distribution does not know what $t_0$ was",
                 fontsize=11, color=PALETTE["black"], loc="left")

    fig.suptitle(r"What $DFT^{\dagger}$ actually does (book Figure 6.7, "
                 "with the numbers filled in)",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: panel (c) is the load-bearing one. The offset moves "
             "the phase of each amplitude and nothing else, so it cannot affect "
             "any measurement, and the algorithm never has to learn it.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    return fig


_BRANCH_COLOR = {"gcd_exit": PALETTE["fill_amber"],
                 "odd": PALETTE["fill_pink"],
                 "minus_one": PALETTE["fill_purple"],
                 "factored": PALETTE["fill_green"]}
_BRANCH_LABEL = {"gcd_exit": "GCD(a,N) > 1  (lucky exit)",
                 "odd": "r odd  (retry)",
                 "minus_one": r"$a^{r/2} = -1$  (retry)",
                 "factored": "factors N"}


def fig_42_6():
    """Every a for N = 15 and N = 247, colored by the branch Step 4 sends it to."""
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 6.2),
                             gridspec_kw={"height_ratios": [1.0, 1.25]})
    for ax in axes:
        apply_base_style(ax)

    for ax, N, tick in [(axes[0], 15, 1), (axes[1], 247, 10)]:
        cls = classify_a(N)
        aa = sorted(cls)
        ax.bar(aa, [1] * len(aa), color=[_BRANCH_COLOR[cls[a]] for a in aa],
               edgecolor=PALETTE["black"], linewidth=(1.0 if N < 40 else 0.25),
               width=1.0)
        ax.set_xlim(1.5, N - 0.5)
        ax.set_ylim(0, 1.35 if N < 40 else 1.02)
        ax.set_yticks([])
        ax.set_xticks([a for a in aa if a % tick == 0] or aa)
        ax.set_xlabel("a", color=PALETTE["black"])
        bc = branch_counts(N)
        c = bc["counts"]
        ax.set_title(f"N = {N}:   {c['factored']} of the {bc['coprime_a']} "
                     f"co-prime a factor it,  {c['odd']} have odd r,  "
                     f"{c['minus_one']} square to $-1$,  {c['gcd_exit']} share a "
                     f"factor with N  "
                     f"(retry rate {bc['retry_fraction_among_coprime']:.1%})",
                     fontsize=10.5, color=PALETTE["black"], loc="left")

    handles = [mpatches.Patch(facecolor=_BRANCH_COLOR[b],
                              edgecolor=PALETTE["black"], label=_BRANCH_LABEL[b])
               for b in ("factored", "odd", "minus_one", "gcd_exit")]
    axes[0].legend(handles=handles, fontsize=9, ncol=4, loc="upper center")
    fig.suptitle("The retry branches are not rare accidents",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: one bar per candidate a. Roughly a quarter of the "
             "legal choices send Step 4 back to Step 2, which is why the retry "
             "loop is in the specification rather than in a footnote.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    return fig


def fig_42_7():
    """Circuit (6.212): modular exponentiation as controlled multiplications."""
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    apply_base_style(ax)
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.4)

    ys = [5.7, 5.0, 4.3, 3.4, 2.5]
    labels = [r"$x_0$", r"$x_1$", r"$x_2$", r"$\vdots$", r"$x_{m-1}$"]
    for y, lbl in zip(ys, labels):
        if lbl == r"$\vdots$":
            ax.text(1.15, y, lbl, ha="right", va="center", fontsize=13)
            ax.text(11.1, y, lbl, ha="left", va="center", fontsize=13)
            continue
        _wire(ax, y, 1.3, 11.0)
        ax.text(1.15, y, lbl, ha="right", va="center", fontsize=11)
        ax.text(11.1, y, lbl, ha="left", va="center", fontsize=11)

    ybot = 1.1
    _wire(ax, ybot, 1.3, 11.0)
    ax.text(1.15, ybot, r"$|\mathbf{y}\rangle$", ha="right", va="center", fontsize=11)
    _slash(ax, 1.9, ybot, r"$n$")
    _slash(ax, 10.5, ybot, r"$n$")

    xs = [3.1, 4.6, 6.1, 7.6, 9.4]
    gate_labels = [r"$U_{a^{2^0}}$", r"$U_{a^{2^1}}$", r"$U_{a^{2^2}}$",
                   r"$U_{\ldots}$", r"$U_{a^{2^{m-1}}}$"]
    for xc, y, lbl in zip(xs, ys, gate_labels):
        _gate(ax, xc, ybot, lbl, PALETTE["fill_blue"], w=1.15, h=0.72, fs=10.5)
        if lbl == r"$U_{\ldots}$":
            ax.text(xc, y, r"$\vdots$", ha="center", va="center", fontsize=13)
            continue
        ax.plot([xc, xc], [ybot + 0.36, y], color=PALETTE["black"], lw=1.5, zorder=3)
        _control(ax, xc, y)

    ax.text(6.0, 0.25,
            r"$y_j = y_{j-1} \times a^{x_j 2^j}$ Mod $N$,   so gate $j$ fires "
            r"exactly when the control bit $x_j$ reads 1",
            ha="center", va="center", fontsize=10.5, color=PALETTE["black"])
    fig.suptitle(r"Circuit (6.212): $U_{f_{a,N}}$ from $m$ controlled modular "
                 r"multiplications", fontsize=13, color=PALETTE["black"])
    ax.text(6.0, -0.35,
            "How to read: the classical square-and-multiply algorithm, wire for "
            "wire. One controlled\nblock per bit of the exponent is where the "
            "polynomial gate count comes from. The book\ndraws the controls as "
            r"$x_0 \ldots x_{n-1}$ over an $m$-wide target; in (6.166) it is the "
            "top register\nthat supplies the exponent bits.",
            ha="center", va="top", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    return fig


register_figure("fig_42_1_shor_circuit.png", fig_42_1)
register_figure("fig_42_2_f13_15.png", fig_42_2)
register_figure("fig_42_3_f24_371.png", fig_42_3)
register_figure("fig_42_4_collapse.png", fig_42_4)
register_figure("fig_42_5_dft_action.png", fig_42_5)
register_figure("fig_42_6_retry_map.png", fig_42_6)
register_figure("fig_42_7_modexp_circuit.png", fig_42_7)


# ===========================================================================
# WIDGETS
# ===========================================================================

def _draw_pipeline(N, a):
    """Walk Steps 1-5 for one (N, a) and draw the branch that was taken."""
    rec = shor_pipeline(N, a)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2),
                             gridspec_kw={"width_ratios": [1.15, 1.0]})
    for ax in axes:
        apply_base_style(ax)

    # left: the table of f_{a,N}
    ax = axes[0]
    if rec["branch"] == "gcd_exit" or rec["branch"] == "step1_reject":
        ax.axis("off")
        ax.text(0.5, 0.5, rec["why"] if "why" in rec else rec["step1"],
                ha="center", va="center", fontsize=11, wrap=True,
                color=PALETTE["black"], transform=ax.transAxes)
    else:
        r = rec["r"]
        vals = f_table(a, N, min(2 * r + 1, 40))
        ax.bar(range(len(vals)), vals,
               color=[FILL_COLORS[x % min(r, 5)] for x in range(len(vals))],
               edgecolor=PALETTE["black"], linewidth=0.7)
        for b in range(r, len(vals), r):
            ax.axvline(b - 0.5, color=PALETTE["red"], lw=1.6,
                       linestyle=(0, (5, 3)))
        ax.set_xlabel("x", color=PALETTE["black"])
        ax.set_ylabel(f"${a}^x$ Mod {N}", color=PALETTE["black"])
        ax.set_title(f"$f_{{{a},{N}}}$, period r = {r}", fontsize=11,
                     color=PALETTE["black"])

    # right: the branch report
    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    lines = [f"Step 1:  {rec['step1']}"]
    if rec["branch"] != "step1_reject":
        lines.append(f"Step 2:  GCD({a}, {N}) = {rec['gcd_a_N']}")
    if rec["branch"] == "gcd_exit":
        lines.append("         not 1 -- lucky exit, no quantum work needed")
    elif rec["branch"] != "step1_reject":
        lines.append(f"Step 3:  n = {rec['n']}, m = {rec['m']}, "
                     f"period r = {rec['r']}")
        if rec.get("measured_x") is not None:
            lines.append(f"         simulated shot measured x = "
                         f"{rec['measured_x']}, read r = {rec['period_read']}")
            lines.append(f"         P(one shot is usable) = "
                         f"{rec['shot_success_probability']:.3f}")
        lines.append("Step 4:  " + ("r is ODD -- go back to Step 2"
                                    if rec["branch"] == "odd" else
                                    f"a^(r/2) = {rec['half']} Mod {N}"))
        if rec["branch"] == "minus_one":
            lines.append(f"         that is -1 Mod {N} -- go back to Step 2")
    if rec["branch"] == "factored" or rec["branch"] == "gcd_exit":
        if rec["branch"] == "factored":
            lines.append(f"Step 5:  GCD(a^(r/2)+1, N) = {rec['gcd_plus']},  "
                         f"GCD(a^(r/2)-1, N) = {rec['gcd_minus']}")
        lines.append(f"RESULT:  {N} = " +
                     " x ".join(str(f) for f in rec["factors"]))
    else:
        lines.append("RESULT:  no factor from this a")
    color = {"factored": PALETTE["fill_green"], "gcd_exit": PALETTE["fill_amber"],
             "odd": PALETTE["fill_pink"], "minus_one": PALETTE["fill_purple"],
             "step1_reject": PALETTE["fill_blue"]}[rec["branch"]]
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.01, 0.02), 0.98, 0.96, boxstyle="round,pad=0.01", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=color, zorder=1))
    for i, line in enumerate(lines):
        ax.text(0.04, 0.90 - 0.105 * i, line, ha="left", va="center",
                fontsize=9.2, family="monospace", color=PALETTE["black"], zorder=3)
    ax.set_title(f"branch taken:  {rec['branch']}", fontsize=11,
                 color=PALETTE["black"])
    fig.suptitle(f"Shor's algorithm on N = {N} with a = {a}",
                 fontsize=12.5, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.0, 1, 0.93))
    return fig


def widget_shor_pipeline():
    """Interactive: pick N and a, and watch which of the four branches fires."""
    import ipywidgets as W
    from IPython.display import display

    n_dd = W.Dropdown(options=[9, 13, 15, 21, 25, 33, 35, 51, 55, 77, 91,
                               143, 247, 371],
                      value=15, description="N:")
    a_sl = W.IntSlider(value=13, min=2, max=14, step=1, description="a:")
    out = W.Output()

    def resize(*_):
        a_sl.max = max(2, n_dd.value - 1)
        if a_sl.value > a_sl.max:
            a_sl.value = a_sl.max

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_pipeline(n_dd.value, a_sl.value)
            show_and_close(fig)

    n_dd.observe(resize, "value")
    n_dd.observe(update, "value")
    a_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([n_dd, a_sl]), out]))


def _draw_dft_view(r, m, t0):
    """Before and after DFT^dagger for a chosen period, offset and register size."""
    M = 2 ** int(m)
    t0 = int(t0) % int(r)
    before = phi3_vector(t0, r, m)
    after = apply_dft_dagger(before)
    pb, pa = np.abs(before) ** 2, np.abs(after) ** 2

    fig, axes = plt.subplots(2, 1, figsize=(9.4, 5.4))
    for ax in axes:
        apply_base_style(ax)
    step = M / r

    ax = axes[0]
    ax.bar(range(M), pb, color=PALETTE["fill_blue"], edgecolor=PALETTE["blue"],
           linewidth=0.4, width=1.0)
    ax.set_xlim(-1, M)
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.set_title(rf"before: spikes every r = {r}, starting at $t_0$ = {t0}",
                 fontsize=11, color=PALETTE["black"], loc="left")

    ax = axes[1]
    ax.bar(range(M), pa, color=PALETTE["fill_pink"], edgecolor=PALETTE["red"],
           linewidth=0.4, width=1.0)
    ax.set_xlim(-1, M)
    ax.set_xlabel("x", color=PALETTE["black"])
    ax.set_ylabel("probability", color=PALETTE["black"])
    clean = (M % r == 0)
    ax.set_title(rf"after $DFT^{{\dagger}}$: spikes every $2^m/r$ = {step:.3f}"
                 + ("" if clean else "  --  r does not divide $2^m$, so the "
                    "spikes smear and continued fractions are needed"),
                 fontsize=11, color=PALETTE["black"], loc="left")
    fig.suptitle(rf"$m$ = {m},  $2^m$ = {M},  r = {r},  offset {t0}",
                 fontsize=12.5, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "Move the offset and watch the bottom panel refuse to change.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    return fig


def widget_dft_view():
    """Interactive: the measured distribution before and after DFT^dagger."""
    import ipywidgets as W
    from IPython.display import display

    r_sl = W.IntSlider(value=4, min=2, max=20, step=1, description="period r:")
    m_sl = W.IntSlider(value=8, min=4, max=10, step=1, description="m:")
    t_sl = W.IntSlider(value=3, min=0, max=19, step=1, description="offset:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_dft_view(r_sl.value, m_sl.value, t_sl.value)
            show_and_close(fig)

    for w in (r_sl, m_sl, t_sl):
        w.observe(update, "value")
    update()
    display(W.VBox([W.HBox([r_sl, m_sl, t_sl]), out]))


# ===========================================================================
# SELF-TEST
# ===========================================================================

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    # --- Example 6.5.1 and Exercise 6.5.1
    assert worked_reductions(EXAMPLE_651)[0] == (7, 15, 0, 7)
    assert worked_reductions(EXAMPLE_651)[1] == (99, 15, 6, 9)
    assert worked_reductions(EXAMPLE_651)[2] == (199, 15, 13, 4)
    assert worked_reductions(EXAMPLE_651)[3] == (5317, 371, 14, 123)
    assert worked_reductions(EXAMPLE_651)[4] == (23374, 371, 63, 1)
    assert worked_reductions(EXAMPLE_651)[5] == (1446, 371, 3, 333)
    assert [row[-1] for row in worked_reductions(EXERCISE_651)] == [160, 123, 1]

    # --- Example 6.5.2 and Exercise 6.5.2
    assert all(row[-1] for row in worked_congruences(EXAMPLE_652))
    assert all(row[-1] for row in worked_congruences(EXERCISE_652))

    # --- the tables of Examples 6.5.3 and 6.5.4
    assert f_table(2, 15, 12) == [1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1]
    assert f_table(4, 15, 12) == [1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1, 4, 1]
    assert f_table(13, 15, 12) == [1, 13, 4, 7, 1, 13, 4, 7, 1, 13, 4, 7, 1]
    assert f_table(2, 371, 7)[:8] == [1, 2, 4, 8, 16, 32, 64, 128]
    assert f_table(2, 371, 158)[78] == 211 and f_table(2, 371, 158)[156] == 1
    assert f_table(6, 371, 28)[:8] == [1, 6, 36, 216, 183, 356, 281, 202]
    assert f_table(6, 371, 28)[13] == 370 and f_table(6, 371, 28)[26] == 1
    assert f_table(24, 371, 80)[:8] == [1, 24, 205, 97, 102, 222, 134, 248]
    assert f_table(24, 371, 80)[39] == 160 and f_table(24, 371, 80)[78] == 1
    assert [row[-1] for row in f_table_naive(2, 15, 6)] == f_table(2, 15, 6)

    # --- periods, Example 6.5.5 and Exercise 6.5.4
    assert (period(2, 15), period(4, 15), period(13, 15)) == (4, 2, 4)
    assert (period(2, 371), period(6, 371), period(24, 371)) == (156, 26, 78)
    assert (period(2, 247), period(17, 247), period(23, 247)) == (36, 18, 18)
    assert period(7, 247) == 12 and period(9, 247) == 9
    assert period_check(24, 371, 78) == (True, True)

    # --- register sizes, Examples 6.5.6, 6.5.7 and Exercise 6.5.5
    assert register_sizes(15) == (4, 8)
    assert register_sizes(371) == (9, 18)
    assert register_sizes(247) == (8, 16)
    _h, _t, _M = phi2_terms(13, 15, 8, first=5, last=2)
    assert _h == ["|0, 1>", "|1, 13>", "|2, 4>", "|3, 7>", "|4, 1>"] and _M == 256
    assert _t == ["|254, 4>", "|255, 7>"]
    _h7, _t7, _M7 = phi2_terms(24, 371, 18, first=5, last=1)
    assert _h7 == ["|0, 1>", "|1, 24>", "|2, 205>", "|3, 97>", "|4, 102>"]
    assert _M7 == 2 ** 18
    assert phi2_terms(9, 247, 16, first=4, last=1)[0] == \
        ["|0, 1>", "|1, 9>", "|2, 81>", "|3, 235>"]

    # --- the honest joint state for N = 15
    _psi = phi2_joint(13, 15, 8)
    assert _psi.shape == (256, 16)
    assert abs(np.linalg.norm(_psi) - 1.0) < 1e-12
    assert set(bottom_probabilities(13, 15, 8)) == {1, 4, 7, 13}
    assert all(abs(p - 0.25) < 1e-12 for p in bottom_probabilities(13, 15, 8).values())

    # --- Example 6.5.8, Example 6.5.9, Exercise 6.5.6
    _t0, _r, _pos, _nt = measured_positions(13, 15, 8, 7)
    assert (_t0, _r, _nt) == (3, 4, 64) and list(_pos[:4]) == [3, 7, 11, 15]
    assert _pos[-1] == 255 and len(_pos) == 64
    assert measured_positions(24, 371, 18, 222)[0] == 5
    assert measured_positions(24, 371, 18, 222)[3] == 2 ** 18 // 78
    assert list(measured_positions(24, 371, 18, 222)[2][:4]) == [5, 83, 161, 239]
    assert measured_positions(9, 247, 16, 55)[:2] == (8, 9)
    assert measured_positions(9, 247, 16, 55)[3] == 2 ** 16 // 9 == 7281
    assert np.allclose(phi3_from_joint(13, 15, 8, 7), phi3_vector(3, 4, 8))

    # --- the DFT is unitary, by matrix and by geometric series
    for _M in (4, 8, 16, 64):
        _rep = dft_unitarity_report(_M)
        assert _rep["max_deviation"] < 1e-10
        assert abs(_rep["diagonal_entry"] - 1.0) < 1e-10
        assert abs(_rep["offdiagonal_entry"]) < 1e-10
        assert abs(_rep["geometric_series_sum"]) < 1e-10
    assert np.allclose(dft_matrix(8), vandermonde(roots_of_unity(8)) / math.sqrt(8))
    assert np.allclose(dft_dagger_matrix(8), dft_matrix(8).conj().T)
    # matrix route and FFT route agree
    _v = phi3_vector(3, 4, 10)
    assert np.allclose(dft_dagger_matrix(1024) @ _v, np.fft.fft(_v) / math.sqrt(1024))

    # --- DFT^dagger turns r into 2^m/r and kills the offset
    _after = apply_dft_dagger(phi3_vector(3, 4, 8))
    assert [j for j, _ in peaks(_after)] == [0, 64, 128, 192]
    assert all(abs(p - 0.25) < 1e-10 for _, p in peaks(_after))
    _inv = offset_invariance(4, 8)
    _ref = [p for _, p in _inv[0][1]]
    for _t, _pk, _ph in _inv:
        assert [j for j, _ in _pk] == [0, 64, 128, 192]
        assert all(abs(p - q) < 1e-10 for (_, p), q in zip(_pk, _ref))
    assert len({round(_ph[1][1], 6) for _, _, _ph in _inv}) == 4  # phases DO move
    for _j, _amp in dft_closed_form(3, 4, 8):
        assert abs(abs(_amp) - 0.5) < 1e-12
        assert abs(_amp - _after[_j]) < 1e-10

    # --- reading the period back off x
    assert lambda_over_r(64, 8) == (1, 4)
    assert lambda_over_r(192, 8) == (3, 4)
    assert read_period(64, 8, 13, 15)["accepted"] == 4
    assert read_period(38229, 16, 7, 247)["accepted"] == 12
    assert [row["den"] for row in read_period(38229, 16, 7, 247)["convergents"]][:6] \
        == [1, 1, 2, 5, 7, 12]
    assert [row["verifies"] for row in
            read_period(38229, 16, 7, 247)["convergents"]][:6] \
        == [False, False, False, False, False, True]
    assert abs(success_probability(13, 15, 8) - 0.5) < 1e-9

    # --- Examples 6.5.10, 6.5.11, 6.5.12 and Exercise 6.5.7
    _r10 = factors_from_period(2, 15)
    assert _r10["r"] == 4 and _r10["half"] == 4
    assert (_r10["gcd_plus"], _r10["gcd_minus"]) == (5, 3)
    assert _r10["factors"] == [3, 5] and _r10["branch"] == "factored"
    _r11 = factors_from_period(6, 371)
    assert _r11["r"] == 26 and _r11["half"] == 370 and _r11["branch"] == "minus_one"
    assert _r11["factors"] == []
    _r12 = factors_from_period(24, 371)
    assert _r12["r"] == 78 and _r12["half"] == 160
    assert (_r12["gcd_plus"], _r12["gcd_minus"]) == (7, 53)
    assert _r12["factors"] == [7, 53] and 7 * 53 == 371
    _r13 = factors_from_period(7, 247, 12)
    assert _r13["half"] == 77 and sorted(_r13["factors"]) == [13, 19]
    assert 13 * 19 == 247

    # --- Step 1
    assert step1_check(13)[0] is False and "prime" in step1_check(13)[1]
    assert step1_check(25)[0] is False and prime_power(25) == (5, 2)
    assert step1_check(15)[0] is True and prime_power(15) is None

    # --- book failure 1: odd r
    assert factors_from_period(9, 247)["branch"] == "odd"
    assert demo_odd_period(247, 3)[0] == (9, 9, 4.5)
    assert all(rr % 2 == 1 for _, rr, _ in demo_odd_period(371, 5))
    # --- book failure 2: a^{r/2} = -1
    assert demo_minus_one(371, 1)[0][:3] == (6, 26, 370)
    assert factors_from_period(14, 15)["branch"] == "minus_one"
    # --- book failure 3: the lucky exit
    _hits, _n, _frac = demo_gcd_exit(15)
    assert _hits[0] == (3, 3) and _n == 6
    assert demo_gcd_exit(247)[1] == 30

    # --- designer's error 1: too few top qubits
    _tf = demo_too_few_top_qubits(7, 247, [5, 6, 8, 16])
    assert _tf[0][3] == 0.0 and _tf[0][2] is False       # m = 5 recovers nothing
    assert _tf[-1][2] is True and _tf[-1][3] > 0.33      # m = 2n saturates
    assert _tf[1][3] < _tf[-1][3] and _tf[2][3] < _tf[-1][3]
    # --- designer's error 2: forming a^x first
    _rows, _worst, _digits = demo_power_blowup(24, 371, [5, 39, 78], m=18)
    assert _rows[0] == (5, 7, 222)
    assert _worst == 2 ** 18 - 1 and _digits > 350000
    assert f_table_naive(24, 371, 5)[5][2] == 7
    # --- designer's error 3: feeding it a prime
    _ok, _msg, _recs, _any = demo_prime_input(13)
    assert _ok is False and _any is False
    assert all(rec["branch"] in ("odd", "minus_one") for rec in _recs)
    assert demo_prime_input(25)[3] is False               # prime powers too
    # --- designer's error 4: trusting the first convergent
    _naive, _naive_ok, _good, _info = demo_first_convergent(49152, 16, 7, 247)
    assert _naive == 4 and _naive_ok is False and pow(7, 4, 247) != 1
    assert demo_first_convergent(38229, 16, 7, 247)[2] == 12

    # --- the appendix
    _rows2, _val = mod_exp_gate_trace(24, 39, 371, nbits=6)
    assert _val == pow(24, 39, 371) == 160
    assert [row[1] for row in _rows2] == [1, 1, 1, 0, 0, 1]
    assert mod_exp_gate_trace(13, 255, 15, nbits=8)[1] == pow(13, 255, 15)
    assert gate_count_estimate(371)["controlled_blocks"] == 18

    # --- whole-pipeline records
    _p = shor_pipeline(15, 13)
    assert _p["branch"] == "factored" and _p["factors"] == [3, 5]
    assert _p["period_read"] == 4 and _p["measured_x"] in (64, 128, 192)
    assert shor_pipeline(15, 5)["branch"] == "gcd_exit"
    assert shor_pipeline(13, 2)["branch"] == "step1_reject"
    assert shor_pipeline(247, 9)["branch"] == "odd"
    assert shor_pipeline(371, 6)["branch"] == "minus_one"
    assert shor_pipeline(371, 24)["factors"] == [7, 53]
    _bc = branch_counts(247)
    assert _bc["counts"]["factored"] == 162 and _bc["coprime_a"] == 215
    assert 0.2 < _bc["retry_fraction_among_coprime"] < 0.3

    # --- render everything
    for name, builder in list(FIGURE_MAP.items()):
        if name.startswith("fig_42_"):
            plt.close(builder())
    written = [p for p in render_all() if "fig_42_" in p]
    plt.close(_draw_pipeline(15, 13))
    plt.close(_draw_pipeline(247, 9))
    plt.close(_draw_pipeline(371, 6))
    plt.close(_draw_pipeline(13, 5))
    plt.close(_draw_pipeline(15, 5))
    plt.close(_draw_dft_view(4, 8, 3))
    plt.close(_draw_dft_view(6, 8, 0))

    print("qc_support_m42 self-test OK:",
          sum(1 for k in FIGURE_MAP if k.startswith("fig_42_")), "figures")
