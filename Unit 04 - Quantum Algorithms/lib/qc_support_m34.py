"""qc_support_m34.py -- figures, widgets, and toy code for Module 34
(Shor's Factoring Algorithm).

Per the course's per-module library layout, this file begins with
`from qc_support import *` so it reuses the shared palette, the number-theory
helpers (order, continued_fraction, convergents), and the figure infrastructure
(register_figure / save_fig / render_all). It merges the two original staging
libraries for old Module 10 (order finding) and old Module 11 (factoring and
order finding) into one collision-free namespace.

Run headless self-test:  cd v2_merged && python3 qc_support_m34.py
It builds every figure, renders the PNGs into images/, calls each _draw_* once,
prints a short report, and exits 0.

Toy conventions for this module (deliberately different from the lecture notes'
a=4, N=35 and a=7, N=15): the running composite is N = 21 = 3 * 7 with base
a = 2, whose multiplicative order modulo 21 is r = 6. The distinct powers are
a^0..a^5 = 1, 2, 4, 8, 16, 11 (mod 21). The index register uses
n = floor(log2(N-1)) + 1 = 5 bits (equivalently ceil(log2 N) = 5), and the
phase-estimation register uses m = 2n = 10 bits (2^m = 1024). Every quoted number
in the notebook is produced by the functions below or by the shared helpers
`order`, `continued_fraction`, `convergents`.
"""

from qc_support import *

import math
from fractions import Fraction

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ===========================================================================
# Section A. Tested toy kit
# ===========================================================================

# ---- A.1 The multiplicative order and the multiply-by-a operator ----------

def power_cycle(a, N):
    """Return the list of distinct powers [a^0, a^1, ..., a^{r-1}] mod N.

    The length of this list is exactly the multiplicative order r of a mod N.
    Requires gcd(a, N) = 1.
    """
    if math.gcd(a, N) != 1:
        raise ValueError("a and N must be coprime")
    seq = []
    x = 1
    while True:
        seq.append(x)
        x = (x * a) % N
        if x == 1:
            break
    return seq


def n_bits(N):
    """Number of bits to encode elements of Z_N: floor(log2(N-1)) + 1."""
    return math.floor(math.log2(N - 1)) + 1


def register_bits(N):
    """Bits of a single index register for order finding modulo N: ceil(log2 N).

    Agrees with n_bits(N) on all N of interest here (both give 5 for N = 21);
    kept as a separate name because the two original modules referred to the
    register width by different formulas.
    """
    return int(math.ceil(math.log2(N)))


def m_precision(N):
    """Phase-precision bits sufficient for order finding: m = 2n."""
    return 2 * n_bits(N)


def multiply_by_a_matrix(a, N):
    """The multiply-by-a operator M_a on the 2^n-dimensional register.

    M_a|x> = |a x mod N> for 0 <= x < N, and M_a|x> = |x> for N <= x < 2^n.
    Returns a real permutation matrix of size 2^n by 2^n.
    """
    n = n_bits(N)
    dim = 2 ** n
    M = np.zeros((dim, dim))
    for x in range(dim):
        target = (a * x) % N if x < N else x
        M[target, x] = 1.0
    return M


def order_eigenvector(a, N, j):
    """The eigenvector |psi_j> of M_a as a length-2^n column vector.

    |psi_j> = (1/sqrt(r)) sum_{k=0}^{r-1} omega_r^{-jk} |a^k mod N>,
    with omega_r = exp(2 pi i / r). It satisfies M_a|psi_j> = exp(2 pi i j/r)|psi_j>.
    """
    cycle = power_cycle(a, N)
    r = len(cycle)
    n = n_bits(N)
    dim = 2 ** n
    w = np.exp(2j * np.pi / r)
    psi = np.zeros((dim, 1), dtype=complex)
    for k, p in enumerate(cycle):
        psi[p, 0] = (w ** (-j * k)) / math.sqrt(r)
    return psi


# ---- A.2 Phase readout and continued-fraction recovery --------------------

def phase_estimate_of_eigenvalue(a, N, j, m=None):
    """Idealized phase-estimation readout for eigenvector |psi_j>.

    Returns the integer y in {0, ..., 2^m - 1} whose fraction y/2^m is the
    nearest m-bit approximation to the true phase j/r. This is the value the
    ideal (rounded) phase-estimation circuit reports most often.
    """
    r = len(power_cycle(a, N))
    if m is None:
        m = m_precision(N)
    return int(round((j / r) * (2 ** m))) % (2 ** m)


def phase_estimate(k, r, m):
    """The best m-bit phase estimate j for the eigenphase k/r: j = round(2^m * k / r)."""
    return int(round((2 ** m) * k / r))


def cf_of(y, m):
    """Continued-fraction partial quotients of y/2^m (thin wrapper for clarity)."""
    return continued_fraction(y, 2 ** m)


def recover_order_from_phase(y, m, N):
    """Extract r from a phase readout y/2^m using continued fractions.

    Among the convergents num/denom of y/2^m, keep those whose denominator is at
    least 1 and below N and whose value stays within the tolerance 1/(2 N^2) of
    y/2^m; return the largest such denominator (the best resolved order). Returns
    None if no convergent qualifies.
    """
    if y == 0:
        return None
    target = y / 2 ** m
    tol = 1.0 / (2 * N ** 2)
    best = None
    for num, denom in convergents(cf_of(y, m)):
        if 1 <= denom < N and abs(num / denom - target) <= tol:
            if best is None or denom > best:
                best = denom
    return best


def best_convergent(j, twom, N):
    """Recover a fraction x/y from a phase estimate j / 2^m using continued fractions.

    Returns (x, y) in lowest terms: the last convergent of j/2^m whose denominator y is
    below N and that approximates j/2^m to within 1/(2 N^2). This is the guaranteed-unique
    fraction from the continued-fraction fact. Returns None if no such convergent exists.
    """
    target = Fraction(j, twom)
    thresh = Fraction(1, 2 * N * N)
    cf = continued_fraction(j, twom)
    best = None
    for (h, k) in convergents(cf):
        if k != 0 and k < N and abs(target - Fraction(h, k)) < thresh:
            best = (h, k)
    return best


def denominator_from_sample(k, r, N, m):
    """Denominator y recovered from the phase estimate for eigenphase k/r.

    Runs phase_estimate then best_convergent and returns y (the denominator of the
    recovered fraction in lowest terms), or None. When gcd(k, r) = 1 this equals r; in
    general y divides r.
    """
    j = phase_estimate(k, r, m)
    bc = best_convergent(j, 2 ** m, N)
    return bc[1] if bc else None


def _lcm(a, b):
    """Least common multiple of two positive integers."""
    return a * b // math.gcd(a, b)


def lcm_list(values):
    """Least common multiple of a list of positive integers (empty list -> 1)."""
    out = 1
    for v in values:
        if v > 0:
            out = _lcm(out, v)
    return out


def recover_order_by_lcm(a, N, ks, m=None):
    """Simulate Shor order-finding recovery: for each measured eigenphase index k in `ks`,
    recover a denominator y via continued fractions, then return the LCM of the y values.

    With enough distinct k this equals the true order r. Uses m = 2n bits by default.
    Returns (recovered_r, list_of_y).
    """
    r = order(a, N)
    if m is None:
        m = 2 * register_bits(N)
    ys = []
    for k in ks:
        y = denominator_from_sample(k, r, N, m)
        if y:
            ys.append(y)
    return lcm_list(ys), ys


# ---- A.3 The factoring reduction ------------------------------------------

def factor_via_order(a, N):
    """One trial of the factoring reduction using a given base a.

    Returns a dict describing the trial: gcd(a, N), the order r (if a is a unit), whether
    r is even, a^(r/2) mod N, whether that equals N-1 (the -1 residue that dooms the
    trial), and the nontrivial factors gcd(a^(r/2) -/+ 1, N) when the trial succeeds.
    """
    g = math.gcd(a, N)
    info = {"a": a, "N": N, "gcd_aN": g}
    if g > 1:
        # incredibly lucky: a shares a factor with N outright
        info.update(lucky=True, factor=g, cofactor=N // g, success=True)
        return info
    r = order(a, N)
    info["r"] = r
    info["r_even"] = (r % 2 == 0)
    if r % 2 != 0:
        info.update(success=False, reason="order is odd")
        return info
    half = pow(a, r // 2, N)
    info["a_half"] = half
    info["is_minus_one"] = (half == N - 1)
    if half == N - 1:
        info.update(success=False, reason="a^(r/2) = -1 mod N")
        return info
    f1 = math.gcd(half - 1, N)
    f2 = math.gcd(half + 1, N)
    info.update(factor=f1, cofactor=N // f1, gcd_plus=f2, success=(1 < f1 < N))
    return info


def iteration_failure_bound(t):
    """Per-iteration success lower bound 1 - 2^(1-t) for N with t distinct prime factors."""
    return 1.0 - 2.0 ** (1 - t)


# ---- A.4 Extra number-theory helpers for the added worked examples --------

def units_group(N):
    """The multiplicative group Z_N^* = {a in Z_N : gcd(a, N) = 1}, sorted."""
    return [a for a in range(N) if math.gcd(a, N) == 1]


def element_orders(N):
    """Dict a -> order of a modulo N for every a in Z_N^*.

    Reproduces the per-element smallest-power-to-1 table (for example the one
    the IBM lesson lists for Z_21^*: 1->1, 8->2, 16->3, 2->6, and so on).
    """
    return {a: order(a, N) for a in units_group(N)}


def multiply_action_table(a, N):
    """The action of M_a on the standard basis of Z_N as a dict x -> a*x mod N.

    This is the permutation the operator M_a induces (for gcd(a, N) = 1). For
    a = 2, N = 15 it matches the shuffle listed in the IBM lesson, for instance
    0 -> 0, 1 -> 2, 5 -> 10, 8 -> 1, 14 -> 13.
    """
    if math.gcd(a, N) != 1:
        raise ValueError("a and N must be coprime")
    return {x: (a * x) % N for x in range(N)}


def m_precision_high_prob(N):
    """Control-qubit count m = 2 lg(N) + 1 giving a high success probability.

    The IBM lesson notes that m = 2n suffices with a lower bound near 40% on the
    success probability, while m = 2 lg(N) + 1 pushes the probability high. Here
    lg(N) = floor(log2 N) + 1 = n_bits(N) is the bit length used elsewhere.
    """
    return 2 * n_bits(N) + 1


# ---- A.5 Qiskit-lab support: idealized order-finding sampling -------------

def modexp_permutation(a, N, n):
    """The controlled multiply permutation on n qubits: x -> a*x mod N (else x).

    Same rule as multiply_by_a_matrix but returned as a length-2^n list P with
    P[x] the image of basis state x. Used to build the Qiskit unitary for M_a.
    """
    dim = 2 ** n
    return [((a * x) % N if x < N else x) for x in range(dim)]


def order_from_counts(counts_dict, m, N):
    """Post-process phase-estimation counts into an order estimate.

    counts_dict maps a measured integer y (0..2^m - 1) to a shot count. For each
    observed y with y != 0 we run the continued-fraction recovery to get a
    denominator that divides r, then return the least common multiple of all such
    denominators. This is exactly the classical tail of Shor order finding applied
    to sampled outcomes. Returns None if no nonzero outcome yields a denominator.
    """
    ys = []
    for y, c in counts_dict.items():
        if c <= 0 or y == 0:
            continue
        bc = best_convergent(int(y), 2 ** m, N)
        if bc and bc[1] > 0:
            ys.append(bc[1])
    if not ys:
        return None
    return lcm_list(ys)


# Canonical worked toy: N = 21 = 3 * 7, base a = 2, order r = 6.
TOY_N = 21
TOY_A = 2
TOY_R = order(TOY_A, TOY_N)          # 6
TOY_N_BITS = register_bits(TOY_N)    # 5
TOY_M = 2 * TOY_N_BITS               # 10
TOY_2M = 2 ** TOY_M                  # 1024


# ===========================================================================
# Section B. Figures (single sequential series fig_34_1 .. fig_34_7)
# ===========================================================================

def fig_34_1():
    """The power cycle of a=2 mod N=21: a^k walks a length-r loop back to 1."""
    a, N = 2, 21
    cycle = power_cycle(a, N)
    r = len(cycle)

    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    R = 1.0
    angles = [np.pi / 2 - 2 * np.pi * k / r for k in range(r)]
    xs = [R * np.cos(t) for t in angles]
    ys = [R * np.sin(t) for t in angles]

    # arrows around the loop
    for k in range(r):
        x0, y0 = xs[k], ys[k]
        x1, y1 = xs[(k + 1) % r], ys[(k + 1) % r]
        ax.annotate("", xy=(0.82 * x1 + 0.18 * x0, 0.82 * y1 + 0.18 * y0),
                    xytext=(0.82 * x0 + 0.18 * x1, 0.82 * y0 + 0.18 * y1),
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=2))

    for k in range(r):
        col = PALETTE["fill_green"] if k == 0 else PALETTE["fill_blue"]
        ax.scatter([xs[k]], [ys[k]], s=1500, color=col,
                   edgecolors=PALETTE["black"], zorder=3)
        ax.text(xs[k], ys[k] + 0.02, f"$a^{{{k}}}$\n$={cycle[k]}$",
                ha="center", va="center", fontsize=11, color=PALETTE["black"],
                zorder=4)

    ax.text(0, 0, f"multiply by\n$a={a}$ (mod ${N}$)", ha="center", va="center",
            fontsize=11, color=PALETTE["black"])
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Figure 7.1  Power cycle of $a={a}$ modulo $N={N}$ "
                 f"(order $r={r}$)",
                 fontsize=12, color=PALETTE["black"])
    ax.text(0, -1.42,
            "How to read: start at $a^0=1$ (green) and follow the arrows; after "
            f"$r={r}$ steps you return to 1.",
            ha="center", va="center", fontsize=9.5, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_34_2():
    """Eigenphases j/r of M_a sit on the unit circle; phase estimation reads one."""
    a, N = 2, 21
    r = len(power_cycle(a, N))

    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    thetas = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(thetas), np.sin(thetas), color=PALETTE["black"], lw=1.2)

    for j in range(r):
        ang = 2 * np.pi * j / r
        x, y = np.cos(ang), np.sin(ang)
        ax.scatter([x], [y], s=420, color=PALETTE["fill_purple"],
                   edgecolors=PALETTE["black"], zorder=3)
        ax.annotate("", xy=(x, y), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=1.4))
        lbl = "0" if j == 0 else f"{j}/{r}"
        off = 1.18
        ax.text(off * x, off * y, f"$j={j}$\n$j/r={lbl}$", ha="center",
                va="center", fontsize=10, color=PALETTE["black"])

    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Figure 7.2  Eigenvalues $e^{{2\\pi i\\, j/r}}$ of $M_a$ "
                 f"($a={a}$, $N={N}$, $r={r}$)",
                 fontsize=12, color=PALETTE["black"])
    ax.text(0, -1.4,
            "How to read: each eigenvector $|\\psi_j\\rangle$ has eigenvalue at "
            "angle $2\\pi j/r$; phase estimation returns an estimate of $j/r$.",
            ha="center", va="center", fontsize=9.5, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_34_3():
    """Precision: the m-bit grid separates 1/r from its integer-reciprocal neighbors."""
    a, N = 2, 21
    r = len(power_cycle(a, N))
    m = m_precision(N)

    fig, ax = plt.subplots(figsize=(7.6, 3.6))

    # neighboring reciprocals 1/(r-1), 1/r, 1/(r+1)
    recs = {(r - 1): 1 / (r - 1), r: 1 / r, (r + 1): 1 / (r + 1)}
    xmin, xmax = 0.12, 0.24
    # m-bit grid points in range
    grid = [y / 2 ** m for y in range(2 ** m) if xmin <= y / 2 ** m <= xmax]
    ax.vlines(grid, 0.0, 0.5, color=PALETTE["fill_blue"], lw=0.8)

    colors = {r - 1: PALETTE["orange"], r: PALETTE["green"], r + 1: PALETTE["red"]}
    for s, val in recs.items():
        ax.axvline(val, color=colors[s], lw=2.5)
        ax.text(val, 1.02, f"$1/{s}$\n$={val:.4f}$", ha="center", va="bottom",
                fontsize=10, color=PALETTE["black"])

    # readout for j=1 (nearest grid point to 1/r)
    y1 = phase_estimate_of_eigenvalue(a, N, 1, m)
    est = y1 / 2 ** m
    ax.scatter([est], [0.25], s=180, color=PALETTE["fill_pink"],
               edgecolors=PALETTE["black"], zorder=4)
    ax.text(est, 0.30, f"readout\n$y/2^m={est:.4f}$", ha="center", va="bottom",
            fontsize=9, color=PALETTE["black"])

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0, 1.5)
    ax.set_yticks([])
    apply_base_style(ax)
    ax.set_xlabel("phase value (fraction of a full turn)", color=PALETTE["black"])
    ax.set_title(f"Figure 7.3  With $m=2n={m}$ bits, the grid resolves $1/r$ "
                 f"from its neighbors ($r={r}$)",
                 fontsize=12, color=PALETTE["black"])
    ax.text((xmin + xmax) / 2, -0.42,
            "How to read: thin blue lines are the $2^{-m}$ grid; the readout "
            "(pink) lands nearest the true $1/r$ (green), not $1/(r\\pm1)$.",
            ha="center", va="top", fontsize=9.5, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_34_4():
    """Phase-estimation circuit whose output feeds the continued-fraction post-processor."""
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    apply_base_style(ax)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    y_top = 5.6   # index register (m qubits)
    y_bot = 2.6   # target register holding |1>

    for y in (y_top, y_bot):
        ax.plot([1.3, 8.4], [y, y], color=PALETTE["black"], lw=1.8, zorder=1)

    ax.text(1.05, y_top, r"$|0\rangle^{\otimes m}$", ha="right", va="center",
            fontsize=13, color=PALETTE["black"])
    ax.text(1.05, y_bot, r"$|1\rangle$", ha="right", va="center",
            fontsize=13, color=PALETTE["black"])

    def gate(xc, y, w, h, label, fill, fs=12):
        ax.add_patch(mpatches.FancyBboxPatch(
            (xc - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02",
            linewidth=1.7, edgecolor=PALETTE["black"], facecolor=fill, zorder=3))
        ax.text(xc, y, label, ha="center", va="center",
                fontsize=fs, color=PALETTE["black"], zorder=4)

    gate(2.5, y_top, 0.9, 0.8, r"$H^{\otimes m}$", PALETTE["fill_amber"])
    # controlled powers of M_a acting on the target register
    ax.add_patch(mpatches.FancyBboxPatch(
        (3.7, y_bot - 0.55), 1.7, 3.7, boxstyle="round,pad=0.02",
        linewidth=1.8, edgecolor=PALETTE["black"], facecolor=PALETTE["fill_blue"],
        zorder=2))
    ax.text(4.55, y_bot + 1.0, r"controlled $M_a^{\,2^j}$",
            ha="center", va="center", fontsize=11, color=PALETTE["black"], zorder=4)
    gate(6.6, y_top, 1.3, 0.8, r"$\mathrm{QFT}^{\dagger}$", PALETTE["fill_purple"])
    gate(8.0, y_top, 0.7, 0.7, "M", PALETTE["fill_green"])

    # output arrow into the classical post-processor
    ax.annotate("", xy=(9.9, y_top), xytext=(8.4, y_top),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=1.8))
    ax.text(9.15, y_top + 0.35, r"$j/2^m$", ha="center", va="bottom",
            fontsize=12, color=PALETTE["black"])
    ax.add_patch(mpatches.FancyBboxPatch(
        (9.9, y_top - 1.0), 2.0, 2.0, boxstyle="round,pad=0.03",
        linewidth=1.7, edgecolor=PALETTE["black"], facecolor=PALETTE["fill_pink"],
        zorder=3))
    ax.text(10.9, y_top + 0.35, "continued\nfraction", ha="center", va="center",
            fontsize=10, color=PALETTE["black"], zorder=4)
    ax.text(10.9, y_top - 0.5, r"$x/y \approx k/r$", ha="center", va="center",
            fontsize=11, color=PALETTE["black"], zorder=4)

    ax.set_title("Figure 7.4  Order finding: phase estimation feeds a "
                 "continued-fraction step",
                 fontsize=12.5, color=PALETTE["black"])
    ax.text(6.0, 0.5,
            "How to read: left to right. Amber = Hadamards, blue = controlled powers of "
            r"$M_a$, purple = inverse QFT, green = measure. The classical box turns the "
            r"reading $j/2^m$ into a fraction $x/y$ close to $k/r$.",
            ha="center", va="center", fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_34_5():
    """Convergents of the phase estimate for a chosen eigenphase, showing the recovered y."""
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    apply_base_style(ax)
    N, r, m = TOY_N, TOY_R, TOY_M
    k = 5  # a k coprime to r, so one shot already recovers y = r
    j = phase_estimate(k, r, m)
    twom = 2 ** m
    cf = continued_fraction(j, twom)
    conv = convergents(cf)
    target = Fraction(j, twom)
    thresh = Fraction(1, 2 * N * N)

    labels = [f"{h}/{kk}" for (h, kk) in conv]
    errs = [float(abs(target - Fraction(h, kk))) if kk != 0 else 1.0 for (h, kk) in conv]
    xs = range(len(conv))
    # a convergent is "accepted" if denominator < N and error < 1/(2N^2)
    accept = [(kk != 0 and kk < N and abs(target - Fraction(h, kk)) < thresh)
              for (h, kk) in conv]
    colors = [PALETTE["fill_green"] if ok else PALETTE["fill_pink"] for ok in accept]

    ax.bar(xs, errs, color=colors, edgecolor=PALETTE["black"], linewidth=1.2, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=10, color=PALETTE["black"])
    ax.set_ylabel(r"$|j/2^m - x/y|$  (log scale)", color=PALETTE["black"])
    ax.set_xlabel("convergent x/y of the phase estimate", color=PALETTE["black"])
    ax.axhline(float(thresh), color=PALETTE["black"], linestyle="--", linewidth=1.3,
               zorder=4)
    ax.text(len(conv) - 0.5, float(thresh) * 1.3, r"$1/(2N^2)$",
            ha="right", va="bottom", fontsize=10, color=PALETTE["black"])

    green = mpatches.Patch(facecolor=PALETTE["fill_green"], edgecolor=PALETTE["black"],
                           label="accepted (y<N and close enough)")
    pink = mpatches.Patch(facecolor=PALETTE["fill_pink"], edgecolor=PALETTE["black"],
                          label="rejected")
    ax.legend(handles=[green, pink], loc="upper left", fontsize=8.5)
    ax.set_title(f"Figure 7.5  Convergents of j/2^m for N={N}, a={TOY_A}, "
                 f"phase k/r = {k}/{r} (j={j}, 2^m={twom})",
                 fontsize=11, color=PALETTE["black"])
    ax.text(0.5, -0.30,
            "How to read: each bar is a convergent; the accepted green one has the "
            "smallest error and its denominator is the recovered r.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_34_6():
    """Denominator recovered for each eigenphase index k, and the LCM that rebuilds r."""
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    apply_base_style(ax)
    N, r, m = TOY_N, TOY_R, TOY_M
    ks = list(range(1, r))       # k = 1..r-1 (k=0 gives the useless y=1)
    ys = [denominator_from_sample(k, r, N, m) for k in ks]
    xs = range(len(ks))
    colors = [PALETTE["fill_green"] if y == r else PALETTE["fill_amber"] for y in ys]
    ax.bar(xs, ys, color=colors, edgecolor=PALETTE["black"], linewidth=1.2, zorder=3)
    for xi, y in zip(xs, ys):
        ax.text(xi, y + 0.12, str(y), ha="center", va="bottom",
                fontsize=11, color=PALETTE["black"])
    ax.set_xticks(list(xs))
    ax.set_xticklabels([str(k) for k in ks], fontsize=11, color=PALETTE["black"])
    ax.set_xlabel("eigenphase index k (the run samples one k uniformly)",
                  color=PALETTE["black"])
    ax.set_ylabel("recovered denominator y", color=PALETTE["black"])
    ax.axhline(r, color=PALETTE["black"], linestyle="--", linewidth=1.3, zorder=4)
    ax.text(len(ks) - 0.5, r + 0.06, f"true order r = {r}",
            ha="right", va="bottom", fontsize=10, color=PALETTE["black"])
    ax.set_ylim(0, r + 1.0)
    green = mpatches.Patch(facecolor=PALETTE["fill_green"], edgecolor=PALETTE["black"],
                           label="y = r in one shot (gcd(k,r)=1)")
    amber = mpatches.Patch(facecolor=PALETTE["fill_amber"], edgecolor=PALETTE["black"],
                           label="y is a proper divisor of r")
    ax.legend(handles=[green, amber], loc="upper right", fontsize=8.5)
    ax.set_title(f"Figure 7.6  Each k gives a divisor of r; LCM of the y values "
                 f"rebuilds r (N={N}, a={TOY_A}, r={r})",
                 fontsize=10.5, color=PALETTE["black"])
    ax.text(0.5, -0.30,
            "How to read: amber runs recover only a divisor of r; the least common "
            "multiple of a few y values equals r.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_34_7():
    """Flowchart of the randomized factoring reduction with its two failure branches."""
    fig, ax = plt.subplots(figsize=(7.8, 6.4))
    apply_base_style(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")

    def box(xc, yc, w, h, txt, fill, fs=9.5):
        ax.add_patch(mpatches.FancyBboxPatch(
            (xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0.03",
            linewidth=1.7, edgecolor=PALETTE["black"], facecolor=fill, zorder=3))
        ax.text(xc, yc, txt, ha="center", va="center",
                fontsize=fs, color=PALETTE["black"], zorder=4)

    def arrow(x0, y0, x1, y1, label="", lx=0, ly=0):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=1.7))
        if label:
            ax.text((x0 + x1) / 2 + lx, (y0 + y1) / 2 + ly, label,
                    ha="center", va="center", fontsize=9, color=PALETTE["black"])

    box(5, 11.3, 5.2, 0.9, "pick random a in {2, ..., N-1}", PALETTE["fill_amber"])
    box(5, 9.9, 5.2, 0.9, "d = gcd(a, N)", PALETTE["fill_blue"])
    box(2.3, 8.5, 3.6, 0.9, "d > 1: lucky!\nreturn d and N/d", PALETTE["fill_green"])
    box(6.6, 8.5, 3.8, 0.9, "d = 1: find order r of a", PALETTE["fill_blue"])
    box(6.6, 7.0, 3.8, 0.9, "is r even?", PALETTE["fill_amber"])
    box(2.0, 5.5, 3.2, 1.0, "r odd:\nfail, retry", PALETTE["fill_pink"])
    box(6.6, 5.5, 4.4, 0.9, r"x = a^(r/2) mod N", PALETTE["fill_blue"])
    box(6.6, 4.0, 4.4, 0.9, "is x = N-1  (i.e. -1)?", PALETTE["fill_amber"])
    box(2.0, 2.5, 3.2, 1.0, "x = -1:\nfail, retry", PALETTE["fill_pink"])
    box(6.6, 2.3, 4.4, 1.1, "gcd(x-1, N) is a\nnontrivial factor", PALETTE["fill_green"])

    arrow(5, 10.85, 5, 10.35)
    arrow(3.9, 9.6, 2.9, 8.95, "yes", -0.5, 0.2)
    arrow(6.1, 9.6, 6.6, 8.95, "no", 0.4, 0.2)
    arrow(6.6, 8.05, 6.6, 7.45)
    arrow(5.0, 6.75, 3.2, 6.0, "no", -0.2, 0.25)
    arrow(6.6, 6.55, 6.6, 5.95, "yes", 0.45, 0)
    arrow(6.6, 5.05, 6.6, 4.45)
    arrow(5.0, 3.75, 3.2, 3.0, "yes", -0.2, 0.25)
    arrow(6.6, 3.55, 6.6, 2.85, "no", 0.45, 0)

    ax.set_title("Figure 7.7  Randomized reduction of factoring to order finding",
                 fontsize=12, color=PALETTE["black"])
    ax.text(5.0, 0.5,
            "How to read: follow the arrows. Green boxes return a factor; pink boxes fail "
            "and the loop retries with a fresh a. Each pass succeeds with probability at "
            "least 1/2.",
            ha="center", va="center", fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


register_figure("fig_34_1_power_cycle.png", fig_34_1)
register_figure("fig_34_2_eigenphases.png", fig_34_2)
register_figure("fig_34_3_precision_grid.png", fig_34_3)
register_figure("fig_34_4_orderfinding_circuit.png", fig_34_4)
register_figure("fig_34_5_convergents.png", fig_34_5)
register_figure("fig_34_6_lcm_recovery.png", fig_34_6)
register_figure("fig_34_7_factoring_flow.png", fig_34_7)


# ===========================================================================
# Section C. Interactive widgets (each = a tested _draw_* + a thin widget_*)
# ===========================================================================

def _draw_power_cycle(a, N):
    """Bar-and-loop view of the powers of a mod N, highlighting the order r."""
    if math.gcd(a, N) != 1:
        fig, ax = plt.subplots(figsize=(7.0, 3.2))
        ax.text(0.5, 0.5, f"gcd({a}, {N}) = {math.gcd(a, N)} is not 1;\n"
                          f"the order is undefined for non-coprime $a$.",
                ha="center", va="center", fontsize=13, color=PALETTE["black"])
        ax.axis("off")
        return fig

    cycle = power_cycle(a, N)
    r = len(cycle)
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ks = list(range(r))
    ax.bar(ks, cycle, color=PALETTE["fill_amber"], edgecolor=PALETTE["black"])
    for k, v in enumerate(cycle):
        ax.text(k, v + max(cycle) * 0.02, str(v), ha="center", va="bottom",
                fontsize=10, color=PALETTE["black"])
    apply_base_style(ax)
    ax.set_xlabel("exponent $k$", color=PALETTE["black"])
    ax.set_ylabel("$a^k \\,\\mathrm{mod}\\, N$", color=PALETTE["black"])
    ax.set_xticks(ks)
    ax.set_title(f"Powers of $a={a}$ mod $N={N}$:  order $r={r}$ "
                 f"(the sequence returns to 1)",
                 fontsize=12, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_order_cycle():
    """Interactive: pick a and N, watch the power cycle and read off the order r."""
    import ipywidgets as widgets
    from IPython.display import display

    a_sl = widgets.IntSlider(value=2, min=2, max=20, step=1, description="base a")
    N_sl = widgets.IntSlider(value=21, min=3, max=40, step=1, description="modulus N")
    out = widgets.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_power_cycle(int(a_sl.value), int(N_sl.value))
            show_and_close(fig)

    a_sl.observe(update, "value")
    N_sl.observe(update, "value")
    update()
    display(widgets.VBox([widgets.HBox([a_sl, N_sl]), out]))


def _draw_eigenvector_check(a, N, j):
    """Amplitudes of |psi_j> and a verification that M_a|psi_j> = e^{2pi i j/r}|psi_j>."""
    cycle = power_cycle(a, N)
    r = len(cycle)
    j = j % r
    psi = order_eigenvector(a, N, j)
    M = multiply_by_a_matrix(a, N)
    lam = np.exp(2j * np.pi * j / r)
    resid = np.linalg.norm(M @ psi - lam * psi)

    # show only the r occupied basis states
    labels = [f"$|{p}\\rangle$" for p in cycle]
    phases = [np.angle((np.exp(-2j * np.pi * j * k / r))) for k in range(r)]

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.bar(range(r), phases, color=PALETTE["fill_purple"],
           edgecolor=PALETTE["black"])
    for k in range(r):
        ax.text(k, phases[k] + (0.15 if phases[k] >= 0 else -0.15),
                f"$-2\\pi\\cdot{j}\\cdot{k}/{r}$", ha="center",
                va="bottom" if phases[k] >= 0 else "top",
                fontsize=8, color=PALETTE["black"])
    apply_base_style(ax)
    ax.set_xticks(range(r))
    ax.set_xticklabels(labels)
    ax.set_ylabel("phase of amplitude (rad)", color=PALETTE["black"])
    ax.set_ylim(-np.pi - 1.2, np.pi + 1.2)
    ax.set_title(f"$|\\psi_{{{j}}}\\rangle$ for $a={a}$, $N={N}$:  "
                 f"eigenvalue $e^{{2\\pi i\\,{j}/{r}}}$, residual $= {resid:.1e}$",
                 fontsize=12, color=PALETTE["black"])
    fig.text(0.5, -0.02,
             f"All amplitudes have magnitude $1/\\sqrt{{r}}$; the phases wind by "
             f"$-2\\pi j/r$ per step. Residual near 0 confirms the eigenvector.",
             ha="center", fontsize=9.5, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_eigenvector():
    """Interactive: pick j and confirm |psi_j> is an eigenvector with phase j/r."""
    import ipywidgets as widgets
    from IPython.display import display

    a, N = 2, 21
    r = len(power_cycle(a, N))
    j_sl = widgets.IntSlider(value=1, min=0, max=r - 1, step=1, description="index j")
    out = widgets.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_eigenvector_check(a, N, int(j_sl.value))
            show_and_close(fig)

    j_sl.observe(update, "value")
    update()
    display(widgets.VBox([j_sl, out]))


def _draw_extraction(a, N, j, m):
    """Show the phase readout y/2^m, its continued fraction, and the recovered r."""
    r = len(power_cycle(a, N))
    j = j % r
    y = phase_estimate_of_eigenvalue(a, N, j, m)
    est = y / 2 ** m
    true = j / r
    cf = continued_fraction(y, 2 ** m) if y else [0]
    conv = convergents(cf) if y else [(0, 1)]

    # naive reciprocal-and-round guess
    recip = (2 ** m / y) if y else float("inf")
    naive = int(round(recip)) if y else None
    # continued-fraction recovered order
    cf_r = recover_order_from_phase(y, m, N)

    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    ax.axis("off")
    lines = [
        f"base $a={a}$,  modulus $N={N}$,  true order $r={r}$",
        f"eigenphase  $j/r = {j}/{r} = {true:.6f}$",
        f"phase readout  $y = {y}$,  $y/2^m = {est:.6f}$  (m={m})",
        "",
        f"naive reciprocal  $2^m/y = {recip:.4f}$  ->  round = {naive}"
        + ("   (matches r)" if naive == r else "   (does NOT give r)"),
        "",
        f"continued fraction of $y/2^m$:  {cf}",
        f"convergents (num/den):  {conv}",
        f"recovered order from convergents:  r = {cf_r}"
        + ("   (correct)" if cf_r == r else "   (retry / more copies)"),
    ]
    y0 = 0.95
    for i, ln in enumerate(lines):
        ok = ("correct" in ln) or ("matches r" in ln)
        bad = ("does NOT" in ln) or ("retry" in ln)
        col = PALETTE["green"] if ok else (PALETTE["red"] if bad else PALETTE["black"])
        ax.text(0.02, y0 - i * 0.105, ln, ha="left", va="top", fontsize=11,
                color=col, family="monospace")
    ax.set_title(f"Extracting r from a phase estimate (j={j})",
                 fontsize=12, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_extract_order():
    """Interactive: vary j and m, watch the reciprocal trick fail and CF recover r."""
    import ipywidgets as widgets
    from IPython.display import display

    a, N = 2, 21
    r = len(power_cycle(a, N))
    j_sl = widgets.IntSlider(value=1, min=1, max=r - 1, step=1, description="index j")
    m_sl = widgets.IntSlider(value=m_precision(N), min=4, max=14, step=1,
                             description="precision m")
    out = widgets.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_extraction(a, N, int(j_sl.value), int(m_sl.value))
            show_and_close(fig)

    j_sl.observe(update, "value")
    m_sl.observe(update, "value")
    update()
    display(widgets.VBox([widgets.HBox([j_sl, m_sl]), out]))


def _draw_cf_recovery(k):
    """Show the continued-fraction recovery for eigenphase index k of the toy order r.
    Displays j = round(2^m k/r), the CF partial quotients, all convergents, and the
    accepted fraction x/y whose denominator y divides r. Returns a Figure."""
    N, r, m = TOY_N, TOY_R, TOY_M
    twom = 2 ** m
    j = phase_estimate(k, r, m)
    cf = continued_fraction(j, twom)
    conv = convergents(cf)
    bc = best_convergent(j, twom, N)

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    apply_base_style(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    lines = [
        f"toy: N = {N},  a = {TOY_A},  true order r = {r},  m = {m} bits, 2^m = {twom}",
        "",
        f"sampled eigenphase index k = {k}   (true phase k/r = {k}/{r})",
        f"phase estimate j = round(2^m * k/r) = {j}",
        f"j / 2^m = {j}/{twom} = {j/twom:.5f}",
        "",
        f"continued fraction of j/2^m: {cf}",
        "convergents (x/y): " + ", ".join(f"{h}/{kk}" for (h, kk) in conv),
    ]
    ax.text(0.4, 9.5, "\n".join(lines), ha="left", va="top",
            fontsize=10.5, family="monospace", color=PALETTE["black"])

    if bc:
        x, y = bc
        rec_line = f"accepted fraction x/y = {x}/{y}   ->  denominator y = {y}"
        note = (f"y = r, one shot recovers the order" if y == r
                else f"y is a proper divisor of r = {r} (gcd(k,r) = {math.gcd(k, r)})")
        fill = PALETTE["fill_green"] if y == r else PALETTE["fill_amber"]
    else:
        rec_line = "no convergent qualifies (k = 0 gives the useless fraction 0/1)"
        note = "this sample contributes nothing; retry with another k"
        fill = PALETTE["fill_pink"]

    ax.add_patch(mpatches.FancyBboxPatch(
        (0.3, 0.5), 9.4, 2.2, boxstyle="round,pad=0.03", linewidth=1.6,
        edgecolor=PALETTE["black"], facecolor=fill, zorder=1))
    ax.text(5.0, 1.9, rec_line, ha="center", va="center",
            fontsize=11, color=PALETTE["black"], zorder=2)
    ax.text(5.0, 1.1, note, ha="center", va="center",
            fontsize=10, color=PALETTE["black"], zorder=2)

    ax.set_title("Continued-fraction recovery of a phase estimate",
                 fontsize=12, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_cf_recovery():
    """Interactive: choose the eigenphase index k the run happens to sample, and watch the
    continued-fraction algorithm turn j/2^m into a fraction x/y whose denominator divides
    the order r."""
    import ipywidgets as W
    from IPython.display import display

    k_sl = W.IntSlider(value=5, min=0, max=TOY_R - 1, step=1, description="k:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_cf_recovery(k_sl.value)
            show_and_close(fig)

    k_sl.observe(update, "value")
    update()
    display(W.VBox([k_sl, out]))


def _draw_lcm_recovery(selected_ks):
    """Show the running LCM of denominators recovered from a chosen set of eigenphase
    indices. Illustrates that a single sample may give only a divisor of r, but the LCM of
    a few samples equals r. Returns a Figure."""
    N, r, m = TOY_N, TOY_R, TOY_M
    ys = []
    rows = []
    running = 1
    for k in selected_ks:
        y = denominator_from_sample(k, r, N, m)
        if y:
            ys.append(y)
            running = _lcm(running, y)
        rows.append((k, y, running))

    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    apply_base_style(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    header = f"toy: N = {N},  a = {TOY_A},  true order r = {r}"
    ax.text(0.4, 9.4, header, ha="left", va="top", fontsize=11,
            family="monospace", color=PALETTE["black"])
    ax.text(0.4, 8.5, "  k      y = denom      LCM so far", ha="left", va="top",
            fontsize=10.5, family="monospace", color=PALETTE["black"])
    yline = 7.8
    for (k, y, run) in rows:
        ytxt = "none" if y is None else str(y)
        ax.text(0.4, yline, f"  {k:<6} {ytxt:<14} {run}", ha="left", va="top",
                fontsize=10.5, family="monospace", color=PALETTE["black"])
        yline -= 0.75

    done = (running == r)
    fill = PALETTE["fill_green"] if done else PALETTE["fill_amber"]
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.3, 0.5), 9.4, 1.6, boxstyle="round,pad=0.03", linewidth=1.6,
        edgecolor=PALETTE["black"], facecolor=fill, zorder=1))
    verdict = (f"LCM of the y values = {running} = r: order recovered"
               if done else
               f"LCM so far = {running}, not yet r = {r}: add another sample")
    ax.text(5.0, 1.3, verdict, ha="center", va="center",
            fontsize=11, color=PALETTE["black"], zorder=2)

    ax.set_title("Rebuilding the order r as the LCM of sampled denominators",
                 fontsize=12, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_lcm_recovery():
    """Interactive: toggle which eigenphase indices the runs sampled and watch the least
    common multiple of the recovered denominators climb toward the true order r."""
    import ipywidgets as W
    from IPython.display import display

    boxes = [W.Checkbox(value=(k in (2, 3)), description=f"k={k}",
                        indent=False) for k in range(1, TOY_R)]
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            chosen = [k for k, b in zip(range(1, TOY_R), boxes) if b.value]
            fig = _draw_lcm_recovery(chosen if chosen else [1])
            show_and_close(fig)

    for b in boxes:
        b.observe(update, "value")
    update()
    display(W.VBox([W.HBox(boxes), out]))


def _draw_factor_trial(a):
    """Run one factoring trial for base a on the toy composite N and display every step:
    gcd(a,N), the order r, its parity, a^(r/2) mod N, the -1 check, and the resulting
    factors when the trial succeeds. Returns a Figure."""
    N = TOY_N
    info = factor_via_order(a, N)

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    apply_base_style(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    lines = [f"composite N = {N} = 3 * 7", f"chosen base a = {a}", ""]
    if info.get("lucky"):
        lines.append(f"gcd(a, N) = {info['gcd_aN']} > 1: incredibly lucky")
        lines.append(f"factors: {info['factor']} and {info['cofactor']}")
        success = True
    else:
        lines.append(f"gcd(a, N) = 1, so a is a unit; find its order")
        lines.append(f"order r = {info['r']}   ({'even' if info['r_even'] else 'odd'})")
        if not info["r_even"]:
            lines.append("r is odd: this trial fails, pick a new a")
            success = False
        else:
            half = info["a_half"]
            lines.append(f"a^(r/2) = {a}^{info['r'] // 2} mod {N} = {half}")
            if info["is_minus_one"]:
                lines.append(f"a^(r/2) = {half} = N - 1 = -1 mod N")
                lines.append("the -1 case: (a^(r/2)+1) absorbs all of N, trial fails")
                success = False
            else:
                lines.append(f"a^(r/2) is not -1 mod N")
                lines.append(f"gcd(a^(r/2) - 1, N) = gcd({half - 1}, {N}) = {info['factor']}")
                lines.append(f"gcd(a^(r/2) + 1, N) = gcd({half + 1}, {N}) = {info['gcd_plus']}")
                lines.append(f"nontrivial factors: {info['factor']} and {info['cofactor']}")
                success = True

    ax.text(0.4, 9.5, "\n".join(lines), ha="left", va="top",
            fontsize=10.5, family="monospace", color=PALETTE["black"])

    fill = PALETTE["fill_green"] if success else PALETTE["fill_pink"]
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.3, 0.4), 9.4, 1.1, boxstyle="round,pad=0.03", linewidth=1.6,
        edgecolor=PALETTE["black"], facecolor=fill, zorder=1))
    banner = "SUCCESS: a nontrivial factor of N found" if success else \
        "FAIL: retry the loop with a fresh random a"
    ax.text(5.0, 0.95, banner, ha="center", va="center",
            fontsize=11, color=PALETTE["black"], zorder=2)

    ax.set_title(f"One factoring trial on N = {N}, base a = {a}",
                 fontsize=12, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_factor_trial():
    """Interactive: pick the random base a and watch a full trial of the factoring
    reduction, including the odd-order and a^(r/2)=-1 failure branches, on the toy N."""
    import ipywidgets as W
    from IPython.display import display

    a_dd = W.Dropdown(options=[a for a in range(2, TOY_N)], value=2, description="a:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_factor_trial(a_dd.value)
            show_and_close(fig)

    a_dd.observe(update, "value")
    update()
    display(W.VBox([a_dd, out]))


def _draw_success_bound(t, iters):
    """Plot the failure probability (1 - p)^iters of the outer factoring loop against the
    number of iterations, where p = 1 - 2^(1-t) is the per-iteration success lower bound
    for a composite with t distinct prime factors. Returns a Figure."""
    p = iteration_failure_bound(t)
    xs = np.arange(1, iters + 1)
    fail = (1 - p) ** xs
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    apply_base_style(ax)
    ax.semilogy(xs, fail, marker="o", color=PALETTE["purple"], lw=2.2, markersize=5)
    ax.set_xlabel("number of loop iterations (each picks a fresh random a)",
                  color=PALETTE["black"])
    ax.set_ylabel("probability all iterations fail (log scale)", color=PALETTE["black"])
    ax.set_xticks(list(xs))
    ax.grid(True, which="both", axis="y", color=PALETTE["black"], alpha=0.15)
    ax.axhline(1e-3, color=PALETTE["black"], linestyle="--", linewidth=1.1)
    ax.text(iters, 1.15e-3, "1 in 1000", ha="right", va="bottom",
            fontsize=9, color=PALETTE["black"])
    ax.set_title(f"Failure probability drops geometrically "
                 f"(t = {t} distinct primes, per-iteration success p >= {p:.3f})",
                 fontsize=10.5, color=PALETTE["black"])
    ax.text(0.5, -0.30,
            "How to read: a composite with more distinct prime factors succeeds faster; "
            "even the worst case (two primes) halves the failure odds each pass.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_success_bound():
    """Interactive: vary the number of distinct prime factors t and the iteration count,
    and watch the outer-loop failure probability fall. Shows why the odd/prime-power ban
    (which forces t >= 2) matters for the 1 - 2^(1-t) guarantee."""
    import ipywidgets as W
    from IPython.display import display

    t_sl = W.IntSlider(value=2, min=2, max=6, step=1, description="t primes:")
    i_sl = W.IntSlider(value=8, min=1, max=20, step=1, description="iterations:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_success_bound(t_sl.value, i_sl.value)
            show_and_close(fig)

    t_sl.observe(update, "value")
    i_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([t_sl, i_sl]), out]))


# ===========================================================================
# Section D. Headless self-test: build every figure, render PNGs, exercise
# every _draw_* once.
# ===========================================================================

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg", force=True)

    a, N = TOY_A, TOY_N
    r = TOY_R
    m = TOY_M

    # ---- order-finding building blocks (old Module 10 code paths) ----
    assert r == order(a, N) == 6, r
    assert power_cycle(a, N) == [1, 2, 4, 8, 16, 11]
    assert n_bits(N) == 5 and register_bits(N) == 5 and m_precision(N) == 10

    M = multiply_by_a_matrix(a, N)
    for j in range(r):
        psi = order_eigenvector(a, N, j)
        lam = np.exp(2j * np.pi * j / r)
        assert np.allclose(M @ psi, lam * psi), j
    dim = 2 ** n_bits(N)
    sup = sum(order_eigenvector(a, N, j) for j in range(r)) / math.sqrt(r)
    e1 = np.zeros((dim, 1)); e1[1, 0] = 1.0
    assert np.allclose(sup, e1)

    y1 = phase_estimate_of_eigenvalue(a, N, 1)
    assert recover_order_from_phase(y1, m_precision(N), N) == r

    # ---- continued-fraction recovery and LCM (old Module 11 code paths) ----
    assert TOY_N_BITS == 5 and m == 10 and TOY_2M == 1024
    ys = {}
    for k in range(r):
        y = denominator_from_sample(k, r, N, m)
        ys[k] = y
        if k == 0:
            assert y == 1, f"k=0 should give y=1, got {y}"
        else:
            assert y is not None and r % y == 0, f"k={k} gave non-divisor y={y}"
            if math.gcd(k, r) == 1:
                assert y == r, f"k={k} coprime to r should give y=r, got {y}"
    assert ys == {0: 1, 1: 6, 2: 3, 3: 2, 4: 3, 5: 6}, f"denominators changed: {ys}"

    rec, ylist = recover_order_by_lcm(a, N, [2, 3])   # y=3 and y=2 -> lcm 6
    assert rec == r, f"LCM recovery gave {rec}, expected {r}"
    rec2, _ = recover_order_by_lcm(a, N, [1])          # single coprime sample suffices
    assert rec2 == r

    # ---- factoring reduction: success, -1 failure, second success, lucky gcd ----
    info = factor_via_order(2, N)
    assert info["r"] == 6 and info["a_half"] == 8 and not info["is_minus_one"]
    assert info["factor"] == 7 and info["cofactor"] == 3 and info["gcd_plus"] == 3
    assert info["success"]
    info5 = factor_via_order(5, N)
    assert info5["a_half"] == 20 and info5["is_minus_one"] and not info5["success"]
    info10 = factor_via_order(10, N)
    assert info10["a_half"] == 13 and info10["factor"] == 3 and info10["cofactor"] == 7
    assert info10["success"]
    infL = factor_via_order(6, N)   # gcd(6,21)=3
    assert infL.get("lucky") and infL["factor"] == 3 and infL["cofactor"] == 7

    assert abs(iteration_failure_bound(2) - 0.5) < 1e-12
    assert abs(iteration_failure_bound(3) - 0.75) < 1e-12

    # ---- added number-theory helpers for the new worked examples ----
    assert units_group(6) == [1, 5]
    assert units_group(21) == [1, 2, 4, 5, 8, 10, 11, 13, 16, 17, 19, 20]
    eo = element_orders(21)
    assert eo[1] == 1 and eo[8] == 2 and eo[16] == 3 and eo[2] == 6 and eo[20] == 2
    tab15 = multiply_action_table(2, 15)
    assert tab15[0] == 0 and tab15[1] == 2 and tab15[5] == 10 and tab15[8] == 1
    assert tab15[14] == 13 and tab15[11] == 7
    assert m_precision_high_prob(21) == 11        # 2*5 + 1
    perm = modexp_permutation(2, 15, 4)
    assert perm[1] == 2 and perm[8] == 1 and perm[0] == 0
    # order_from_counts: ideal readouts for a=2, N=15 (r=4) recover r via lcm
    r15 = order(2, 15)
    m15 = 2 * register_bits(15)
    ideal = {phase_estimate(k, r15, m15): 100 for k in range(r15)}
    assert order_from_counts(ideal, m15, 15) == r15, order_from_counts(ideal, m15, 15)

    # ---- render every registered figure to images/ ----
    written = render_all()
    m07 = [p for p in written if "fig_34_" in p]
    for p in m07:
        assert os.path.exists(p), p
    print("[figures] rendered", len(m07), "Module 34 PNGs")

    # ---- exercise every _draw_* once (headless) ----
    for fig in [
        _draw_power_cycle(2, 21),
        _draw_power_cycle(4, 8),          # non-coprime branch
        _draw_eigenvector_check(2, 21, 1),
        _draw_extraction(2, 21, 1, 10),
        _draw_extraction(2, 21, 5, 10),   # reciprocal-fails branch
        _draw_cf_recovery(5),
        _draw_cf_recovery(2),
        _draw_cf_recovery(0),
        _draw_lcm_recovery([2, 3]),
        _draw_lcm_recovery([2]),
        _draw_factor_trial(2),
        _draw_factor_trial(5),
        _draw_factor_trial(6),
        _draw_success_bound(2, 8),
        _draw_success_bound(3, 8),
    ]:
        assert fig is not None
        plt.close(fig)

    print("Module 34 self-test OK:",
          f"a={a}, N={N}, r={r}, n={n_bits(N)}, m={m}, 2^m={TOY_2M}")
    print("  recovered denominators by k:", ys)
    print("  LCM of y for k in {2,3} =", rec, "(equals r)")
    print("  factor trial a=2: a^(r/2)=8, gcd(7,21)=7, gcd(9,21)=3")
    print("  factor trial a=5: a^(r/2)=20=-1 mod 21 -> fails")
