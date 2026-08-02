"""qc_support_m35.py -- figures, widgets, and toy code for Module 35 (Grover's Algorithm).

Merged from the two original per-module libraries for old modules 12 and 13. Begins with
`from qc_support import *` so it reuses the shared palette and figure infrastructure and
can be tested headless.

Run the headless self-test:  cd v2_merged && python3 qc_support_m35.py
(builds every figure, calls each _draw_* once, prints a short report, exits 0).

Toy conventions for this module. Two consistent worked settings run through the chapter,
carried over from the two source modules and kept distinct so the numbers stay fresh:

  * The geometry half (old module 12) fixes the worked search space at n = 5 qubits, so
    N = 2^5 = 32 strings, with a single marked good string (a = 1). Constants: TOY_N_GEO,
    TOY_NUM_GEO, TOY_A_GEO.
  * The analysis half (old module 13) uses n = 6 qubits, N = 2^6 = 64 strings, a = 1 for
    the single-solution recipe, and a = 4 for the multiple-solution over-rotation example.
    Constants: TOY_N, TOY_NUM, TOY_A, TABLE_SIZES.

The four core helpers grover_theta, grover_amplitudes, grover_success, and
grover_optimal_iterations were defined identically in both source libraries; a single
merged copy is kept here. All quoted numbers in the notebook come from the tested
functions below.
"""

from qc_support import *

import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ===========================================================================
# Section A. Tested toy kit for Grover's algorithm (small, exact, deterministic)
# ===========================================================================

def _bits(x, n):
    """Return the length-n bit string of integer x, most significant bit first."""
    return format(x, f"0{n}b")


# ---- Core geometry helpers (deduped: identical in old modules 12 and 13) ----

def grover_theta(a, N):
    """Half-angle theta with sin(theta) = sqrt(a / N).

    Here a = |A| is the number of good (marked) strings and N = 2^n is the size of
    the search space. The uniform superposition sits at angle theta above the |B>
    (bad) axis, and each Grover iterate rotates the state by 2*theta toward |A>.
    """
    return math.asin(math.sqrt(a / N))


def grover_amplitudes(a, N, k):
    """State coordinates (alpha, beta) on the good/bad axes after k Grover iterates.

    The state after k iterations is alpha*|A> + beta*|B>, with the angle from the
    |B> axis equal to (2k+1)*theta. Returns (alpha, beta) = (sin, cos) of that angle.
    alpha^2 is the total probability of measuring some good string.
    """
    theta = grover_theta(a, N)
    angle = (2 * k + 1) * theta
    alpha = math.sin(angle)   # amplitude along |A>
    beta = math.cos(angle)    # amplitude along |B>
    return alpha, beta


def grover_success(a, N, k):
    """Probability of measuring a good string after k Grover iterates: sin^2((2k+1)*theta)."""
    alpha, _ = grover_amplitudes(a, N, k)
    return alpha * alpha


def grover_optimal_iterations(a, N):
    """Integer iteration count nearest the ideal (pi/(4*theta) - 1/2).

    Rounding the continuous optimum to the nearest nonnegative integer gives the number
    of Grover iterates that lands the state closest to the |A> axis (highest success).
    """
    theta = grover_theta(a, N)
    ideal = math.pi / (4 * theta) - 0.5
    k = int(round(ideal))
    return max(k, 0)


# ---- Geometry-half extras (old module 12) ----

def grover_iterate_matrix(a, N):
    """The 2x2 matrix of one Grover iterate G in the {|A>, |B>} basis.

    Column order is (|A>, |B>). The oracle Z_f flips the sign of the |A> component;
    the diffusion H^{n} Z_0 H^{n} = 2|h><h| - I reflects about the uniform state |h>.
    Their product is a rotation by 2*theta in the plane. The matrix is built directly
    from the marked-count a and the space size N, matching the closed-form action
    G|A> = (1 - 2a/N)|A> - (2 sqrt(ab)/N)|B>,  G|B> = (2 sqrt(ab)/N)|A> - (1 - 2b/N)|B>,
    where b = N - a. (Sign convention places |h> at +theta from |B>.)
    """
    b = N - a
    c11 = 1 - 2 * a / N
    c21 = -2 * math.sqrt(a * b) / N
    c12 = 2 * math.sqrt(a * b) / N
    c22 = -(1 - 2 * b / N)
    return np.array([[c11, c12], [c21, c22]], dtype=float)


def reflect_about_line(vec, line_angle):
    """Reflect a 2D vector about a line through the origin at angle line_angle (radians).

    The reflection matrix is [[cos2t, sin2t], [sin2t, -cos2t]] with t = line_angle.
    Used to illustrate that two reflections compose into a rotation by twice the angle
    between the mirror lines.
    """
    t = line_angle
    R = np.array([[math.cos(2 * t), math.sin(2 * t)],
                  [math.sin(2 * t), -math.cos(2 * t)]], dtype=float)
    return R @ np.asarray(vec, dtype=float)


def classical_worst_case_queries(n):
    """Worst-case deterministic query count for unstructured search on n bits: 2^n.

    A deterministic algorithm must probe every string to tell "no good string exists"
    apart from "exactly one good string is the last one probed."
    """
    return 2 ** n


# ---- Analysis-half extras (old module 13) ----

def grover_k_floor(N):
    """The single-solution iteration recipe k = floor((pi/4)*sqrt(N)).

    This is the count the analysis suggests when exactly one string is marked (a = 1):
    with sin(theta) approx 1/sqrt(N) for small theta, the ideal continuous count
    pi/(4 theta) - 1/2 is close to (pi/4) sqrt(N), and flooring it gives a valid whole
    number of queries. It is ALSO the number of oracle queries the algorithm makes.
    """
    return int(math.floor((math.pi / 4.0) * math.sqrt(N)))


def grover_success_floor(N):
    """Success probability of the a = 1 recipe k = floor((pi/4) sqrt(N)) on N strings.

    Returns sin^2((2k+1) theta) with theta = asin(1/sqrt(N)) and k = grover_k_floor(N).
    This reproduces the classic table of sample success values as N grows: the value
    tends to 1 as N grows large and never drops below 1/2.
    """
    theta = math.asin(1.0 / math.sqrt(N))
    k = grover_k_floor(N)
    return math.sin((2 * k + 1) * theta) ** 2


def grover_success_table(sizes):
    """List of (N, k, success) rows for the single-solution recipe over the given sizes.

    Each row uses k = floor((pi/4) sqrt(N)) and success = sin^2((2k+1) theta). Handy for
    tabulating how the success probability behaves as the search space grows.
    """
    rows = []
    for N in sizes:
        k = grover_k_floor(N)
        rows.append((N, k, grover_success_floor(N)))
    return rows


def grover_success_wrong_a(a, N, k):
    """Success when a marked strings are present but the count k assumed a = 1.

    Uses the true angle theta = asin(sqrt(a/N)) with the (possibly wrong) iteration
    count k. Feeding the a = 1 recipe k = floor((pi/4) sqrt(N)) here with a > 1 shows the
    over-rotation failure: the state sweeps roughly a times as far as it should, so the
    success probability collapses instead of peaking near 1.
    """
    theta = grover_theta(a, N)
    return math.sin((2 * k + 1) * theta) ** 2


def boosted_success(p, r):
    """Probability that at least one of r independent Grover runs succeeds: 1 - (1-p)^r.

    Each run succeeds with probability p and is checked by evaluating f at the measured
    string, so a single lucky run suffices. Repeating a small constant number of times
    drives the failure probability (1-p)^r down geometrically.
    """
    return 1.0 - (1.0 - p) ** r


def runs_for_target(p, target):
    """Smallest number of repeated runs r so that 1 - (1-p)^r >= target.

    Solves (1-p)^r <= 1 - target for the least integer r. With per-run success p and a
    confidence target (say 0.99), this is how many independent Grover attempts guarantee
    at least one success with that confidence.
    """
    if p >= 1.0:
        return 1
    if p <= 0.0:
        return math.inf
    import math as _m
    r = _m.log(1.0 - target) / _m.log(1.0 - p)
    return int(math.ceil(r))


def query_count_single(N):
    """Oracle-query count of Grover's algorithm for one marked string: floor((pi/4) sqrt N).

    Because each Grover iterate makes exactly one query to the black box, the query count
    equals the iteration count. This grows like O(sqrt(N)), the quadratic speedup over the
    classical worst case of N queries.
    """
    return grover_k_floor(N)


def grover_t_floor_theta(a, N):
    """The IBM iteration recipe t = floor(pi / (4*theta)) for a marked strings in N.

    This is the tidier general form of the recommended iteration count: it rounds the
    ideal continuous value pi/(4*theta) - 1/2 to the nearest integer by flooring
    pi/(4*theta). For a = 1 with theta approx 1/sqrt(N) it reduces to floor((pi/4) sqrt(N)),
    the single-solution recipe. It matches grover_optimal_iterations for the sizes used in
    this module and makes the number-of-queries bound t <= (pi/4) sqrt(N/s) explicit.
    """
    theta = grover_theta(a, N)
    return int(math.floor(math.pi / (4.0 * theta)))


def success_lower_bound_unique(N):
    """The proved floor on unique-search success: p(N, 1) >= 1 - 1/N.

    Grover's single-solution recipe is guaranteed to find the unique marked string with
    probability at least this bound, so the success probability tends to 1 as N grows.
    """
    return 1.0 - 1.0 / N


def success_lower_bound_multi(N, s):
    """The proved floor on multi-solution success with the matched count: p(N, s) >= 1 - s/N.

    With s marked strings and the iteration count matched to theta = asin(sqrt(s/N)), the
    success probability is at least 1 - s/N. It also always beats random guessing, since
    p(N, s) >= s/N as well; the guessing floor is available from random_guess_success.
    """
    return 1.0 - s / N


def random_guess_success(N, s):
    """Probability that a single uniform random string is one of the s solutions: s/N.

    Grover's algorithm never does worse than this: p(N, s) >= s/N, and at zero iterates
    (t = 0) the algorithm is exactly random guessing.
    """
    return s / N


def grover_marked_probability(n, marked, k):
    """Exact probability of measuring the marked string after k Grover iterates on n qubits.

    Simulates Grover's algorithm on the full 2^n-dimensional state vector with a single
    marked computational-basis string given by the integer `marked`. Each iterate applies
    the phase oracle Z_f (flip the sign of the marked amplitude) followed by the diffusion
    operator 2|u><u| - I about the uniform state |u>. Returns the probability that a final
    measurement yields exactly the marked string. This is the numpy reference the Qiskit
    lab grades its sampled counts against, so it must match a correct circuit built from an
    oracle and a diffuser. For a single marked string it equals grover_success(1, 2^n, k).
    """
    N = 2 ** n
    if not (0 <= marked < N):
        raise ValueError("marked must be a computational-basis index in [0, 2^n)")
    amp = np.full(N, 1.0 / math.sqrt(N))          # uniform superposition
    for _ in range(k):
        amp[marked] = -amp[marked]                # phase oracle Z_f
        mean = amp.mean()
        amp = 2.0 * mean - amp                     # diffusion 2|u><u| - I
    prob = float(amp[marked] * amp[marked])
    return prob


def grover_marked_iterations(n):
    """Recommended Grover iteration count for one marked string among N = 2^n: floor((pi/4) sqrt(N)).

    Convenience wrapper matching the single-solution recipe used by the Qiskit lab, so the
    circuit and the numpy reference agree on how many iterates to apply.
    """
    return grover_k_floor(2 ** n)


# Canonical worked toys.
# Geometry half (old module 12): n = 5, N = 32, one marked string.
TOY_N_GEO = 5
TOY_NUM_GEO = 2 ** TOY_N_GEO     # N = 32
TOY_A_GEO = 1
# Analysis half (old module 13): n = 6, N = 64, single-solution recipe (a = 1),
# multiple-solution over-rotation uses a = 4.
TOY_N = 6                        # n = 6 qubits
TOY_NUM = 2 ** TOY_N             # N = 64 strings
TOY_A = 1                        # single marked good string
TABLE_SIZES = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


# ===========================================================================
# Section B. Static figures (single sequential series fig_35_1 .. fig_35_8)
# ===========================================================================

def fig_35_1():
    """The oracle sign-flip: the black box marks good strings by a phase of -1."""
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    apply_base_style(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # incoming superposition ket
    ax.text(0.3, 3.0, r"$\frac{1}{\sqrt{N}}\sum_x |x\rangle$",
            ha="left", va="center", fontsize=14, color=PALETTE["black"])

    # the oracle box
    ox0, ox1 = 3.4, 6.0
    ax.add_patch(mpatches.FancyBboxPatch(
        (ox0, 1.4), ox1 - ox0, 3.2, boxstyle="round,pad=0.02",
        linewidth=1.8, edgecolor=PALETTE["black"],
        facecolor=PALETTE["fill_blue"], zorder=2))
    ax.text((ox0 + ox1) / 2, 3.6, r"$Z_f$", ha="center", va="center",
            fontsize=17, color=PALETTE["black"], zorder=3)
    ax.text((ox0 + ox1) / 2, 2.3,
            r"$Z_f|x\rangle=(-1)^{f(x)}|x\rangle$",
            ha="center", va="center", fontsize=11, color=PALETTE["black"], zorder=3)

    # arrows in and out
    ax.annotate("", xy=(ox0, 3.0), xytext=(2.3, 3.0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=2.0))
    ax.annotate("", xy=(8.4, 3.0), xytext=(ox1, 3.0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=2.0))

    # outgoing state showing the flipped sign on good strings
    ax.text(8.6, 3.0,
            r"$\frac{1}{\sqrt{N}}\sum_x (-1)^{f(x)}|x\rangle$",
            ha="left", va="center", fontsize=12, color=PALETTE["black"])

    ax.set_title("The oracle marks good strings with a minus sign",
                 fontsize=13, color=PALETTE["black"])
    ax.text(5.0, 0.5,
            "How to read: a good string (f(x)=1) leaves the box with its amplitude "
            "negated; a bad string (f(x)=0) is unchanged.",
            ha="center", va="center", fontsize=8.8, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_35_2():
    """Two reflections compose into a rotation by twice the angle between the mirrors."""
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    apply_base_style(ax)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.axhline(0, color=PALETTE["black"], lw=0.8, alpha=0.3)
    ax.axvline(0, color=PALETTE["black"], lw=0.8, alpha=0.3)

    L1_angle = math.radians(15)   # first mirror
    L2_angle = math.radians(55)   # second mirror; angle between = 40 deg

    def line(angle, color, label, lblpos):
        dx, dy = math.cos(angle), math.sin(angle)
        ax.plot([-dx, dx], [-dy, dy], color=color, lw=2.2)
        ax.text(lblpos[0], lblpos[1], label, ha="center", va="center",
                fontsize=11, color=PALETTE["black"])

    # place the mirror labels on the negative end so they clear the vector arrows
    line(L1_angle, PALETTE["blue"], "L1", (1.12 * math.cos(L1_angle),
                                           1.12 * math.sin(L1_angle)))
    line(L2_angle, PALETTE["orange"], "L2", (-1.12 * math.cos(L2_angle),
                                             -1.12 * math.sin(L2_angle)))

    v0 = np.array([math.cos(math.radians(-20)), math.sin(math.radians(-20))])
    v1 = reflect_about_line(v0, L1_angle)     # reflect about L1
    v2 = reflect_about_line(v1, L2_angle)     # then reflect about L2

    def arrow(v, color, label, offset):
        ax.annotate("", xy=(v[0], v[1]), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2.4))
        ax.text(v[0] * 1.10 + offset[0], v[1] * 1.10 + offset[1], label,
                ha="center", va="center", fontsize=11, color=PALETTE["black"])

    arrow(v0, PALETTE["green"], r"$|\psi\rangle$", (0.14, -0.02))
    arrow(v1, PALETTE["purple"], r"$|\psi'\rangle$", (0.16, -0.04))
    arrow(v2, PALETTE["red"], r"$|\psi''\rangle$", (-0.14, 0.08))

    ax.set_title("Reflect about L1, then L2: a rotation by twice the angle between them",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0, -1.18,
            "How to read: the two mirrors L1 and L2 are 40 degrees apart, so the pair of "
            "reflections rotates the green vector by 80 degrees to the red one.",
            ha="center", va="center", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_35_3():
    """Grover as rotation in the |A>, |B> plane: initial state and one iterate."""
    fig, ax = plt.subplots(figsize=(6.8, 6.4))
    apply_base_style(ax)
    ax.set_xlim(-0.15, 1.25)
    ax.set_ylim(-0.15, 1.25)
    ax.set_aspect("equal")

    a, N = TOY_A_GEO, TOY_NUM_GEO
    theta = grover_theta(a, N)

    # axes: horizontal = |B> (bad), vertical = |A> (good)
    ax.annotate("", xy=(1.18, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=1.6))
    ax.annotate("", xy=(0, 1.18), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=1.6))
    ax.text(1.20, 0.02, r"$|B\rangle$ (bad)", ha="left", va="bottom",
            fontsize=12, color=PALETTE["black"])
    ax.text(0.02, 1.20, r"$|A\rangle$ (good)", ha="left", va="bottom",
            fontsize=12, color=PALETTE["black"])

    def state_arrow(angle, color, label, r=1.0):
        x, y = r * math.cos(angle), r * math.sin(angle)
        ax.annotate("", xy=(x, y), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2.6))
        ax.text(x * 1.03 + 0.02, y * 1.03 + 0.02, label, ha="left",
                va="bottom", fontsize=11, color=PALETTE["black"])
        return x, y

    # initial uniform state at angle theta above |B>
    state_arrow(theta, PALETTE["blue"], r"$|h\rangle$ (start)")
    # after one iterate: angle 3*theta
    state_arrow(3 * theta, PALETTE["red"], r"$G|h\rangle$")

    # draw the theta arc
    from matplotlib.patches import Arc
    ax.add_patch(Arc((0, 0), 0.5, 0.5, angle=0, theta1=0,
                     theta2=math.degrees(theta), color=PALETTE["black"], lw=1.6))
    ax.text(0.30, 0.05, r"$\theta$", fontsize=12, color=PALETTE["black"])
    ax.add_patch(Arc((0, 0), 0.66, 0.66, angle=0,
                     theta1=math.degrees(theta), theta2=math.degrees(3 * theta),
                     color=PALETTE["red"], lw=1.6))
    ax.text(0.24, 0.30, r"$2\theta$", fontsize=12, color=PALETTE["red"])

    ax.set_title("One Grover iterate rotates the state toward the good axis",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0.6, -0.12,
            f"How to read: the start |h> sits at theta above the bad axis "
            f"(sin theta = sqrt(a/N), a={a}, N={N}); each iterate adds 2*theta.",
            ha="center", va="center", fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_35_4():
    """Success probability as a function of iteration count; the optimal k marked."""
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    apply_base_style(ax)
    a, N = TOY_A_GEO, TOY_NUM_GEO
    kmax = 12
    ks = np.arange(0, kmax + 1)
    probs = [grover_success(a, N, int(k)) for k in ks]
    kopt = grover_optimal_iterations(a, N)

    ax.plot(ks, probs, marker="o", color=PALETTE["blue"], lw=2.2, markersize=6,
            label="success probability")
    ax.axvline(kopt, color=PALETTE["red"], linestyle="--", lw=1.6)
    ax.plot([kopt], [grover_success(a, N, kopt)], marker="*", markersize=18,
            color=PALETTE["red"], zorder=5,
            label=f"optimal k = {kopt}")
    ax.set_xlabel("number of Grover iterates k", color=PALETTE["black"])
    ax.set_ylabel("P(measure a good string)", color=PALETTE["black"])
    ax.set_ylim(-0.03, 1.08)
    ax.set_xticks(ks)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, axis="y", color=PALETTE["black"], alpha=0.15)
    ax.set_title(f"Success oscillates with k; peak near k = {kopt} (a={a}, N={N})",
                 fontsize=12, color=PALETTE["black"])
    ax.text(0.5, -0.30,
            "How to read: too few iterates undershoot the good axis, too many overshoot "
            "past it, so more is not always better.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_35_5():
    """State after k iterates: sin((2k+1)theta)|A> + cos((2k+1)theta)|B> in the plane."""
    fig, ax = plt.subplots(figsize=(6.9, 6.5))
    apply_base_style(ax)
    ax.set_xlim(-0.15, 1.3)
    ax.set_ylim(-0.15, 1.3)
    ax.set_aspect("equal")

    a, N = TOY_A, TOY_NUM
    theta = grover_theta(a, N)

    # axes: horizontal = |B> (bad), vertical = |A> (good)
    ax.annotate("", xy=(1.22, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=1.6))
    ax.annotate("", xy=(0, 1.22), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=1.6))
    ax.text(1.23, 0.02, r"$|B\rangle$ (bad)", ha="left", va="bottom",
            fontsize=12, color=PALETTE["black"])
    ax.text(0.02, 1.24, r"$|A\rangle$ (good)", ha="left", va="bottom",
            fontsize=12, color=PALETTE["black"])

    from matplotlib.patches import Arc

    colors = [PALETTE["fill_amber"], PALETTE["blue"], PALETTE["green"], PALETTE["red"]]
    for j, k in enumerate([0, 1, 2, 3]):
        ang = (2 * k + 1) * theta
        x, y = math.cos(ang), math.sin(ang)
        ax.annotate("", xy=(x, y), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=colors[j], lw=2.6))
        ax.text(x * 1.02 + 0.01, y * 1.02 + 0.01, f"k={k}", ha="left", va="bottom",
                fontsize=10.5, color=PALETTE["black"])

    # mark the (2k+1)theta angle for k=1 with an arc
    ax.add_patch(Arc((0, 0), 0.44, 0.44, angle=0, theta1=0,
                     theta2=math.degrees(3 * theta), color=PALETTE["black"], lw=1.4))
    ax.text(0.26, 0.10, r"$(2k{+}1)\theta$", fontsize=11, color=PALETTE["black"])

    ax.set_title("After k iterates the state sits at angle (2k+1)*theta",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0.62, -0.12,
            f"How to read: each arrow is the state after k iterates, "
            f"sin((2k+1)theta)|A> + cos((2k+1)theta)|B> (a={a}, N={N}); "
            f"it climbs 2*theta toward the good axis each step.",
            ha="center", va="center", fontsize=8.1, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_35_6():
    """Success probability vs. k for one marked string, with the chosen floor(k) starred."""
    fig, ax = plt.subplots(figsize=(7.9, 4.6))
    apply_base_style(ax)
    a, N = TOY_A, TOY_NUM
    theta = grover_theta(a, N)
    kmax = 14
    ks = np.arange(0, kmax + 1)
    probs = [grover_success(a, N, int(k)) for k in ks]
    kfloor = grover_k_floor(N)
    kopt = grover_optimal_iterations(a, N)

    ax.plot(ks, probs, marker="o", color=PALETTE["blue"], lw=2.2, markersize=6,
            label="success probability")
    ax.axhline(0.5, color=PALETTE["purple"], linestyle=":", lw=1.6,
               label="floor of 1/2")
    ax.plot([kfloor], [grover_success(a, N, kfloor)], marker="*", markersize=20,
            color=PALETTE["red"], zorder=5,
            label=f"chosen k = floor(pi*sqrt(N)/4) = {kfloor}")
    ax.set_xlabel("number of Grover iterates k = number of oracle queries",
                  color=PALETTE["black"])
    ax.set_ylabel("P(measure a good string)", color=PALETTE["black"])
    ax.set_ylim(-0.03, 1.08)
    ax.set_xticks(ks)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, axis="y", color=PALETTE["black"], alpha=0.15)
    pbest = grover_success(a, N, kfloor)
    ax.set_title(f"Single solution, N={N}: k={kfloor} gives P={pbest:.4f}",
                 fontsize=12, color=PALETTE["black"])
    ax.text(0.5, -0.30,
            "How to read: the recipe k = floor((pi/4) sqrt(N)) lands near the peak; "
            "the state never has less than a 1/2 chance at that k.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_35_7():
    """Sample success values as N grows: tends to 1, always at least 1/2."""
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    apply_base_style(ax)
    rows = grover_success_table(TABLE_SIZES)
    Ns = [r[0] for r in rows]
    Ps = [r[2] for r in rows]
    xs = np.arange(len(Ns))

    bars = ax.bar(xs, Ps, color=PALETTE["fill_green"], edgecolor=PALETTE["black"],
                  linewidth=1.2)
    ax.axhline(0.5, color=PALETTE["red"], linestyle="--", lw=1.8,
               label="lower bound 1/2")
    ax.axhline(1.0, color=PALETTE["blue"], linestyle=":", lw=1.6,
               label="limit 1 as N grows")
    for x, p in zip(xs, Ps):
        ax.text(x, min(p + 0.015, 1.02), f"{p:.3f}", ha="center", va="bottom",
                fontsize=7.4, color=PALETTE["black"], rotation=90)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(N) for N in Ns], fontsize=8.5, color=PALETTE["black"])
    ax.set_xlabel("search space size N (one marked string)", color=PALETTE["black"])
    ax.set_ylabel("success probability", color=PALETTE["black"])
    ax.set_ylim(0, 1.14)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Success of the single-solution recipe as N grows",
                 fontsize=12, color=PALETTE["black"])
    ax.text(0.5, -0.32,
            "How to read: each bar is sin^2((2k+1)theta) with k = floor((pi/4) sqrt N); "
            "the values approach 1 and stay above the dashed 1/2 line.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_35_8():
    """Boosting by repetition: at least one of r runs succeeds, 1-(1-p)^r."""
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    apply_base_style(ax)
    rs = np.arange(1, 8)
    for j, p in enumerate([0.5, 0.75, 0.9]):
        ys = [boosted_success(p, int(r)) for r in rs]
        ax.plot(rs, ys, marker="o", lw=2.4, markersize=7,
                color=LINE_COLORS[j],
                label=f"per-run p = {p}")
    ax.axhline(0.99, color=PALETTE["black"], linestyle=":", lw=1.4)
    ax.text(7.05, 0.99, "0.99", ha="left", va="center", fontsize=9,
            color=PALETTE["black"])
    ax.set_xlabel("number of independent runs r", color=PALETTE["black"])
    ax.set_ylabel("P(at least one run succeeds)", color=PALETTE["black"])
    ax.set_ylim(0.4, 1.03)
    ax.set_xticks(rs)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, axis="y", color=PALETTE["black"], alpha=0.15)
    ax.set_title("Repetition boosts a worst-case p = 1/2 toward certainty",
                 fontsize=12, color=PALETTE["black"])
    ax.text(0.5, -0.30,
            "How to read: even the worst case p = 1/2 needs only a few checked runs to "
            "exceed 0.99, since failure (1-p)^r shrinks geometrically.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


register_figure("fig_35_1_oracle_signflip.png", fig_35_1)
register_figure("fig_35_2_two_reflections.png", fig_35_2)
register_figure("fig_35_3_grover_rotation.png", fig_35_3)
register_figure("fig_35_4_success_vs_iterations.png", fig_35_4)
register_figure("fig_35_5_state_after_k.png", fig_35_5)
register_figure("fig_35_6_success_vs_k.png", fig_35_6)
register_figure("fig_35_7_success_table.png", fig_35_7)
register_figure("fig_35_8_repetition_boost.png", fig_35_8)


# ===========================================================================
# Section C. Interactive widgets (each = a tested _draw_* + a thin widget_*)
# ===========================================================================

def _draw_query_cost(n):
    """Classical worst-case 2^n vs. quantum O(sqrt(2^n)) query counts up to size n.
    Illustrates the quadratic speedup of unstructured search."""
    ns = np.arange(2, n + 1)
    classical = [2.0 ** k for k in ns]
    quantum = [math.sqrt(2.0 ** k) for k in ns]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    apply_base_style(ax)
    ax.semilogy(ns, classical, marker="o", color=PALETTE["red"], lw=2.4,
                markersize=6, label=r"classical worst case $2^{\,n}$")
    ax.semilogy(ns, quantum, marker="s", color=PALETTE["blue"], lw=2.4,
                markersize=6, label=r"Grover $\sim\sqrt{2^{\,n}}$")
    ax.set_xlabel("number of bits n", color=PALETTE["black"])
    ax.set_ylabel("oracle queries (log scale)", color=PALETTE["black"])
    ax.set_xticks(ns)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, which="both", axis="y", color=PALETTE["black"], alpha=0.15)
    ratio = (2.0 ** n) / math.sqrt(2.0 ** n)
    ax.set_title(f"Query cost of search: classical vs. Grover "
                 f"(at n={n}, ratio ~ {ratio:.0f}x)",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0.5, -0.30,
            "How to read: the log axis makes 2^n a straight line; Grover halves its slope, "
            "the quadratic speedup.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_query_cost():
    """Interactive: slide the bit length n and compare classical 2^n with Grover sqrt."""
    import ipywidgets as W
    from IPython.display import display

    n_sl = W.IntSlider(value=10, min=2, max=30, step=1, description="n:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_query_cost(n_sl.value)
            show_and_close(fig)

    n_sl.observe(update, "value")
    update()
    display(W.VBox([n_sl, out]))


def _draw_two_reflections(deg1, deg2):
    """Show a test vector reflected about mirror L1 then L2, at the chosen angles, and
    confirm the net effect equals a rotation by 2*(deg2 - deg1). Illustrates why the
    Grover iterate (oracle reflection then diffusion reflection) is a rotation."""
    L1 = math.radians(deg1)
    L2 = math.radians(deg2)
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    apply_base_style(ax)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axhline(0, color=PALETTE["black"], lw=0.8, alpha=0.3)
    ax.axvline(0, color=PALETTE["black"], lw=0.8, alpha=0.3)

    def line(angle, color, label):
        dx, dy = math.cos(angle), math.sin(angle)
        ax.plot([-dx, dx], [-dy, dy], color=color, lw=2.2)
        ax.text(dx * 1.1, dy * 1.1, label, ha="center", va="center",
                fontsize=11, color=PALETTE["black"])

    line(L1, PALETTE["blue"], "L1")
    line(L2, PALETTE["orange"], "L2")

    v0 = np.array([math.cos(math.radians(-25)), math.sin(math.radians(-25))])
    v1 = reflect_about_line(v0, L1)
    v2 = reflect_about_line(v1, L2)

    # direct rotation of v0 by 2*(deg2-deg1) for comparison
    rot = math.radians(2 * (deg2 - deg1))
    Rm = np.array([[math.cos(rot), -math.sin(rot)],
                   [math.sin(rot), math.cos(rot)]])
    v_rot = Rm @ v0

    def arrow(v, color, label):
        ax.annotate("", xy=(v[0], v[1]), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2.4))
        ax.text(v[0] * 1.13, v[1] * 1.13, label, ha="center", va="center",
                fontsize=10.5, color=PALETTE["black"])

    arrow(v0, PALETTE["green"], "v")
    arrow(v1, PALETTE["purple"], "reflect L1")
    arrow(v2, PALETTE["red"], "then L2")

    match = np.allclose(v2, v_rot, atol=1e-9)
    net = 2 * (deg2 - deg1)
    ax.set_title(f"Two reflections = rotation by {net:.0f} deg "
                 f"({'matches' if match else 'check'})",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0, -1.22,
            f"How to read: mirrors are {deg2 - deg1:.0f} deg apart, so reflecting v about "
            f"L1 then L2 rotates it by {net:.0f} deg.",
            ha="center", va="center", fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_two_reflections():
    """Interactive: set the two mirror angles and see that reflecting a vector about one
    then the other rotates it by twice the angle between the mirrors."""
    import ipywidgets as W
    from IPython.display import display

    l1 = W.IntSlider(value=15, min=0, max=90, step=5, description="L1 deg:")
    l2 = W.IntSlider(value=55, min=0, max=90, step=5, description="L2 deg:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_two_reflections(l1.value, l2.value)
            show_and_close(fig)

    l1.observe(update, "value")
    l2.observe(update, "value")
    update()
    display(W.VBox([W.HBox([l1, l2]), out]))


def _draw_grover_state(a, N, k):
    """Draw the Grover state in the {|A>, |B>} plane after k iterates, plus a small
    bar of the good/bad measurement split. Illustrates the (2k+1)*theta rotation and
    how success oscillates as k grows."""
    theta = grover_theta(a, N)
    angle = (2 * k + 1) * theta
    alpha, beta = grover_amplitudes(a, N, k)

    fig, (axp, axb) = plt.subplots(1, 2, figsize=(10.4, 5.0),
                                   gridspec_kw={"width_ratios": [1.35, 1]})
    apply_base_style(axp)
    apply_base_style(axb)

    # ---- left: the rotation plane ----
    axp.set_xlim(-0.15, 1.25)
    axp.set_ylim(-0.15, 1.25)
    axp.set_aspect("equal")
    axp.annotate("", xy=(1.18, 0), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=1.5))
    axp.annotate("", xy=(0, 1.18), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=1.5))
    axp.text(1.20, 0.02, r"$|B\rangle$", ha="left", va="bottom",
             fontsize=12, color=PALETTE["black"])
    axp.text(0.02, 1.20, r"$|A\rangle$", ha="left", va="bottom",
             fontsize=12, color=PALETTE["black"])

    # start state (k=0)
    x0, y0 = math.cos(theta), math.sin(theta)
    axp.annotate("", xy=(x0, y0), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["fill_amber"], lw=2.0))
    axp.text(x0 * 1.02, y0 * 1.02 - 0.06, "start", ha="left", va="top",
             fontsize=9.5, color=PALETTE["black"])
    # current state
    xk, yk = math.cos(angle), math.sin(angle)
    axp.annotate("", xy=(xk, yk), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["red"], lw=2.8))
    axp.text(xk * 1.03 + 0.02, yk * 1.03 + 0.02, f"after k={k}", ha="left",
             va="bottom", fontsize=10, color=PALETTE["black"])
    axp.set_title(f"State at angle (2k+1)*theta = {math.degrees(angle):.1f} deg",
                  fontsize=10.5, color=PALETTE["black"])

    # ---- right: measurement split ----
    p_good = alpha * alpha
    p_bad = beta * beta
    axb.bar([0, 1], [p_good, p_bad],
            color=[PALETTE["fill_green"], PALETTE["fill_pink"]],
            edgecolor=PALETTE["black"], linewidth=1.3)
    axb.set_xticks([0, 1])
    axb.set_xticklabels(["good (A)", "bad (B)"], fontsize=10, color=PALETTE["black"])
    axb.set_ylim(0, 1.05)
    axb.set_ylabel("probability", color=PALETTE["black"])
    axb.text(0, p_good + 0.02, f"{p_good:.3f}", ha="center", va="bottom",
             fontsize=10, color=PALETTE["black"])
    axb.text(1, p_bad + 0.02, f"{p_bad:.3f}", ha="center", va="bottom",
             fontsize=10, color=PALETTE["black"])
    axb.set_title("Measurement outcome split", fontsize=10.5, color=PALETTE["black"])

    fig.suptitle(f"Grover rotation and success (a={a} good of N={N}, k={k} iterates)",
                 fontsize=12, color=PALETTE["black"])
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def widget_grover_state():
    """Interactive: vary the number of good strings a and the iteration count k; watch the
    state rotate in the |A>,|B> plane and the good/bad probabilities change."""
    import ipywidgets as W
    from IPython.display import display

    a_sl = W.IntSlider(value=1, min=1, max=8, step=1, description="a (good):")
    k_sl = W.IntSlider(value=0, min=0, max=15, step=1, description="k (iterates):")
    out = W.Output()
    N = 32

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_grover_state(a_sl.value, N, k_sl.value)
            show_and_close(fig)

    a_sl.observe(update, "value")
    k_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([a_sl, k_sl]), out]))


def _draw_iteration_sweep(a, N):
    """Plot success probability across iteration counts for a chosen (a, N), marking the
    integer optimum. Illustrates that overshooting the optimal k lowers success."""
    theta = grover_theta(a, N)
    kmax = max(6, int(math.pi / (2 * theta)) + 2)
    ks = np.arange(0, kmax + 1)
    probs = [grover_success(a, N, int(k)) for k in ks]
    kopt = grover_optimal_iterations(a, N)

    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    apply_base_style(ax)
    ax.plot(ks, probs, marker="o", color=PALETTE["blue"], lw=2.2, markersize=6)
    ax.axvline(kopt, color=PALETTE["red"], linestyle="--", lw=1.6)
    ax.plot([kopt], [grover_success(a, N, kopt)], marker="*", markersize=18,
            color=PALETTE["red"], zorder=5)
    ax.set_xlabel("number of Grover iterates k", color=PALETTE["black"])
    ax.set_ylabel("P(measure a good string)", color=PALETTE["black"])
    ax.set_ylim(-0.03, 1.08)
    ax.set_xticks(ks)
    ax.grid(True, axis="y", color=PALETTE["black"], alpha=0.15)
    pbest = grover_success(a, N, kopt)
    ax.set_title(f"a={a} good of N={N}: best k={kopt} gives P={pbest:.3f}",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0.5, -0.30,
            "How to read: the red star is the best integer number of iterates; going past "
            "it rotates the state beyond the good axis and success falls.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_iteration_sweep():
    """Interactive: choose the number of good strings a and the space size N and watch the
    success curve and the optimal iteration count move."""
    import ipywidgets as W
    from IPython.display import display

    a_sl = W.IntSlider(value=1, min=1, max=16, step=1, description="a (good):")
    N_dd = W.Dropdown(options=[16, 32, 64, 128, 256], value=64, description="N:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            a = min(a_sl.value, N_dd.value - 1)
            fig = _draw_iteration_sweep(a, N_dd.value)
            show_and_close(fig)

    a_sl.observe(update, "value")
    N_dd.observe(update, "value")
    update()
    display(W.VBox([W.HBox([a_sl, N_dd]), out]))


def _draw_iteration_success(N, k):
    """Show the single-solution state after k iterates: the rotation-plane angle on the
    left and the good/bad measurement split on the right, for a = 1 marked string in N.
    Illustrates the (2k+1)theta law and how success oscillates as k passes the peak."""
    a = 1
    theta = grover_theta(a, N)
    angle = (2 * k + 1) * theta
    alpha, beta = grover_amplitudes(a, N, k)
    kfloor = grover_k_floor(N)

    fig, (axp, axb) = plt.subplots(1, 2, figsize=(10.4, 5.0),
                                   gridspec_kw={"width_ratios": [1.3, 1]})
    apply_base_style(axp)
    apply_base_style(axb)

    # ---- left: rotation plane ----
    axp.set_xlim(-0.15, 1.25)
    axp.set_ylim(-0.15, 1.25)
    axp.set_aspect("equal")
    axp.annotate("", xy=(1.18, 0), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=1.5))
    axp.annotate("", xy=(0, 1.18), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=1.5))
    axp.text(1.20, 0.02, r"$|B\rangle$", ha="left", va="bottom",
             fontsize=12, color=PALETTE["black"])
    axp.text(0.02, 1.20, r"$|A\rangle$", ha="left", va="bottom",
             fontsize=12, color=PALETTE["black"])
    # start
    x0, y0 = math.cos(theta), math.sin(theta)
    axp.annotate("", xy=(x0, y0), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["fill_amber"], lw=2.0))
    axp.text(x0 * 1.02, y0 * 1.02 - 0.06, "start", ha="left", va="top",
             fontsize=9.5, color=PALETTE["black"])
    # current
    xk, yk = math.cos(angle), math.sin(angle)
    axp.annotate("", xy=(xk, yk), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=PALETTE["red"], lw=2.8))
    axp.text(xk * 1.03 + 0.02, yk * 1.03 + 0.02, f"after k={k}", ha="left",
             va="bottom", fontsize=10, color=PALETTE["black"])
    axp.set_title(f"Angle (2k+1)*theta = {math.degrees(angle):.1f} deg",
                  fontsize=10.5, color=PALETTE["black"])

    # ---- right: measurement split ----
    p_good = alpha * alpha
    p_bad = beta * beta
    axb.bar([0, 1], [p_good, p_bad],
            color=[PALETTE["fill_green"], PALETTE["fill_pink"]],
            edgecolor=PALETTE["black"], linewidth=1.3)
    axb.set_xticks([0, 1])
    axb.set_xticklabels(["good (A)", "bad (B)"], fontsize=10, color=PALETTE["black"])
    axb.set_ylim(0, 1.05)
    axb.set_ylabel("probability", color=PALETTE["black"])
    axb.text(0, p_good + 0.02, f"{p_good:.3f}", ha="center", va="bottom",
             fontsize=10, color=PALETTE["black"])
    axb.text(1, p_bad + 0.02, f"{p_bad:.3f}", ha="center", va="bottom",
             fontsize=10, color=PALETTE["black"])
    tag = "  <-- recipe k" if k == kfloor else ""
    axb.set_title(f"Measurement split (recipe k = {kfloor}){tag}",
                  fontsize=10.5, color=PALETTE["black"])

    fig.suptitle(f"Single solution in N={N}: success after k={k} iterates = {p_good:.4f}",
                 fontsize=12, color=PALETTE["black"])
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def widget_iteration_success():
    """Interactive: pick the space size N and the iteration count k for a single marked
    string, and watch the state angle and the good/bad measurement split. The recipe count
    floor((pi/4) sqrt(N)) is flagged so you can see it sits near the success peak."""
    import ipywidgets as W
    from IPython.display import display

    N_dd = W.Dropdown(options=[16, 32, 64, 128, 256], value=64, description="N:")
    k_sl = W.IntSlider(value=6, min=0, max=25, step=1, description="k:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_iteration_success(N_dd.value, k_sl.value)
            show_and_close(fig)

    N_dd.observe(update, "value")
    k_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([N_dd, k_sl]), out]))


def _draw_over_rotation(a, N):
    """Compare, for a marked strings in N, the success of the a=1 recipe k=floor(pi sqrt(N)/4)
    against the count matched to the true a. Illustrates the over-rotation failure: assuming
    one solution when there are several rotates the state too far and success collapses."""
    theta = grover_theta(a, N)
    kmax = max(8, int(math.pi / (2 * theta)) + 2)
    ks = np.arange(0, kmax + 1)
    probs = [grover_success(a, N, int(k)) for k in ks]
    k_recipe = grover_k_floor(N)                    # the a = 1 recipe
    k_matched = grover_optimal_iterations(a, N)     # matched to true a
    p_recipe = grover_success(a, N, k_recipe)

    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    apply_base_style(ax)
    ax.plot(ks, probs, marker="o", color=PALETTE["blue"], lw=2.2, markersize=6,
            label=f"success vs k (a={a} good)")
    ax.plot([k_matched], [grover_success(a, N, k_matched)], marker="*", markersize=20,
            color=PALETTE["green"], zorder=5,
            label=f"matched k = {k_matched}")
    if k_recipe <= kmax:
        ax.plot([k_recipe], [grover_success(a, N, k_recipe)], marker="X",
                markersize=14, color=PALETTE["red"], zorder=6,
                label=f"a=1 recipe k = {k_recipe}")
    else:
        ax.axvline(kmax, color=PALETTE["red"], linestyle="--", lw=1.4)
        ax.text(kmax, 0.5, f"a=1 recipe k={k_recipe}\noff to the right\nP={p_recipe:.3f}",
                ha="right", va="center", fontsize=8.5, color=PALETTE["black"])
    ax.set_xlabel("number of Grover iterates k", color=PALETTE["black"])
    ax.set_ylabel("P(measure a good string)", color=PALETTE["black"])
    ax.set_ylim(-0.03, 1.08)
    ax.set_xticks(ks)
    ax.legend(loc="lower left", fontsize=8.6)
    ax.grid(True, axis="y", color=PALETTE["black"], alpha=0.15)
    ax.set_title(f"a={a} good of N={N}: matched k peaks, a=1 recipe over-rotates "
                 f"(P={p_recipe:.3f})",
                 fontsize=11, color=PALETTE["black"])
    ax.text(0.5, -0.30,
            "How to read: with several solutions the state turns faster, so the a=1 recipe "
            "sweeps past the good axis and its success (red X) drops well below the peak.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.2, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_over_rotation():
    """Interactive: raise the number of good strings a while N is fixed and watch the a=1
    recipe over-rotate. The green star is the count matched to the true a; the red cross is
    what the single-solution recipe would do, which falls apart once a exceeds one."""
    import ipywidgets as W
    from IPython.display import display

    a_sl = W.IntSlider(value=4, min=1, max=16, step=1, description="a (good):")
    N_dd = W.Dropdown(options=[64, 128, 256, 512], value=256, description="N:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            a = min(a_sl.value, N_dd.value - 1)
            fig = _draw_over_rotation(a, N_dd.value)
            show_and_close(fig)

    a_sl.observe(update, "value")
    N_dd.observe(update, "value")
    update()
    display(W.VBox([W.HBox([a_sl, N_dd]), out]))


def _draw_repetition_boost(p, r):
    """Show how repeating a Grover run r times, each succeeding with probability p and
    checked against f, boosts the overall success to 1-(1-p)^r. Illustrates that a small
    constant number of checked repetitions turns even a worst-case p=1/2 into near-certainty."""
    trials = np.arange(1, max(r, 1) + 1)
    boosted = [boosted_success(p, int(t)) for t in trials]
    fail = [(1.0 - p) ** int(t) for t in trials]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.4, 4.7),
                                   gridspec_kw={"width_ratios": [1.2, 1]})
    apply_base_style(axL)
    apply_base_style(axR)

    # ---- left: cumulative success curve ----
    axL.plot(trials, boosted, marker="o", color=PALETTE["green"], lw=2.6,
             markersize=7, label="P(at least one success)")
    axL.plot(trials, fail, marker="s", color=PALETTE["red"], lw=2.2,
             markersize=6, label="P(all runs fail)")
    axL.axhline(0.99, color=PALETTE["black"], linestyle=":", lw=1.3)
    axL.set_xlabel("runs r", color=PALETTE["black"])
    axL.set_ylabel("probability", color=PALETTE["black"])
    axL.set_ylim(-0.03, 1.05)
    axL.set_xticks(trials)
    axL.legend(loc="center right", fontsize=8.8)
    axL.grid(True, axis="y", color=PALETTE["black"], alpha=0.15)
    axL.set_title(f"After r={r} runs: success = {boosted_success(p, r):.4f}",
                  fontsize=10.5, color=PALETTE["black"])

    # ---- right: single-bar current boosted value ----
    cur = boosted_success(p, r)
    axR.bar([0, 1], [p, cur],
            color=[PALETTE["fill_pink"], PALETTE["fill_green"]],
            edgecolor=PALETTE["black"], linewidth=1.3)
    axR.set_xticks([0, 1])
    axR.set_xticklabels(["one run", f"{r} runs"], fontsize=10, color=PALETTE["black"])
    axR.set_ylim(0, 1.05)
    axR.set_ylabel("P(success)", color=PALETTE["black"])
    axR.text(0, p + 0.02, f"{p:.3f}", ha="center", va="bottom", fontsize=10,
             color=PALETTE["black"])
    axR.text(1, cur + 0.02, f"{cur:.3f}", ha="center", va="bottom", fontsize=10,
             color=PALETTE["black"])
    need = runs_for_target(p, 0.99)
    axR.set_title(f"Runs to reach 0.99: {need}", fontsize=10.5, color=PALETTE["black"])

    fig.suptitle(f"Boosting by repetition (per-run p = {p}, r = {r} checked runs)",
                 fontsize=12, color=PALETTE["black"])
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def widget_repetition_boost():
    """Interactive: set the per-run success probability p (for example the worst-case 1/2)
    and the number of repeated, checked runs r, and watch the overall success 1-(1-p)^r
    climb toward 1 while the all-fail probability (1-p)^r shrinks geometrically."""
    import ipywidgets as W
    from IPython.display import display

    p_sl = W.FloatSlider(value=0.5, min=0.1, max=0.95, step=0.05, description="p:")
    r_sl = W.IntSlider(value=4, min=1, max=12, step=1, description="runs r:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_repetition_boost(round(p_sl.value, 2), r_sl.value)
            show_and_close(fig)

    p_sl.observe(update, "value")
    r_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([p_sl, r_sl]), out]))


# ===========================================================================
# Section D. Headless self-test
# ===========================================================================

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg", force=True)

    # ---- geometry half: verify the toy kit with a = 1, N = 32 ----
    a, N = TOY_A_GEO, TOY_NUM_GEO
    theta = grover_theta(a, N)
    assert abs(math.sin(theta) - math.sqrt(1 / 32)) < 1e-12, "theta wrong"
    assert abs(grover_success(a, N, 0) - a / N) < 1e-12, "k=0 success != a/N"
    kopt = grover_optimal_iterations(a, N)
    ideal = math.pi / (4 * theta) - 0.5
    assert kopt == int(round(ideal)), "optimal k rounding wrong"
    p_best = grover_success(a, N, kopt)
    assert p_best > 0.99, f"best success only {p_best}"

    # success at every k equals sin^2((2k+1)theta) and matches the 2x2 matrix action
    G = grover_iterate_matrix(a, N)
    state = np.array([math.sin(theta), math.cos(theta)])
    for k in range(0, 8):
        alpha, beta = grover_amplitudes(a, N, k)
        assert abs(alpha - math.sin((2 * k + 1) * theta)) < 1e-12
        assert abs(state[0] - alpha) < 1e-9, f"matrix vs closed form mismatch at k={k}"
        assert abs(state[1] - beta) < 1e-9, f"matrix vs closed form mismatch at k={k}"
        assert abs(alpha * alpha + beta * beta - 1.0) < 1e-12
        state = G @ state

    assert abs(np.linalg.det(G) - 1.0) < 1e-9, "Grover iterate not a rotation (det!=1)"
    Rt = np.array([[math.cos(2 * theta), math.sin(2 * theta)],
                   [-math.sin(2 * theta), math.cos(2 * theta)]])
    assert np.allclose(G, Rt, atol=1e-9), "Grover iterate != rotation by 2*theta"

    # two reflections compose into a rotation by twice the angle between them
    v0 = np.array([math.cos(math.radians(-25)), math.sin(math.radians(-25))])
    v_two = reflect_about_line(reflect_about_line(v0, math.radians(15)), math.radians(55))
    rot = math.radians(2 * (55 - 15))
    Rm = np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
    assert np.allclose(v_two, Rm @ v0, atol=1e-9), "two reflections != rotation"

    # a single reflection has determinant -1
    Rline = np.array([[math.cos(2 * 0.3), math.sin(2 * 0.3)],
                      [math.sin(2 * 0.3), -math.cos(2 * 0.3)]])
    assert abs(np.linalg.det(Rline) + 1.0) < 1e-12, "reflection det should be -1"

    # classical worst case
    assert classical_worst_case_queries(TOY_N_GEO) == 32, "classical worst case wrong"

    print("[geometry] N =", N, " a =", a,
          " theta(deg) =", round(math.degrees(theta), 4))
    print("[geometry] P(good) at k=0 =", round(grover_success(a, N, 0), 6))
    print("[geometry] optimal k =", kopt, " ideal =", round(ideal, 4),
          " P(good) =", round(p_best, 6))
    print("[geometry] success at k=0..5 =",
          [round(grover_success(a, N, k), 4) for k in range(6)])
    print("[geometry] classical worst case queries (n=5) =",
          classical_worst_case_queries(TOY_N_GEO))

    # ---- analysis half: verify with a = 1, N = 64 ----
    a2, N2 = TOY_A, TOY_NUM  # a = 1, N = 64
    theta2 = grover_theta(a2, N2)
    assert abs(math.sin(theta2) - math.sqrt(1 / 64)) < 1e-12, "theta wrong"
    for k in range(0, 10):
        alpha, beta = grover_amplitudes(a2, N2, k)
        assert abs(alpha - math.sin((2 * k + 1) * theta2)) < 1e-12
        assert abs(beta - math.cos((2 * k + 1) * theta2)) < 1e-12
        assert abs(alpha * alpha + beta * beta - 1.0) < 1e-12

    kfloor = grover_k_floor(N2)
    assert kfloor == 6, f"expected 6, got {kfloor}"
    assert query_count_single(N2) == kfloor, "query count != iteration count"
    p_recipe = grover_success_floor(N2)
    assert p_recipe > 0.99, f"recipe success only {p_recipe}"
    assert grover_optimal_iterations(a2, N2) == kfloor

    # reproduce the classic success-value table exactly
    expected = {
        2: 0.5, 4: 1.0, 8: 0.9453125, 16: 0.961319, 32: 0.9991823,
        64: 0.9965857, 128: 0.9956199, 256: 0.999947, 512: 0.999448,
        1024: 0.9994612, 2048: 0.9999968, 4096: 0.9999453,
    }
    for Nrow, k, s in grover_success_table(TABLE_SIZES):
        assert abs(s - expected[Nrow]) < 5e-7, f"table mismatch at N={Nrow}: {s}"
    assert all(s >= 0.5 - 1e-12 for _, _, s in grover_success_table(TABLE_SIZES)), \
        "some success below 1/2"
    big = grover_success_floor(2 ** 20)
    assert big > 0.999, f"large-N success not near 1: {big}"

    # over-rotation: a = 4 with the a = 1 recipe collapses for large N
    for Nbig in [1024, 4096, 16384]:
        k_recipe = grover_k_floor(Nbig)
        pbad = grover_success_wrong_a(4, Nbig, k_recipe)
        pgood = grover_success(4, Nbig, grover_optimal_iterations(4, Nbig))
        assert pbad < 0.05, f"over-rotation should fail, got {pbad} at N={Nbig}"
        assert pgood > 0.99, f"matched count should succeed, got {pgood}"

    # tidier IBM recipe t = floor(pi/(4 theta)) agrees with the module count
    for Ntest in [16, 32, 64, 128, 256, 1024]:
        assert grover_t_floor_theta(1, Ntest) == grover_k_floor(Ntest), \
            f"t_floor_theta != k_floor at N={Ntest}"
    assert grover_t_floor_theta(4, 4096) == grover_optimal_iterations(4, 4096)

    # proved success lower bounds and the random-guess floor
    for Nb in [16, 64, 256, 1024, 4096]:
        assert grover_success_floor(Nb) >= success_lower_bound_unique(Nb) - 1e-12, \
            f"unique success below 1 - 1/N at N={Nb}"
    for Nb, sb in [(256, 4), (1024, 4), (4096, 8)]:
        p_matched = grover_success(sb, Nb, grover_optimal_iterations(sb, Nb))
        assert p_matched >= success_lower_bound_multi(Nb, sb) - 1e-9, \
            f"matched success below 1 - s/N at N={Nb}, s={sb}"
        assert p_matched >= random_guess_success(Nb, sb) - 1e-9
    assert abs(random_guess_success(64, 4) - 4 / 64) < 1e-12

    # numpy Grover-circuit reference: matches the closed form for one marked string
    for n_bits in [2, 3, 4]:
        Nn = 2 ** n_bits
        kk = grover_marked_iterations(n_bits)
        assert kk == grover_k_floor(Nn)
        for marked in range(Nn):
            for kt in range(0, kk + 2):
                p_sim = grover_marked_probability(n_bits, marked, kt)
                p_closed = grover_success(1, Nn, kt)
                assert abs(p_sim - p_closed) < 1e-9, \
                    f"sim vs closed form mismatch n={n_bits}, marked={marked}, k={kt}"
    assert abs(grover_marked_probability(2, 0, 1) - 1.0) < 1e-9, \
        "2-qubit Grover should find the marked item with certainty at k=1"
    assert abs(grover_marked_probability(3, 5, 0) - 1.0 / 8) < 1e-12, \
        "k=0 should be a uniform guess"

    # boosting by repetition
    assert abs(boosted_success(0.5, 1) - 0.5) < 1e-12
    assert abs(boosted_success(0.5, 3) - 0.875) < 1e-12
    assert abs(boosted_success(0.5, 4) - 0.9375) < 1e-12
    assert runs_for_target(0.5, 0.99) == 7, runs_for_target(0.5, 0.99)
    assert runs_for_target(0.75, 0.99) == 4
    seq = [boosted_success(0.5, r) for r in range(1, 8)]
    assert all(seq[i] < seq[i + 1] for i in range(len(seq) - 1))

    print("[analysis] N =", N2, " a =", a2,
          " theta(deg) =", round(math.degrees(theta2), 4))
    print("[analysis] recipe k = floor(pi*sqrt(N)/4) =", kfloor,
          " P(good) =", round(p_recipe, 6))
    print("[analysis] O(sqrt N) query count at N=64 =", query_count_single(N2))
    print("[analysis] table (N, k, success):")
    for row in grover_success_table(TABLE_SIZES):
        print("           N=%-5d k=%-3d P=%.7f" % row)
    print("[analysis] over-rotation a=4, N=4096: a=1-recipe P =",
          round(grover_success_wrong_a(4, 4096, grover_k_floor(4096)), 6),
          " matched P =",
          round(grover_success(4, 4096, grover_optimal_iterations(4, 4096)), 6))
    print("[analysis] boost p=0.5: r=1..5 ->",
          [round(boosted_success(0.5, r), 4) for r in range(1, 6)],
          " runs to 0.99 =", runs_for_target(0.5, 0.99))
    print("[analysis] IBM recipe t=floor(pi/(4 theta)) at N=64 =",
          grover_t_floor_theta(1, 64),
          " lower bound 1-1/N =", round(success_lower_bound_unique(64), 6))
    print("[qiskit-ref] 2-qubit marked search: P at k=1 =",
          round(grover_marked_probability(2, 0, 1), 6),
          " 3-qubit best k =", grover_marked_iterations(3),
          " P =", round(grover_marked_probability(3, 5, grover_marked_iterations(3)), 6))

    # ---- render every figure PNG into images/ ----
    written = render_all()
    written = [w for w in written if "fig_35_" in w]
    print("[figures] rendered", len(written), "PNGs into images/")

    # ---- call every _draw_* once ----
    for fig in [
        _draw_query_cost(10),
        _draw_query_cost(20),
        _draw_two_reflections(15, 55),
        _draw_two_reflections(30, 30),
        _draw_grover_state(1, 32, 0),
        _draw_grover_state(1, 32, 4),
        _draw_grover_state(4, 32, 2),
        _draw_iteration_sweep(1, 64),
        _draw_iteration_sweep(8, 256),
        _draw_iteration_success(64, 0),
        _draw_iteration_success(64, 6),
        _draw_iteration_success(128, 9),
        _draw_over_rotation(4, 256),
        _draw_over_rotation(1, 64),
        _draw_over_rotation(8, 512),
        _draw_repetition_boost(0.5, 4),
        _draw_repetition_boost(0.75, 3),
        _draw_repetition_boost(0.9, 6),
    ]:
        assert fig is not None
        plt.close(fig)
    print("[widgets] all _draw_* helpers rendered")

    print("SELF-TEST OK")
