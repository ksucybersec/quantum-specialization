"""qc_support_m30.py: figures, widgets, and toy code for Module 30.

Module 30. Deutsch-Jozsa and Bernstein-Vazirani Algorithms.

This merged module joins the searching warm-up and the Deutsch-Jozsa algorithm
(old local module 5) with Simon's algorithm (old local module 6); Simon has since
been split out into module 31 and this file covers Deutsch-Jozsa and
Bernstein-Vazirani only.
The file begins with ``from qc_support import *`` so it reuses the shared palette,
gates, tensor/Hadamard helpers, and the figure registry, and so it can be tested
headless.

Figures:
  fig_30_1  warm-up circuit
  fig_30_2  four orthonormal states
  fig_30_3  Deutsch-Jozsa circuit
  fig_30_4  all-zeros probability (includes the DJ query-cost comparison)

Simon's algorithm moved to module 31 (qc_support_m31.py) when it was split into its own module.
Its query-separation figure (formerly fig_30_8, classical sqrt(2^n) vs quantum O(n)) was removed
from here along with it -- it was Simon's figure, not Deutsch-Jozsa's, and had been left behind
mislabeled as a DJ figure in the lecture notebook.

Run headless self-test:  cd v2_merged && python3 qc_support_m30.py
(verifies the toy math, builds every figure, renders all PNGs into images/,
calls each _draw_* once, exits 0 on success).
"""

from qc_support import *

import math
import itertools
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ===========================================================================
# PART A. Deutsch-Jozsa and Bernstein-Vazirani toy routines
# ===========================================================================

def m04_search_state(s):
    """Post-oracle two-qubit state of the searching warm-up for the indicator
    function that returns 1 only on the length-2 string ``s``.

    Phase kickback flips the sign of the amplitude on the marked input, so the
    query register lands in ``(1/2) * sum_x (-1)^{[x==s]} |x>``. The ancilla
    factors out and is discarded, leaving this two-qubit column vector.
    """
    v = np.ones((4, 1), dtype=complex) / 2.0
    v[int(s, 2), 0] *= -1.0
    return v


def m04_distinguisher():
    """Unitary that exactly distinguishes the four searching-warm-up states.

    Stacking the four post-oracle states as columns of a matrix M and taking the
    conjugate transpose gives U = M^dagger. Because the four states are
    orthonormal, U maps each one to its own computational-basis label, so a
    single query plus U plus a measurement recovers the marked string.
    """
    labels = ["00", "01", "10", "11"]
    M = np.hstack([m04_search_state(s) for s in labels])
    return M.conj().T


def m04_dj_all_zero_prob(f_values, n):
    """Probability that the Deutsch-Jozsa query register reads all zeros.

    ``f_values`` is a dict mapping each integer input 0..2^n-1 to 0 or 1. The
    routine runs the register through the uniform superposition, the phase
    kickback from the oracle, and the final Hadamard layer, then returns the
    Born probability of the all-zeros outcome. It is 1 exactly when f is
    constant and 0 exactly when f is balanced.
    """
    N = 2 ** n
    state = np.ones((N, 1), dtype=complex) / math.sqrt(N)
    for x in range(N):
        state[x, 0] *= (-1) ** (f_values[x] & 1)
    state = hadamard_n(n) @ state
    return float(abs(state[0, 0]) ** 2)


def m04_dj_verdict(f_values, n):
    """Return 'constant' or 'balanced' from the all-zeros probability test."""
    return "constant" if m04_dj_all_zero_prob(f_values, n) > 0.5 else "balanced"


def m04_hadamard_column(x, n):
    """The column H^{\\otimes n}|x> as amplitudes 1/sqrt(2^n) * (-1)^{x.y}."""
    N = 2 ** n
    return hadamard_n(n) @ ket(format(x, f"0{n}b"))


# small library of named n-bit functions used by figures and widgets
def m04_function_table(kind, n, seed=0):
    """Build a dict input->bit for a named family: 'const0', 'const1',
    'balanced_half' (0 on the low half, 1 on the high half), 'balanced_parity'
    (parity of the input bits), or 'random_balanced' (a shuffled half/half)."""
    N = 2 ** n
    if kind == "const0":
        return {x: 0 for x in range(N)}
    if kind == "const1":
        return {x: 1 for x in range(N)}
    if kind == "balanced_half":
        return {x: (0 if x < N // 2 else 1) for x in range(N)}
    if kind == "balanced_parity":
        return {x: bin(x).count("1") % 2 for x in range(N)}
    if kind == "random_balanced":
        rng = np.random.default_rng(seed)
        vals = [0] * (N // 2) + [1] * (N // 2)
        rng.shuffle(vals)
        return {x: int(vals[x]) for x in range(N)}
    raise ValueError(f"unknown function kind: {kind}")


# ---------------------------------------------------------------------------
# Query-model helpers: classical query gates, unitary oracle, Bernstein-Vazirani
# ---------------------------------------------------------------------------

def m04_unitary_oracle(f_values, n, m=1):
    """The unitary query gate U_f on n input and m output qubits.

    Acts on standard basis states by U_f |x>|y> = |x>|y XOR f(x)>, where
    ``f_values`` maps each integer input 0..2^n-1 to an integer output in
    0..2^m-1. The returned 2^(n+m) x 2^(n+m) matrix is a permutation matrix
    (a single 1 in each row and column), hence unitary, and it is its own
    inverse. Basis states are ordered with the input register as the high bits
    and the output register as the low bits.
    """
    N_in = 2 ** n
    N_out = 2 ** m
    dim = N_in * N_out
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(N_in):
        fx = f_values[x] & (N_out - 1)
        for y in range(N_out):
            col = x * N_out + y
            row = x * N_out + (y ^ fx)
            U[row, col] = 1.0
    return U


def m04_parity_classical_queries(n):
    """Classical query cost to compute the parity of a function f:Sigma^n->Sigma.

    Parity needs the value on every one of the 2^n inputs, so a deterministic
    classical algorithm must make all 2^n queries: knowing 2^n - 1 of the bits
    still leaves the parity undetermined until the last one is read. Returns the
    integer 2^n.
    """
    return 2 ** n


def _bits(x, n):
    """Return the n bits of x, most significant first."""
    return [(x >> (n - 1 - i)) & 1 for i in range(n)]


def bitdot(a, b, n):
    """Bitwise dot product of a and b over n bits, modulo 2.

    Shared with qc_support_m31 (Simon): duplicated rather than imported so each
    module library stays self-contained, per lib/README.md."""
    return sum(((a >> i) & 1) * ((b >> i) & 1) for i in range(n)) % 2


def m04_bv_query_table(s, n):
    """Truth table for a Bernstein-Vazirani function f(x) = s . x (mod 2).

    ``s`` is an integer hidden string of n bits. Returns a dict mapping each
    integer input 0..2^n-1 to the single output bit s . x. The Deutsch-Jozsa
    circuit applied to this f recovers s from one query.
    """
    return {x: bitdot(s, x, n) for x in range(2 ** n)}


def m04_bv_recover(s, n):
    """Run the Deutsch-Jozsa circuit on f(x) = s . x and return the measured string.

    Builds the uniform superposition, applies the phase kickback (-1)^{f(x)}
    with f(x) = s . x, applies the final Hadamard layer, and returns the integer
    outcome that carries all the probability. Under the Bernstein-Vazirani
    promise the whole state collapses onto |s>, so the returned integer equals s.
    """
    N = 2 ** n
    state = np.ones((N, 1), dtype=complex) / math.sqrt(N)
    for x in range(N):
        state[x, 0] *= (-1) ** bitdot(s, x, n)
    state = hadamard_n(n) @ state
    probs = np.abs(state.flatten()) ** 2
    return int(np.argmax(probs))


# Canonical worked toy: n = 3, hidden string s = 011.


# ===========================================================================
# PART C. Figures (single sequential series fig_30_1 .. fig_30_8)
# ===========================================================================

def fig_30_1():
    """Warm-up circuit: two data lines and an ancilla through H, the oracle, and
    the still-to-be-determined completing block."""
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    apply_base_style(ax)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    black = PALETTE["black"]

    ys = {"q0": 5.0, "q1": 3.6, "anc": 1.6}
    for y in ys.values():
        ax.plot([0.8, 11.2], [y, y], color=black, lw=1.6, zorder=1)

    ax.text(0.4, ys["q0"], r"$|0\rangle$", ha="right", va="center", fontsize=13, color=black)
    ax.text(0.4, ys["q1"], r"$|0\rangle$", ha="right", va="center", fontsize=13, color=black)
    ax.text(0.4, ys["anc"], r"$|1\rangle$", ha="right", va="center", fontsize=13, color=black)

    def box(x, y, label, fill, w=0.9, h=0.9):
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h,
                                   facecolor=fill, edgecolor=black, lw=1.6, zorder=2))
        ax.text(x, y, label, ha="center", va="center", fontsize=12, color=black, zorder=3)

    # first Hadamard layer on all three lines
    for y in ys.values():
        box(2.0, y, "H", PALETTE["fill_blue"])

    # oracle B_f spanning all three lines
    ax.add_patch(plt.Rectangle((4.4, 0.8), 1.7, 5.0,
                               facecolor=PALETTE["fill_amber"], edgecolor=black, lw=1.8, zorder=2))
    ax.text(5.25, 3.3, r"$B_f$", ha="center", va="center", fontsize=15, color=black, zorder=3)

    # completing block (unknown) on the two data lines
    ax.add_patch(plt.Rectangle((7.4, 2.9), 2.2, 3.0,
                               facecolor=PALETTE["fill_green"], edgecolor=black, lw=1.8,
                               linestyle="--", zorder=2))
    ax.text(8.5, 4.4, "?", ha="center", va="center", fontsize=20, color=black, zorder=3)
    ax.text(8.5, 3.25, "to be\nfilled in", ha="center", va="center", fontsize=8.5, color=black, zorder=3)

    # ancilla goes to trash after the oracle
    ax.annotate("", xy=(10.9, ys["anc"]), xytext=(6.4, ys["anc"]),
                arrowprops=dict(arrowstyle="->", color=black, lw=1.6))
    ax.text(11.0, ys["anc"], "trash", ha="left", va="center", fontsize=10, color=black)

    ax.set_title("Searching warm-up: circuit with one gap to determine",
                 fontsize=13, color=black, pad=12)
    ax.text(6.0, 0.15,
            "How to read: input on the left, gates left to right; the dashed block is the part we solve for.",
            ha="center", va="center", fontsize=8.5, color=black)
    fig.tight_layout()
    return fig


def fig_30_2():
    """The four post-oracle states of the warm-up as a sign grid, showing they
    form an orthonormal set that a single unitary can separate."""
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    apply_base_style(ax)
    labels = ["00", "01", "10", "11"]
    M = np.hstack([m04_search_state(s) for s in labels])  # columns = states
    signs = M.real  # each entry is +/- 0.5

    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels([f"marked\n{s}" for s in labels], fontsize=9)
    ax.set_yticklabels([f"|{b}>" for b in labels], fontsize=10)
    ax.set_xlabel("which input is marked (which state we prepared)", fontsize=10, color=PALETTE["black"])
    ax.set_ylabel("basis amplitude", fontsize=10, color=PALETTE["black"])

    for col in range(4):
        for row in range(4):
            val = signs[row, col]
            fill = PALETTE["fill_pink"] if val < 0 else PALETTE["fill_blue"]
            ax.add_patch(plt.Rectangle((col - 0.5, row - 0.5), 1, 1,
                                       facecolor=fill, edgecolor=PALETTE["black"], lw=1.2))
            txt = "-1/2" if val < 0 else "+1/2"
            ax.text(col, row, txt, ha="center", va="center", fontsize=10, color=PALETTE["black"])

    ax.set_title("Four orthonormal states: only the marked input flips sign",
                 fontsize=12.5, color=PALETTE["black"], pad=10)
    ax.text(1.5, -1.15,
            "How to read: each column is one prepared state; the lone pink cell (a minus sign) sits on the marked input.",
            ha="center", va="center", fontsize=8.3, color=PALETTE["black"])
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def fig_30_3():
    """Deutsch-Jozsa circuit for a general n-bit register: Hadamard layers around
    the oracle, ancilla in |1>, measure the top register."""
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    apply_base_style(ax)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7)
    ax.axis("off")
    black = PALETTE["black"]

    ys = [5.6, 4.4, 3.2]  # three shown data lines (top register)
    y_dots = 3.85
    y_anc = 1.3
    for y in ys:
        ax.plot([0.9, 12.2], [y, y], color=black, lw=1.5)
    ax.plot([0.9, 12.2], [y_anc, y_anc], color=black, lw=1.5)
    ax.text(4.9, y_dots, r"$\vdots$", ha="center", va="center", fontsize=14, color=black)

    for i, y in enumerate(ys):
        ax.text(0.5, y, r"$|0\rangle$", ha="right", va="center", fontsize=12, color=black)
    ax.text(0.5, y_anc, r"$|1\rangle$", ha="right", va="center", fontsize=12, color=black)

    def box(x, y, label, fill, w=0.85, h=0.8):
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h,
                                   facecolor=fill, edgecolor=black, lw=1.5, zorder=2))
        ax.text(x, y, label, ha="center", va="center", fontsize=11, color=black, zorder=3)

    # first H layer on data lines and the ancilla
    for y in ys:
        box(2.1, y, "H", PALETTE["fill_blue"])
    box(2.1, y_anc, "H", PALETTE["fill_blue"])

    # oracle
    ax.add_patch(plt.Rectangle((3.9, 0.85), 1.7, 5.55,
                               facecolor=PALETTE["fill_amber"], edgecolor=black, lw=1.8, zorder=2))
    ax.text(4.75, 3.6, r"$B_f$", ha="center", va="center", fontsize=15, color=black, zorder=3)

    # second H layer on data lines only
    for y in ys:
        box(7.0, y, "H", PALETTE["fill_blue"])

    # ancilla discarded
    ax.annotate("", xy=(11.9, y_anc), xytext=(6.0, y_anc),
                arrowprops=dict(arrowstyle="->", color=black, lw=1.5))
    ax.text(12.0, y_anc, "trash", ha="left", va="center", fontsize=9.5, color=black)

    # measurements on data lines
    for y in ys:
        box(9.3, y, "M", PALETTE["fill_green"])

    ax.set_title("Deutsch-Jozsa: n query qubits, Hadamard both sides of the oracle",
                 fontsize=12.5, color=black, pad=10)
    ax.text(6.5, 0.25,
            "How to read: all-zeros on the M meters means constant; any 1 means balanced.",
            ha="center", va="center", fontsize=8.4, color=black)
    fig.tight_layout()
    return fig


def fig_30_4():
    """All-zeros probability across constant and balanced functions for several n,
    with the classical worst-case query count for contrast."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2))
    apply_base_style(ax1)
    apply_base_style(ax2)

    # Left: P(all-zero) for one constant and one balanced function at each n
    ns = [2, 3, 4, 5]
    p_const, p_bal = [], []
    for n in ns:
        p_const.append(m04_dj_all_zero_prob(m04_function_table("const1", n), n))
        p_bal.append(m04_dj_all_zero_prob(m04_function_table("balanced_parity", n), n))
    xpos = np.arange(len(ns))
    w = 0.38
    ax1.bar(xpos - w / 2, p_const, w, color=PALETTE["fill_blue"],
            edgecolor=PALETTE["black"], label="constant")
    ax1.bar(xpos + w / 2, p_bal, w, color=PALETTE["fill_pink"],
            edgecolor=PALETTE["black"], label="balanced")
    ax1.set_xticks(xpos)
    ax1.set_xticklabels([f"n={n}" for n in ns])
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("probability of all-zeros outcome", fontsize=10, color=PALETTE["black"])
    ax1.set_title("One query decides it with certainty", fontsize=11.5, color=PALETTE["black"])
    leg = ax1.legend(loc="upper center", fontsize=9)
    for t in leg.get_texts():
        t.set_color(PALETTE["black"])
    for xi, pc in zip(xpos, p_const):
        ax1.text(xi - w / 2, pc + 0.03, f"{pc:.0f}", ha="center", fontsize=9, color=PALETTE["black"])
    for xi, pb in zip(xpos, p_bal):
        ax1.text(xi + w / 2, pb + 0.03, f"{pb:.0f}", ha="center", fontsize=9, color=PALETTE["black"])

    # Right: classical worst-case deterministic queries 2^{n-1}+1 vs quantum 1
    q_classical = [2 ** (n - 1) + 1 for n in ns]
    ax2.plot(ns, q_classical, marker="o", color=PALETTE["red"], lw=2,
             markerfacecolor=PALETTE["fill_pink"], markeredgecolor=PALETTE["black"],
             label="classical worst case")
    ax2.plot(ns, [1] * len(ns), marker="s", color=PALETTE["blue"], lw=2,
             markerfacecolor=PALETTE["fill_blue"], markeredgecolor=PALETTE["black"],
             label="quantum")
    ax2.set_xticks(ns)
    ax2.set_xlabel("number of input bits n", fontsize=10, color=PALETTE["black"])
    ax2.set_ylabel("queries to be certain", fontsize=10, color=PALETTE["black"])
    ax2.set_title("Query cost for a certain answer", fontsize=11.5, color=PALETTE["black"])
    for n, q in zip(ns, q_classical):
        ax2.text(n, q + max(q_classical) * 0.03, str(q), ha="center", fontsize=9, color=PALETTE["black"])
    leg2 = ax2.legend(loc="upper left", fontsize=9)
    for t in leg2.get_texts():
        t.set_color(PALETTE["black"])

    fig.suptitle("How to read: left shows the measurement test; right shows why one quantum query is a big win.",
                 fontsize=9, color=PALETTE["black"], y=0.02)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


register_figure("fig_30_1_warmup_circuit.png", fig_30_1)
register_figure("fig_30_2_orthonormal_states.png", fig_30_2)
register_figure("fig_30_3_dj_circuit.png", fig_30_3)
register_figure("fig_30_4_all_zero_probability.png", fig_30_4)


# ===========================================================================
# PART D. Interactive widgets (each = a tested _draw_* + a thin widget_*)
# ===========================================================================

def _draw_search_pipeline(marked, guess_unitary):
    """Draw the searching warm-up: prepared state for a marked input and the
    result of applying the distinguishing unitary. If ``guess_unitary`` is False,
    the raw superposition is shown (no gate applied yet)."""
    state = m04_search_state(marked)
    labels = ["00", "01", "10", "11"]
    if guess_unitary:
        out = m04_distinguisher() @ state
        title = "After the distinguishing unitary U: one basis state stands out"
    else:
        out = state
        title = "Right after the oracle: sign flip hidden in a flat superposition"

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    apply_base_style(ax)
    amps = out.real.flatten()
    colors = [PALETTE["fill_pink"] if a < 0 else PALETTE["fill_blue"] for a in amps]
    ax.bar(range(4), amps, color=colors, edgecolor=PALETTE["black"], lw=1.4)
    ax.axhline(0, color=PALETTE["black"], lw=1)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"|{b}>" for b in labels], fontsize=11)
    ax.set_ylim(-1.15, 1.15)
    ax.set_ylabel("amplitude", fontsize=10, color=PALETTE["black"])
    ax.set_title(title, fontsize=11.5, color=PALETTE["black"])
    for i, a in enumerate(amps):
        ax.text(i, a + (0.06 if a >= 0 else -0.12), f"{a:+.2f}",
                ha="center", fontsize=9, color=PALETTE["black"])
    ax.text(1.5, -1.05, f"marked input: {marked}", ha="center", fontsize=9.5, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_search_pipeline():
    """Pick the marked input and toggle the distinguishing unitary to see one
    query recover the searched string."""
    import ipywidgets as widgets
    from IPython.display import display

    marked = widgets.ToggleButtons(options=["00", "01", "10", "11"], value="10",
                                   description="Marked:")
    apply_u = widgets.Checkbox(value=True, description="apply distinguishing U")
    out = widgets.Output()

    def render(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_search_pipeline(marked.value, apply_u.value)
            show_and_close(fig)

    marked.observe(render, "value")
    apply_u.observe(render, "value")
    render()
    display(widgets.VBox([marked, apply_u, out]))


def _draw_dj_spectrum(kind, n, seed):
    """Draw the final Deutsch-Jozsa amplitudes over all 2^n outcomes for a chosen
    function family, highlighting the all-zeros bar and stating the verdict."""
    f = m04_function_table(kind, n, seed=seed)
    N = 2 ** n
    state = np.ones((N, 1), dtype=complex) / math.sqrt(N)
    for x in range(N):
        state[x, 0] *= (-1) ** (f[x] & 1)
    state = hadamard_n(n) @ state
    amps = state.real.flatten()
    p0 = float(abs(state[0, 0]) ** 2)
    verdict = "constant" if p0 > 0.5 else "balanced"

    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    apply_base_style(ax)
    colors = [PALETTE["fill_green"]] * N
    colors[0] = PALETTE["fill_amber"]
    ax.bar(range(N), amps, color=colors, edgecolor=PALETTE["black"], lw=1.0)
    ax.axhline(0, color=PALETTE["black"], lw=1)
    ax.set_ylim(-1.15, 1.15)
    ax.set_xlabel("measurement outcome (0 .. 2^n - 1)", fontsize=10, color=PALETTE["black"])
    ax.set_ylabel("final amplitude", fontsize=10, color=PALETTE["black"])
    ax.set_title(f"n={n}, function = {kind}   ->   verdict: {verdict}",
                 fontsize=11.5, color=PALETTE["black"])
    if N <= 16:
        ax.set_xticks(range(N))
        ax.set_xticklabels([format(i, f"0{n}b") for i in range(N)], fontsize=7, rotation=90)
    ax.text(N / 2, -1.02,
            f"amber bar = all-zeros outcome; its probability = {p0:.2f}",
            ha="center", fontsize=9, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_dj_spectrum():
    """Vary n and the promised function family, and watch the all-zeros bar snap
    to full height for constant functions and vanish for balanced ones."""
    import ipywidgets as widgets
    from IPython.display import display

    kind = widgets.Dropdown(
        options=[("constant f = 0", "const0"), ("constant f = 1", "const1"),
                 ("balanced (low/high half)", "balanced_half"),
                 ("balanced (parity)", "balanced_parity"),
                 ("balanced (random)", "random_balanced")],
        value="balanced_parity", description="Function:")
    n = widgets.IntSlider(value=3, min=1, max=5, step=1, description="n:")
    seed = widgets.IntSlider(value=0, min=0, max=9, step=1, description="rand seed:")
    out = widgets.Output()

    def render(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_dj_spectrum(kind.value, n.value, seed.value)
            show_and_close(fig)

    for w in (kind, n, seed):
        w.observe(render, "value")
    render()
    display(widgets.VBox([kind, n, seed, out]))


def _draw_tamper_oracle(base_kind, n, flip_index):
    """Start from a balanced function, let the learner flip one output bit, and
    show how a single tampered value breaks the balance and shifts the all-zeros
    probability off its clean 0 or 1 value."""
    f = dict(m04_function_table(base_kind, n))
    N = 2 ** n
    clean_p0 = m04_dj_all_zero_prob(f, n)
    if 0 <= flip_index < N:
        f[flip_index] ^= 1
    p0 = m04_dj_all_zero_prob(f, n)
    ones = sum(f.values())
    if ones == 0 or ones == N:
        status = "now constant"
    elif ones == N // 2:
        status = "still balanced"
    else:
        status = f"neither ({ones} ones of {N})"

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    apply_base_style(ax)
    xs = list(range(N))
    outs = [f[x] for x in xs]
    colors = [PALETTE["fill_amber"] if x == flip_index else PALETTE["fill_blue"] for x in xs]
    ax.bar(xs, outs, color=colors, edgecolor=PALETTE["black"], lw=1.1)
    ax.set_ylim(0, 1.35)
    ax.set_yticks([0, 1])
    ax.set_xlabel("input x", fontsize=10, color=PALETTE["black"])
    ax.set_ylabel("f(x)", fontsize=10, color=PALETTE["black"])
    if N <= 16:
        ax.set_xticks(xs)
        ax.set_xticklabels([format(i, f"0{n}b") for i in xs], fontsize=7, rotation=90)
    ax.set_title(f"Tampered truth table: {status}", fontsize=11.5, color=PALETTE["black"])
    ax.text(N / 2, 1.18,
            f"clean P(all-zeros) = {clean_p0:.2f}   ->   after flip = {p0:.2f}",
            ha="center", fontsize=9.5, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_tamper_oracle():
    """Flip one output of a promised function and watch the all-zeros test lose
    its clean verdict once the promise is broken."""
    import ipywidgets as widgets
    from IPython.display import display

    base = widgets.Dropdown(
        options=[("balanced (parity)", "balanced_parity"),
                 ("balanced (low/high half)", "balanced_half"),
                 ("constant f = 0", "const0")],
        value="balanced_parity", description="Start from:")
    n = widgets.IntSlider(value=3, min=2, max=4, step=1, description="n:")
    flip = widgets.IntSlider(value=0, min=0, max=7, step=1, description="flip input #:")
    out = widgets.Output()

    def sync_max(*_):
        flip.max = 2 ** n.value - 1

    def render(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_tamper_oracle(base.value, n.value, flip.value)
            show_and_close(fig)

    n.observe(sync_max, "value")
    for w in (base, n, flip):
        w.observe(render, "value")
    sync_max()
    render()
    display(widgets.VBox([base, n, flip, out]))


# ===========================================================================
# PART E. Headless self-test (build every figure, render PNGs, exercise draws)
# ===========================================================================

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    n = 2
    f = m04_function_table("balanced_parity", n)
    U = m04_unitary_oracle(f, n, m=1)
    dim = 2 ** (n + 1)
    assert np.allclose(U.conj().T @ U, np.eye(dim))
    assert np.allclose(U @ U, np.eye(dim))

    D = m04_distinguisher()
    for s in ("00", "01", "10", "11"):
        assert dirac(D @ m04_search_state(s)) == "1|%s>" % s

    for k in (3, 4):
        assert m04_dj_verdict(m04_function_table("balanced_parity", k), k) == "balanced"
        assert m04_dj_verdict(m04_function_table("const1", k), k) == "constant"

    for k, s in ((4, 0b1011), (5, 0b10110)):
        assert m04_bv_recover(s, k) == s

    for name, builder in list(FIGURE_MAP.items()):
        if name.startswith("fig_30_"):
            plt.close(builder())

    plt.close(_draw_search_pipeline("01", True))
    plt.close(_draw_dj_spectrum("balanced_parity", 3, 0))
    plt.close(_draw_tamper_oracle("const0", 3, 0))

    print("qc_support_m30 self-test OK:",
          sum(1 for k in FIGURE_MAP if k.startswith("fig_30_")), "figures")
