"""qc_support_m31.py: figures, widgets, and toy code for Module 31.

Module 31. Simon's Algorithm.

Split out of module 30 so Simon gets a module of
its own. Begins with ``from qc_support import *`` to reuse the shared palette,
gates, tensor/Hadamard helpers and the figure registry, and so it can be tested
headless.

Figures:
  fig_31_1  Simon circuit
  fig_31_2  Simon coset structure
  fig_31_3  Simon outcome distribution

Run headless self-test:  python3 qc_support_m31.py
"""

from qc_support import *

import math
import itertools
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ===========================================================================
# TOY ROUTINES
# ===========================================================================

def _bits(x, n):
    """Return the length-n bit string of integer x, most significant bit first."""
    return format(x, f"0{n}b")


def bitdot(a, b, n):
    """Binary inner product a . b (mod 2) of two length-n integers a and b."""
    r = 0
    for i in range(n):
        r ^= ((a >> i) & 1) & ((b >> i) & 1)
    return r


def simon_function(n, s, outputs=None):
    """Build a Simon function f: {0,1}^n -> {0,1}^n hidden string s (an integer).

    Returns a list f where f[x] is the integer output on input x. The function obeys
    the promise f(x) == f(x XOR s) for every x, and if s != 0 it is exactly two-to-one.
    If s == 0 the function is a permutation (one-to-one). `outputs`, when given, is the
    ordered pool of integer output labels assigned to successive cosets; it must hold at
    least as many distinct values as there are cosets.
    """
    N = 2 ** n
    if s == 0:
        # one-to-one: a fixed, reproducible permutation (rotate the label by a constant)
        return [(x * 5 + 1) % N for x in range(N)]
    ncosets = N // 2
    if outputs is None:
        # deterministic distinct labels, skipping any that could collide accidentally
        outputs = [(3 * k + 2) % N for k in range(N)]
        # de-duplicate while preserving order, then take the first ncosets
        seen, pool = set(), []
        for v in outputs:
            if v not in seen:
                seen.add(v)
                pool.append(v)
        outputs = pool
    f = [None] * N
    it = iter(outputs)
    for x in range(N):
        if f[x] is not None:
            continue
        partner = x ^ s
        val = next(it)
        f[x] = val
        f[partner] = val
    return f


def simon_output_probs(n, f):
    """Exact measurement distribution on the first register of Simon's circuit.

    Given f (a list of integer outputs), returns a dict y_bitstring -> probability of
    measuring y after |0..0>|0..0>, Hadamards on the first register, the oracle B_f, and
    a second layer of Hadamards on the first register. Computed directly from the closed
    form amplitude (-1)^{x.y} / 2^n grouped by output value; no phase kickback.
    """
    N = 2 ** n
    probs = {}
    for y in range(N):
        amp_by_output = {}
        for x in range(N):
            z = f[x]
            amp_by_output[z] = amp_by_output.get(z, 0) + ((-1) ** bitdot(x, y, n))
        p = sum(abs(a) ** 2 for a in amp_by_output.values()) / (2 ** (2 * n))
        probs[_bits(y, n)] = float(p)
    return probs


def gf2_solve_null(rows, n):
    """Nonzero null-space vectors of a GF(2) system rows . s = 0 (each row an integer).

    Row-reduce the given equations over GF(2) and return the list of nonzero solutions s
    (as integers) consistent with every equation. For a full-rank set of n-1 independent
    rows this list has exactly one element, the recovered Simon string.
    """
    M = [r for r in rows]
    pivots = []
    row = 0
    for col in range(n - 1, -1, -1):  # columns from MSB bit position down
        bit = 1 << col
        sel = None
        for r in range(row, len(M)):
            if M[r] & bit:
                sel = r
                break
        if sel is None:
            continue
        M[row], M[sel] = M[sel], M[row]
        for r in range(len(M)):
            if r != row and (M[r] & bit):
                M[r] ^= M[row]
        pivots.append(col)
        row += 1
    free = [c for c in range(n) if c not in pivots]
    sols = []
    for combo in range(1, 2 ** len(free)):
        s = 0
        for i, c in enumerate(free):
            if (combo >> i) & 1:
                s |= (1 << c)
        # back-fill pivot bits so every equation holds
        for r in range(len(pivots)):
            col = pivots[r]
            val = 0
            for c in range(n):
                if c != col and (M[r] & (1 << c)):
                    val ^= (s >> c) & 1
            if val:
                s |= (1 << col)
            else:
                s &= ~(1 << col)
        sols.append(s)
    return sorted(set(sols))


def independence_probability(n):
    """Probability that n-1 uniform samples from {y : s.y=0} are linearly independent.

    Product_{k=1}^{n-1} (1 - 2^{-k}); the lecture's infinite-product lower bound is the
    n -> infinity limit, about 0.288788.
    """
    p = 1.0
    for k in range(1, n):
        p *= (1 - 2.0 ** (-k))
    return p


def infinite_product_bound(terms=60):
    """Product_{k=1}^{terms} (1 - 2^{-k}); converges to about 0.288788."""
    p = 1.0
    for k in range(1, terms + 1):
        p *= (1 - 2.0 ** (-k))
    return p



# The running toy example used throughout the module.
TOY_N = 3

TOY_S = 0b011

TOY_OUTPUTS = [0b100, 0b001, 0b111, 0b010]

TOY_F = simon_function(TOY_N, TOY_S, TOY_OUTPUTS)



# ===========================================================================
# FIGURES
# ===========================================================================

def fig_31_1():
    """The Simon circuit: two n-qubit registers, Hadamard sandwich around the oracle."""
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    apply_base_style(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    n = 3
    ys_top = [6.6, 5.7, 4.8]      # first register (query) qubits
    ys_bot = [3.0, 2.1, 1.2]      # second register (response) qubits

    # wires
    for y in ys_top + ys_bot:
        ax.plot([0.6, 9.4], [y, y], color=PALETTE["black"], lw=1.6, zorder=1)

    # left kets
    ax.text(0.35, sum(ys_top) / 3, r"$|0\rangle^{\otimes n}$",
            ha="right", va="center", fontsize=13, color=PALETTE["black"])
    ax.text(0.35, sum(ys_bot) / 3, r"$|0\rangle^{\otimes n}$",
            ha="right", va="center", fontsize=13, color=PALETTE["black"])

    def gate(xc, y, label, fill):
        w, h = 0.7, 0.6
        ax.add_patch(mpatches.FancyBboxPatch(
            (xc - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.02", linewidth=1.6,
            edgecolor=PALETTE["black"], facecolor=fill, zorder=3))
        ax.text(xc, y, label, ha="center", va="center",
                fontsize=12, color=PALETTE["black"], zorder=4)

    # first Hadamard layer on top register
    for y in ys_top:
        gate(1.9, y, "H", PALETTE["fill_amber"])
    # oracle box spanning both registers
    ox0, ox1 = 3.6, 5.4
    ax.add_patch(mpatches.FancyBboxPatch(
        (ox0, ys_bot[-1] - 0.55), ox1 - ox0, ys_top[0] - ys_bot[-1] + 1.1,
        boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_blue"], zorder=2))
    ax.text((ox0 + ox1) / 2, (ys_top[0] + ys_bot[-1]) / 2, r"$B_f$",
            ha="center", va="center", fontsize=16, color=PALETTE["black"], zorder=4)
    # second Hadamard layer on top register
    for y in ys_top:
        gate(6.6, y, "H", PALETTE["fill_amber"])
    # measurement on top register
    for y in ys_top:
        gate(8.4, y, "M", PALETTE["fill_green"])

    # register brackets / labels
    ax.text(9.7, sum(ys_top) / 3, "measure\nfirst register",
            ha="left", va="center", fontsize=9.5, color=PALETTE["black"])
    ax.text(9.7, sum(ys_bot) / 3, "response\nregister",
            ha="left", va="center", fontsize=9.5, color=PALETTE["black"])

    ax.set_title("Simon's circuit: Hadamards, oracle, Hadamards, measure",
                 fontsize=13, color=PALETTE["black"])
    ax.text(5.0, 0.2,
            "How to read: read left to right. Amber H = Hadamard, blue box = the oracle "
            r"$B_f|x\rangle|y\rangle=|x\rangle|y\oplus f(x)\rangle$, green M = measurement.",
            ha="center", va="center", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_31_2():
    """Coset (pairing) structure of a two-to-one Simon function, n=3, s=011."""
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    apply_base_style(ax)
    n = TOY_N
    N = 2 ** n
    f = TOY_F
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, N + 0.5)
    ax.axis("off")

    # list inputs on the left, outputs on the right, join partners
    xin, xout = 2.2, 7.8
    ypos = {x: N - 1 - x for x in range(N)}
    # color each coset (pair) with a cycling fill
    cosets = []
    done = set()
    for x in range(N):
        if x in done:
            continue
        p = x ^ TOY_S
        cosets.append((x, p))
        done.add(x)
        done.add(p)
    coset_color = {}
    for i, (a, b) in enumerate(cosets):
        c = FILL_COLORS[i % len(FILL_COLORS)]
        coset_color[a] = c
        coset_color[b] = c

    for x in range(N):
        y = ypos[x]
        ax.add_patch(mpatches.FancyBboxPatch(
            (xin - 0.9, y - 0.28), 1.8, 0.56, boxstyle="round,pad=0.02",
            linewidth=1.4, edgecolor=PALETTE["black"],
            facecolor=coset_color[x], zorder=3))
        ax.text(xin, y, _bits(x, n), ha="center", va="center",
                fontsize=11, color=PALETTE["black"], zorder=4)

    # outputs (distinct labels) placed by first-seen order
    out_y = {}
    slot = 0
    for x in range(N):
        z = f[x]
        if z not in out_y:
            out_y[z] = N - 1 - slot * (N / len(cosets)) - (N / len(cosets)) / 2 + 0.5
            slot += 1
    for z, yv in out_y.items():
        ax.add_patch(mpatches.FancyBboxPatch(
            (xout - 0.9, yv - 0.28), 1.8, 0.56, boxstyle="round,pad=0.02",
            linewidth=1.4, edgecolor=PALETTE["black"],
            facecolor=PALETTE["white"], zorder=3))
        ax.text(xout, yv, _bits(z, n), ha="center", va="center",
                fontsize=11, color=PALETTE["black"], zorder=4)

    for x in range(N):
        z = f[x]
        ax.plot([xin + 0.9, xout - 0.9], [ypos[x], out_y[z]],
                color=coset_color[x], lw=2.0, zorder=2)

    ax.text(xin, N + 0.1, "input x", ha="center", fontsize=11,
            color=PALETTE["black"])
    ax.text(xout, N + 0.1, "output f(x)", ha="center", fontsize=11,
            color=PALETTE["black"])
    ax.set_title("Two-to-one structure of a Simon function (n=3, s=011)",
                 fontsize=13, color=PALETTE["black"])
    ax.text(5.0, -0.35,
            "How to read: same-color inputs are a pair whose XOR is s=011; both map to "
            "one shared output.",
            ha="center", va="center", fontsize=8.8, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_31_3():
    """Measurement distribution over y for the toy oracle; bars split by s.y parity."""
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    apply_base_style(ax)
    n = TOY_N
    probs = simon_output_probs(n, TOY_F)
    labels = sorted(probs)
    vals = [probs[l] for l in labels]
    parity = [bitdot(int(l, 2), TOY_S, n) for l in labels]
    colors = [PALETTE["fill_green"] if p == 0 else PALETTE["fill_pink"] for p in parity]
    xs = range(len(labels))
    ax.bar(xs, vals, color=colors, edgecolor=PALETTE["black"], linewidth=1.2)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, rotation=0, fontsize=10, color=PALETTE["black"])
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.set_xlabel("measured string y", color=PALETTE["black"])
    ax.set_ylim(0, max(vals) * 1.35 + 0.02)
    # theoretical level line 2^{-(n-1)}
    lvl = 2.0 ** (-(n - 1))
    ax.axhline(lvl, color=PALETTE["black"], linestyle="--", linewidth=1.2)
    ax.text(len(labels) - 0.5, lvl + 0.01, r"$2^{-(n-1)}$",
            ha="right", va="bottom", fontsize=10, color=PALETTE["black"])
    green = mpatches.Patch(facecolor=PALETTE["fill_green"], edgecolor=PALETTE["black"],
                           label="s.y = 0 (allowed)")
    pink = mpatches.Patch(facecolor=PALETTE["fill_pink"], edgecolor=PALETTE["black"],
                          label="s.y = 1 (forbidden)")
    ax.legend(handles=[green, pink], loc="upper right", fontsize=9)
    ax.set_title("Simon measurement outcomes: only y with s.y=0 appear (n=3, s=011)",
                 fontsize=12, color=PALETTE["black"])
    fig.tight_layout()
    return fig


register_figure("fig_31_1_simon_circuit.png", fig_31_1)
register_figure("fig_31_2_coset_structure.png", fig_31_2)
register_figure("fig_31_3_outcome_distribution.png", fig_31_3)


# ===========================================================================
# WIDGETS
# ===========================================================================

def _draw_simon_promise(s_str, x_str):
    """Show, for a chosen hidden string s and input x, the partner x XOR s and that both
    share one output. Returns a Figure. Illustrates the Simon promise f(x)=f(x XOR s)."""
    n = len(s_str)
    s = int(s_str, 2)
    x = int(x_str, 2)
    N = 2 ** n
    f = simon_function(n, s) if s != 0 else simon_function(n, 0)
    partner = x ^ s
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    apply_base_style(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def box(xc, yc, txt, fill):
        ax.add_patch(mpatches.FancyBboxPatch(
            (xc - 1.0, yc - 0.45), 2.0, 0.9, boxstyle="round,pad=0.02",
            linewidth=1.6, edgecolor=PALETTE["black"], facecolor=fill, zorder=3))
        ax.text(xc, yc, txt, ha="center", va="center", fontsize=12,
                color=PALETTE["black"], zorder=4)

    box(2.0, 3.6, f"x = {_bits(x, n)}", PALETTE["fill_amber"])
    box(2.0, 1.4, f"x XOR s = {_bits(partner, n)}", PALETTE["fill_pink"])
    box(8.0, 2.5, f"f = {_bits(f[x], n)}", PALETTE["fill_green"])
    ax.plot([3.0, 7.0], [3.6, 2.5], color=PALETTE["black"], lw=2.0, zorder=2)
    ax.plot([3.0, 7.0], [1.4, 2.5], color=PALETTE["black"], lw=2.0, zorder=2)

    same = (f[x] == f[partner])
    note = "same output: promise holds" if same else "MISMATCH"
    if s == 0:
        note = "s = 0: f is one-to-one, x is its own partner"
    ax.set_title(f"Simon promise for s = {_bits(s, n)}   ({note})",
                 fontsize=12, color=PALETTE["black"])
    ax.text(5.0, 0.2,
            "Change x: the amber input and its pink partner x XOR s always land on the "
            "same green output.",
            ha="center", va="center", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_simon_promise():
    """Interactive: pick a hidden string s and an input x; watch x and x XOR s collide."""
    import ipywidgets as W
    from IPython.display import display

    s_dd = W.Dropdown(options=["000", "011", "101", "110", "111"],
                      value="011", description="s:")
    x_dd = W.Dropdown(options=[format(i, "03b") for i in range(8)],
                      value="001", description="x:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_simon_promise(s_dd.value, x_dd.value)
            show_and_close(fig)

    s_dd.observe(update, "value")
    x_dd.observe(update, "value")
    update()
    display(W.VBox([W.HBox([s_dd, x_dd]), out]))


def _draw_outcome_distribution(s_str):
    """Recompute and plot the exact Simon measurement distribution for a chosen s.
    Bars are green when s.y=0 (allowed) and pink when s.y=1 (suppressed to zero)."""
    n = len(s_str)
    s = int(s_str, 2)
    f = simon_function(n, s)
    probs = simon_output_probs(n, f)
    labels = sorted(probs)
    vals = [probs[l] for l in labels]
    parity = [bitdot(int(l, 2), s, n) for l in labels]
    colors = [PALETTE["fill_green"] if p == 0 else PALETTE["fill_pink"] for p in parity]

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    apply_base_style(ax)
    ax.bar(range(len(labels)), vals, color=colors,
           edgecolor=PALETTE["black"], linewidth=1.1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9, color=PALETTE["black"])
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.set_xlabel("measured y", color=PALETTE["black"])
    nallowed = sum(1 for p in parity if p == 0)
    ax.set_ylim(0, (max(vals) if vals else 1) * 1.3 + 0.02)
    kind = "one-to-one (s=0): uniform over all y" if s == 0 else \
        f"{nallowed} strings with s.y=0 share the weight"
    ax.set_title(f"Outcome distribution, s = {_bits(s, n)}  ({kind})",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0.5, -0.28,
            "Green bars satisfy s.y=0 and each carry probability 2^-(n-1); pink bars are "
            "exactly zero.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_outcome_distribution():
    """Interactive: change the hidden string s and watch which y-outcomes survive."""
    import ipywidgets as W
    from IPython.display import display

    s_dd = W.Dropdown(options=["000", "001", "011", "101", "110", "111"],
                      value="011", description="s:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_outcome_distribution(s_dd.value)
            show_and_close(fig)

    s_dd.observe(update, "value")
    update()
    display(W.VBox([s_dd, out]))


def _draw_gf2_solver(s_str, y_choices):
    """Show a GF(2) linear system built from sampled y's and its recovered solution.
    y_choices is a list of bit strings; each contributes a row s.y=0. Illustrates
    recovering s once the sampled rows are independent."""
    n = len(s_str)
    s = int(s_str, 2)
    rows = [int(y, 2) for y in y_choices]
    # rank over GF(2)
    M = [r for r in rows]
    rank = 0
    tmp = [r for r in M]
    for col in range(n - 1, -1, -1):
        bit = 1 << col
        sel = None
        for r in range(rank, len(tmp)):
            if tmp[r] & bit:
                sel = r
                break
        if sel is None:
            continue
        tmp[rank], tmp[sel] = tmp[sel], tmp[rank]
        for r in range(len(tmp)):
            if r != rank and (tmp[r] & bit):
                tmp[r] ^= tmp[rank]
        rank += 1
    sols = gf2_solve_null(rows, n)
    nonzero = [v for v in sols if v != 0]

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    apply_base_style(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    lines = [f"hidden string s = {_bits(s, n)}", "", "sampled equations (each  y . s = 0):"]
    for y in y_choices:
        chk = "ok" if bitdot(int(y, 2), s, n) == 0 else "BAD"
        lines.append(f"   {y} . s = 0     [{chk}]")
    lines.append("")
    lines.append(f"rank over GF(2): {rank}   (need {n - 1} independent rows)")
    if rank >= n - 1 and len(nonzero) == 1:
        rec = _bits(nonzero[0], n)
        verdict = f"unique nonzero solution recovered: s = {rec}"
    elif rank < n - 1:
        verdict = "rows not independent yet: many solutions, s undetermined"
    else:
        verdict = "solutions: " + ", ".join(_bits(v, n) for v in nonzero)
    lines.append(verdict)

    ax.text(0.4, 9.4, "\n".join(lines), ha="left", va="top",
            fontsize=11, family="monospace", color=PALETTE["black"])
    ok = (rank >= n - 1 and len(nonzero) == 1 and nonzero[0] == s)
    fill = PALETTE["fill_green"] if ok else PALETTE["fill_amber"]
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.3, 0.4), 9.4, 1.1, boxstyle="round,pad=0.02", linewidth=1.5,
        edgecolor=PALETTE["black"], facecolor=fill, zorder=1))
    banner = "recovered s equals the true hidden string" if ok else \
        "add another independent y to pin down s"
    ax.text(5.0, 0.95, banner, ha="center", va="center",
            fontsize=10, color=PALETTE["black"], zorder=2)
    ax.set_title("Solving the GF(2) system to recover s",
                 fontsize=12, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_gf2_solver():
    """Interactive: pick sampled y's (each satisfies s.y=0) and solve for s over GF(2).
    Watch the system stay ambiguous until the chosen rows are independent."""
    import ipywidgets as W
    from IPython.display import display

    s_str = "011"
    n = len(s_str)
    s = int(s_str, 2)
    allowed = [format(i, f"0{n}b") for i in range(2 ** n)
               if bitdot(i, s, n) == 0 and i != 0]
    y1 = W.Dropdown(options=allowed, value=allowed[0], description="y1:")
    y2 = W.Dropdown(options=allowed, value=allowed[min(1, len(allowed) - 1)],
                    description="y2:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_gf2_solver(s_str, [y1.value, y2.value])
            show_and_close(fig)

    y1.observe(update, "value")
    y2.observe(update, "value")
    update()
    display(W.VBox([W.HBox([y1, y2]), out]))


def _draw_success_probability(n, rounds):
    """Plot the failure probability of Simon's outer loop against the number of rounds.
    One round of n-1 samples succeeds with probability p_ind(n); `rounds` independent
    rounds fail with (1 - p_ind)^rounds. Illustrates the O(n) query, high-confidence
    guarantee."""
    p = independence_probability(n)
    rs = np.arange(1, rounds + 1)
    fail = (1 - p) ** rs
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    apply_base_style(ax)
    ax.semilogy(rs, fail, marker="o", color=PALETTE["purple"], lw=2.2, markersize=5)
    ax.set_xlabel("number of rounds (each round = n-1 samples)", color=PALETTE["black"])
    ax.set_ylabel("probability all rounds fail (log scale)", color=PALETTE["black"])
    ax.set_xticks(rs)
    ax.grid(True, which="both", axis="y", color=PALETTE["black"], alpha=0.15)
    ax.axhline(1e-3, color=PALETTE["black"], linestyle="--", linewidth=1.1)
    ax.text(rounds, 1.1e-3, "1 in 1000", ha="right", va="bottom",
            fontsize=9, color=PALETTE["black"])
    ax.set_title(f"Failure probability falls geometrically (n={n}, "
                 f"per-round success p={p:.3f})",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0.5, -0.30,
            "How to read: more rounds means the whole procedure almost never fails, at "
            "only O(n) queries each.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_success_probability():
    """Interactive: vary n and the number of rounds; watch the failure probability drop."""
    import ipywidgets as W
    from IPython.display import display

    n_sl = W.IntSlider(value=4, min=2, max=8, step=1, description="n:")
    r_sl = W.IntSlider(value=8, min=1, max=20, step=1, description="rounds:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_success_probability(n_sl.value, r_sl.value)
            show_and_close(fig)

    n_sl.observe(update, "value")
    r_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([n_sl, r_sl]), out]))



if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    assert simon_output_probs(TOY_N, TOY_F)
    assert bitdot(TOY_S, TOY_S, TOY_N) == 0
    for name, builder in list(FIGURE_MAP.items()):
        if name.startswith("fig_31_"):
            plt.close(builder())
    plt.close(_draw_simon_promise("011", "101"))
    plt.close(_draw_outcome_distribution("011"))
    plt.close(_draw_success_probability(3, 4))
    print("qc_support_m31 self-test OK:",
          sum(1 for k in FIGURE_MAP if k.startswith("fig_31_")), "figures")
