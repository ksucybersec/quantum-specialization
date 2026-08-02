"""qc_support_m37.py: figures, widgets, and toy code for Module 37.

Module 37. Three-Qubit Search and Multi-Controlled Gates.

Begins with ``from qc_support import *`` for the shared palette, gates and
figure registry. Reuses nothing from ``qc_support_m36``: per ``lib/README.md``
each module library is self-contained, and the few shared helpers below are
deliberately copied rather than imported across module libraries.

Bit order is BIG-endian: qubit 0 is the leftmost character of a basis label.

Register layout for the seven-qubit circuit (the work qubit is analysed
separately, in the C^3(X) figures):

    qubits 0,1,2   index register
    qubits 3,4,5   database register
    qubit  6       marking qubit

Figures:
  fig_37_1  the three-qubit search circuit with a work qubit
  fig_37_2  the three-qubit Grover operator and its phase gate
  fig_37_3  C^3(X) built from Toffolis and one work qubit
  fig_37_4  success probability against the number of Grover iterations
  fig_37_5  the measured index distribution for the Table II search
  fig_37_6  how the database circuit's gate count grows with n

Run headless self-test:  python3 qc_support_m37.py
"""

from qc_support import *

import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter


# ===========================================================================
# TOY ROUTINES
# ===========================================================================

def _bits(x, n):
    """Return the length-n bit string of integer x, most significant bit first."""
    return format(x, f"0{n}b")


def controlled_op(nqubits, gate, target, controls=(), ctrl_vals=None):
    """Matrix for a one-qubit `gate` on `target`, controlled on `controls`
    taking the values in `ctrl_vals` (default all ones). Big-endian."""
    if ctrl_vals is None:
        ctrl_vals = (1,) * len(controls)
    N = 2 ** nqubits
    M = np.zeros((N, N), dtype=complex)
    for col in range(N):
        bits = [(col >> (nqubits - 1 - i)) & 1 for i in range(nqubits)]
        if all(bits[c] == v for c, v in zip(controls, ctrl_vals)):
            for out_bit in (0, 1):
                amp = gate[out_bit, bits[target]]
                if amp == 0:
                    continue
                nb = list(bits)
                nb[target] = out_bit
                row = sum(b << (nqubits - 1 - i) for i, b in enumerate(nb))
                M[row, col] += amp
        else:
            M[col, col] += 1.0
    return M


def layer(nqubits, gate, targets):
    """Product of a one-qubit `gate` applied independently to each of `targets`."""
    M = np.eye(2 ** nqubits, dtype=complex)
    for t in targets:
        M = controlled_op(nqubits, gate, t) @ M
    return M


# --------------------------------------------------------------------------
# The database of Table II
# --------------------------------------------------------------------------

TABLE_II = {0b000: 0b100, 0b001: 0b011, 0b010: 0b000, 0b011: 0b011,
            0b100: 0b001, 0b101: 0b000, 0b110: 0b010, 0b111: 0b011}
COLOR_NAME3 = {0b100: "yellow", 0b011: "red", 0b000: "blue",
               0b001: "green", 0b010: "orange"}
CODE_OF3 = {v: k for k, v in COLOR_NAME3.items()}


def color_multiplicities(table=None):
    """How many indexes carry each color-code -- the number of targets M."""
    table = TABLE_II if table is None else table
    return {COLOR_NAME3.get(c, _bits(c, 3)): k
            for c, k in sorted(Counter(table.values()).items())}


def targets_for(desired_code, table=None):
    """Every index whose record carries `desired_code`."""
    table = TABLE_II if table is None else table
    return [i for i in sorted(table) if table[i] == desired_code]


# --------------------------------------------------------------------------
# The seven-qubit circuit
# --------------------------------------------------------------------------

def database_circuit3(table=None):
    """The three-qubit database circuit as a 128x128 matrix: one controlled load
    per record, writing that record's 3-bit color-code into qubits 3,4,5."""
    table = TABLE_II if table is None else table
    M = np.eye(128, dtype=complex)
    for idx in range(8):
        code = table[idx]
        cv = tuple((idx >> (2 - i)) & 1 for i in range(3))
        for b in range(3):
            if (code >> (2 - b)) & 1:
                M = controlled_op(7, X, 3 + b, controls=(0, 1, 2), ctrl_vals=cv) @ M
    return M


def marking_gate3(desired_code):
    """A C^3(X) on the marking qubit, controlled on the DATABASE register
    holding `desired_code`."""
    cv = tuple((desired_code >> (2 - i)) & 1 for i in range(3))
    return controlled_op(7, X, 6, controls=(3, 4, 5), ctrl_vals=cv)


def diffusion(nindex):
    """The operator 2|s><s| - I on `nindex` qubits, |s> the uniform superposition."""
    N = 2 ** nindex
    s = np.ones((N, 1), dtype=complex) / math.sqrt(N)
    return 2 * (s @ s.conj().T) - np.eye(N, dtype=complex)


def phase_gate3():
    """2|000><000| - I on the three index qubits, as an 8x8 matrix."""
    k = np.zeros((8, 1), dtype=complex)
    k[0, 0] = 1.0
    return 2 * (k @ k.conj().T) - np.eye(8, dtype=complex)


def phase_gate3_circuit():
    """The Fig. 7(c) implementation: X on all three wires, H on the last one, a
    Toffoli onto it, H again, X on all three.

    As in module 36 this comes out as MINUS the matrix it is supposed to be --
    a global phase, and therefore harmless.
    """
    seq = ([controlled_op(3, X, i) for i in range(3)]
           + [controlled_op(3, H, 2),
              controlled_op(3, X, 2, controls=(0, 1)),
              controlled_op(3, H, 2)]
           + [controlled_op(3, X, i) for i in range(3)])
    M = np.eye(8, dtype=complex)
    for g in seq:
        M = g @ M
    return M


def search3(desired_code, iterations=2, table=None):
    """Run the seven-qubit algorithm for `iterations` Grover operators and
    return the index-register distribution."""
    psi = ket("0" * 6 + "1")
    psi = layer(7, H, [0, 1, 2, 6]) @ psi
    db = database_circuit3(table)
    oracle = db @ marking_gate3(desired_code) @ db
    grover = np.kron(diffusion(3), np.eye(16))
    for _ in range(iterations):
        psi = grover @ oracle @ psi
    p = np.abs(np.asarray(psi).ravel()) ** 2
    return {_bits(i, 3): float(p[i * 16:(i + 1) * 16].sum()) for i in range(8)}


def hit_probability(desired_code, iterations=2, table=None):
    """Total probability of measuring ANY index that carries `desired_code`."""
    probs = search3(desired_code, iterations, table)
    return sum(probs[_bits(t, 3)] for t in targets_for(desired_code, table))


# --------------------------------------------------------------------------
# How many iterations
# --------------------------------------------------------------------------

def rotation_angle(nrecords, ntargets):
    """The half-angle theta with sin(theta) = sqrt(M/N)."""
    return math.asin(math.sqrt(ntargets / nrecords))


def success_probability(nrecords, ntargets, iterations):
    """The textbook prediction sin^2((2k+1) theta) for the total weight on the
    target subspace after `iterations` Grover operators."""
    th = rotation_angle(nrecords, ntargets)
    return math.sin((2 * iterations + 1) * th) ** 2


def optimal_iterations(nrecords, ntargets):
    """The smallest iteration count that maximizes the success probability,
    floor(pi / (4 theta)). For N = 8 this gives 2 targets -> 1, 1 target -> 2."""
    return int(math.floor(math.pi / (4 * rotation_angle(nrecords, ntargets))))


def iteration_table(nrecords=8, kmax=4):
    """Success probability for every M and every k up to `kmax` -- the table
    section 37.4 quotes."""
    return {M: [round(success_probability(nrecords, M, k), 6) for k in range(kmax + 1)]
            for M in range(1, nrecords)}


# --------------------------------------------------------------------------
# Multi-controlled gates
# --------------------------------------------------------------------------

def c3x_exact():
    """C^3(X) on five wires (controls 0,1,2; work 3 unused; target 4), as the
    ideal matrix to compare a decomposition against."""
    return controlled_op(5, X, 4, controls=(0, 1, 2))


def c3x_from_toffolis(uncompute=True):
    """The Fig. 8 decomposition: Toffoli(0,1 -> work), Toffoli(2,work -> target),
    then Toffoli(0,1 -> work) again to clean the work qubit.

    Pass ``uncompute=False`` to drop the third gate and see the work qubit left
    dirty -- entangled with the controls, which is exactly what section 37.2.1
    warns about.
    """
    seq = [controlled_op(5, X, 3, controls=(0, 1)),
           controlled_op(5, X, 4, controls=(2, 3))]
    if uncompute:
        seq.append(controlled_op(5, X, 3, controls=(0, 1)))
    M = np.eye(32, dtype=complex)
    for g in seq:
        M = g @ M
    return M


def work_qubit_report(uncompute=True):
    """For every input with the work qubit starting in |0>, record the output
    basis state and whether the work qubit came back to |0>.

    Returns (acts_as_c3x, work_always_clean, dirty_inputs).
    """
    M = c3x_from_toffolis(uncompute)
    acts, clean, dirty = True, True, []
    for c0 in (0, 1):
        for c1 in (0, 1):
            for c2 in (0, 1):
                for t in (0, 1):
                    lab = f"{c0}{c1}{c2}0{t}"
                    out = M @ ket(lab)
                    j = int(np.argmax(np.abs(np.asarray(out).ravel())))
                    ob = _bits(j, 5)
                    want_t = t ^ (c0 & c1 & c2)
                    acts &= (ob[:3] == lab[:3] and ob[4] == str(want_t))
                    if ob[3] != "0":
                        clean = False
                        dirty.append(lab)
    return acts, clean, dirty


def toffoli_count(ncontrols):
    """Toffolis needed for a C^n(X) using n-2 clean work qubits: 2n-3."""
    if ncontrols < 2:
        raise ValueError("use a CNOT for one control")
    if ncontrols == 2:
        return 1
    return 2 * ncontrols - 3


def table_gate_count(table=None, nindex=3):
    """(loads, toffolis) for the ACTUAL table: one controlled load per set bit of
    each record's color-code, each load a C^n(X) built from Toffolis."""
    table = TABLE_II if table is None else table
    loads = sum(bin(c).count("1") for c in table.values())
    return loads, loads * toffoli_count(nindex)


def database_gate_counts(nindex):
    """(loads, toffolis) for a database circuit on `nindex` index qubits, on the
    worst case where every record's color-code has all its bits set."""
    loads = (2 ** nindex) * nindex
    return loads, loads * toffoli_count(nindex)


# ===========================================================================
# FIGURES
# ===========================================================================

def _wire(ax, y, x0, x1):
    ax.plot([x0, x1], [y, y], color=PALETTE["black"], lw=1.5, zorder=1)


def _gate(ax, xc, y, label, fill, w=0.6, h=0.52, fs=10.5):
    ax.add_patch(mpatches.FancyBboxPatch(
        (xc - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02",
        linewidth=1.5, edgecolor=PALETTE["black"], facecolor=fill, zorder=3))
    ax.text(xc, y, label, ha="center", va="center", fontsize=fs,
            color=PALETTE["black"], zorder=4)


def _control(ax, xc, y, filled=True):
    ax.add_patch(plt.Circle((xc, y), 0.09, facecolor=(PALETTE["black"] if filled
                                                      else PALETTE["white"]),
                            edgecolor=PALETTE["black"], lw=1.4, zorder=4))


def _xtarget(ax, xc, y, r=0.15):
    ax.add_patch(plt.Circle((xc, y), r, facecolor=PALETTE["white"],
                            edgecolor=PALETTE["black"], lw=1.4, zorder=4))
    ax.plot([xc - r, xc + r], [y, y], color=PALETTE["black"], lw=1.3, zorder=5)
    ax.plot([xc, xc], [y - r, y + r], color=PALETTE["black"], lw=1.3, zorder=5)


def fig_37_1():
    """The three-qubit search circuit: seven wires plus a work qubit, two Grovers."""
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    apply_base_style(ax)
    ax.axis("off")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 8.4)
    ys = [7.6, 7.0, 6.4, 5.2, 4.6, 4.0, 2.6, 1.4]
    labels = [r"$|0\rangle$"] * 6 + [r"$|1\rangle$", r"$|0\rangle$"]
    for y in ys:
        _wire(ax, y, 1.5, 10.4)
    for y, k in zip(ys, labels):
        ax.text(1.4, y, k, ha="right", va="center", fontsize=10.5)
    ax.text(0.55, 7.0, "index", ha="center", va="center", fontsize=9)
    ax.text(0.55, 4.6, "database", ha="center", va="center", fontsize=9)
    ax.text(0.55, 2.6, "marking", ha="center", va="center", fontsize=9)
    ax.text(0.55, 1.4, "work", ha="center", va="center", fontsize=9)
    for y in ys[:3] + [ys[6]]:
        _gate(ax, 2.6, y, "H", PALETTE["fill_amber"])
    for x0 in (3.7, 6.2):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x0, 1.0), 2.1, 7.0, boxstyle="round,pad=0.02", linewidth=1.8,
            edgecolor=PALETTE["black"], facecolor=PALETTE["fill_blue"], zorder=2))
        ax.text(x0 + 1.05, 4.5, "Grover", ha="center", va="center",
                fontsize=12, zorder=4)
    for y in ys[:3]:
        _gate(ax, 9.3, y, "M", PALETTE["fill_green"])
    ax.set_title("Three-qubit search: the Grover operator runs twice",
                 fontsize=12.5, color=PALETTE["black"])
    ax.text(5.5, 0.35,
            "How to read: the work qubit carries no data. It exists so that a "
            r"$C^3(X)$ can be built out of ordinary Toffolis, and it must be returned to "
            r"$|0\rangle$ before it is reused.",
            ha="center", va="center", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_37_2():
    """The three-qubit Grover operator and the three-qubit phase gate."""
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 6.2))
    for ax in axes:
        apply_base_style(ax)
        ax.axis("off")
        ax.set_xlim(0, 11)

    ax = axes[0]
    ax.set_ylim(0, 5.2)
    ys = [4.6, 4.1, 3.6, 2.7, 2.2, 1.7, 0.7]
    for y in ys:
        _wire(ax, y, 2.0, 10.4)
    ax.text(1.0, 2.6, "Grover  =", ha="center", va="center", fontsize=12.5)
    ax.add_patch(mpatches.FancyBboxPatch(
        (2.3, 0.35), 1.5, 4.6, boxstyle="round,pad=0.02", linewidth=1.7,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_pink"], zorder=2))
    ax.text(3.05, 2.6, "oracle", ha="center", va="center", fontsize=10.5, zorder=4)
    for y in ys[:3]:
        _gate(ax, 4.9, y, "H", PALETTE["fill_amber"])
    ax.add_patch(mpatches.FancyBboxPatch(
        (5.8, 3.3), 1.6, 1.7, boxstyle="round,pad=0.02", linewidth=1.7,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_purple"], zorder=2))
    ax.text(6.6, 4.15, "phase", ha="center", va="center", fontsize=10.5, zorder=4)
    for y in ys[:3]:
        _gate(ax, 8.4, y, "H", PALETTE["fill_amber"])
    ax.set_title("(b)  Same shape as two-qubit search, one wire wider",
                 fontsize=11.5, color=PALETTE["black"], loc="left")

    ax = axes[1]
    ax.set_ylim(0, 4.0)
    ys = [3.2, 2.4, 1.4]
    for y in ys:
        _wire(ax, y, 2.0, 10.4)
    ax.text(1.0, 2.3, "phase  =", ha="center", va="center", fontsize=12.5)
    for y in ys:
        _gate(ax, 2.9, y, "X", PALETTE["fill_green"])
    _gate(ax, 4.2, ys[2], "H", PALETTE["fill_amber"])
    _control(ax, 5.6, ys[0])
    _control(ax, 5.6, ys[1])
    _xtarget(ax, 5.6, ys[2])
    ax.plot([5.6, 5.6], [ys[2], ys[0]], color=PALETTE["black"], lw=1.5, zorder=3)
    _gate(ax, 7.0, ys[2], "H", PALETTE["fill_amber"])
    for y in ys:
        _gate(ax, 8.3, y, "X", PALETTE["fill_green"])
    ax.set_title("(c)  The three-qubit phase gate: one Toffoli where the "
                 "two-qubit version had a CNOT",
                 fontsize=11.5, color=PALETTE["black"], loc="left")
    ax.text(5.5, 0.35,
            "How to read: H before and after turns the Toffoli's X into a Z, so the "
            r"sandwich flips the sign of $|111\rangle$; the outer X gates move that "
            r"sign onto $|000\rangle$.",
            ha="center", va="center", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_37_3():
    """C^3(X) built from three Toffolis and one work qubit."""
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    apply_base_style(ax)
    ax.axis("off")
    ax.set_xlim(0.8, 10.2)
    ax.set_ylim(-0.2, 5.4)
    ax.set_aspect("equal", adjustable="box")
    ys = [4.8, 4.0, 3.2, 1.9, 0.6]
    names = [r"$c_0$", r"$c_1$", r"$c_2$", "work", "target"]
    for y in ys:
        _wire(ax, y, 2.6, 9.4)
    for y, nm in zip(ys, names):
        ax.text(2.5, y, nm, ha="right", va="center", fontsize=10)
    ax.text(1.3, 1.9, r"$|0\rangle$", ha="center", va="center", fontsize=11)
    ax.text(9.6, 1.9, r"$|0\rangle$", ha="left", va="center", fontsize=11)

    for xc in (3.8, 8.2):
        _control(ax, xc, ys[0])
        _control(ax, xc, ys[1])
        _xtarget(ax, xc, ys[3])
        ax.plot([xc, xc], [ys[3], ys[0]], color=PALETTE["black"], lw=1.5, zorder=3)
    _control(ax, 6.0, ys[2])
    _control(ax, 6.0, ys[3])
    _xtarget(ax, 6.0, ys[4])
    ax.plot([6.0, 6.0], [ys[4], ys[2]], color=PALETTE["black"], lw=1.5, zorder=3)

    ax.set_title(r"$C^3(X)$ from three Toffolis and one borrowed work qubit",
                 fontsize=12.5, color=PALETTE["black"])
    fig.text(0.5, 0.01,
             "How to read: the first Toffoli writes the AND of two controls onto the "
             "work qubit; the second uses it as a third control; the third erases it. "
             "Drop the third and the work qubit stays entangled with the controls.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def fig_37_4():
    """Success probability against iteration count for one, two and three targets."""
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    apply_base_style(ax)
    ks = np.linspace(0, 4.4, 400)
    for i, M in enumerate((1, 2, 3)):
        th = rotation_angle(8, M)
        ax.plot(ks, np.sin((2 * ks + 1) * th) ** 2, color=LINE_COLORS[i], lw=2.0,
                label=f"M = {M} target" + ("s" if M > 1 else ""))
        kk = list(range(5))
        ax.plot(kk, [success_probability(8, M, k) for k in kk], "o",
                color=LINE_COLORS[i], markersize=7, markeredgecolor=PALETTE["black"])
        kb = optimal_iterations(8, M)
        ax.annotate(f"{success_probability(8, M, kb):.3f}",
                    (kb, success_probability(8, M, kb)),
                    textcoords="offset points", xytext=(6, 8), fontsize=9,
                    color=PALETTE["black"])
    ax.set_xlabel("Grover iterations $k$", color=PALETTE["black"])
    ax.set_ylabel("probability of a target", color=PALETTE["black"])
    ax.set_ylim(0, 1.15)
    ax.set_xticks(range(5))
    ax.legend(fontsize=9)
    ax.set_title("Eight records: more iterations is not better",
                 fontsize=12.5, color=PALETTE["black"])
    ax.text(0.5, -0.26,
            "Dots are whole numbers of iterations, the only ones a circuit can run. "
            "Past the peak the rotation overshoots and the probability falls again.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.6,
            color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_37_5():
    """Measured index distribution for the Table II search, at k = 1 and k = 2."""
    desired = CODE_OF3["orange"]
    tg = [_bits(t, 3) for t in targets_for(desired)]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, k in zip(axes, (1, 2)):
        apply_base_style(ax)
        probs = search3(desired, k)
        labels = sorted(probs)
        vals = [probs[l] for l in labels]
        colors = [PALETTE["fill_green"] if l in tg else PALETTE["fill_blue"]
                  for l in labels]
        ax.bar(range(8), vals, color=colors, edgecolor=PALETTE["black"], linewidth=1.1)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(8))
        ax.set_xticklabels(labels, fontsize=9, rotation=90, color=PALETTE["black"])
        ax.set_ylim(0, 1.15)
        ax.set_xlabel("measured index", color=PALETTE["black"])
        ax.set_title(f"$k = {k}$", fontsize=11, color=PALETTE["black"])
    axes[0].set_ylabel("probability", color=PALETTE["black"])
    fig.suptitle("Searching Table II for orange-010, whose only index is 110",
                 fontsize=12.5, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: unlike two-qubit search this never reaches certainty. The "
             "second iteration lifts the right answer from 0.781 to 0.945, and each "
             "wrong index keeps 1/128.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return fig


def fig_37_6():
    """How the database circuit's gate count grows with the index width."""
    ns = list(range(2, 9))
    loads = [database_gate_counts(n)[0] for n in ns]
    toffs = [database_gate_counts(n)[1] for n in ns]
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    apply_base_style(ax)
    ax.semilogy(ns, loads, "o-", color=PALETTE["blue"], lw=2.0, markersize=7,
                markeredgecolor=PALETTE["black"], label="controlled loads")
    ax.semilogy(ns, toffs, "s-", color=PALETTE["orange"], lw=2.0, markersize=7,
                markeredgecolor=PALETTE["black"], label="Toffoli gates")
    ax.semilogy(ns, [2 ** (n / 2) for n in ns], "--", color=PALETTE["green"], lw=2.0,
                label=r"Grover's $\sqrt{N}$ query saving")
    ax.set_xlabel("index qubits $n$", color=PALETTE["black"])
    ax.set_ylabel("gates (log scale)", color=PALETTE["black"])
    ax.legend(fontsize=9)
    ax.set_title("The database circuit is the expensive part",
                 fontsize=12.5, color=PALETTE["black"])
    ax.text(0.5, -0.26,
            "The quadratic query saving is real, but writing all N records into a "
            "circuit costs order N gates -- which is why the speedup only pays when the "
            "database is given as hardware rather than rebuilt each run.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.6,
            color=PALETTE["black"])
    fig.tight_layout()
    return fig


register_figure("fig_37_1_three_qubit_circuit.png", fig_37_1)
register_figure("fig_37_2_grover_and_phase.png", fig_37_2)
register_figure("fig_37_3_c3x_work_qubit.png", fig_37_3)
register_figure("fig_37_4_iteration_curve.png", fig_37_4)
register_figure("fig_37_5_results.png", fig_37_5)
register_figure("fig_37_6_gate_count.png", fig_37_6)


# ===========================================================================
# WIDGETS
# ===========================================================================

def _draw_iteration_sweep(nbits, ntargets):
    """Success curve for a chosen search space and number of targets."""
    N = 2 ** nbits
    ntargets = min(ntargets, N - 1)
    kbest = optimal_iterations(N, ntargets)
    kmax = max(4, 2 * kbest + 2)
    ks = np.linspace(0, kmax, 500)
    th = rotation_angle(N, ntargets)
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    apply_base_style(ax)
    ax.plot(ks, np.sin((2 * ks + 1) * th) ** 2, color=PALETTE["blue"], lw=2.0)
    kk = list(range(kmax + 1))
    ax.plot(kk, [success_probability(N, ntargets, k) for k in kk], "o",
            color=PALETTE["orange"], markersize=7, markeredgecolor=PALETTE["black"])
    ax.axvline(kbest, color=PALETTE["green"], lw=1.6, linestyle="--")
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("Grover iterations $k$", color=PALETTE["black"])
    ax.set_ylabel("probability of a target", color=PALETTE["black"])
    ax.set_title(f"N = {N} records, M = {ntargets} target(s): best k = {kbest}, "
                 f"P = {success_probability(N, ntargets, kbest):.4f}",
                 fontsize=11, color=PALETTE["black"])
    ax.text(0.5, -0.30,
            "The dashed line is floor(pi / 4 theta). Running past it makes things worse.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.4,
            color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_iteration_sweep():
    """Interactive: vary the search space and the number of targets."""
    import ipywidgets as W
    from IPython.display import display

    n_sl = W.IntSlider(value=3, min=2, max=10, step=1, description="n bits:")
    m_sl = W.IntSlider(value=1, min=1, max=8, step=1, description="targets:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_iteration_sweep(n_sl.value, m_sl.value)
            show_and_close(fig)

    n_sl.observe(update, "value")
    m_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([n_sl, m_sl]), out]))


def _draw_three_qubit_search(color, k):
    """Index distribution for a chosen color-code and iteration count."""
    desired = CODE_OF3[color]
    tg = [_bits(t, 3) for t in targets_for(desired)]
    probs = search3(desired, k)
    labels = sorted(probs)
    vals = [probs[l] for l in labels]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    apply_base_style(ax)
    colors = [PALETTE["fill_green"] if l in tg else PALETTE["fill_blue"] for l in labels]
    ax.bar(range(8), vals, color=colors, edgecolor=PALETTE["black"], linewidth=1.1)
    ax.set_xticks(range(8))
    ax.set_xticklabels(labels, fontsize=9, color=PALETTE["black"])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.set_xlabel("measured index", color=PALETTE["black"])
    hit = sum(probs[t] for t in tg)
    ax.set_title(f"{color} ({_bits(desired,3)}), {len(tg)} target(s) at {', '.join(tg)}"
                 f"\nk = {k}, P(any target) = {hit:.4f}, "
                 f"best k = {optimal_iterations(8, len(tg))}",
                 fontsize=10.5, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_three_qubit_search():
    """Interactive: pick a color-code from Table II and an iteration count."""
    import ipywidgets as W
    from IPython.display import display

    color_dd = W.Dropdown(options=["yellow", "red", "blue", "green", "orange"],
                          value="orange", description="color:")
    k_sl = W.IntSlider(value=2, min=0, max=5, step=1, description="k:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_three_qubit_search(color_dd.value, k_sl.value)
            show_and_close(fig)

    color_dd.observe(update, "value")
    k_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([color_dd, k_sl]), out]))


def _draw_work_qubit(uncompute):
    """Show the work qubit's final value across all eight control settings."""
    M = c3x_from_toffolis(uncompute)
    rows = []
    for c0 in (0, 1):
        for c1 in (0, 1):
            for c2 in (0, 1):
                lab = f"{c0}{c1}{c2}00"
                out = M @ ket(lab)
                j = int(np.argmax(np.abs(np.asarray(out).ravel())))
                ob = _bits(j, 5)
                rows.append((f"{c0}{c1}{c2}", ob[3], ob[4]))
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    apply_base_style(ax)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.text(2.0, 9.2, "controls", ha="center", fontsize=11)
    ax.text(5.0, 9.2, "work qubit", ha="center", fontsize=11)
    ax.text(8.0, 9.2, "target", ha="center", fontsize=11)
    for i, (c, w, t) in enumerate(rows):
        y = 8.2 - i * 0.95
        ax.text(2.0, y, c, ha="center", fontsize=11)
        ax.add_patch(mpatches.FancyBboxPatch(
            (4.4, y - 0.3), 1.2, 0.6, boxstyle="round,pad=0.02", linewidth=1.3,
            edgecolor=PALETTE["black"],
            facecolor=(PALETTE["fill_green"] if w == "0" else PALETTE["fill_pink"])))
        ax.text(5.0, y, w, ha="center", va="center", fontsize=11)
        ax.text(8.0, y, t, ha="center", fontsize=11)
    ax.set_title(f"After the decomposition, uncompute = {uncompute}",
                 fontsize=12, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_work_qubit():
    """Interactive: drop the uncomputing Toffoli and watch the work qubit go dirty."""
    import ipywidgets as W
    from IPython.display import display

    cb = W.Checkbox(value=True, description="uncompute")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_work_qubit(cb.value)
            show_and_close(fig)

    cb.observe(update, "value")
    update()
    display(W.VBox([cb, out]))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    assert np.allclose(phase_gate3_circuit(), -phase_gate3())
    assert np.allclose(np.kron(np.kron(H, H), H) @ phase_gate3()
                       @ np.kron(np.kron(H, H), H), diffusion(3))
    # the decomposition equals C^3(X) on the subspace where the work qubit is |0>
    _cols = [j for j in range(32) if ((j >> 1) & 1) == 0]
    assert np.allclose(c3x_from_toffolis(True)[:, _cols], c3x_exact()[:, _cols])
    assert work_qubit_report(True) == (True, True, [])
    assert work_qubit_report(False)[1] is False
    assert abs(hit_probability(CODE_OF3["orange"], 2) - 0.9453125) < 1e-12
    assert abs(hit_probability(CODE_OF3["blue"], 1) - 1.0) < 1e-12
    assert abs(hit_probability(CODE_OF3["red"], 1) - 0.84375) < 1e-12
    assert optimal_iterations(8, 1) == 2 and optimal_iterations(8, 2) == 1
    assert table_gate_count() == (9, 27)
    assert toffoli_count(3) == 3 and database_gate_counts(3) == (24, 72)
    assert abs(success_probability(8, 1, 2) - 0.9453125) < 1e-9
    for name, builder in list(FIGURE_MAP.items()):
        if name.startswith("fig_37_"):
            plt.close(builder())
    plt.close(_draw_iteration_sweep(4, 1))
    plt.close(_draw_three_qubit_search("red", 1))
    plt.close(_draw_work_qubit(False))
    print("qc_support_m37 self-test OK:",
          sum(1 for k in FIGURE_MAP if k.startswith("fig_37_")), "figures")
