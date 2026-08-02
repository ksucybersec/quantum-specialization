"""qc_support_m36.py: figures, widgets, and toy code for Module 36.

Module 36. Grover's Search with a Quantum Database.

Begins with ``from qc_support import *`` to reuse the shared palette, gates,
tensor helpers and the figure registry, and so it can be tested headless.

Everything here is an exact, pure-NumPy statevector calculation on small
registers. Bit order is BIG-endian throughout: qubit 0 is the leftmost
character of a basis label, matching the way the lecture writes its kets.
(Qiskit is little-endian; the vibe-coding notebook handles that separately,
and section 36.4.4 explains why.)

Register layout for the five-qubit circuit:

    qubit 0, 1   index register      (the answer we are searching for)
    qubit 2, 3   database register   (the color-code, loaded by the DB circuit)
    qubit 4      marking qubit       (prepared in |1> and Hadamarded)

Figures:
  fig_36_1  the standard two-qubit search circuit, Grover operator, phase gate
  fig_36_2  the four C^2(X) oracle variants
  fig_36_3  the five-qubit circuit and its oracle = DB . MG . DB
  fig_36_4  the database circuit loading Table I
  fig_36_5  open controls built from X-conjugation
  fig_36_6  measured index distribution, with and without uncomputation

Run headless self-test:  python3 qc_support_m36.py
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


def controlled_op(nqubits, gate, target, controls=(), ctrl_vals=None):
    """Matrix for a one-qubit `gate` on `target`, controlled on `controls`.

    ``ctrl_vals`` gives the value each control must take; the default is all
    ones (a filled dot in the circuit diagrams), and a zero entry is an OPEN
    control (a hollow dot), which section 36.4.2 builds by conjugating with X.
    Big-endian: qubit 0 is the most significant bit of the basis index.
    """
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
# The database of Table I
# --------------------------------------------------------------------------

TABLE_I = {0b00: 0b11, 0b01: 0b10, 0b10: 0b00, 0b11: 0b01}
COLOR_NAME = {0b11: "red", 0b10: "orange", 0b00: "blue", 0b01: "green"}
CODE_OF = {v: k for k, v in COLOR_NAME.items()}


def database_table(codes=None):
    """Return an index -> color-code dict. `codes` is the list of the four
    color-codes in index order; the default is Table I."""
    if codes is None:
        return dict(TABLE_I)
    if sorted(codes) != [0, 1, 2, 3]:
        raise ValueError("codes must be a permutation of 0,1,2,3")
    return {i: int(c) for i, c in enumerate(codes)}


def random_database(seed=None):
    """A shuffled database, as the paper's ``random.shuffle(color_codes)`` does."""
    rng = np.random.default_rng(seed)
    return database_table(list(rng.permutation(4)))


# --------------------------------------------------------------------------
# Section 36.2 -- the standard three-qubit circuit (no database register)
# --------------------------------------------------------------------------

def standard_oracle(target_index):
    """The Fig. 2 oracle: a C^2(X) on the marking qubit whose two controls are
    satisfied only by `target_index`. Three qubits: index 0,1 and marking 2.

    This is the version section 36.2.4 objects to -- choosing which of the four
    variants to use already requires knowing the answer.
    """
    cv = ((target_index >> 1) & 1, target_index & 1)
    return controlled_op(3, X, 2, controls=(0, 1), ctrl_vals=cv)


def phase_gate():
    """Equation (10): 2|00><00| - I on the two index qubits, as a 4x4 matrix."""
    k = np.zeros((4, 1), dtype=complex)
    k[0, 0] = 1.0
    return 2 * (k @ k.conj().T) - np.eye(4, dtype=complex)


def phase_gate_circuit():
    """The Fig. 1(c) implementation: X on both wires, H on wire 1, CNOT(0->1),
    H on wire 1, X on both wires.

    This is NOT equal to :func:`phase_gate` -- it is minus it. The two differ by
    an overall factor of -1, which is a global phase and therefore has no
    physical consequence. Section 36.2.3 makes the point.
    """
    seq = [controlled_op(2, X, 0), controlled_op(2, X, 1),
           controlled_op(2, H, 1),
           controlled_op(2, X, 1, controls=(0,)),
           controlled_op(2, H, 1),
           controlled_op(2, X, 0), controlled_op(2, X, 1)]
    M = np.eye(4, dtype=complex)
    for g in seq:
        M = g @ M
    return M


def diffusion(nindex):
    """The operator 2|s><s| - I on `nindex` qubits, where |s> is the uniform
    superposition. Equation (12) shows this is what the Hadamard-phase-Hadamard
    sandwich computes."""
    N = 2 ** nindex
    s = np.ones((N, 1), dtype=complex) / math.sqrt(N)
    return 2 * (s @ s.conj().T) - np.eye(N, dtype=complex)


def standard_search_trace(target_index=0b01):
    """Walk the standard circuit and return [(label, state), ...] for the
    states equations (4), (7), (8) and (13) name."""
    psi0 = ket("001")
    trace = [(r"\psi_0", psi0.copy())]
    psi1 = layer(3, H, [0, 1, 2]) @ psi0
    trace.append((r"\psi_1", psi1))
    psi2 = standard_oracle(target_index) @ psi1
    trace.append((r"\psi_2", psi2))
    psi3 = np.kron(diffusion(2), np.eye(2)) @ psi2
    trace.append((r"\psi_3", psi3))
    return trace


# --------------------------------------------------------------------------
# Section 36.3 -- the five-qubit circuit with a quantum database
# --------------------------------------------------------------------------

def database_circuit(table=None):
    """The Fig. 4 database circuit as a 32x32 matrix.

    For each index, one controlled load writes that index's color-code into the
    database register. The controls sit on the index qubits and are open or
    filled according to the bits of the index, so exactly one load fires per
    branch of the superposition.
    """
    table = database_table() if table is None else table
    M = np.eye(32, dtype=complex)
    for idx in range(4):
        code = table[idx]
        cv = ((idx >> 1) & 1, idx & 1)
        if code & 0b10:
            M = controlled_op(5, X, 2, controls=(0, 1), ctrl_vals=cv) @ M
        if code & 0b01:
            M = controlled_op(5, X, 3, controls=(0, 1), ctrl_vals=cv) @ M
    return M


def marking_gate(desired_code):
    """The Fig. 3(c) marking gate: a C^2(X) on the marking qubit whose controls
    sit on the DATABASE qubits and are satisfied by `desired_code`.

    This is the whole point of the module. The gate is chosen from the color-code
    we want, which we know, and not from the index, which we do not.
    """
    cv = ((desired_code >> 1) & 1, desired_code & 1)
    return controlled_op(5, X, 4, controls=(2, 3), ctrl_vals=cv)


def oracle_with_database(desired_code, table=None, uncompute=True):
    """The full oracle of Fig. 3(c): database circuit, marking gate, database
    circuit again. Set ``uncompute=False`` to drop the second database call and
    watch section 36.3.3's argument fail."""
    db = database_circuit(table)
    mg = marking_gate(desired_code)
    return (db @ mg @ db) if uncompute else (mg @ db)


def database_search_trace(desired_code=0b10, table=None, uncompute=True):
    """Walk the five-qubit circuit and return [(label, state), ...] for the
    states equations (14) through (18) name."""
    psi0 = ket("00001")
    db = database_circuit(table)
    mg = marking_gate(desired_code)
    trace = [(r"\psi_0", psi0.copy())]
    psi1 = layer(5, H, [0, 1, 4]) @ psi0
    trace.append((r"\psi_1", psi1))
    psi2 = db @ psi1
    trace.append((r"\psi_2", psi2))
    psi3 = mg @ psi2
    trace.append((r"\psi_3", psi3))
    psi4 = (db @ psi3) if uncompute else psi3
    trace.append((r"\psi_4", psi4))
    psi5 = np.kron(diffusion(2), np.eye(8)) @ psi4
    trace.append((r"\psi_5", psi5))
    return trace


def index_probabilities(state, nindex=2):
    """Marginal distribution over the index register: sum the Born probabilities
    of every basis state sharing the same first `nindex` bits."""
    amps = np.asarray(state).ravel()
    ntot = int(round(math.log2(len(amps))))
    rest = 2 ** (ntot - nindex)
    p = np.abs(amps) ** 2
    return {_bits(i, nindex): float(p[i * rest:(i + 1) * rest].sum())
            for i in range(2 ** nindex)}


def search_result(desired_code=0b10, table=None, uncompute=True):
    """Run the whole five-qubit algorithm and return the index distribution."""
    return index_probabilities(database_search_trace(desired_code, table, uncompute)[-1][1])


def target_index(desired_code, table=None):
    """The index whose record carries `desired_code` -- the answer the circuit
    is supposed to find, computed classically here only so figures can label it."""
    table = database_table() if table is None else table
    for idx, code in table.items():
        if code == desired_code:
            return idx
    raise ValueError("that color-code is not in the database")


def database_entanglement(desired_code=0b10, table=None):
    """How entangled the database register still is with the index register at
    the moment the diffusion operator is about to act, with and without the
    uncomputing call. Returns (with_uncompute, without_uncompute) as the number
    of distinct database values still correlated with an index."""
    out = []
    for unc in (True, False):
        psi4 = database_search_trace(desired_code, table, unc)[-2][1]
        amps = np.asarray(psi4).ravel()
        pairs = {(_bits(i >> 3, 2), _bits((i >> 1) & 3, 2))
                 for i in range(32) if abs(amps[i]) > 1e-12}
        out.append(len({d for _, d in pairs}))
    return tuple(out)


def classical_query_average(nrecords=4):
    """Average queries a classical algorithm needs on an unsorted database of
    `nrecords` records, searching for a unique target.

    The subtlety the paper's footnote 13 records: once only one unchecked record
    remains, its identity is known without querying it, so the last query is
    never spent. For four records this gives (1 + 2 + 3 + 3)/4 = 2.25.
    """
    costs = [min(k, nrecords - 1) for k in range(1, nrecords + 1)]
    return sum(costs) / nrecords


# --------------------------------------------------------------------------
# Constants the notebook prints
# --------------------------------------------------------------------------

DESIRED = 0b10                      # orange
TARGET = target_index(DESIRED)      # 0b01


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


def fig_36_1():
    """The standard two-qubit search circuit, the Grover operator, the phase gate."""
    fig, axes = plt.subplots(3, 1, figsize=(8.8, 8.4),
                             gridspec_kw={"height_ratios": [1.25, 1.0, 1.0]})
    for ax in axes:
        apply_base_style(ax)
        ax.axis("off")

    # ---- (a) the whole circuit
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ys = [3.1, 2.3, 1.0]
    for y in ys:
        _wire(ax, y, 1.0, 9.3)
    ax.text(0.9, ys[0], r"$|0\rangle$", ha="right", va="center", fontsize=12)
    ax.text(0.9, ys[1], r"$|0\rangle$", ha="right", va="center", fontsize=12)
    ax.text(0.9, ys[2], r"$|1\rangle$", ha="right", va="center", fontsize=12)
    ax.text(0.25, 2.7, "index\nregister", ha="center", va="center", fontsize=9)
    ax.text(0.25, 1.0, "marking\nregister", ha="center", va="center", fontsize=9)
    for y in ys:
        _gate(ax, 2.1, y, "H", PALETTE["fill_amber"])
    ax.add_patch(mpatches.FancyBboxPatch(
        (3.6, 0.6), 2.6, 2.9, boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_blue"], zorder=2))
    ax.text(4.9, 2.05, "Grover", ha="center", va="center", fontsize=13, zorder=4)
    for y in ys[:2]:
        _gate(ax, 7.6, y, "M", PALETTE["fill_green"])
    ax.text(9.5, 2.7, "measure", ha="left", va="center", fontsize=9)
    ax.set_title("(a)  Two-qubit search: Hadamards, one Grover operator, measure",
                 fontsize=12, color=PALETTE["black"], loc="left")

    # ---- (b) the Grover operator
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ys = [3.0, 2.2, 0.9]
    for y in ys:
        _wire(ax, y, 1.6, 9.3)
    ax.text(0.7, 2.0, "Grover  =", ha="center", va="center", fontsize=13)
    ax.add_patch(mpatches.FancyBboxPatch(
        (1.9, 0.5), 1.5, 3.0, boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_pink"], zorder=2))
    ax.text(2.65, 2.0, "oracle", ha="center", va="center", fontsize=11, zorder=4)
    for y in ys[:2]:
        _gate(ax, 4.3, y, "H", PALETTE["fill_amber"])
    ax.add_patch(mpatches.FancyBboxPatch(
        (5.3, 1.7), 1.6, 1.8, boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_purple"], zorder=2))
    ax.text(6.1, 2.6, "phase", ha="center", va="center", fontsize=11, zorder=4)
    for y in ys[:2]:
        _gate(ax, 7.9, y, "H", PALETTE["fill_amber"])
    ax.set_title("(b)  The Grover operator: the oracle, then the diffusion sandwich",
                 fontsize=12, color=PALETTE["black"], loc="left")

    # ---- (c) the phase gate
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ys = [2.8, 1.4]
    for y in ys:
        _wire(ax, y, 1.6, 9.3)
    ax.text(0.7, 2.1, "phase  =", ha="center", va="center", fontsize=13)
    for y in ys:
        _gate(ax, 2.3, y, "X", PALETTE["fill_green"])
    _gate(ax, 3.6, ys[1], "H", PALETTE["fill_amber"])
    _control(ax, 5.0, ys[0])
    _xtarget(ax, 5.0, ys[1])
    ax.plot([5.0, 5.0], [ys[1], ys[0]], color=PALETTE["black"], lw=1.5, zorder=3)
    _gate(ax, 6.4, ys[1], "H", PALETTE["fill_amber"])
    for y in ys:
        _gate(ax, 7.7, y, "X", PALETTE["fill_green"])
    ax.set_title("(c)  The phase gate, built from X, H and one CNOT",
                 fontsize=12, color=PALETTE["black"], loc="left")
    ax.text(5.0, 0.25,
            "How to read: read left to right. This circuit realizes minus the matrix "
            r"$2|00\rangle\langle 00| - I$; the overall sign is a global phase.",
            ha="center", va="center", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_36_2():
    """The four C^2(X) oracle variants of Fig. 2, one per possible target index."""
    fig, axes = plt.subplots(1, 4, figsize=(10.2, 3.2))
    for idx, ax in enumerate(axes):
        apply_base_style(ax)
        ax.axis("off")
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 4)
        ys = [3.1, 2.2, 1.0]
        for y in ys:
            _wire(ax, y, 0.4, 3.6)
        cv = ((idx >> 1) & 1, idx & 1)
        _control(ax, 2.0, ys[0], filled=bool(cv[0]))
        _control(ax, 2.0, ys[1], filled=bool(cv[1]))
        _xtarget(ax, 2.0, ys[2])
        ax.plot([2.0, 2.0], [ys[2], ys[0]], color=PALETTE["black"], lw=1.5, zorder=3)
        ax.set_title(f"({'abcd'[idx]})  marks index {_bits(idx, 2)}",
                     fontsize=11, color=PALETTE["black"])
    fig.suptitle("The four oracle variants: a filled dot demands 1, a hollow dot demands 0",
                 fontsize=12, color=PALETTE["black"])
    fig.text(0.5, 0.02,
             "How to read: exactly one of the four basis states of the index register "
             "satisfies both controls, and only that branch has its marking qubit flipped.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.06, 1, 0.99))
    return fig


def fig_36_3():
    """The five-qubit circuit and the structure of its oracle."""
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.6),
                             gridspec_kw={"height_ratios": [1.55, 1.0]})
    for ax in axes:
        apply_base_style(ax)
        ax.axis("off")

    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.4)
    ys = [5.6, 4.8, 3.6, 2.8, 1.4]
    for y in ys:
        _wire(ax, y, 1.3, 9.2)
    for y, k in zip(ys, [r"$|0\rangle$"] * 4 + [r"$|1\rangle$"]):
        ax.text(1.2, y, k, ha="right", va="center", fontsize=11)
    ax.text(0.35, 5.2, "index", ha="center", va="center", fontsize=9)
    ax.text(0.35, 3.2, "database", ha="center", va="center", fontsize=9)
    ax.text(0.35, 1.4, "marking", ha="center", va="center", fontsize=9)
    for y in [ys[0], ys[1], ys[4]]:
        _gate(ax, 2.4, y, "H", PALETTE["fill_amber"])
    ax.add_patch(mpatches.FancyBboxPatch(
        (3.9, 1.0), 2.6, 5.0, boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_blue"], zorder=2))
    ax.text(5.2, 3.5, "Grover", ha="center", va="center", fontsize=13, zorder=4)
    for y in ys[:2]:
        _gate(ax, 7.6, y, "M", PALETTE["fill_green"])
    ax.text(9.4, 5.2, "measure only\nthe index", ha="left", va="center", fontsize=8.6)
    ax.set_title("(a)  Five qubits: the database register is the only new hardware",
                 fontsize=12, color=PALETTE["black"], loc="left")

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ys = [3.2, 2.6, 1.8, 1.2, 0.4]
    for y in ys:
        _wire(ax, y, 1.7, 9.2)
    ax.text(0.8, 1.8, "oracle  =", ha="center", va="center", fontsize=13)
    for xc, lbl, fill in [(3.0, "database", PALETTE["fill_amber"]),
                          (5.5, "marking\ngate", PALETTE["fill_pink"]),
                          (8.0, "database", PALETTE["fill_amber"])]:
        ax.add_patch(mpatches.FancyBboxPatch(
            (xc - 0.85, 0.1), 1.7, 3.5, boxstyle="round,pad=0.02", linewidth=1.8,
            edgecolor=PALETTE["black"], facecolor=fill, zorder=2))
        ax.text(xc, 1.8, lbl, ha="center", va="center", fontsize=10.5, zorder=4)
    ax.set_title("(c)  The oracle: load the database, mark, then unload it again",
                 fontsize=12, color=PALETTE["black"], loc="left")
    ax.text(5.0, -0.35,
            "How to read: the third box is not a typo. Section 36.3.3 shows the "
            "diffusion step fails unless the database register is returned to "
            r"$|00\rangle$ first.",
            ha="center", va="center", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_36_4():
    """The database circuit: four controlled loads writing Table I."""
    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    apply_base_style(ax)
    ax.axis("off")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5)
    ys = [4.2, 3.5, 2.2, 1.5]
    for y in ys:
        _wire(ax, y, 1.4, 10.6)
    ax.text(1.3, 4.2, r"$x_0$", ha="right", va="center", fontsize=11)
    ax.text(1.3, 3.5, r"$x_1$", ha="right", va="center", fontsize=11)
    ax.text(1.3, 2.2, r"$d_0$", ha="right", va="center", fontsize=11)
    ax.text(1.3, 1.5, r"$d_1$", ha="right", va="center", fontsize=11)
    ax.text(0.55, 3.85, "index", ha="center", va="center", fontsize=9)
    ax.text(0.55, 1.85, "database", ha="center", va="center", fontsize=9)

    xs = [2.6, 4.8, 7.0, 9.2]
    for idx, xc in zip(range(4), xs):
        code = TABLE_I[idx]
        cv = ((idx >> 1) & 1, idx & 1)
        targets = []
        if code & 0b10:
            targets.append(ys[2])
        if code & 0b01:
            targets.append(ys[3])
        if targets:
            ax.plot([xc, xc], [min(targets), ys[0]], color=PALETTE["black"],
                    lw=1.5, zorder=3)
            _control(ax, xc, ys[0], filled=bool(cv[0]))
            _control(ax, xc, ys[1], filled=bool(cv[1]))
            for ty in targets:
                _xtarget(ax, xc, ty)
        else:
            # a color-code of 00 needs no gate at all -- the empty circuit
            ax.add_patch(mpatches.FancyBboxPatch(
                (xc - 0.6, 1.2), 1.2, 3.4, boxstyle="round,pad=0.02",
                linewidth=1.4, linestyle=(0, (4, 3)), edgecolor=PALETTE["black"],
                facecolor=PALETTE["white"], zorder=2))
            ax.text(xc, 2.9, "no gate\nneeded", ha="center", va="center",
                    fontsize=9, color=PALETTE["black"], zorder=4)
        ax.text(xc, 0.6, f"{COLOR_NAME[code]}\n{_bits(idx,2)} $\\rightarrow$ {_bits(code,2)}",
                ha="center", va="center", fontsize=9.5, color=PALETTE["black"])
    ax.set_title("The database circuit: one controlled load per record",
                 fontsize=12.5, color=PALETTE["black"])
    ax.text(5.5, 0.02,
            "How to read: each gate fires on exactly one index, so in superposition all "
            "four fire at once, on their own branches.",
            ha="center", va="center", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_36_5():
    """Open controls rebuilt from filled controls by conjugating with X."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    for ax in axes:
        apply_base_style(ax)
        ax.axis("off")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4)

    ax = axes[0]
    ys = [3.1, 2.2, 1.0]
    for y in ys:
        _wire(ax, y, 1.0, 3.2)
    _control(ax, 2.1, ys[0], filled=False)
    _control(ax, 2.1, ys[1], filled=False)
    _xtarget(ax, 2.1, ys[2])
    ax.plot([2.1, 2.1], [ys[2], ys[0]], color=PALETTE["black"], lw=1.5, zorder=3)
    ax.text(3.8, 2.1, "=", ha="center", va="center", fontsize=16)
    for y in ys:
        _wire(ax, y, 4.4, 9.6)
    for y in ys[:2]:
        _gate(ax, 5.4, y, "X", PALETTE["fill_green"])
    _control(ax, 7.0, ys[0])
    _control(ax, 7.0, ys[1])
    _xtarget(ax, 7.0, ys[2])
    ax.plot([7.0, 7.0], [ys[2], ys[0]], color=PALETTE["black"], lw=1.5, zorder=3)
    for y in ys[:2]:
        _gate(ax, 8.6, y, "X", PALETTE["fill_green"])
    ax.set_title("Two open controls (index 00)", fontsize=11, color=PALETTE["black"])

    ax = axes[1]
    for y in ys:
        _wire(ax, y, 1.0, 3.2)
    _control(ax, 2.1, ys[0], filled=False)
    _control(ax, 2.1, ys[1], filled=True)
    _xtarget(ax, 2.1, ys[2])
    ax.plot([2.1, 2.1], [ys[2], ys[0]], color=PALETTE["black"], lw=1.5, zorder=3)
    ax.text(3.8, 2.1, "=", ha="center", va="center", fontsize=16)
    for y in ys:
        _wire(ax, y, 4.4, 9.6)
    _gate(ax, 5.4, ys[0], "X", PALETTE["fill_green"])
    _control(ax, 7.0, ys[0])
    _control(ax, 7.0, ys[1])
    _xtarget(ax, 7.0, ys[2])
    ax.plot([7.0, 7.0], [ys[2], ys[0]], color=PALETTE["black"], lw=1.5, zorder=3)
    _gate(ax, 8.6, ys[0], "X", PALETTE["fill_green"])
    ax.set_title("One open, one filled (index 01)", fontsize=11, color=PALETTE["black"])

    fig.suptitle("Every open control is a filled control wrapped in a pair of X gates",
                 fontsize=12.5, color=PALETTE["black"])
    fig.text(0.5, 0.01,
             "How to read: the X gates relabel 0 as 1 just long enough for the standard "
             "gate to fire, then put the wire back.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    return fig


def fig_36_6():
    """Measured index distribution with and without the uncomputing database call."""
    good = search_result(DESIRED, uncompute=True)
    bad = search_result(DESIRED, uncompute=False)
    labels = sorted(good)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
    for ax, data, title, base in [
            (axes[0], good, "with the second database call", PALETTE["fill_green"]),
            (axes[1], bad, "without it", PALETTE["fill_pink"])]:
        apply_base_style(ax)
        vals = [data[l] for l in labels]
        colors = [base if l == _bits(TARGET, 2) else PALETTE["fill_blue"] for l in labels]
        ax.bar(range(4), vals, color=colors, edgecolor=PALETTE["black"], linewidth=1.2)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=9, color=PALETTE["black"])
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=10, color=PALETTE["black"])
        ax.set_ylim(0, 1.18)
        ax.set_xlabel("measured index", color=PALETTE["black"])
        ax.set_title(title, fontsize=11, color=PALETTE["black"])
    axes[0].set_ylabel("probability", color=PALETTE["black"])
    fig.suptitle(f"Searching for {COLOR_NAME[DESIRED]}, whose index is "
                 f"{_bits(TARGET, 2)}", fontsize=12.5, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: dropping the uncomputing call does not degrade the answer a "
             "little. It destroys it completely, back to a uniform guess.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    return fig


register_figure("fig_36_1_search_circuit.png", fig_36_1)
register_figure("fig_36_2_oracle_variants.png", fig_36_2)
register_figure("fig_36_3_database_circuit.png", fig_36_3)
register_figure("fig_36_4_database_load.png", fig_36_4)
register_figure("fig_36_5_open_control.png", fig_36_5)
register_figure("fig_36_6_results.png", fig_36_6)


# ===========================================================================
# WIDGETS
# ===========================================================================

def _draw_search_run(code_order, desired_name, uncompute):
    """Bar chart of the index distribution for a chosen database and color-code."""
    table = database_table([CODE_OF[c] for c in code_order])
    desired = CODE_OF[desired_name]
    probs = index_probabilities(
        database_search_trace(desired, table, uncompute)[-1][1])
    want = target_index(desired, table)
    labels = sorted(probs)
    vals = [probs[l] for l in labels]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    apply_base_style(ax)
    colors = [PALETTE["fill_green"] if l == _bits(want, 2) else PALETTE["fill_blue"]
              for l in labels]
    ax.bar(range(4), vals, color=colors, edgecolor=PALETTE["black"], linewidth=1.2)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=10, color=PALETTE["black"])
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.set_xlabel("measured index", color=PALETTE["black"])
    rec = ",  ".join(f"{_bits(i,2)}:{code_order[i]}" for i in range(4))
    ax.set_title(f"database  {rec}\nsearching for {desired_name} "
                 f"(index {_bits(want,2)}), uncompute = {uncompute}",
                 fontsize=10.5, color=PALETTE["black"])
    ax.text(0.5, -0.32,
            "Green marks the record that actually holds the color-code you asked for.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.4,
            color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_search_run():
    """Interactive: shuffle the database, pick a color, toggle the uncompute step."""
    import ipywidgets as W
    from IPython.display import display

    names = ["red", "orange", "blue", "green"]
    perms = ["".join(str(i) for i in p) for p in itertools.permutations(range(4))]
    order_dd = W.Dropdown(options=perms, value="3201", description="records:")
    color_dd = W.Dropdown(options=names, value="orange", description="search:")
    unc_cb = W.Checkbox(value=True, description="uncompute")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            order = [names[["red", "orange", "blue", "green"].index(
                COLOR_NAME[int(ch)])] for ch in order_dd.value]
            fig = _draw_search_run(order, color_dd.value, unc_cb.value)
            show_and_close(fig)

    for w in (order_dd, color_dd, unc_cb):
        w.observe(update, "value")
    update()
    display(W.VBox([W.HBox([order_dd, color_dd, unc_cb]), out]))


def _draw_state_trace(step, uncompute):
    """Amplitude bar chart of the five-qubit state at a chosen point in the circuit."""
    trace = database_search_trace(DESIRED, None, uncompute)
    label, state = trace[step]
    amps = np.asarray(state).ravel().real
    keep = [i for i in range(32) if abs(amps[i]) > 1e-12]
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    apply_base_style(ax)
    colors = [PALETTE["fill_pink"] if amps[i] < 0 else PALETTE["fill_blue"]
              for i in keep]
    ax.bar(range(len(keep)), [amps[i] for i in keep], color=colors,
           edgecolor=PALETTE["black"], linewidth=1.0)
    ax.set_xticks(range(len(keep)))
    ax.set_xticklabels([f"{_bits(i>>3,2)}|{_bits((i>>1)&3,2)}|{i&1}" for i in keep],
                       rotation=90, fontsize=7.5, color=PALETTE["black"])
    ax.axhline(0, color=PALETTE["black"], lw=1.0)
    ax.set_ylabel("amplitude", color=PALETTE["black"])
    ax.set_title(f"${label}$   (index | database | marking),  uncompute = {uncompute}",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0.5, -0.55, "Pink bars are negative amplitudes -- that is where the mark lives.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.4,
            color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_state_trace():
    """Interactive: step through the five-qubit state, with or without uncomputation."""
    import ipywidgets as W
    from IPython.display import display

    step_sl = W.IntSlider(value=0, min=0, max=5, step=1, description="step:")
    unc_cb = W.Checkbox(value=True, description="uncompute")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_state_trace(step_sl.value, unc_cb.value)
            show_and_close(fig)

    step_sl.observe(update, "value")
    unc_cb.observe(update, "value")
    update()
    display(W.VBox([W.HBox([step_sl, unc_cb]), out]))


def _draw_oracle_choice(desired_name):
    """Show which marking gate you pick and which index it ends up flagging."""
    desired = CODE_OF[desired_name]
    want = target_index(desired)
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    apply_base_style(ax)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    rows = [(0.4, "you know", f"color-code {_bits(desired,2)} ({desired_name})",
             PALETTE["fill_green"]),
            (5.2, "the circuit finds", f"index {_bits(want,2)}", PALETTE["fill_amber"])]
    for x0, head, body, fill in rows:
        ax.add_patch(mpatches.FancyBboxPatch(
            (x0, 1.1), 4.2, 1.8, boxstyle="round,pad=0.05", linewidth=1.8,
            edgecolor=PALETTE["black"], facecolor=fill))
        ax.text(x0 + 2.1, 2.45, head, ha="center", va="center", fontsize=10)
        ax.text(x0 + 2.1, 1.75, body, ha="center", va="center", fontsize=12.5)
    ax.annotate("", xy=(5.1, 2.0), xytext=(4.7, 2.0),
                arrowprops=dict(arrowstyle="-|>", lw=2, color=PALETTE["black"]))
    ax.text(5.0, 0.6,
            "The marking gate is chosen from the left box only. Nothing in the "
            "construction consults the right box.",
            ha="center", va="center", fontsize=9, color=PALETTE["black"])
    ax.set_title("Which gate you choose, and what you learn",
                 fontsize=12, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_oracle_choice():
    """Interactive: pick the color-code you want and watch the index fall out."""
    import ipywidgets as W
    from IPython.display import display

    color_dd = W.Dropdown(options=["red", "orange", "blue", "green"],
                          value="orange", description="color:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_oracle_choice(color_dd.value)
            show_and_close(fig)

    color_dd.observe(update, "value")
    update()
    display(W.VBox([color_dd, out]))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    # toy-routine self-checks
    assert np.allclose(phase_gate_circuit(), -phase_gate())
    assert np.allclose(np.kron(H, H) @ phase_gate() @ np.kron(H, H), diffusion(2))
    assert abs(search_result(DESIRED)[_bits(TARGET, 2)] - 1.0) < 1e-12
    assert all(abs(v - 0.25) < 1e-12 for v in
               search_result(DESIRED, uncompute=False).values())
    assert abs(classical_query_average(4) - 2.25) < 1e-12
    for _seed in range(25):
        _t = random_database(_seed)
        for _c in range(4):
            assert abs(search_result(_c, _t)[_bits(target_index(_c, _t), 2)] - 1.0) < 1e-12
    for name, builder in list(FIGURE_MAP.items()):
        if name.startswith("fig_36_"):
            plt.close(builder())
    plt.close(_draw_search_run(["red", "orange", "blue", "green"], "orange", True))
    plt.close(_draw_state_trace(3, True))
    plt.close(_draw_oracle_choice("green"))
    print("qc_support_m36 self-test OK:",
          sum(1 for k in FIGURE_MAP if k.startswith("fig_36_")), "figures")
