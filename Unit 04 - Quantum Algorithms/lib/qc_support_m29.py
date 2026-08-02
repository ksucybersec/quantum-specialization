"""_staging_03.py: staged figures, widgets, and toy code for Module 3.

Module 3: Quantum Teleportation and Deutsch's Algorithm.

This staging file is authored per the module-agent brief. It begins with
`from qc_support import *` so it can reuse the shared kit and register figures.
The lead later merges these definitions into qc_support.py and renders the PNGs.

Everything here runs headless: `python3 _staging_03.py` builds every figure and
calls each `_draw_*` helper once, exiting 0. Import `ipywidgets` INSIDE each
`widget_*` function so this file imports with no GUI dependency.
"""

from qc_support import *

import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch


# ===========================================================================
# Toy quantum routines (tested; the notebook shows these via inspect.getsource)
# ===========================================================================

def bell_phi_plus():
    """The shared entangled resource |phi+> = (|00> + |11>)/sqrt(2)."""
    return (tensor(KET0, KET0) + tensor(KET1, KET1)) / math.sqrt(2)


def teleport_pre_measure(alpha, beta):
    """Run the teleportation circuit up to (but not including) Alice's measurement.

    Alice holds an unknown qubit alpha|0> + beta|1> plus her half of a shared
    Bell pair; Bob holds the other half. We build the three-qubit start state,
    apply CNOT (Alice's data qubit controls her Bell qubit), then a Hadamard on
    the data qubit. Returns the resulting three-qubit column vector. Qubit order
    is (data, Alice-Bell, Bob-Bell).
    """
    psi = alpha * KET0 + beta * KET1
    state = tensor(psi, bell_phi_plus())
    state = tensor(CNOT, I2) @ state          # CNOT on qubits 0 (control), 1 (target)
    state = tensor(H, I2, I2) @ state          # Hadamard on the data qubit
    return state


def teleport_bob_branch(state, alice_bits):
    """Given the pre-measurement state and Alice's two-bit outcome, return Bob's
    (unnormalized then normalized) residual qubit before any correction."""
    a, b = int(alice_bits[0]), int(alice_bits[1])
    amp = np.zeros((2, 1), dtype=complex)
    for bob in (0, 1):
        amp[bob, 0] = state.flatten()[a * 4 + b * 2 + bob]
    return normalize(amp)


# Pauli correction Bob applies for each of Alice's four measurement outcomes.
TELEPORT_CORRECTION = {"00": I2, "01": X, "10": Z, "11": Z @ X}


def teleport_full(alpha, beta, alice_bits):
    """Return (bob_before_correction, bob_after_correction) for one branch.

    After correction the qubit equals alpha|0> + beta|1> up to a global phase.
    """
    state = teleport_pre_measure(alpha, beta)
    before = teleport_bob_branch(state, alice_bits)
    after = TELEPORT_CORRECTION[alice_bits] @ before
    return before, after


# The four one-bit functions f:{0,1}->{0,1}, given as (f(0), f(1)).
DEUTSCH_FUNCS = {"f0": (0, 0), "f1": (0, 1), "f2": (1, 0), "f3": (1, 1)}


def is_constant(f):
    """True if the one-bit function f=(f(0),f(1)) is constant, False if balanced."""
    return f[0] == f[1]


def oracle_Bf(f):
    """Reversible oracle B_f for a one-bit function f=(f(0),f(1)).

    Acts as B_f|a>|b> = |a>|b XOR f(a)>. Always a 4x4 permutation matrix, hence
    unitary. Basis order is 00, 01, 10, 11.
    """
    M = np.zeros((4, 4), dtype=complex)
    for a in (0, 1):
        for b in (0, 1):
            col = a * 2 + b
            row = a * 2 + (b ^ f[a])
            M[row, col] = 1.0
    return M


def deutsch_run(f):
    """Run Deutsch's algorithm on oracle B_f and return the top-qubit outcome.

    Prepares |0>|1>, applies H to both qubits, applies B_f (one query), applies
    H to the top qubit, then reads the top qubit. Returns (outcome_bit, probs)
    where probs maps the top-qubit value to its probability. The outcome equals
    f(0) XOR f(1): 0 means constant, 1 means balanced.
    """
    state = tensor(KET0, KET1)
    state = tensor(H, H) @ state
    state = oracle_Bf(f) @ state
    state = tensor(H, I2) @ state
    p = measure_probs(state)
    top = {}
    for label, val in p.items():
        top[label[0]] = top.get(label[0], 0.0) + val
    outcome = max(top, key=top.get)
    return int(outcome), top


def _controlled(control, target, gate, n=3):
    """Build the 2^n x 2^n matrix that applies `gate` to qubit `target` whenever
    qubit `control` is 1, for an n-qubit register (qubit 0 is the leftmost tensor
    factor). Used for the deferred-measurement teleportation circuit."""
    dim = 2 ** n
    M = np.zeros((dim, dim), dtype=complex)
    for basis in range(dim):
        bits = [(basis >> (n - 1 - q)) & 1 for q in range(n)]
        if bits[control] == 0:
            M[basis, basis] = 1.0
            continue
        out = np.zeros((dim, 1), dtype=complex)
        # apply the single-qubit gate on the target index
        for new_t in (0, 1):
            amp = gate[new_t, bits[target]]
            if amp == 0:
                continue
            nb = bits.copy()
            nb[target] = new_t
            idx = 0
            for b in nb:
                idx = (idx << 1) | b
            out[idx, 0] += amp
        M[:, basis:basis + 1] = out
    return M


def teleport_deferred_state(alpha, beta):
    """Run teleportation with deferred measurement as an all-quantum circuit.

    Qubit order is (data=Q, Alice-Bell=A, Ben-Bell=B). We prepare Q in
    alpha|0> + beta|1> and (A,B) in the Bell pair, apply CNOT(Q->A) and H(Q) as
    usual, then, instead of measuring and classically controlling, apply a quantum
    CX(A->B) and CZ(Q->B). By the principle of deferred measurement the final
    readout statistics match the standard protocol, and Ben's qubit B ends in the
    input state on every branch. Returns the final three-qubit column vector.
    """
    state = teleport_pre_measure(alpha, beta)          # after CNOT(Q->A), H(Q)
    state = _controlled(1, 2, X) @ state               # CX: A controls B
    state = _controlled(0, 2, Z) @ state               # CZ: Q controls B
    return state


def teleport_deferred_bob_probs(alpha, beta):
    """Born-rule probabilities for Ben's qubit (B) after deferred-measurement
    teleportation, marginalized over Alice's two qubits. For a valid input this
    equals {'0': |alpha|^2, '1': |beta|^2}, confirming Ben holds the input state."""
    state = teleport_deferred_state(alpha, beta)
    probs = probabilities(state)                        # over 000..111, order (Q,A,B)
    p0 = float(sum(probs[i] for i in range(8) if (i & 1) == 0))
    p1 = float(sum(probs[i] for i in range(8) if (i & 1) == 1))
    return {"0": p0, "1": p1}


# ===========================================================================
# Figures (static PNGs). Each fig_29_M() returns a Figure and is registered.
# ===========================================================================

def _circuit_wire(ax, y, x0, x1):
    ax.plot([x0, x1], [y, y], color=PALETTE["black"], lw=1.6, zorder=1)


def _gate_box(ax, x, y, label, fill, w=0.5, h=0.5):
    box = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                         boxstyle="round,pad=0.02,rounding_size=0.06",
                         linewidth=1.6, edgecolor=PALETTE["black"],
                         facecolor=fill, zorder=3)
    ax.add_patch(box)
    ax.text(x, y, label, ha="center", va="center", fontsize=12,
            color=PALETTE["black"], zorder=4)


def fig_29_1():
    """Teleportation circuit: CNOT + H on Alice's side, two classical bits to Bob,
    then Bob's conditional X and Z corrections."""
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    apply_base_style(ax)

    y_data, y_alice, y_bob = 3.0, 2.0, 1.0
    x_lo, x_hi = 0.4, 8.6
    for y in (y_data, y_alice, y_bob):
        _circuit_wire(ax, y, x_lo, x_hi)

    # input labels
    ax.text(0.1, y_data, r"$|\psi\rangle$", ha="right", va="center", fontsize=13, color=PALETTE["black"])
    ax.text(0.1, y_alice, r"$|\phi^+\rangle$", ha="right", va="center", fontsize=13, color=PALETTE["black"])
    ax.text(0.35, y_bob + 0.28, "(Bob's half)", ha="left", va="bottom", fontsize=8, color=PALETTE["black"])

    # CNOT: control on data, target on Alice's Bell qubit
    xc = 1.6
    ax.plot([xc, xc], [y_data, y_alice], color=PALETTE["black"], lw=1.6, zorder=2)
    ax.plot(xc, y_data, "o", color=PALETTE["black"], markersize=7, zorder=4)
    circ = plt.Circle((xc, y_alice), 0.18, fill=False, lw=1.6, color=PALETTE["black"], zorder=4)
    ax.add_patch(circ)
    ax.plot([xc - 0.18, xc + 0.18], [y_alice, y_alice], color=PALETTE["black"], lw=1.6, zorder=5)
    ax.plot([xc, xc], [y_alice - 0.18, y_alice + 0.18], color=PALETTE["black"], lw=1.6, zorder=5)

    # Hadamard on data qubit
    _gate_box(ax, 2.7, y_data, "H", PALETTE["fill_amber"])

    # measurement meters on Alice's two qubits
    for xm, y in [(3.7, y_data), (3.7, y_alice)]:
        _gate_box(ax, xm, y, "M", PALETTE["fill_blue"])

    # double classical wires to Bob's corrections
    ax.annotate("", xy=(6.1, y_bob + 0.10), xytext=(3.95, y_data),
                arrowprops=dict(arrowstyle="->", color=PALETTE["black"], lw=1.2, linestyle="--"))
    ax.annotate("", xy=(5.0, y_bob + 0.10), xytext=(3.95, y_alice),
                arrowprops=dict(arrowstyle="->", color=PALETTE["black"], lw=1.2, linestyle="--"))
    ax.text(4.7, 2.55, "2 classical bits", ha="center", va="center", fontsize=9, color=PALETTE["black"])

    # Bob's conditional X then Z
    _gate_box(ax, 5.4, y_bob, "X", PALETTE["fill_green"])
    _gate_box(ax, 6.4, y_bob, "Z", PALETTE["fill_pink"])
    ax.text(5.4, y_bob - 0.42, "if 2nd bit = 1", ha="center", va="top", fontsize=8, color=PALETTE["black"])
    ax.text(6.4, y_bob - 0.42, "if 1st bit = 1", ha="center", va="top", fontsize=8, color=PALETTE["black"])

    ax.text(8.75, y_bob, r"$|\psi\rangle$", ha="left", va="center", fontsize=13, color=PALETTE["black"])

    # Alice / Bob partition
    ax.axvline(4.4, color=PALETTE["purple"], lw=1.4, linestyle=":", zorder=0)
    ax.text(2.2, 3.75, "Alice", ha="center", fontsize=12, color=PALETTE["black"])
    ax.text(6.6, 3.75, "Bob", ha="center", fontsize=12, color=PALETTE["black"])

    ax.set_title("How to read: Alice's two meter (M) readouts travel as classical bits;\n"
                 "Bob applies X then Z only when the matching bit is 1, recovering the exact input state.",
                 fontsize=9)
    ax.set_xlim(-0.4, 9.4)
    ax.set_ylim(0.2, 4.1)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig


def fig_29_2():
    """Bar chart of Alice's four measurement outcomes: each occurs with probability
    1/4, and each dictates a specific Pauli correction for Bob."""
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    apply_base_style(ax)

    outcomes = ["00", "01", "10", "11"]
    probs = [0.25, 0.25, 0.25, 0.25]
    corr = ["none (I)", "X (NOT)", "Z", "X then Z"]
    colors = [PALETTE["fill_blue"], PALETTE["fill_amber"],
              PALETTE["fill_green"], PALETTE["fill_pink"]]

    xs = np.arange(len(outcomes))
    ax.bar(xs, probs, color=colors, edgecolor=PALETTE["black"], linewidth=1.4, width=0.6)
    for x, p, c in zip(xs, probs, corr):
        ax.text(x, p + 0.012, f"{p:.2f}", ha="center", va="bottom", fontsize=11, color=PALETTE["black"])
        ax.text(x, p / 2, c, ha="center", va="center", fontsize=10, color=PALETTE["black"])

    ax.set_xticks(xs)
    ax.set_xticklabels([f"Alice reads {o}" for o in outcomes], fontsize=10)
    ax.set_ylabel("probability", fontsize=11)
    ax.set_ylim(0, 0.32)
    ax.set_title("How to read: all four of Alice's outcomes are equally likely (0.25);\n"
                 "the label inside each bar is the correction Bob must apply for that outcome.",
                 fontsize=9)
    fig.tight_layout()
    return fig


def fig_29_3():
    """Deutsch's circuit: two Hadamards up front, one query to B_f, a final H on the
    top qubit, then a single measurement. The bottom qubit is discarded."""
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    apply_base_style(ax)

    y_top, y_bot = 2.2, 1.0
    x_lo, x_hi = 0.5, 8.2
    _circuit_wire(ax, y_top, x_lo, x_hi)
    _circuit_wire(ax, y_bot, x_lo, 6.6)

    ax.text(0.2, y_top, r"$|0\rangle$", ha="right", va="center", fontsize=13, color=PALETTE["black"])
    ax.text(0.2, y_bot, r"$|1\rangle$", ha="right", va="center", fontsize=13, color=PALETTE["black"])

    _gate_box(ax, 1.4, y_top, "H", PALETTE["fill_amber"])
    _gate_box(ax, 1.4, y_bot, "H", PALETTE["fill_amber"])

    # oracle spanning both wires
    orc = FancyBboxPatch((3.0 - 0.7, y_bot - 0.35), 1.4, (y_top - y_bot) + 0.7,
                         boxstyle="round,pad=0.02,rounding_size=0.06",
                         linewidth=1.8, edgecolor=PALETTE["black"],
                         facecolor=PALETTE["fill_purple"], zorder=3)
    ax.add_patch(orc)
    ax.text(3.0, (y_top + y_bot) / 2, r"$B_f$", ha="center", va="center", fontsize=15, color=PALETTE["black"])

    _gate_box(ax, 4.6, y_top, "H", PALETTE["fill_amber"])
    _gate_box(ax, 5.6, y_top, "M", PALETTE["fill_blue"])

    ax.text(6.9, y_bot, "trash", ha="left", va="center", fontsize=11, color=PALETTE["black"])
    ax.annotate("", xy=(6.85, y_bot), xytext=(6.6, y_bot),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=1.4))

    ax.annotate("", xy=(7.7, y_top), xytext=(5.85, y_top),
                arrowprops=dict(arrowstyle="->", color=PALETTE["black"], lw=1.4))
    ax.text(7.85, y_top, r"$f(0)\oplus f(1)$", ha="left", va="center", fontsize=12, color=PALETTE["black"])

    ax.set_title("How to read: one query to the oracle B_f, then a single measurement of the top qubit.\n"
                 "The readout is 0 when f is constant and 1 when f is balanced; the bottom qubit is discarded.",
                 fontsize=9)
    ax.set_xlim(-0.3, 10.2)
    ax.set_ylim(0.4, 3.1)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig


def fig_29_4():
    """Phase-kickback picture: the |-> target qubit is unchanged, while a (-1)^{f(a)}
    sign is stamped onto each branch of the control register."""
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    apply_base_style(ax)

    # left: control branches with signs; right: unchanged target
    ax.text(2.1, 3.55, "Control register (top qubit)", ha="center", fontsize=11, color=PALETTE["black"])
    ax.text(6.6, 3.55, "Target qubit", ha="center", fontsize=11, color=PALETTE["black"])

    # two control branches
    for i, (lbl, sign) in enumerate([(r"$|0\rangle$", r"$(-1)^{f(0)}$"),
                                     (r"$|1\rangle$", r"$(-1)^{f(1)}$")]):
        y = 2.6 - i * 1.1
        box = FancyBboxPatch((0.6, y - 0.32), 3.0, 0.64,
                             boxstyle="round,pad=0.02,rounding_size=0.06",
                             linewidth=1.6, edgecolor=PALETTE["black"],
                             facecolor=FILL_COLORS[i], zorder=2)
        ax.add_patch(box)
        ax.text(2.1, y, f"branch {lbl}: picks up {sign}", ha="center", va="center",
                fontsize=11, color=PALETTE["black"])

    # target box unchanged
    tbox = FancyBboxPatch((4.9, 1.2), 3.4, 1.9,
                          boxstyle="round,pad=0.02,rounding_size=0.06",
                          linewidth=1.8, edgecolor=PALETTE["black"],
                          facecolor=PALETTE["fill_green"], zorder=2)
    ax.add_patch(tbox)
    ax.text(6.6, 2.45, r"$|-\rangle=\frac{1}{\sqrt{2}}(|0\rangle-|1\rangle)$",
            ha="center", va="center", fontsize=12, color=PALETTE["black"])
    ax.text(6.6, 1.65, "stays exactly the same\n(then thrown away)",
            ha="center", va="center", fontsize=10, color=PALETTE["black"])

    ax.annotate("", xy=(4.85, 2.05), xytext=(3.7, 2.05),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["black"], lw=1.6))
    ax.text(4.28, 2.28, "kickback", ha="center", va="bottom", fontsize=9, color=PALETTE["black"])

    ax.set_title("How to read: applying B_f with a |-> target leaves the target unchanged\n"
                 "but stamps a (-1)^{f(a)} sign onto each control branch. That sign carries the answer.",
                 fontsize=9)
    ax.set_xlim(0.2, 10.6)
    ax.set_ylim(0.8, 3.9)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig


register_figure("fig_29_1_teleportation_circuit.png", fig_29_1)
register_figure("fig_29_2_alice_outcomes.png", fig_29_2)
register_figure("fig_29_3_deutsch_circuit.png", fig_29_3)
register_figure("fig_29_4_phase_kickback.png", fig_29_4)


# ===========================================================================
# Interactive widgets (>=3). Each has a testable _draw_* plus a thin widget_*.
# ===========================================================================

def _draw_teleport_branch(alpha, beta, alice_bits, apply_correction):
    """Draw Bob's qubit for one of Alice's outcomes, before or after correction,
    against the target state. Amplitudes are shown as a two-bar chart."""
    nrm = math.hypot(alpha, beta)
    if nrm == 0:
        alpha, beta, nrm = 1.0, 0.0, 1.0
    alpha, beta = alpha / nrm, beta / nrm

    before, after = teleport_full(alpha, beta, alice_bits)
    bob = after if apply_correction else before
    bob = bob.flatten().real
    target = np.array([alpha, beta])

    # fix global sign of bob for readability
    ref = bob[np.argmax(np.abs(bob))]
    if ref < 0:
        bob = -bob

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    apply_base_style(ax)
    xs = np.array([0, 1])
    w = 0.34
    ax.bar(xs - w / 2, target, width=w, color=PALETTE["fill_blue"],
           edgecolor=PALETTE["black"], linewidth=1.3, label="target (Alice's input)")
    ax.bar(xs + w / 2, bob, width=w, color=PALETTE["fill_pink"],
           edgecolor=PALETTE["black"], linewidth=1.3,
           label="Bob's qubit " + ("(after correction)" if apply_correction else "(before correction)"))

    for x, t, b in zip(xs, target, bob):
        ax.text(x - w / 2, t + 0.02 * np.sign(t or 1), f"{t:.2f}", ha="center",
                va="bottom" if t >= 0 else "top", fontsize=9, color=PALETTE["black"])
        ax.text(x + w / 2, b + 0.02 * np.sign(b or 1), f"{b:.2f}", ha="center",
                va="bottom" if b >= 0 else "top", fontsize=9, color=PALETTE["black"])

    matched = np.allclose(bob, target, atol=1e-6)
    corr_label = {"00": "I (none)", "01": "X", "10": "Z", "11": "X then Z"}[alice_bits]
    verdict = "MATCH: Bob holds the input" if matched else "MISMATCH: needs the correction"
    ax.set_xticks(xs)
    ax.set_xticklabels([r"amplitude of $|0\rangle$", r"amplitude of $|1\rangle$"], fontsize=10)
    ax.set_ylim(-1.15, 1.25)
    ax.axhline(0, color=PALETTE["black"], lw=1.0)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"Alice reads {alice_bits}  ->  correction {corr_label}\n{verdict}", fontsize=10)
    fig.tight_layout()
    return fig


def widget_teleport_branch():
    """Interactive: pick Alice's input amplitudes and her measured outcome, then
    toggle the Pauli correction on and off to watch Bob's qubit snap onto the input."""
    import ipywidgets as w
    from IPython.display import display

    alpha = w.FloatSlider(value=0.6, min=-1.0, max=1.0, step=0.05, description="alpha")
    beta = w.FloatSlider(value=0.8, min=-1.0, max=1.0, step=0.05, description="beta")
    bits = w.Dropdown(options=["00", "01", "10", "11"], value="10", description="Alice reads")
    corr = w.Checkbox(value=False, description="apply correction")
    out = w.Output()

    def render(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_teleport_branch(alpha.value, beta.value, bits.value, corr.value)
            show_and_close(fig)

    for c in (alpha, beta, bits, corr):
        c.observe(render, names="value")
    render()
    display(w.VBox([alpha, beta, bits, corr, out]))


def _draw_oracle_matrix(fname):
    """Draw the 4x4 permutation matrix of oracle B_f for the chosen function, with
    a truth-table strip and a constant/balanced verdict."""
    f = DEUTSCH_FUNCS[fname]
    M = oracle_Bf(f).real.astype(int)
    kind = "constant" if is_constant(f) else "balanced"

    fig, (axt, axm) = plt.subplots(1, 2, figsize=(9.0, 4.0),
                                   gridspec_kw={"width_ratios": [1, 1.4]})
    apply_base_style(axt)
    apply_base_style(axm)

    # truth table strip
    axt.axis("off")
    axt.set_xlim(0, 3)
    axt.set_ylim(0, 4)
    axt.text(1.5, 3.6, f"Function {fname}", ha="center", fontsize=13, color=PALETTE["black"])
    axt.text(0.7, 3.0, "a", ha="center", fontsize=11, color=PALETTE["black"])
    axt.text(2.1, 3.0, "f(a)", ha="center", fontsize=11, color=PALETTE["black"])
    for i, a in enumerate((0, 1)):
        y = 2.3 - i * 0.7
        fill = PALETTE["fill_green"] if f[a] == 0 else PALETTE["fill_pink"]
        axt.add_patch(Rectangle((1.6, y - 0.28), 1.0, 0.56, facecolor=fill,
                                edgecolor=PALETTE["black"], lw=1.2))
        axt.text(0.7, y, str(a), ha="center", va="center", fontsize=12, color=PALETTE["black"])
        axt.text(2.1, y, str(f[a]), ha="center", va="center", fontsize=12, color=PALETTE["black"])
    vcolor = PALETTE["fill_blue"] if kind == "constant" else PALETTE["fill_amber"]
    axt.add_patch(FancyBboxPatch((0.35, 0.2), 2.3, 0.7,
                                 boxstyle="round,pad=0.02,rounding_size=0.08",
                                 facecolor=vcolor, edgecolor=PALETTE["black"], lw=1.4))
    axt.text(1.5, 0.55, f"f is {kind}", ha="center", va="center", fontsize=12, color=PALETTE["black"])

    # matrix grid
    labels = ["00", "01", "10", "11"]
    axm.set_xlim(0, 4)
    axm.set_ylim(0, 4)
    axm.set_xticks(np.arange(4) + 0.5)
    axm.set_yticks(np.arange(4) + 0.5)
    axm.set_xticklabels(labels, fontsize=10)
    axm.set_yticklabels(labels[::-1], fontsize=10)
    axm.set_xlabel("input column", fontsize=10)
    axm.set_ylabel("output row", fontsize=10)
    for r in range(4):
        for c in range(4):
            val = M[r, c]
            yy = 3 - r
            fill = PALETTE["fill_purple"] if val == 1 else PALETTE["white"]
            axm.add_patch(Rectangle((c, yy), 1, 1, facecolor=fill,
                                    edgecolor=PALETTE["black"], lw=1.2))
            axm.text(c + 0.5, yy + 0.5, str(val), ha="center", va="center",
                     fontsize=11, color=PALETTE["black"])
    axm.set_title(f"B_f is a permutation matrix (unitary)", fontsize=10)
    fig.suptitle("How to read: each column has exactly one 1, so B_f is a reversible permutation.",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def widget_oracle_matrix():
    """Interactive: choose one of the four one-bit functions and watch its reversible
    oracle matrix B_f, its truth table, and the constant/balanced verdict update."""
    import ipywidgets as w
    from IPython.display import display

    pick = w.Dropdown(options=list(DEUTSCH_FUNCS.keys()), value="f2", description="function")
    out = w.Output()

    def render(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_oracle_matrix(pick.value)
            show_and_close(fig)

    pick.observe(render, names="value")
    render()
    display(w.VBox([pick, out]))


def _draw_deutsch_run(fname):
    """Draw the top-qubit measurement distribution after Deutsch's algorithm on B_f,
    with the read-out bit and the constant/balanced conclusion."""
    f = DEUTSCH_FUNCS[fname]
    outcome, top = deutsch_run(f)
    kind = "constant" if is_constant(f) else "balanced"

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    apply_base_style(ax)
    p0 = top.get("0", 0.0)
    p1 = top.get("1", 0.0)
    ax.bar([0, 1], [p0, p1],
           color=[PALETTE["fill_blue"], PALETTE["fill_amber"]],
           edgecolor=PALETTE["black"], linewidth=1.4, width=0.55)
    for x, p in zip([0, 1], [p0, p1]):
        ax.text(x, p + 0.02, f"{p:.2f}", ha="center", va="bottom", fontsize=11, color=PALETTE["black"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["measure 0\n(would mean constant)", "measure 1\n(would mean balanced)"], fontsize=9)
    ax.set_ylabel("probability", fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_title(f"Function {fname} = (f(0),f(1))=({f[0]},{f[1]})  ->  one query reads {outcome}\n"
                 f"f(0) XOR f(1) = {f[0] ^ f[1]}, so f is {kind} (certain, single shot)", fontsize=10)
    fig.tight_layout()
    return fig


def widget_deutsch_run():
    """Interactive: choose any of the four functions and see that a single query to
    Deutsch's circuit reads f(0) XOR f(1) with certainty, correctly labeling it."""
    import ipywidgets as w
    from IPython.display import display

    pick = w.Dropdown(options=list(DEUTSCH_FUNCS.keys()), value="f1", description="function")
    out = w.Output()

    def render(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_deutsch_run(pick.value)
            show_and_close(fig)

    pick.observe(render, names="value")
    render()
    display(w.VBox([pick, out]))


# ===========================================================================
# Headless self-test: build every figure and call each _draw_* once.
# ===========================================================================

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg", force=True)

    # sanity checks on the toy routines
    for name, f in DEUTSCH_FUNCS.items():
        M = oracle_Bf(f)
        assert np.allclose(M @ M.conj().T, np.eye(4)), f"{name} oracle not unitary"
        outcome, _ = deutsch_run(f)
        assert outcome == (f[0] ^ f[1]), f"{name} Deutsch outcome wrong"
    # f2 matches the source's worked permutation matrix
    assert np.array_equal(oracle_Bf(DEUTSCH_FUNCS["f2"]).real.astype(int),
                          np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))

    a, b = 0.6, 0.8
    for bits in ("00", "01", "10", "11"):
        _, after = teleport_full(a, b, bits)
        after = after.flatten()
        target = np.array([a, b], dtype=complex)
        ratio = after[np.argmax(np.abs(after))] / target[np.argmax(np.abs(after))]
        assert np.allclose(after, ratio * target, atol=1e-9), f"teleport branch {bits} failed"

    # build every registered figure
    for fn in (fig_29_1, fig_29_2, fig_29_3, fig_29_4):
        fig = fn()
        plt.close(fig)

    # call each _draw_* once
    plt.close(_draw_teleport_branch(0.6, 0.8, "10", True))
    plt.close(_draw_teleport_branch(0.5, -0.5, "11", False))
    plt.close(_draw_oracle_matrix("f2"))
    plt.close(_draw_deutsch_run("f1"))

    print("staging_03 self-test OK:",
          f"{len(FIGURE_MAP)} figures registered, all toy checks passed")
