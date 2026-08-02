"""qc_support_m28.py: figures, widgets, and toy code for Module 28.

Module 28. Superdense Coding and Quantum Teleportation.

This file supports Module 28. It begins with
`from qc_support import *` so it can reuse the shared quantum kit and figure
infrastructure, and it MUST run headless with no error:

    cd project && python3 _staging_02.py

The `if __name__ == "__main__"` self-test at the bottom builds every figure and
calls each `_draw_*` helper once, using the Agg backend, so a headless run
exercises all drawing code. The lead later merges these definitions into
qc_support.py and renders the PNGs.

Design rules (repeated from qc_support.py):
  * All fonts are BLACK. Colors are bright and saturated, no pastels, no gray.
  * `_draw_*` helpers must NOT force a Matplotlib backend; only save_fig does.
"""

from qc_support import *

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle


# ===========================================================================
# TOY CODE (tested helpers reused verbatim in the notebook via inspect)
# ===========================================================================

def superdense_encode(a, b, epr=None):
    """Alice's encoding step of superdense coding.

    Alice holds qubit A (the first of a shared EPR pair). To send classical
    bits (a, b) she conditionally applies Z when a == 1 and X when b == 1 to her
    qubit, leaving Bob's qubit B untouched. Returns the two-qubit column vector
    of the pair (A, B) after encoding.
    """
    if epr is None:
        epr = (ket("00") + ket("11")) / np.sqrt(2)
    op = I2
    if a == 1:
        op = Z @ op
    if b == 1:
        op = X @ op
    return tensor(op, I2) @ epr


def superdense_decode(state):
    """Bob's decoding step: CNOT with A as control and B as target, then a
    Hadamard on A. Returns the two-qubit column vector Bob then measures."""
    return tensor(H, I2) @ (CNOT @ state)


def superdense_roundtrip(a, b):
    """Full superdense-coding round trip. Returns the dict of measurement
    probabilities Bob observes; it should place all weight on the string 'ab'."""
    return measure_probs(superdense_decode(superdense_encode(a, b)))


def inner_product(psi, phi):
    """Inner product <psi|phi> of two column vectors, defined as the conjugate
    transpose of psi times phi. Returns a complex scalar. The Euclidean norm of
    a vector is the square root of its inner product with itself."""
    return complex(np.vdot(psi.flatten(), phi.flatten()))


def is_orthonormal(vectors, tol=1e-9):
    """Return True if the given list of column vectors forms an orthonormal set,
    meaning every vector is a unit vector and every distinct pair has inner
    product zero: <psi_j|psi_k> = 1 when j == k and 0 otherwise."""
    m = len(vectors)
    for j in range(m):
        for k in range(m):
            ip = inner_product(vectors[j], vectors[k])
            target = 1.0 if j == k else 0.0
            if abs(ip - target) > tol:
                return False
    return True


def projector(vectors):
    """Build the projection matrix onto the span of an orthonormal set, formed as
    the sum over |psi_k><psi_k|. The result is Hermitian (equal to its conjugate
    transpose) and idempotent (its square equals itself)."""
    dim = vectors[0].shape[0]
    P = np.zeros((dim, dim), dtype=complex)
    for v in vectors:
        v = v.reshape(dim, 1)
        P = P + v @ v.conj().T
    return P


def projective_measure(state, projectors):
    """Apply a projective measurement to a pure state. `projectors` is a dict
    mapping an outcome label to a projection matrix; the matrices must sum to the
    identity. Returns {outcome: (probability, renormalized_post_state)} using the
    rule prob = || P|psi> ||^2 and post-state = P|psi> / || P|psi> ||."""
    out = {}
    for label, P in projectors.items():
        vec = P @ state
        prob = float(np.vdot(vec, vec).real)
        if prob > 1e-12:
            out[label] = (prob, vec / np.sqrt(prob))
        else:
            out[label] = (0.0, None)
    return out


def differ_by_global_phase(psi, phi, tol=1e-9):
    """Return True if two unit vectors differ only by a global phase, that is
    phi = alpha psi for some complex alpha on the unit circle. Such states are
    physically indistinguishable. A relative phase, which changes only some of
    the entries, returns False."""
    psi = psi.flatten()
    phi = phi.flatten()
    idx = int(np.argmax(np.abs(psi)))
    if abs(psi[idx]) < tol:
        return False
    alpha = phi[idx] / psi[idx]
    if abs(abs(alpha) - 1.0) > tol:
        return False
    return bool(np.allclose(phi, alpha * psi, atol=tol))


def partial_measure(state, qubit):
    """Measure a single qubit (0-indexed, leftmost = 0) of an n-qubit pure
    state. Returns {outcome_bit: (probability, renormalized_post_state)}.

    The method mirrors the "cross off inconsistent terms, then renormalize"
    recipe: for each outcome value of the chosen qubit, keep only the basis
    amplitudes whose bit at that position matches, read off the probability as
    the squared norm of that partial vector, and divide by its norm to get the
    post-measurement state.
    """
    amps = state.flatten()
    dim = len(amps)
    n = int(round(np.log2(dim)))
    out = {}
    for bit in (0, 1):
        vec = np.zeros((dim, 1), dtype=complex)
        for i in range(dim):
            label = format(i, f"0{n}b")
            if int(label[qubit]) == bit:
                vec[i, 0] = amps[i]
        prob = float(np.vdot(vec, vec).real)
        if prob > 1e-12:
            out[bit] = (prob, vec / np.sqrt(prob))
        else:
            out[bit] = (0.0, None)
    return out


# ===========================================================================
# FIGURES
# ===========================================================================

def _circuit_wire(ax, y, x0, x1):
    ax.plot([x0, x1], [y, y], color=PALETTE["black"], lw=1.8, zorder=1)


def _double_wire(ax, y, x0, x1):
    ax.plot([x0, x1], [y + 0.045, y + 0.045], color=PALETTE["black"], lw=1.4, zorder=1)
    ax.plot([x0, x1], [y - 0.045, y - 0.045], color=PALETTE["black"], lw=1.4, zorder=1)


def _gate_box(ax, x, y, label, fill, w=0.5, h=0.5):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h,
                           facecolor=fill, edgecolor=PALETTE["black"],
                           lw=1.8, zorder=3))
    ax.text(x, y, label, ha="center", va="center", color=PALETTE["black"],
            fontsize=13, fontweight="bold", zorder=4)


def _control_dot(ax, x, y):
    ax.add_patch(Circle((x, y), 0.06, facecolor=PALETTE["black"],
                        edgecolor=PALETTE["black"], zorder=4))


def _target_circle(ax, x, y):
    ax.add_patch(Circle((x, y), 0.16, facecolor=PALETTE["white"],
                        edgecolor=PALETTE["black"], lw=1.8, zorder=4))
    ax.plot([x, x], [y - 0.16, y + 0.16], color=PALETTE["black"], lw=1.6, zorder=5)
    ax.plot([x - 0.16, x + 0.16], [y, y], color=PALETTE["black"], lw=1.6, zorder=5)


def fig_28_1():
    """Superdense coding as a labeled circuit: Alice's conditional Z and X, the
    single transmitted qubit, then Bob's CNOT, Hadamard, and measurement."""
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    yA, yB = 1.2, 0.2
    _circuit_wire(ax, yA, 0.3, 8.6)
    _circuit_wire(ax, yB, 0.3, 8.6)

    ax.text(0.15, yA, "A", ha="right", va="center", fontsize=12,
            fontweight="bold", color=PALETTE["black"])
    ax.text(0.15, yB, "B", ha="right", va="center", fontsize=12,
            fontweight="bold", color=PALETTE["black"])
    ax.text(-0.4, 2.05, r"shared EPR pair  $\frac{1}{\sqrt{2}}(|00\rangle+|11\rangle)$",
            ha="left", va="center", fontsize=11, color=PALETTE["black"])

    # Alice's conditional gates on A
    _gate_box(ax, 1.6, yA, "Z", PALETTE["fill_amber"])
    _gate_box(ax, 2.5, yA, "X", PALETTE["fill_pink"])
    ax.text(1.6, yA + 0.5, "if a=1", ha="center", fontsize=9, color=PALETTE["black"])
    ax.text(2.5, yA + 0.5, "if b=1", ha="center", fontsize=9, color=PALETTE["black"])

    # transmission marker
    ax.axvline(3.35, ymin=0.05, ymax=0.75, color=PALETTE["blue"], lw=1.4, ls="--")
    ax.text(3.35, 1.75, "send A", ha="center", fontsize=10,
            color=PALETTE["black"], fontweight="bold")

    # Bob's CNOT (control A, target B)
    xc = 4.6
    _control_dot(ax, xc, yA)
    _target_circle(ax, xc, yB)
    ax.plot([xc, xc], [yB, yA], color=PALETTE["black"], lw=1.6, zorder=2)

    # Bob's Hadamard on A, then measurements
    _gate_box(ax, 5.9, yA, "H", PALETTE["fill_blue"])
    _gate_box(ax, 7.2, yA, "M", PALETTE["fill_green"])
    _gate_box(ax, 7.2, yB, "M", PALETTE["fill_green"])
    _double_wire(ax, yA, 7.45, 8.6)
    _double_wire(ax, yB, 7.45, 8.6)
    ax.text(8.7, yA, r"$= a$", ha="left", va="center", fontsize=12,
            color=PALETTE["black"])
    ax.text(8.7, yB, r"$= b$", ha="left", va="center", fontsize=12,
            color=PALETTE["black"])

    # Alice / Bob brackets
    ax.text(2.0, -0.45, "Alice", ha="center", fontsize=12, fontweight="bold",
            color=PALETTE["blue"])
    ax.text(6.3, -0.45, "Bob", ha="center", fontsize=12, fontweight="bold",
            color=PALETTE["orange"])

    ax.set_title("Superdense coding: 2 classical bits ride on 1 qubit plus a shared EPR pair",
                 fontsize=12, fontweight="bold")
    ax.text(-0.4, 2.55,
            "How to read: time flows left to right; Alice tweaks her qubit A, sends it, "
            "Bob undoes the entanglement and reads a,b.",
            ha="left", fontsize=9.5, color=PALETTE["black"])
    ax.set_xlim(-0.7, 10.4)
    ax.set_ylim(-0.7, 2.85)
    ax.axis("off")
    fig.tight_layout()
    return fig


def fig_28_2():
    """A legend of circuit-diagram symbols: single wire, classical double wire,
    a single-qubit gate box, a measurement box, and the CNOT control/target."""
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    rows = [3.2, 2.4, 1.6, 0.8, 0.0]

    # single qubit wire
    _circuit_wire(ax, rows[0], 0.4, 2.2)
    ax.text(2.5, rows[0], "single qubit (a horizontal line)", va="center",
            fontsize=11, color=PALETTE["black"])

    # classical double wire
    _double_wire(ax, rows[1], 0.4, 2.2)
    ax.text(2.5, rows[1], "classical bit (double line, e.g. a measurement result)",
            va="center", fontsize=11, color=PALETTE["black"])

    # gate box
    _circuit_wire(ax, rows[2], 0.4, 2.2)
    _gate_box(ax, 1.3, rows[2], "U", PALETTE["fill_blue"])
    ax.text(2.5, rows[2], "single-qubit gate (a labeled box, output = U|psi>)",
            va="center", fontsize=11, color=PALETTE["black"])

    # measurement box
    _circuit_wire(ax, rows[3], 0.4, 1.3)
    _gate_box(ax, 1.3, rows[3], "M", PALETTE["fill_green"])
    _double_wire(ax, rows[3], 1.55, 2.2)
    ax.text(2.5, rows[3], "measurement (box with M, emits a classical bit)",
            va="center", fontsize=11, color=PALETTE["black"])

    # CNOT
    _circuit_wire(ax, rows[4] + 0.25, 0.4, 2.2)
    _circuit_wire(ax, rows[4] - 0.25, 0.4, 2.2)
    _control_dot(ax, 1.3, rows[4] + 0.25)
    _target_circle(ax, 1.3, rows[4] - 0.25)
    ax.plot([1.3, 1.3], [rows[4] - 0.25, rows[4] + 0.25],
            color=PALETTE["black"], lw=1.6)
    ax.text(2.5, rows[4], "controlled-NOT (dot = control, circled-plus = target)",
            va="center", fontsize=11, color=PALETTE["black"])

    ax.set_title("Reading a quantum circuit diagram: the common symbols",
                 fontsize=12, fontweight="bold")
    ax.text(0.4, 3.9, "How to read: each row shows one symbol on the left and its meaning on the right.",
            fontsize=9.5, color=PALETTE["black"])
    ax.set_xlim(-0.3, 8.4)
    ax.set_ylim(-0.6, 4.2)
    ax.axis("off")
    fig.tight_layout()
    return fig


def fig_28_3():
    """The H-CNOT-H identity: sandwiching a CNOT between Hadamards on both wires
    swaps the roles of control and target."""
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10.0, 3.6))

    def draw_left(ax):
        yA, yB = 1.0, 0.0
        _circuit_wire(ax, yA, 0.3, 4.7)
        _circuit_wire(ax, yB, 0.3, 4.7)
        ax.text(0.15, yA, "a", ha="right", va="center", fontsize=12,
                fontweight="bold", color=PALETTE["black"])
        ax.text(0.15, yB, "b", ha="right", va="center", fontsize=12,
                fontweight="bold", color=PALETTE["black"])
        _gate_box(ax, 1.0, yA, "H", PALETTE["fill_blue"])
        _gate_box(ax, 1.0, yB, "H", PALETTE["fill_blue"])
        _control_dot(ax, 2.3, yA)
        _target_circle(ax, 2.3, yB)
        ax.plot([2.3, 2.3], [yB, yA], color=PALETTE["black"], lw=1.6)
        _gate_box(ax, 3.6, yA, "H", PALETTE["fill_blue"])
        _gate_box(ax, 3.6, yB, "H", PALETTE["fill_blue"])
        ax.set_title("H on both wires, CNOT, H on both wires",
                     fontsize=11, fontweight="bold")
        ax.set_xlim(-0.4, 5.0)
        ax.set_ylim(-0.9, 1.9)
        ax.axis("off")

    def draw_right(ax):
        yA, yB = 1.0, 0.0
        _circuit_wire(ax, yA, 0.3, 3.0)
        _circuit_wire(ax, yB, 0.3, 3.0)
        ax.text(0.15, yA, "a", ha="right", va="center", fontsize=12,
                fontweight="bold", color=PALETTE["black"])
        ax.text(0.15, yB, "b", ha="right", va="center", fontsize=12,
                fontweight="bold", color=PALETTE["black"])
        _target_circle(ax, 1.6, yA)   # target now on top wire
        _control_dot(ax, 1.6, yB)     # control now on bottom wire
        ax.plot([1.6, 1.6], [yB, yA], color=PALETTE["black"], lw=1.6)
        ax.text(3.2, yA, r"$|a\oplus b\rangle$", ha="left", va="center",
                fontsize=11, color=PALETTE["black"])
        ax.text(3.2, yB, r"$|b\rangle$", ha="left", va="center",
                fontsize=11, color=PALETTE["black"])
        ax.set_title("equals a CNOT with the roles reversed",
                     fontsize=11, fontweight="bold")
        ax.set_xlim(-0.4, 4.6)
        ax.set_ylim(-0.9, 1.9)
        ax.axis("off")

    draw_left(axL)
    draw_right(axR)
    fig.suptitle("How to read: the left circuit and the right gate act identically on every input",
                 fontsize=10.5, y=0.02, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


register_figure("fig_28_1_superdense_circuit.png", fig_28_1)
register_figure("fig_28_2_circuit_symbols.png", fig_28_2)
register_figure("fig_28_3_hcnoth_identity.png", fig_28_3)


# ===========================================================================
# WIDGETS
# ===========================================================================

def _draw_superdense(a, b):
    """Bar chart of Bob's measurement probabilities for a chosen (a, b), showing
    that the round trip lands all weight on the two-bit string 'ab'."""
    probs = superdense_roundtrip(a, b)
    labels = ["00", "01", "10", "11"]
    vals = [probs.get(lbl, 0.0) for lbl in labels]
    target = f"{a}{b}"

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colors = [PALETTE["fill_green"] if lbl == target else PALETTE["fill_blue"]
              for lbl in labels]
    ax.bar(labels, vals, color=colors, edgecolor=PALETTE["black"], lw=1.5)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.03, f"{v:.2f}", ha="center", color=PALETTE["black"],
                fontsize=11, fontweight="bold")
    apply_base_style(ax)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("probability Bob reads this string")
    ax.set_xlabel("two-bit measurement outcome")
    ax.set_title(f"Alice sent (a,b) = ({a},{b}); Bob's outcome is '{target}' with certainty",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def widget_superdense():
    """Interactive: pick Alice's two classical bits and watch Bob decode them
    exactly from the single transmitted qubit."""
    import ipywidgets as widgets
    from IPython.display import display

    a = widgets.ToggleButtons(options=[("a = 0", 0), ("a = 1", 1)], description="bit a")
    b = widgets.ToggleButtons(options=[("b = 0", 0), ("b = 1", 1)], description="bit b")
    out = widgets.Output()

    def refresh(*_):
        with out:
            out.clear_output(wait=True)
            show_and_close(_draw_superdense(a.value, b.value))

    a.observe(refresh, "value")
    b.observe(refresh, "value")
    refresh()
    display(widgets.VBox([a, b, out]))


def _draw_gate_effect(gate_name, in_a, in_b):
    """Show the amplitudes of a two-qubit computational-basis input before and
    after a chosen two-qubit gate (CNOT, reversed CNOT, or the H-CNOT-H circuit).
    Lets the learner confirm the H-CNOT-H identity input by input."""
    gates = {
        "CNOT (A controls B)": CNOT,
        "reversed CNOT (B controls A)":
            np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]],
                     dtype=complex),
        "H-CNOT-H sandwich": tensor(H, H) @ CNOT @ tensor(H, H),
    }
    U = gates[gate_name]
    inp = ket(f"{in_a}{in_b}")
    outp = U @ inp
    labels = ["00", "01", "10", "11"]
    in_vals = np.real(inp.flatten())
    out_vals = np.real(outp.flatten())

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    x = np.arange(4)
    ax.bar(x - 0.2, in_vals, width=0.4, color=PALETTE["fill_amber"],
           edgecolor=PALETTE["black"], lw=1.4, label="input amplitude")
    ax.bar(x + 0.2, out_vals, width=0.4, color=PALETTE["fill_purple"],
           edgecolor=PALETTE["black"], lw=1.4, label="output amplitude")
    apply_base_style(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([f"|{l}>" for l in labels])
    ax.set_ylim(-1.2, 1.2)
    ax.axhline(0, color=PALETTE["black"], lw=1.0)
    ax.set_ylabel("real amplitude")
    ax.legend(loc="upper right", framealpha=1.0)
    out_label = dirac(outp)
    ax.set_title(f"{gate_name}\ninput |{in_a}{in_b}>  ->  {out_label}",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    return fig


def widget_gate_explorer():
    """Interactive: choose a two-qubit gate and a basis input, and watch the
    output. Toggling CNOT vs reversed CNOT vs H-CNOT-H reveals the identity."""
    import ipywidgets as widgets
    from IPython.display import display

    gate = widgets.Dropdown(
        options=["CNOT (A controls B)", "reversed CNOT (B controls A)",
                 "H-CNOT-H sandwich"],
        description="gate")
    ina = widgets.ToggleButtons(options=[("A=0", 0), ("A=1", 1)], description="input A")
    inb = widgets.ToggleButtons(options=[("B=0", 0), ("B=1", 1)], description="input B")
    out = widgets.Output()

    def refresh(*_):
        with out:
            out.clear_output(wait=True)
            show_and_close(_draw_gate_effect(gate.value, ina.value, inb.value))

    for w in (gate, ina, inb):
        w.observe(refresh, "value")
    refresh()
    display(widgets.VBox([gate, ina, inb, out]))


def _draw_partial_measure(c00, c01, c10, c11, which):
    """Take a (real) two-qubit state from four slider amplitudes, normalize it,
    measure the chosen qubit, and display the two outcome probabilities and the
    renormalized post-measurement states."""
    raw = (c00 * ket("00") + c01 * ket("01")
           + c10 * ket("10") + c11 * ket("11"))
    nrm = np.linalg.norm(raw)
    if nrm < 1e-9:
        raw = ket("00")
        nrm = 1.0
    state = raw / nrm
    res = partial_measure(state, which)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.4, 3.8),
                                   gridspec_kw={"width_ratios": [1, 1.3]})

    # left: the two outcome probabilities
    p0 = res[0][0]
    p1 = res[1][0]
    ax0.bar(["outcome 0", "outcome 1"], [p0, p1],
            color=[PALETTE["fill_blue"], PALETTE["fill_pink"]],
            edgecolor=PALETTE["black"], lw=1.5)
    for i, v in enumerate([p0, p1]):
        ax0.text(i, v + 0.03, f"{v:.2f}", ha="center", color=PALETTE["black"],
                 fontsize=11, fontweight="bold")
    apply_base_style(ax0)
    ax0.set_ylim(0, 1.15)
    ax0.set_ylabel("probability")
    ax0.set_title(f"measuring qubit {which} (0 = left qubit)",
                  fontsize=10.5, fontweight="bold")

    # right: the post-measurement states as text
    ax1.axis("off")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.text(0.02, 0.92, "state before measurement:", fontsize=10,
             fontweight="bold", color=PALETTE["black"])
    ax1.text(0.05, 0.82, dirac(state), fontsize=10, color=PALETTE["black"])
    ax1.text(0.02, 0.62, "if outcome 0 (renormalized):", fontsize=10,
             fontweight="bold", color=PALETTE["black"])
    ax1.text(0.05, 0.52, dirac(res[0][1]) if res[0][1] is not None else "(cannot occur)",
             fontsize=10, color=PALETTE["black"])
    ax1.text(0.02, 0.32, "if outcome 1 (renormalized):", fontsize=10,
             fontweight="bold", color=PALETTE["black"])
    ax1.text(0.05, 0.22, dirac(res[1][1]) if res[1][1] is not None else "(cannot occur)",
             fontsize=10, color=PALETTE["black"])
    fig.suptitle("Partial measurement: cross off inconsistent terms, then renormalize",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def widget_partial_measure():
    """Interactive: dial four amplitudes of a two-qubit state, choose which
    qubit to measure, and watch the outcome probabilities and the renormalized
    post-measurement states update."""
    import ipywidgets as widgets
    from IPython.display import display

    def slider(desc, val):
        return widgets.FloatSlider(value=val, min=-1.0, max=1.0, step=0.1,
                                   description=desc, continuous_update=False)

    c00 = slider("c(00)", 0.0)
    c01 = slider("c(01)", 0.5)
    c10 = slider("c(10)", 0.5)
    c11 = slider("c(11)", 0.707)
    which = widgets.ToggleButtons(options=[("measure qubit 0", 0),
                                           ("measure qubit 1", 1)],
                                  description="target")
    out = widgets.Output()

    def refresh(*_):
        with out:
            out.clear_output(wait=True)
            show_and_close(_draw_partial_measure(c00.value, c01.value,
                                                 c10.value, c11.value,
                                                 which.value))

    for w in (c00, c01, c10, c11, which):
        w.observe(refresh, "value")
    refresh()
    display(widgets.VBox([c00, c01, c10, c11, which, out]))


# ===========================================================================
# SELF-TEST (headless)
# ===========================================================================

# ===========================================================================
# TELEPORTATION (moved here from module 29: the lecture now pairs superdense
# coding with teleportation, and module 29 is Deutsch's algorithm alone)
# ===========================================================================

import math
from matplotlib.patches import FancyBboxPatch as _FancyBboxPatch


def _tp_gate_box(ax, x, y, label, fill, w=0.5, h=0.5):
    """Rounded gate box used by the teleportation figures."""
    box = _FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                          boxstyle="round,pad=0.02,rounding_size=0.06",
                          linewidth=1.6, edgecolor=PALETTE["black"],
                          facecolor=fill, zorder=3)
    ax.add_patch(box)
    ax.text(x, y, label, ha="center", va="center", fontsize=12,
            color=PALETTE["black"], zorder=4)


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


def fig_28_6():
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
    _tp_gate_box(ax, 2.7, y_data, "H", PALETTE["fill_amber"])

    # measurement meters on Alice's two qubits
    for xm, y in [(3.7, y_data), (3.7, y_alice)]:
        _tp_gate_box(ax, xm, y, "M", PALETTE["fill_blue"])

    # double classical wires to Bob's corrections
    ax.annotate("", xy=(6.1, y_bob + 0.10), xytext=(3.95, y_data),
                arrowprops=dict(arrowstyle="->", color=PALETTE["black"], lw=1.2, linestyle="--"))
    ax.annotate("", xy=(5.0, y_bob + 0.10), xytext=(3.95, y_alice),
                arrowprops=dict(arrowstyle="->", color=PALETTE["black"], lw=1.2, linestyle="--"))
    ax.text(4.7, 2.55, "2 classical bits", ha="center", va="center", fontsize=9, color=PALETTE["black"])

    # Bob's conditional X then Z
    _tp_gate_box(ax, 5.4, y_bob, "X", PALETTE["fill_green"])
    _tp_gate_box(ax, 6.4, y_bob, "Z", PALETTE["fill_pink"])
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


def fig_28_7():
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


register_figure("fig_28_6_teleportation_circuit.png", fig_28_6)
register_figure("fig_28_7_alice_outcomes.png", fig_28_7)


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



if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg", force=True)

    # toy-code sanity checks against the verified numbers
    for a in (0, 1):
        for b in (0, 1):
            probs = superdense_roundtrip(a, b)
            assert abs(probs.get(f"{a}{b}", 0.0) - 1.0) < 1e-9, (a, b, probs)

    identity = tensor(H, H) @ CNOT @ tensor(H, H)
    rev = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]],
                   dtype=complex)
    assert np.allclose(identity, rev)

    psi = 0.5 * ket("01") + 0.5 * ket("10") + (1 / np.sqrt(2)) * ket("11")
    r = partial_measure(psi, 0)
    assert abs(r[0][0] - 0.25) < 1e-9 and abs(r[1][0] - 0.75) < 1e-9

    # inner products, orthonormality, projections, and phases
    plus = (ket("0") + ket("1")) / np.sqrt(2)
    minus = (ket("0") - ket("1")) / np.sqrt(2)
    assert abs(inner_product(plus, minus)) < 1e-9
    assert is_orthonormal([plus, minus])
    assert not is_orthonormal([plus, ket("0")])
    P = projector([plus])
    assert np.allclose(P, P.conj().T) and np.allclose(P @ P, P)
    pm = projective_measure(ket("0"), {"+": projector([plus]), "-": projector([minus])})
    assert abs(pm["+"][0] - 0.5) < 1e-9 and abs(pm["-"][0] - 0.5) < 1e-9
    assert differ_by_global_phase(minus, -minus)
    assert not differ_by_global_phase(plus, minus)

    # build every registered figure
    for name, builder in FIGURE_MAP.items():
        f = builder()
        plt.close(f)

    # call each _draw_* once
    plt.close(_draw_superdense(1, 0))
    plt.close(_draw_gate_effect("H-CNOT-H sandwich", 0, 1))
    plt.close(_draw_partial_measure(0.0, 0.5, 0.5, 0.707, 0))
    plt.close(_draw_teleport_branch(0.6, 0.8, "10", True))

    print("staging_02 self-test OK:",
          len(FIGURE_MAP), "figures,",
          "4 widget draw helpers exercised")
