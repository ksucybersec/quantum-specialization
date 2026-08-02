"""qc_support_m38.py: figures, widgets, and toy code for Module 38.

Module 38. Designing Deutsch's Algorithm.

Begins with ``from qc_support import *`` to reuse the shared palette, gates,
tensor helpers and the figure registry, and so it can be tested headless.

Everything here is an exact, pure-NumPy statevector calculation on two qubits.
Bit order is BIG-endian throughout: qubit 0 is the leftmost character of a basis
label, matching the way the lecture writes its kets. So the basis of the
two-qubit register is ordered 00, 01, 10, 11, exactly as Yanofsky's matrices
(6.9) and (6.30) are labelled.

Register layout for every circuit in this module:

    qubit 0   top wire      the input |x>, and the wire that gets measured
    qubit 1   bottom wire   the answer wire |y>, which U_f writes into

The four functions {0,1} -> {0,1} are keyed by name in :data:`FUNCTIONS`, in the
order the book draws them in equation (6.1): constant-0, identity, negation,
constant-1.

Figures:
  fig_38_1  the four functions as bipartite arrow diagrams (6.1)
  fig_38_2  the classical decision tree (6.2) and the quantum one (6.42)
  fig_38_3  the three circuits: attempt 1 (6.12), attempt 2 (6.21), Deutsch (6.28)
  fig_38_4  the change-of-basis reading of the circuit (6.43)
  fig_38_5  the amplitudes of |phi_3> for all four functions
  fig_38_6  correct circuit versus the four designer's-error variants

Run headless self-test:  python3 qc_support_m38.py
"""

from qc_support import *

import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ===========================================================================
# TOY ROUTINES
# ===========================================================================

def _bits(x, n):
    """Return the length-n bit string of integer x, most significant bit first."""
    return format(x, f"0{n}b")


# --------------------------------------------------------------------------
# The four functions of equation (6.1)
# --------------------------------------------------------------------------

#: name -> (f(0), f(1)), in the order equation (6.1) draws them.
FUNCTIONS = {
    "constant-0": (0, 0),
    "identity":   (0, 1),
    "negation":   (1, 0),
    "constant-1": (1, 1),
}

FUNC_ORDER = list(FUNCTIONS)

#: the function equation (6.4) singles out, and whose matrices (6.5) and (6.9)
#: the book actually writes down.
BOOK_EXAMPLE = "negation"


def evaluate(name, x):
    """Return f(x) for the named function. One classical query."""
    return FUNCTIONS[name][x]


def is_constant(name):
    """True if f(0) == f(1)."""
    f0, f1 = FUNCTIONS[name]
    return f0 == f1


def verdict(name):
    """The string the algorithm is supposed to produce."""
    return "constant" if is_constant(name) else "balanced"


def verdict_bit(name):
    """The bit the top qubit should carry at the end: 0 constant, 1 balanced."""
    return 0 if is_constant(name) else 1


def classical_matrix(name):
    """The 2x2 matrix of f in the sense of equation (6.5).

    Column name is the input, row name is the output: entry [y][x] is 1 exactly
    when f(x) = y. For the balanced functions this is a permutation matrix. For
    the constant functions it is not a permutation matrix at all -- it has a
    zero row, is singular, and could never be a quantum gate. That failure is
    the reason section 38.2 has to build U_f.
    """
    f = FUNCTIONS[name]
    M = np.zeros((2, 2), dtype=complex)
    for x in (0, 1):
        M[f[x], x] = 1.0
    return M


def classical_matrix_is_unitary(name):
    """Is the 2x2 matrix of f a legal one-qubit gate?"""
    M = classical_matrix(name)
    return bool(np.allclose(M.conj().T @ M, np.eye(2)))


def u_f(name):
    """The 4x4 unitary U_f of equation (6.6): |x, y> goes to |x, y XOR f(x)>.

    Basis order 00, 01, 10, 11, big-endian. For ``negation`` this reproduces
    equation (6.9) entry for entry.
    """
    f = FUNCTIONS[name]
    M = np.zeros((4, 4), dtype=complex)
    for x in (0, 1):
        for y in (0, 1):
            col = 2 * x + y
            row = 2 * x + (y ^ f[x])
            M[row, col] = 1.0
    return M


def u_f_name(name):
    """A familiar name for U_f, since all four turn out to be gates we know."""
    return {"constant-0": "I (x) I     -- the identity, the empty circuit",
            "identity":   "CNOT        -- control top, target bottom",
            "negation":   "CNOT . (I (x) X)  -- an open-control NOT",
            "constant-1": "I (x) X     -- a NOT on the bottom wire alone"}[name]


def u_f_is_self_inverse(name):
    """Exercise 6.1.2 and 6.1.3: check U_f U_f = I by multiplying it out."""
    U = u_f(name)
    return bool(np.allclose(U @ U, np.eye(4)))


def u_f_is_self_adjoint(name):
    """Exercise 6.1.2: check that U_f equals its own adjoint."""
    U = u_f(name)
    return bool(np.allclose(U.conj().T, U))


def u_f_squared(name):
    """The product U_f U_f, returned so the notebook can print it."""
    U = u_f(name)
    return U @ U


# --------------------------------------------------------------------------
# Readout helpers
# --------------------------------------------------------------------------

def top_probs(state):
    """Marginal distribution of the top qubit (qubit 0)."""
    p = np.abs(np.asarray(state).ravel()) ** 2
    return {"0": float(p[0] + p[1]), "1": float(p[2] + p[3])}


def bottom_probs(state):
    """Marginal distribution of the bottom qubit (qubit 1)."""
    p = np.abs(np.asarray(state).ravel()) ** 2
    return {"0": float(p[0] + p[2]), "1": float(p[1] + p[3])}


def readout_probs(state, wire="top"):
    """Marginal distribution of whichever wire the designer chose to measure."""
    return top_probs(state) if wire == "top" else bottom_probs(state)


def joint_probs(state):
    """Full two-qubit Born distribution over 00, 01, 10, 11."""
    p = np.abs(np.asarray(state).ravel()) ** 2
    return {_bits(i, 2): float(p[i]) for i in range(4)}


def is_deterministic(dist, tol=1e-9):
    """True if one outcome has probability 1."""
    return max(dist.values()) > 1 - tol


# --------------------------------------------------------------------------
# ATTEMPT 1 -- equation (6.12): H on the top wire, |0> on the bottom
# --------------------------------------------------------------------------

def attempt1_trace(name):
    """Walk circuit (6.12) and return [(label, state), ...] for (6.16)-(6.18)."""
    phi0 = ket("00")
    trace = [(r"\varphi_0", phi0.copy())]
    phi1 = tensor(H, I2) @ phi0
    trace.append((r"\varphi_1", phi1))
    phi2 = u_f(name) @ phi1
    trace.append((r"\varphi_2", phi2))
    return trace


def attempt1_state(name):
    """The state (6.18) at the end of the first attempt."""
    return attempt1_trace(name)[-1][1]


def attempt1_report():
    """Top, bottom and joint statistics of attempt 1 for all four functions."""
    out = {}
    for name in FUNC_ORDER:
        s = attempt1_state(name)
        out[name] = {"top": top_probs(s), "bottom": bottom_probs(s),
                     "joint": joint_probs(s)}
    return out


def attempt1_decides():
    """Can attempt 1 name the verdict from one shot on either wire? No.

    The top qubit is exactly 50-50 for all four functions, so it carries nothing
    at all. The bottom qubit's marginal does depend on f -- it is
    (f(0)+f(1))/2 -- but it is 1/2 for both balanced functions and for neither
    constant one, so a single shot never separates "constant" from "balanced":
    reading 0 is consistent with constant-0 and with either balanced function.
    Telling the distributions apart needs many runs, which means many
    evaluations of f, which is the cost the whole exercise is trying to avoid.
    """
    return _decides_from(lambda name: top_probs(attempt1_state(name)))


def attempt1_bottom_decides():
    """Same question asked of the bottom wire. Also no -- see the docstring above."""
    return _decides_from(lambda name: bottom_probs(attempt1_state(name)))


def _decides_from(dist_of):
    """True only if the readout is certain for every f AND separates the classes."""
    seen = {}
    for name in FUNC_ORDER:
        d = dist_of(name)
        if not is_deterministic(d):
            return False
        bit = max(d, key=d.get)
        seen.setdefault(verdict(name), set()).add(bit)
    if any(len(v) != 1 for v in seen.values()):
        return False
    labels = [next(iter(v)) for v in seen.values()]
    return len(set(labels)) == len(labels)


# --------------------------------------------------------------------------
# ATTEMPT 2 -- equation (6.21): ambiguous |x> on top, H|1> on the bottom
# --------------------------------------------------------------------------

def attempt2_trace(name, x):
    """Walk circuit (6.21) for a definite top input x, returning (6.23)-(6.25)."""
    phi0 = ket(f"{x}1")
    trace = [(r"\varphi_0", phi0.copy())]
    phi1 = tensor(I2, H) @ phi0
    trace.append((r"\varphi_1", phi1))
    phi2 = u_f(name) @ phi1
    trace.append((r"\varphi_2", phi2))
    return trace


def attempt2_state(name, x):
    """The state (6.27) at the end of the second attempt."""
    return attempt2_trace(name, x)[-1][1]


def kickback_predicted(name, x):
    """The right-hand side of (6.27): (-1)^{f(x)} |x> (x) (|0>-|1>)/sqrt(2)."""
    sign = (-1.0) ** evaluate(name, x)
    minus = (KET0 - KET1) / math.sqrt(2)
    return sign * tensor(ket(str(x)), minus)


def kickback_holds(name, x):
    """Verify equation (6.27) numerically rather than taking it on faith."""
    return bool(np.allclose(attempt2_state(name, x), kickback_predicted(name, x)))


def attempt2_report():
    """Statistics of attempt 2 for both inputs and all four functions."""
    out = {}
    for name in FUNC_ORDER:
        for x in (0, 1):
            s = attempt2_state(name, x)
            out[(name, x)] = {"top": top_probs(s), "bottom": bottom_probs(s),
                              "sign": float(np.sign(np.real(
                                  s[2 * x, 0] if abs(s[2 * x, 0]) > 1e-12 else 1.0)))}
    return out


def attempt2_decides(x=0):
    """Can attempt 2 decide, for a fixed top input x? No: the sign is global."""
    return _decides_from(lambda name: top_probs(attempt2_state(name, x)))


# --------------------------------------------------------------------------
# DEUTSCH'S ALGORITHM -- equation (6.28), plus every designer's-error variant
# --------------------------------------------------------------------------

def deutsch_trace(name, final_h="top", bottom_init="1"):
    """Walk circuit (6.28) and return [(label, state), ...] for (6.31)-(6.40).

    ``final_h``     "top"  the algorithm as designed
                    "none" DESIGNER'S ERROR 1: the final Hadamard is missing
                    "both" DESIGNER'S ERROR 4: it is applied to both wires
    ``bottom_init`` "1"    the algorithm as designed, giving H|1> = |->
                    "0"    DESIGNER'S ERROR 2: the bottom wire is prepared in
                           |0>, so the Hadamard makes |+> instead of |->
    """
    phi0 = ket("0" + bottom_init)
    trace = [(r"\varphi_0", phi0.copy())]
    phi1 = tensor(H, H) @ phi0
    trace.append((r"\varphi_1", phi1))
    phi2 = u_f(name) @ phi1
    trace.append((r"\varphi_2", phi2))
    if final_h == "top":
        M = tensor(H, I2)
    elif final_h == "both":
        M = tensor(H, H)
    elif final_h == "none":
        M = np.eye(4, dtype=complex)
    else:
        raise ValueError("final_h must be 'top', 'both' or 'none'")
    trace.append((r"\varphi_3", M @ phi2))
    return trace


def deutsch_state(name, final_h="top", bottom_init="1"):
    """The final state |phi_3> of (6.40)."""
    return deutsch_trace(name, final_h, bottom_init)[-1][1]


def deutsch_sign(name):
    """The +-1 of equation (6.40), which is (-1)^{f(0)}.

    It is not decoration. It is exactly the answer to the second question of
    decision tree (6.42), "what is the value of the function on 0?", and it is
    the piece of information that measurement throws away.
    """
    return int((-1) ** FUNCTIONS[name][0])


def deutsch_predicted(name):
    """The right-hand side of (6.40), built from the book's rule rather than
    from the circuit, so the notebook can check the two against each other."""
    top = ket("0") if is_constant(name) else ket("1")
    minus = (KET0 - KET1) / math.sqrt(2)
    return deutsch_sign(name) * tensor(top, minus)


def deutsch_matches_book(name):
    """Does the circuit really produce (6.40)?"""
    return bool(np.allclose(deutsch_state(name), deutsch_predicted(name)))


#: the correct circuit and the four designer's-error variants of section 38.7.
VARIANTS = {
    "correct":             dict(final_h="top",  bottom_init="1", readout="top"),
    "no final Hadamard":   dict(final_h="none", bottom_init="1", readout="top"),
    "bottom starts |0>":   dict(final_h="top",  bottom_init="0", readout="top"),
    "measure the bottom":  dict(final_h="top",  bottom_init="1", readout="bottom"),
    "Hadamard both wires": dict(final_h="both", bottom_init="1", readout="top"),
}

VARIANT_ORDER = list(VARIANTS)


def run_variant(name, variant="correct"):
    """Readout distribution for one function under one circuit variant."""
    cfg = VARIANTS[variant]
    s = deutsch_state(name, cfg["final_h"], cfg["bottom_init"])
    return readout_probs(s, cfg["readout"])


def variant_report(variant="correct"):
    """Readout distribution for all four functions under one variant."""
    return {name: run_variant(name, variant) for name in FUNC_ORDER}


def variant_decides(variant="correct"):
    """Does this variant answer the question with certainty in one query?"""
    return _decides_from(lambda name: run_variant(name, variant))


def variant_answer(name, variant="correct"):
    """What the reader would conclude: the certain outcome, or 'coin flip'."""
    d = run_variant(name, variant)
    if not is_deterministic(d):
        return "coin flip"
    bit = max(d, key=d.get)
    return "constant" if bit == "0" else "balanced"


def variant_state_differs(variant):
    """Does this variant change the final state at all, for any function?"""
    cfg = VARIANTS[variant]
    return any(not np.allclose(deutsch_state(n, cfg["final_h"], cfg["bottom_init"]),
                               deutsch_state(n))
               for n in FUNC_ORDER)


def classical_evaluations():
    """What decision tree (6.2) costs: two evaluations of f, then a comparison."""
    return 2


def classical_decision(name):
    """Run the classical decision tree of (6.2) and count the queries it spends."""
    f0 = evaluate(name, 0)
    f1 = evaluate(name, 1)
    return ("constant" if f0 == f1 else "balanced"), 2


def quantum_evaluations():
    """What circuit (6.28) costs: one application of U_f."""
    return 1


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
    """A measurement box, drawn as a dial with a needle."""
    ax.add_patch(mpatches.FancyBboxPatch(
        (xc - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02",
        linewidth=1.5, edgecolor=PALETTE["black"], facecolor=PALETTE["fill_green"],
        zorder=3))
    th = np.linspace(math.pi * 0.12, math.pi * 0.88, 40)
    ax.plot(xc + 0.20 * np.cos(th), y - 0.10 + 0.20 * np.sin(th),
            color=PALETTE["black"], lw=1.2, zorder=4)
    ax.plot([xc, xc + 0.15], [y - 0.10, y + 0.14], color=PALETTE["black"],
            lw=1.2, zorder=4)


def _ubox(ax, xc, y0, y1, label=r"$U_f$", fill=None, w=1.5):
    fill = PALETTE["fill_blue"] if fill is None else fill
    ax.add_patch(mpatches.FancyBboxPatch(
        (xc - w / 2, y0), w, y1 - y0, boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=fill, zorder=2))
    ax.text(xc, (y0 + y1) / 2, label, ha="center", va="center", fontsize=13,
            color=PALETTE["black"], zorder=4)


def _tick(ax, xc, ybase, label):
    """The little up-arrow and |phi_j> label the book prints under its circuits."""
    ax.annotate("", xy=(xc, ybase + 0.28), xytext=(xc, ybase),
                arrowprops=dict(arrowstyle="-|>", lw=1.4, color=PALETTE["black"]))
    ax.text(xc, ybase - 0.30, label, ha="center", va="center", fontsize=10.5,
            color=PALETTE["black"])


def fig_38_1():
    """The four functions {0,1} -> {0,1} as bipartite arrow diagrams, eq (6.1)."""
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.4))
    titles = ["(a) constant-0", "(b) identity", "(c) negation", "(d) constant-1"]
    for ax, name, title in zip(axes, FUNC_ORDER, titles):
        apply_base_style(ax)
        ax.axis("off")
        ax.set_xlim(-0.7, 2.1)
        ax.set_ylim(-0.75, 1.6)
        f = FUNCTIONS[name]
        ys = {0: 1.15, 1: 0.0}
        for b, y in ys.items():
            ax.plot([0.0], [y], marker="o", ms=9, color=PALETTE["black"], zorder=3)
            ax.plot([1.4], [y], marker="o", ms=9, color=PALETTE["black"], zorder=3)
            ax.text(-0.25, y, str(b), ha="center", va="center", fontsize=13,
                    color=PALETTE["black"])
            ax.text(1.65, y, str(b), ha="center", va="center", fontsize=13,
                    color=PALETTE["black"])
        for x in (0, 1):
            col = PALETTE["blue"] if x == 0 else PALETTE["orange"]
            ax.annotate("", xy=(1.32, ys[f[x]]), xytext=(0.09, ys[x]),
                        arrowprops=dict(arrowstyle="-|>", lw=2.4, color=col,
                                        shrinkA=0, shrinkB=0))
        kind = "constant" if is_constant(name) else "balanced"
        ax.set_title(f"{title}\n$f(0)={f[0]},\\; f(1)={f[1]}$   {kind}",
                     fontsize=11, color=PALETTE["black"])
        ax.text(0.7, -0.62, "domain          codomain", ha="center", va="center",
                fontsize=8.4, color=PALETTE["black"])
    fig.suptitle("The four functions from {0, 1} to {0, 1}",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.015,
             "How to read: blue is the arrow leaving 0, orange the arrow leaving 1. "
             "Two of the four functions hit both targets (balanced); the other two "
             "collapse everything onto one target (constant).",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return fig


def _tree(ax, root_labels, leaf_labels, title):
    """A two-level binary decision tree with labelled internal nodes and leaves."""
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.plot([5.0], [9.2], marker="o", ms=7, color=PALETTE["black"], zorder=4)
    mids = [2.6, 7.4]
    for mx, lbl, col in zip(mids, root_labels, [PALETTE["blue"], PALETTE["orange"]]):
        ax.annotate("", xy=(mx, 6.5), xytext=(5.0, 9.0),
                    arrowprops=dict(arrowstyle="-|>", lw=2.0, color=col))
        ax.add_patch(mpatches.FancyBboxPatch(
            (mx - 1.15, 5.55), 2.3, 0.9, boxstyle="round,pad=0.04", linewidth=1.6,
            edgecolor=PALETTE["black"], facecolor=PALETTE["fill_amber"], zorder=3))
        ax.text(mx, 6.0, lbl, ha="center", va="center", fontsize=10.5,
                color=PALETTE["black"], zorder=4)
    leaves = [1.0, 3.75, 6.25, 9.0]
    for i, (lx, lbl) in enumerate(zip(leaves, leaf_labels)):
        mx = mids[0] if i < 2 else mids[1]
        col = PALETTE["blue"] if i < 2 else PALETTE["orange"]
        ax.annotate("", xy=(lx, 3.0), xytext=(mx, 5.4),
                    arrowprops=dict(arrowstyle="-|>", lw=1.8, color=col))
        fill = (PALETTE["fill_green"] if "Constant" in lbl else PALETTE["fill_pink"])
        ax.add_patch(mpatches.FancyBboxPatch(
            (lx - 1.0, 1.1), 2.0, 1.85, boxstyle="round,pad=0.04", linewidth=1.6,
            edgecolor=PALETTE["black"], facecolor=fill, zorder=3))
        ax.text(lx, 2.0, lbl, ha="center", va="center", fontsize=9,
                color=PALETTE["black"], zorder=4)
    ax.set_title(title, fontsize=11.5, color=PALETTE["black"])


def fig_38_2():
    """The classical decision tree (6.2) beside the quantum one (6.42)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    for ax in axes:
        apply_base_style(ax)
    _tree(axes[0], ["$f(0)=0$", "$f(0)=1$"],
          ["$f(0)=0$\n$f(1)=0$\nConstant", "$f(0)=0$\n$f(1)=1$\nBalanced",
           "$f(0)=1$\n$f(1)=0$\nBalanced", "$f(0)=1$\n$f(1)=1$\nConstant"],
          "(a)  Classical: ask for $f(0)$, then ask for $f(1)$   (6.2)")
    _tree(axes[1], ["Balanced", "Constant"],
          ["$f(0)=0$\n$f(1)=1$\nBalanced", "$f(0)=1$\n$f(1)=0$\nBalanced",
           "$f(0)=0$\n$f(1)=0$\nConstant", "$f(0)=1$\n$f(1)=1$\nConstant"],
          "(b)  Quantum: ask the class first, then ask for $f(0)$   (6.42)")
    fig.suptitle("Two decision trees for the same four functions",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.015,
             "How to read: both trees end at the same four leaves, so both extract "
             "the same two bits. Deutsch's circuit answers the top question of tree "
             "(b) in one query, and abandons the bottom one.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return fig


def fig_38_3():
    """The three circuits, in the order the book tries them."""
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 8.6))
    for ax in axes:
        apply_base_style(ax)
        ax.axis("off")
        ax.set_xlim(0, 10)
        ax.set_ylim(-0.9, 3.4)

    # ---- (a) attempt 1, equation (6.12)
    ax = axes[0]
    ys = [2.6, 1.1]
    for y in ys:
        _wire(ax, y, 1.2, 9.4)
    ax.text(1.1, ys[0], r"$|0\rangle$", ha="right", va="center", fontsize=12)
    ax.text(1.1, ys[1], r"$|0\rangle$", ha="right", va="center", fontsize=12)
    _gate(ax, 2.6, ys[0], "H", PALETTE["fill_amber"])
    _ubox(ax, 5.2, 0.6, 3.1)
    _meter(ax, 8.4, ys[1])
    for xc, lbl in [(1.9, r"$|\varphi_0\rangle$"), (3.6, r"$|\varphi_1\rangle$"),
                    (6.6, r"$|\varphi_2\rangle$")]:
        _tick(ax, xc, 0.15, lbl)
    ax.set_title("(a)  Attempt 1, equation (6.12): the obvious circuit",
                 fontsize=12, color=PALETTE["black"], loc="left")

    # ---- (b) attempt 2, equation (6.21)
    ax = axes[1]
    for y in ys:
        _wire(ax, y, 1.2, 9.4)
    ax.text(1.1, ys[0], r"$|x\rangle$", ha="right", va="center", fontsize=12)
    ax.text(1.1, ys[1], r"$|1\rangle$", ha="right", va="center", fontsize=12)
    _gate(ax, 2.6, ys[1], "H", PALETTE["fill_amber"])
    _ubox(ax, 5.2, 0.6, 3.1)
    _meter(ax, 8.4, ys[1])
    for xc, lbl in [(1.9, r"$|\varphi_0\rangle$"), (3.6, r"$|\varphi_1\rangle$"),
                    (6.6, r"$|\varphi_2\rangle$")]:
        _tick(ax, xc, 0.15, lbl)
    ax.set_title("(b)  Attempt 2, equation (6.21): the bottom wire in $|-\\rangle$",
                 fontsize=12, color=PALETTE["black"], loc="left")

    # ---- (c) Deutsch, equation (6.28)
    ax = axes[2]
    for y in ys:
        _wire(ax, y, 1.2, 9.4)
    ax.text(1.1, ys[0], r"$|0\rangle$", ha="right", va="center", fontsize=12)
    ax.text(1.1, ys[1], r"$|1\rangle$", ha="right", va="center", fontsize=12)
    _gate(ax, 2.6, ys[0], "H", PALETTE["fill_amber"])
    _gate(ax, 2.6, ys[1], "H", PALETTE["fill_amber"])
    _ubox(ax, 5.2, 0.6, 3.1)
    _gate(ax, 7.4, ys[0], "H", PALETTE["fill_amber"])
    _meter(ax, 8.8, ys[0])
    for xc, lbl in [(1.9, r"$|\varphi_0\rangle$"), (3.6, r"$|\varphi_1\rangle$"),
                    (6.5, r"$|\varphi_2\rangle$"), (8.1, r"$|\varphi_3\rangle$")]:
        _tick(ax, xc, 0.15, lbl)
    ax.set_title("(c)  Deutsch's algorithm, equation (6.28): three Hadamards",
                 fontsize=12, color=PALETTE["black"], loc="left")
    ax.text(5.0, -0.75,
            "How to read: only two things change between (b) and (c) -- the top wire "
            "starts in a superposition too, and a Hadamard is applied to it at the end. "
            "Note which wire carries the meter in each panel.",
            ha="center", va="center", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_38_4():
    """The change-of-basis reading of the circuit, equation (6.43)."""
    fig, ax = plt.subplots(figsize=(9.4, 4.0))
    apply_base_style(ax)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.0, 3.6)
    ys = [2.7, 0.9]
    _wire(ax, ys[0], 1.2, 9.4)
    _wire(ax, ys[1], 3.5, 9.4)
    ax.text(1.1, ys[0], r"$|0\rangle$", ha="right", va="center", fontsize=12)
    ax.text(3.4, ys[1], r"$|1\rangle$", ha="right", va="center", fontsize=12)
    _gate(ax, 2.0, ys[0], "H", PALETTE["fill_amber"])
    ax.add_patch(mpatches.FancyBboxPatch(
        (2.6, 0.15), 4.5, 3.0, boxstyle="round,pad=0.02", linewidth=1.6,
        linestyle=(0, (5, 4)), edgecolor=PALETTE["black"],
        facecolor=PALETTE["white"], zorder=1))
    _gate(ax, 4.2, ys[1], "H", PALETTE["fill_amber"])
    _ubox(ax, 5.7, 0.45, 3.0)
    _gate(ax, 7.9, ys[0], "H", PALETTE["fill_amber"])
    _meter(ax, 9.0, ys[0])
    ax.text(2.0, 3.35, "change of basis", ha="center", va="center", fontsize=9.5,
            color=PALETTE["blue"])
    ax.text(7.9, 3.35, "change back", ha="center", va="center", fontsize=9.5,
            color=PALETTE["blue"])
    ax.text(4.85, -0.25, "everything inside the dashed box happens in the\n"
                         "non-canonical basis", ha="center", va="center",
            fontsize=9.5, color=PALETTE["black"])
    ax.set_title("Circuit (6.43): the same algorithm, read as a change of basis",
                 fontsize=12.5, color=PALETTE["black"])
    ax.text(5.0, -0.9,
            "How to read: the two outer Hadamards are not part of the computation. "
            "They are the coordinate change that turns 'balanced or constant' into a "
            "question the canonical basis can answer.",
            ha="center", va="center", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_38_5():
    """Amplitudes of |phi_3> for all four functions, equation (6.40)."""
    labels = ["00", "01", "10", "11"]
    fig, axes = plt.subplots(1, 4, figsize=(11.4, 3.6), sharey=True)
    for ax, name in zip(axes, FUNC_ORDER):
        apply_base_style(ax)
        amps = np.real(np.asarray(deutsch_state(name)).ravel())
        colors = [PALETTE["fill_pink"] if a < 0 else PALETTE["fill_blue"] for a in amps]
        ax.bar(range(4), amps, color=colors, edgecolor=PALETTE["black"], linewidth=1.2)
        for i, a in enumerate(amps):
            if abs(a) > 1e-12:
                ax.text(i, a + (0.06 if a > 0 else -0.06), f"{a:+.3f}",
                        ha="center", va="bottom" if a > 0 else "top",
                        fontsize=8.4, color=PALETTE["black"])
        ax.axhline(0, color=PALETTE["black"], lw=1.0)
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=10, color=PALETTE["black"])
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel("basis state $|xy\\rangle$", color=PALETTE["black"])
        ax.set_title(f"{name}\n{verdict(name)}, sign ${deutsch_sign(name):+d}$",
                     fontsize=10.5, color=PALETTE["black"])
    axes[0].set_ylabel("amplitude", color=PALETTE["black"])
    fig.suptitle(r"$|\varphi_3\rangle$ for all four functions: the top qubit reads "
                 r"0 exactly when $f$ is constant",
                 fontsize=12.5, color=PALETTE["black"])
    fig.text(0.5, 0.015,
             "How to read: pink bars are negative amplitudes. The two constant "
             "functions put their whole weight on 00 and 01, so the top qubit reads 0; "
             "the two balanced ones put theirs on 10 and 11, so it reads 1. Within "
             "each pair only the overall sign differs, and no measurement can see it.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    return fig


def fig_38_6():
    """The correct circuit beside each designer's-error variant."""
    fig, axes = plt.subplots(1, 5, figsize=(13.0, 3.9), sharey=True)
    xs = range(4)
    short = ["const-0", "identity", "negation", "const-1"]
    for ax, variant in zip(axes, VARIANT_ORDER):
        apply_base_style(ax)
        want = [1.0 - verdict_bit(n) for n in FUNC_ORDER]
        got = [run_variant(n, variant)["0"] for n in FUNC_ORDER]
        colors = [PALETTE["fill_green"] if abs(g - w) < 1e-9 else PALETTE["fill_pink"]
                  for g, w in zip(got, want)]
        ax.bar(xs, got, color=colors, edgecolor=PALETTE["black"], linewidth=1.2)
        ax.plot(xs, want, linestyle="none", marker="_", ms=26, markeredgewidth=2.5,
                color=PALETTE["red"], zorder=5)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(short, rotation=60, fontsize=8.6, color=PALETTE["black"])
        ax.set_ylim(0, 1.18)
        ok = "decides" if variant_decides(variant) else "cannot decide"
        ax.set_title(f"{variant}\n{ok}", fontsize=10, color=PALETTE["black"])
    axes[0].set_ylabel(r"P(readout $= 0$)", color=PALETTE["black"])
    fig.suptitle("What each broken circuit actually reports",
                 fontsize=13, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: the red dashes mark where the bar has to land for the "
             "readout to be right -- 1 for a constant function, 0 for a balanced one. "
             "A bar at 0.5 is a coin flip.",
             ha="center", va="bottom", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    return fig


register_figure("fig_38_1_four_functions.png", fig_38_1)
register_figure("fig_38_2_decision_trees.png", fig_38_2)
register_figure("fig_38_3_three_circuits.png", fig_38_3)
register_figure("fig_38_4_change_of_basis.png", fig_38_4)
register_figure("fig_38_5_phi3_amplitudes.png", fig_38_5)
register_figure("fig_38_6_failure_cases.png", fig_38_6)


# ===========================================================================
# WIDGETS
# ===========================================================================

_STEP_NOTE = {
    0: r"$|\varphi_0\rangle = |0, 1\rangle$   (6.31)",
    1: r"$|\varphi_1\rangle$: both wires Hadamarded   (6.32)",
    2: r"$|\varphi_2\rangle$: $U_f$ has kicked its phase back   (6.34)",
    3: r"$|\varphi_3\rangle$: the final Hadamard on the top wire   (6.40)",
}


def _draw_phi_step(name, step):
    """Amplitude bar chart of |phi_step> for a chosen function."""
    trace = deutsch_trace(name)
    _, state = trace[step]
    amps = np.real(np.asarray(state).ravel())
    labels = ["00", "01", "10", "11"]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    apply_base_style(ax)
    colors = [PALETTE["fill_pink"] if a < 0 else PALETTE["fill_blue"] for a in amps]
    ax.bar(range(4), amps, color=colors, edgecolor=PALETTE["black"], linewidth=1.2)
    for i, a in enumerate(amps):
        if abs(a) > 1e-12:
            ax.text(i, a + (0.05 if a > 0 else -0.05), f"{a:+.4f}", ha="center",
                    va="bottom" if a > 0 else "top", fontsize=9,
                    color=PALETTE["black"])
    ax.axhline(0, color=PALETTE["black"], lw=1.0)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=11, color=PALETTE["black"])
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlabel(r"basis state $|xy\rangle$   (top, bottom)", color=PALETTE["black"])
    ax.set_ylabel("amplitude", color=PALETTE["black"])
    f = FUNCTIONS[name]
    ax.set_title(f"$f$ = {name}   $f(0)={f[0]},\\, f(1)={f[1]}$   ({verdict(name)})\n"
                 + _STEP_NOTE[step], fontsize=10.5, color=PALETTE["black"])
    tp = top_probs(state)
    ax.text(0.5, -0.34,
            f"top qubit reads 0 with probability {tp['0']:.3f}, "
            f"1 with probability {tp['1']:.3f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=9,
            color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_function_box():
    """Interactive: choose the function hidden in the box, step through the states."""
    import ipywidgets as W
    from IPython.display import display

    func_dd = W.Dropdown(options=FUNC_ORDER, value="negation", description="f:")
    step_sl = W.IntSlider(value=0, min=0, max=3, step=1, description="step:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_phi_step(func_dd.value, step_sl.value)
            show_and_close(fig)

    func_dd.observe(update, "value")
    step_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([func_dd, step_sl]), out]))


def _draw_error_toggle(no_final_h, bottom_zero, measure_bottom, h_both):
    """Readout distribution for whatever combination of errors is switched on."""
    if no_final_h:
        final_h = "none"
    elif h_both:
        final_h = "both"
    else:
        final_h = "top"
    bottom_init = "0" if bottom_zero else "1"
    wire = "bottom" if measure_bottom else "top"

    dists, answers = [], []
    for name in FUNC_ORDER:
        s = deutsch_state(name, final_h, bottom_init)
        d = readout_probs(s, wire)
        dists.append(d)
        answers.append("coin flip" if not is_deterministic(d)
                       else ("constant" if max(d, key=d.get) == "0" else "balanced"))

    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    apply_base_style(ax)
    got = [d["0"] for d in dists]
    want = [1.0 - verdict_bit(n) for n in FUNC_ORDER]
    colors = [PALETTE["fill_green"] if a == verdict(n) else PALETTE["fill_pink"]
              for a, n in zip(answers, FUNC_ORDER)]
    ax.bar(range(4), got, color=colors, edgecolor=PALETTE["black"], linewidth=1.2)
    ax.plot(range(4), want, linestyle="none", marker="_", ms=34, markeredgewidth=2.5,
            color=PALETTE["red"], zorder=5)
    for i, (g, a) in enumerate(zip(got, answers)):
        ax.text(i, g + 0.03, f"{g:.2f}\n{a}", ha="center", va="bottom", fontsize=8.6,
                color=PALETTE["black"])
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{n}\n({verdict(n)})" for n in FUNC_ORDER], fontsize=9,
                       color=PALETTE["black"])
    ax.set_ylim(0, 1.35)
    ax.set_ylabel(f"P({wire} qubit reads 0)", color=PALETTE["black"])
    bits = []
    if no_final_h:
        bits.append("no final H")
    if bottom_zero:
        bits.append("bottom starts |0>")
    if measure_bottom:
        bits.append("measuring the bottom")
    if h_both and not no_final_h:
        bits.append("H on both wires")
    ax.set_title("circuit: " + (", ".join(bits) if bits else "as designed"),
                 fontsize=11, color=PALETTE["black"])
    ax.text(0.5, -0.30, "Red dashes mark where the bar must land for the readout to "
                        "be right. Green bars agree; pink bars do not.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.6,
            color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_designer_errors():
    """Interactive: switch each designer's error on and off and watch the readout."""
    import ipywidgets as W
    from IPython.display import display

    cb1 = W.Checkbox(value=False, description="drop the final H")
    cb2 = W.Checkbox(value=False, description="bottom starts |0>")
    cb3 = W.Checkbox(value=False, description="measure the bottom")
    cb4 = W.Checkbox(value=False, description="H on both wires")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_error_toggle(cb1.value, cb2.value, cb3.value, cb4.value)
            show_and_close(fig)

    for w in (cb1, cb2, cb3, cb4):
        w.observe(update, "value")
    update()
    display(W.VBox([W.HBox([cb1, cb2]), W.HBox([cb3, cb4]), out]))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    # ---- the four functions, and their 2x2 matrices (6.5)
    assert [verdict(n) for n in FUNC_ORDER] == ["constant", "balanced",
                                                "balanced", "constant"]
    assert np.allclose(classical_matrix("negation"), np.array([[0, 1], [1, 0]]))
    assert np.allclose(classical_matrix("constant-0"), np.array([[1, 1], [0, 0]]))
    assert np.allclose(classical_matrix("constant-1"), np.array([[0, 0], [1, 1]]))
    assert np.allclose(classical_matrix("identity"), np.eye(2))
    # only the two balanced functions are legal one-qubit gates
    assert [classical_matrix_is_unitary(n) for n in FUNC_ORDER] == [False, True,
                                                                    True, False]

    # ---- U_f (6.9), self-inverse (6.7)-(6.8) and self-adjoint
    assert np.allclose(u_f("negation"), np.array([[0, 1, 0, 0], [1, 0, 0, 0],
                                                  [0, 0, 1, 0], [0, 0, 0, 1]]))
    assert np.allclose(u_f("identity"), CNOT)
    assert np.allclose(u_f("constant-0"), np.eye(4))
    assert np.allclose(u_f("constant-1"), tensor(I2, X))
    for _n in FUNC_ORDER:
        assert u_f_is_self_inverse(_n), _n
        assert u_f_is_self_adjoint(_n), _n
        assert np.allclose(u_f(_n).conj().T @ u_f(_n), np.eye(4)), _n

    # ---- attempt 1 (6.12)-(6.19): the top qubit is exactly 50-50 for all four
    assert np.allclose(attempt1_state("negation"),
                       (ket("01") + ket("10")) / math.sqrt(2))
    for _n in FUNC_ORDER:
        _t = top_probs(attempt1_state(_n))
        assert abs(_t["0"] - 0.5) < 1e-12 and abs(_t["1"] - 0.5) < 1e-12, _n
    assert not attempt1_decides()
    assert not attempt1_bottom_decides()

    # ---- attempt 2 (6.21)-(6.27): phase kickback, and it still tells us nothing
    for _n in FUNC_ORDER:
        for _x in (0, 1):
            assert kickback_holds(_n, _x), (_n, _x)
    assert not attempt2_decides(0)
    assert not attempt2_decides(1)

    # ---- Deutsch (6.28)-(6.41)
    assert np.allclose(deutsch_trace("negation")[1][1],
                       np.array([[0.5], [-0.5], [0.5], [-0.5]]))
    for _n in FUNC_ORDER:
        assert deutsch_matches_book(_n), _n
        assert variant_answer(_n, "correct") == verdict(_n), _n
    assert [deutsch_sign(n) for n in FUNC_ORDER] == [1, 1, -1, -1]
    # the printed (6.41) says |0>; a balanced function must land on |1>
    assert np.allclose(deutsch_state("negation"),
                       -tensor(ket("1"), (KET0 - KET1) / math.sqrt(2)))
    assert variant_decides("correct")

    # ---- the four designer's errors really do misbehave
    for _n in FUNC_ORDER:                       # 1: no final Hadamard
        _d = run_variant(_n, "no final Hadamard")
        assert abs(_d["0"] - 0.5) < 1e-12, _n
    assert not variant_decides("no final Hadamard")
    for _n in FUNC_ORDER:                       # 2: bottom prepared in |0>
        assert abs(run_variant(_n, "bottom starts |0>")["0"] - 1.0) < 1e-12, _n
        assert variant_answer(_n, "bottom starts |0>") == "constant", _n
    assert not variant_decides("bottom starts |0>")
    for _n in FUNC_ORDER:                       # 3: measuring the wrong wire
        assert abs(run_variant(_n, "measure the bottom")["0"] - 0.5) < 1e-12, _n
    assert not variant_decides("measure the bottom")
    # 4: harmless for the verdict, but it does change the state
    assert variant_decides("Hadamard both wires")
    assert variant_state_differs("Hadamard both wires")
    assert all(variant_answer(n, "Hadamard both wires") == verdict(n)
               for n in FUNC_ORDER)
    assert all(abs(bottom_probs(deutsch_state(n, "both"))["1"] - 1.0) < 1e-12
               for n in FUNC_ORDER)

    # ---- costs
    assert classical_evaluations() == 2 and quantum_evaluations() == 1
    assert classical_decision("identity") == ("balanced", 2)

    for _name, _builder in sorted(FIGURE_MAP.items()):
        if _name.startswith("fig_38_"):
            _fig = _builder()
            save_fig(_fig, _name)
            plt.close(_fig)
    plt.close(_draw_phi_step("negation", 3))
    plt.close(_draw_error_toggle(False, False, False, False))
    plt.close(_draw_error_toggle(True, True, True, True))
    print("qc_support_m38 self-test OK:",
          sum(1 for k in FIGURE_MAP if k.startswith("fig_38_")), "figures")
