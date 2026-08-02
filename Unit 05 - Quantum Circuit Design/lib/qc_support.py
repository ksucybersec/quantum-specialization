"""qc_support.py: shared base library for the Quantum Algorithms mini-course.

This library holds the shared color palette, figure-drawing infrastructure, and a
small kit of tested quantum-computing helpers (states, gates, tensor products,
measurement). Module notebooks import this file and call its functions; the notebook
cells hold only the calls, so the tested code lives in exactly one place.

Design rules (see Notebook-Course-Guide.md):
  * All fonts are BLACK. Colors are bright and saturated, no pastels, no gray.
  * Figures render with the Agg backend at ~200 DPI, tight bounding box, white face.
  * Interactive `_draw_*` helpers must NOT force a Matplotlib backend; only the
    headless figure-export path (`save_fig`) forces Agg.

Section 0 (this file) is built centrally. Per-module figure/widget/toy functions are
authored in `_staging_NN.py` staging files and merged here by the lead.
"""

from __future__ import annotations

import os
import cmath
import math
import numpy as np

# ---------------------------------------------------------------------------
# 1. Palette (single source of truth for color; a global restyle is one edit here)
# ---------------------------------------------------------------------------

PALETTE = {
    # strong line/marker colors
    "blue":   "#1E74E6",
    "orange": "#FB6E00",
    "green":  "#17A44C",
    "red":    "#E61F2B",
    "purple": "#9322D6",
    # bright fills (use these for translucent-looking regions; never alpha-black)
    "fill_blue":   "#5BB6F5",
    "fill_amber":  "#FFB52E",
    "fill_green":  "#5FD06B",
    "fill_pink":   "#FF7C95",
    "fill_purple": "#C9A0FF",
    # text/lines/axes are always black
    "black": "#000000",
    "white": "#FFFFFF",
}

# ordered lists convenient for cycling
LINE_COLORS = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"],
               PALETTE["red"], PALETTE["purple"]]
FILL_COLORS = [PALETTE["fill_blue"], PALETTE["fill_amber"], PALETTE["fill_green"],
               PALETTE["fill_pink"], PALETTE["fill_purple"]]

IMAGES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")


def apply_base_style(ax):
    """Apply the course's black-text, black-axes style to a Matplotlib axis."""
    for spine in ax.spines.values():
        spine.set_color(PALETTE["black"])
    ax.tick_params(colors=PALETTE["black"], labelcolor=PALETTE["black"])
    ax.xaxis.label.set_color(PALETTE["black"])
    ax.yaxis.label.set_color(PALETTE["black"])
    ax.title.set_color(PALETTE["black"])
    return ax


def save_fig(fig, filename, dpi=200):
    """Headless figure export. Forces the Agg backend ONLY here, never in _draw_*.

    Saves into images/<filename>. Returns the absolute path.
    """
    import matplotlib
    matplotlib.use("Agg", force=True)
    os.makedirs(IMAGES_DIR, exist_ok=True)
    path = os.path.join(IMAGES_DIR, filename)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=PALETTE["white"])
    return path


def show_and_close(fig):
    """Route every live-widget callback through this: display once, then close so the
    inline backend does not auto-render a duplicate copy at the end of the callback."""
    try:
        from IPython.display import display
        display(fig)
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Core quantum kit (small, exact, tested). Column vectors are numpy arrays.
# ---------------------------------------------------------------------------

# single-qubit computational basis
KET0 = np.array([[1.0], [0.0]], dtype=complex)
KET1 = np.array([[0.0], [1.0]], dtype=complex)

# common single-qubit gates
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
T = np.array([[1, 0], [0, cmath.exp(1j * math.pi / 4)]], dtype=complex)

# two-qubit controlled-NOT (control = first qubit, target = second), basis order 00,01,10,11
CNOT = np.array([[1, 0, 0, 0],
                 [0, 1, 0, 0],
                 [0, 0, 0, 1],
                 [0, 0, 1, 0]], dtype=complex)


def ket(bitstring):
    """Return the computational-basis column vector |bitstring>, e.g. ket('101')."""
    idx = int(bitstring, 2)
    dim = 2 ** len(bitstring)
    v = np.zeros((dim, 1), dtype=complex)
    v[idx, 0] = 1.0
    return v


def tensor(*ops):
    """Kronecker (tensor) product of any number of vectors/matrices, left to right."""
    out = ops[0]
    for m in ops[1:]:
        out = np.kron(out, m)
    return out


def normalize(v):
    """Return v scaled to unit Euclidean norm."""
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("cannot normalize the zero vector")
    return v / n


def hadamard_n(n):
    """The n-fold tensor Hadamard H^{\\otimes n} as a 2^n x 2^n matrix."""
    out = np.array([[1.0]], dtype=complex)
    for _ in range(n):
        out = np.kron(out, H)
    return out


def probabilities(state):
    """Born-rule outcome probabilities for a pure state (column vector)."""
    p = np.abs(state.flatten()) ** 2
    return p / p.sum()


def measure_probs(state):
    """Dict mapping basis label -> probability for a pure n-qubit state."""
    p = probabilities(state)
    n = int(round(math.log2(len(p))))
    return {format(i, f"0{n}b"): float(pi) for i, pi in enumerate(p) if pi > 1e-12}


def dirac(state, tol=1e-9):
    """Render a pure state as a Dirac-notation string over the computational basis."""
    amps = state.flatten()
    n = int(round(math.log2(len(amps))))
    terms = []
    for i, a in enumerate(amps):
        if abs(a) < tol:
            continue
        lbl = format(i, f"0{n}b")
        if abs(a.imag) < tol:
            coeff = f"{a.real:.3g}"
        elif abs(a.real) < tol:
            coeff = f"{a.imag:.3g}i"
        else:
            coeff = f"({a.real:.3g}{'+' if a.imag >= 0 else '-'}{abs(a.imag):.3g}i)"
        terms.append(f"{coeff}|{lbl}>")
    return " + ".join(terms) if terms else "0"


# ---------------------------------------------------------------------------
# 3. Number-theory helpers (used by the arithmetic / order-finding / Shor modules)
# ---------------------------------------------------------------------------

def order(a, N):
    """Multiplicative order of a modulo N: smallest r>=1 with a^r = 1 (mod N)."""
    if math.gcd(a, N) != 1:
        raise ValueError("a and N must be coprime")
    r, x = 1, a % N
    while x != 1:
        x = (x * a) % N
        r += 1
    return r


def continued_fraction(x, y, max_terms=64):
    """Continued-fraction expansion of x/y as a list of partial quotients."""
    cf = []
    for _ in range(max_terms):
        q = x // y
        cf.append(q)
        x, y = y, x - q * y
        if y == 0:
            break
    return cf


def convergents(cf):
    """Convergents (numerator, denominator) of a continued-fraction list."""
    h0, h1 = 0, 1
    k0, k1 = 1, 0
    out = []
    for q in cf:
        h0, h1 = h1, q * h1 + h0
        k0, k1 = k1, q * k1 + k0
        out.append((h1, k1))
    return out


# ---------------------------------------------------------------------------
# 4. Figure registry (module staging files append their figure builders here).
#    Central lead uses render_all() to write every PNG.
# ---------------------------------------------------------------------------

FIGURE_MAP = {}  # filename -> zero-arg callable returning a Matplotlib Figure


def register_figure(filename, builder):
    """Register a zero-arg figure builder under its output PNG filename."""
    FIGURE_MAP[filename] = builder


def render_all():
    """Render every registered figure to images/. Returns list of written paths."""
    written = []
    for filename, builder in sorted(FIGURE_MAP.items()):
        fig = builder()
        written.append(save_fig(fig, filename))
        import matplotlib.pyplot as plt
        plt.close(fig)
    return written


# ===========================================================================
# MERGED MODULE CODE BELOW (appended by the lead from _staging_NN.py files)
# ===========================================================================
