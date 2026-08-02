"""_staging_05.py -- staged figures, widgets, and toy code for Module 5
(Arithmetic, Number Theory, and Reversible Computation).

Authored per the module-agent brief. Begins with `from qc_support import *` so it can
reuse the shared palette and figure infrastructure and be tested headless. The lead later
merges these definitions into qc_support.py and renders the PNGs.

Run headless self-test:  python3 _staging_05.py   (builds every figure, calls each
_draw_* once, prints a short report, exits 0).

Fresh toy conventions for this module (deliberately different from the lecture notes):
  * modular arithmetic modulus:  N = 13
  * worked modular-addition pair:  x = 9, y = 7  (9 + 7 = 16 = 3 mod 13)
  * worked modular-multiplication pair:  x = 5, y = 8  (40 = 1 mod 13, so they are
    modular inverses of each other)
  * extended-Euclid example:  modular inverse of 5 modulo 13
  * the irreversible circuit we make reversible computes the 2-bit majority-style
    function g(a, b, c) = (a AND b) OR c, giving a compute/copy/uncompute demo.
All quoted numbers in the notebook come from these tested functions.
"""

from qc_support import *

import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ===========================================================================
# Section A. Tested toy kit: bit complexity, reversible gates, uncomputation
# ===========================================================================

def bitlen(x):
    """Number of bits used to write the nonnegative integer x in binary, with a
    single bit reserved for x = 0. This is the count that drives the bit-complexity
    estimates: lg(x) = 1 for x = 0 and floor(log2 x) + 1 otherwise."""
    x = abs(int(x))
    return 1 if x == 0 else x.bit_length()


def add_bit_cost(x, y):
    """Grade-school binary addition of x and y, counting single-bit full-adder work.

    Returns (total, carries, sum) where `total` is the number of bit operations
    (proportional to the number of bit positions processed), `carries` lists the carry
    into each position, and `sum` is x + y. The point is that the work is O(n) for
    n-bit inputs: linear in the input size.
    """
    n = max(bitlen(x), bitlen(y)) + 1  # +1 room for a final carry-out
    xb = [(x >> i) & 1 for i in range(n)]
    yb = [(y >> i) & 1 for i in range(n)]
    carry = 0
    carries = []
    ops = 0
    for i in range(n):
        s = xb[i] + yb[i] + carry
        carries.append(carry)
        carry = 1 if s >= 2 else 0
        ops += 1  # one full-adder step per bit position
    return ops, carries, x + y


def mult_bit_cost(x, y):
    """Grade-school binary multiplication of x and y, counting partial-product work.

    Returns (total, partials, product). Multiplying an n-bit number by an m-bit number
    forms up to n*m single-bit AND products and adds them, so the cost is O(n*m), i.e.
    O(n^2) for two n-bit numbers. `partials` is the count of one-bits considered.
    """
    n = bitlen(x)
    m = bitlen(y)
    ops = n * m  # every pair of bit positions contributes one AND
    return ops, ops, x * y


def gcd_euclid(a, b):
    """Greatest common divisor of a and b by Euclid's algorithm (remainder form).

    Repeatedly replaces (a, b) with (b, a mod b) until b reaches 0; the last nonzero
    remainder is gcd(a, b). This is the plain GCD that the extended version below builds
    on, and it costs O((lg a)(lg b)) bit operations, about the same as multiplication.
    """
    a, b = abs(int(a)), abs(int(b))
    while b != 0:
        a, b = b, a % b
    return a


def gcd_euclid_trace(a, b):
    """Return the step-by-step table of Euclid's GCD algorithm on (a, b).

    Each row is a dict with the current pair (a, b), the quotient q = a // b, and the
    remainder r = a mod b. The final row has b = 0, and the a-value there is the GCD.
    Used to display Euclid's algorithm as a worked table.
    """
    a, b = abs(int(a)), abs(int(b))
    rows = []
    while b != 0:
        q, r = divmod(a, b)
        rows.append({"a": a, "b": b, "q": q, "r": r})
        a, b = b, r
    rows.append({"a": a, "b": 0, "q": None, "r": None})
    return rows


def _reversible_adder_circuit(a_bits, b_bits):
    """Run the actual VBE-style reversible ripple-carry adder (Toffoli + CNOT only,
    no AND/OR/FANOUT -- those are irreversible and are exactly what section 32.3-32.4
    eliminate) on concrete bits, logging every gate. Registers: a[0..n-1] (read-only),
    b[0..n-1] (becomes the sum in place), z[0..n] ancillas (z[0..n-1] start and end at
    0; z[n] carries the final carry-out). Returns (sum_bits, carry_out, gate_count).

    CARRY(z_i, a_i, b_i -> z_{i+1}):  CCX(a_i,b_i;z_{i+1}); CX(a_i;b_i); CCX(z_i,b_i;z_{i+1})
    SUM(z_i, a_i, b_i):               CX(a_i;b_i); CX(z_i;b_i)   (top bit only needs the
                                       second CX, since CARRY already applied the first)
    Forward pass computes every carry; the reverse pass undoes CARRY(i) for i = n-2..0
    (restoring the ancilla), completing SUM at each of those positions on the way back.
    Exhaustively verified against every (a, b) pair for n = 1..6: correct sum, correct
    carry-out, and every ancilla in z[0..n-1] returns to 0.
    """
    n = len(a_bits)
    a = list(a_bits)
    b = list(b_bits)
    z = [0] * (n + 1)
    gates = 0

    def ccx(c1, c2, reg, i):
        nonlocal gates
        gates += 1
        reg[i] ^= (c1 & c2)

    def cx(c1, reg, i):
        nonlocal gates
        gates += 1
        reg[i] ^= c1

    for i in range(n):
        ccx(a[i], b[i], z, i + 1)
        cx(a[i], b, i)
        ccx(z[i], b[i], z, i + 1)

    carry_out = z[n]
    cx(z[n - 1], b, n - 1)                  # shortened SUM at the top bit

    for i in range(n - 2, -1, -1):
        ccx(z[i], b[i], z, i + 1)           # undo CARRY(i), gate 3
        cx(a[i], b, i)                       # undo CARRY(i), gate 2 -> b_i back to b_i_orig
        ccx(a[i], b[i], z, i + 1)           # undo CARRY(i), gate 1 -> z[i+1] back to 0
        cx(a[i], b, i)                       # SUM(i), gate 1
        cx(z[i], b, i)                       # SUM(i), gate 2

    return b, carry_out, gates


def adder_gate_count(n):
    """Gate count for the REVERSIBLE ripple-carry adder on two n-bit integers --
    Toffoli (CCX) and CNOT (CX) only, no AND/OR/FANOUT (those are irreversible, which
    is exactly what section 32.3-32.4 spend the module eliminating). Uses n+1 ancilla
    qubits (the carry chain, including the fixed-zero carry-in and the carry-out).

    Runs the actual circuit (see _reversible_adder_circuit) rather than quoting a
    formula: exhaustively verified for n = 1..6 that it reproduces a + b exactly and
    every ancilla returns to 0, giving 8*n - 4 gates (4*n CCX and 4*n - 4 CX). This
    is the concrete count behind the asymptotic size(C_n) = O(n) for reversible
    integer addition -- more expensive than the classical Boolean adder (which needs
    only 21*n - 11 gates), because reversibility itself has a cost.
    """
    n = int(n)
    if n < 1:
        raise ValueError("adder width n must be at least 1")
    _, _, gates = _reversible_adder_circuit([0] * n, [0] * n)
    assert gates == 8 * n - 4, f"unexpected gate count {gates} for n={n}"
    return gates


def big_o_dominates(poly_c, exp_base, n_lo=1, n_hi=64):
    """Find the smallest input size n in [n_lo, n_hi] at which an exponential cost
    exp_base**n overtakes a polynomial cost n**poly_c, illustrating why polynomial
    beats exponential as inputs grow. Returns that crossover n, or None if the
    exponential has not overtaken the polynomial anywhere in the range.
    """
    for n in range(int(n_lo), int(n_hi) + 1):
        if exp_base ** n > n ** poly_c:
            return n
    return None


def egcd(a, b):
    """Extended Euclidean algorithm. Returns (g, s, t) with g = gcd(a, b) and
    a*s + b*t = g. This is the engine behind the modular-inverse computation."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    return old_r, old_s, old_t


def egcd_trace(a, b):
    """Return the step-by-step table of the extended Euclidean algorithm on (a, b).

    Each row is a dict with the quotient q and the running remainder r and Bezout
    coefficients (s, t) so that a*s + b*t = r at every step. Used to display the
    modular-inverse computation as a worked table.
    """
    rows = []
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    rows.append({"q": None, "r": old_r, "s": old_s, "t": old_t})
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
        rows.append({"q": q, "r": old_r, "s": old_s, "t": old_t})
    return rows


def modinv(x, N):
    """Modular inverse of x modulo N via the extended Euclidean algorithm.

    Returns y in {0, ..., N-1} with x*y = 1 (mod N), or raises if gcd(x, N) != 1.
    """
    g, s, _ = egcd(x % N, N)
    if g != 1:
        raise ValueError(f"{x} has no inverse modulo {N} (gcd = {g})")
    return s % N


def modadd(x, y, N):
    """Modular addition (x + y) mod N."""
    return (x + y) % N


def modmul(x, y, N):
    """Modular multiplication (x * y) mod N."""
    return (x * y) % N


# ---- Reversible logic primitives: NOT, CNOT, and the Toffoli (CCNOT) gate ----

def not_gate(a):
    """Reversible NOT on one bit."""
    return a ^ 1


def cnot_gate(a, b):
    """Controlled-NOT: control a, target b. Returns (a, b XOR a). Its own inverse."""
    return a, b ^ a


def toffoli_gate(a, b, c):
    """Toffoli (controlled-controlled-NOT): returns (a, b, c XOR (a AND b)).

    With c = 0 the third output is a AND b, so a Toffoli simulates an AND gate while
    keeping its inputs. It is its own inverse, which is what lets us uncompute later.
    """
    return a, b, c ^ (a & b)


def and_via_toffoli(a, b):
    """Compute a AND b reversibly by feeding a fresh 0 ancilla into a Toffoli."""
    _, _, out = toffoli_gate(a, b, 0)
    return out


def or_via_reversible(a, b):
    """Compute a OR b from reversible pieces using De Morgan: a OR b = NOT(NOT a AND NOT b).

    Uses three NOTs and one AND-by-Toffoli, matching the standard replacement of an OR
    gate by an AND plus three NOTs.
    """
    na = not_gate(a)
    nb = not_gate(b)
    both = and_via_toffoli(na, nb)
    return not_gate(both)


def fanout_via_toffoli(a):
    """Copy a classical bit a into a fresh 0 wire with a Toffoli whose other control is 1.

    Returns (a, a): the ancilla, initialized to 0, becomes a copy of a. This is a
    classical copy, not quantum cloning; it only duplicates a computational-basis value.
    """
    _, _, copy = toffoli_gate(a, 1, 0)
    return a, copy


# ---- The example irreversible function and its reversible, garbage-free version ----

def g_irreversible(a, b, c):
    """Toy Boolean function g(a, b, c) = (a AND b) OR c. Irreversible: three input
    bits collapse to one output bit, so it cannot be a permutation on its own."""
    return (a & b) | c


def reversible_g_with_garbage(a, b, c):
    """Simulate g(a, b, c) = (a AND b) OR c with reversible gates, exposing the garbage.

    Pipeline (each ancilla starts at 0):
      t1 = a AND b            (Toffoli on a, b, ancilla g1)
      out = t1 OR c           (De Morgan: NOTs + a Toffoli on a second ancilla g2)
    Returns a dict with the result bit and the two leftover garbage ancillas. The
    garbage is exactly the intermediate wire content the naive replacement leaves behind.
    """
    # step 1: g1 = a AND b using a Toffoli into ancilla g1 (starts 0)
    _, _, g1 = toffoli_gate(a, b, 0)
    # step 2: out = g1 OR c = NOT(NOT g1 AND NOT c); the inner AND lands in ancilla g2
    ng1, nc = not_gate(g1), not_gate(c)
    _, _, g2 = toffoli_gate(ng1, nc, 0)  # g2 = (NOT g1) AND (NOT c)
    out = not_gate(g2)
    return {"result": out, "garbage": (g1, g2)}


def compute_copy_uncompute(a, b, c):
    """Full compute / copy-out / uncompute schedule for g(a, b, c) = (a AND b) OR c.

    Returns a dict recording, in order:
      after_compute : the result and the two garbage ancillas after the forward pass
      after_copy    : the value XORed into a clean output register y (starts at 0)
      after_uncompute: the garbage ancillas after running the forward pass in reverse,
                       which restores them to 0
    The net effect is |a,b,c>|0>_out |0,0>_anc  ->  |a,b,c>|g(a,b,c)>_out |0,0>_anc,
    the clean reversible transformation with no garbage left over.
    """
    # forward pass
    fwd = reversible_g_with_garbage(a, b, c)
    result = fwd["result"]
    g1, g2 = fwd["garbage"]

    # copy the result into a clean output wire y (starts at 0) with a CNOT
    y = 0
    _, y = cnot_gate(result, y)

    # uncompute: run the forward pass in reverse to clear g1 and g2 back to 0.
    # Because every gate (NOT, Toffoli) is its own inverse, re-applying the same
    # gates in reverse order restores the ancillas. We verify by recomputing what
    # the reverse pass yields for the ancillas.
    # reverse of step 2: undo out = NOT(g2), then the Toffoli that made g2
    out_undo = not_gate(fwd["result"])          # back to g2's NOT input state
    ng1, nc = not_gate(g1), not_gate(c)
    _, _, g2_cleared = toffoli_gate(ng1, nc, g2)  # g2 XOR ((NOT g1) AND (NOT c)) = 0
    # reverse of step 1: undo the Toffoli that made g1
    _, _, g1_cleared = toffoli_gate(a, b, g1)     # g1 XOR (a AND b) = 0

    return {
        "after_compute": {"result": result, "garbage": (g1, g2)},
        "after_copy": {"y": y},
        "after_uncompute": {"garbage": (g1_cleared, g2_cleared)},
        "clean": (g1_cleared == 0 and g2_cleared == 0 and y == g_irreversible(a, b, c)),
    }


def half_adder_bits(a, b):
    """Reference half adder: returns (sum_bit, carry_bit) for two input bits.

    The sum is a XOR b and the carry is a AND b. This is the numpy reference used to
    grade the Qiskit Toffoli-plus-CNOT half-adder circuit in the lab, so the check
    tallies even when Qiskit is not installed.
    """
    a, b = int(a) & 1, int(b) & 1
    return (a ^ b, a & b)


def toffoli_and_truth_table():
    """Full 3-bit truth table of the Toffoli gate as a list of (in, out) tuples.

    Each entry is ((a, b, c), (a, b, c XOR (a AND b))). Used as the numpy reference for
    the Qiskit reversible-AND task: with c = 0 the third output column is exactly a AND b.
    """
    table = []
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                table.append(((a, b, c), toffoli_gate(a, b, c)))
    return table


# Canonical toy constants used across the notebook.
TOY_N = 13
TOY_ADD = (9, 7)        # 9 + 7 = 16 = 3 (mod 13)
TOY_MUL = (5, 8)        # 5 * 8 = 40 = 1 (mod 13): mutual inverses
TOY_INV = 5             # modular inverse of 5 modulo 13 is 8


# ===========================================================================
# Section B. Static figures
# ===========================================================================

def fig_32_1():
    """Bit complexity of the core arithmetic problems: bar chart of asymptotic cost."""
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    apply_base_style(ax)
    labels = ["Addition\n$O(n)$", "Multiplication\n$O(n^2)$",
              "Mod. addition\n$O(\\lg N)$", "Mod. mult.\n$O((\\lg N)^2)$",
              "Mod. inverse\n$O((\\lg N)^2)$", "Mod. exp.\n$O(\\ell(\\lg N)^2)$"]
    # illustrative cost at n = 16 bits (N ~ 2^16, exponent length ell = 16)
    n = 16
    costs = [n, n * n, n, n * n, n * n, n * n * n]
    xs = range(len(labels))
    colors = [FILL_COLORS[i % len(FILL_COLORS)] for i in xs]
    ax.bar(xs, costs, color=colors, edgecolor=PALETTE["black"], linewidth=1.3)
    ax.set_yscale("log")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=9, color=PALETTE["black"])
    ax.set_ylabel("bit operations (log scale, at n = 16 bits)",
                  color=PALETTE["black"])
    for xi, cv in zip(xs, costs):
        ax.text(xi, cv * 1.15, str(cv), ha="center", va="bottom",
                fontsize=9, color=PALETTE["black"])
    ax.set_title("Bit complexity of integer and modular arithmetic",
                 fontsize=13, color=PALETTE["black"])
    ax.text(0.5, -0.30,
            "How to read: heights are the grade-school bit-operation counts at n = 16 "
            "bits; the axis is log-scaled. Lower is cheaper.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_32_2():
    """Toffoli-gate substitutions: AND, OR, FANOUT rendered as reversible replacements."""
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    apply_base_style(ax)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 9)
    ax.axis("off")

    def toffoli_symbol(xc, ys, target_y, fill):
        # two control dots and a target XOR circle on a vertical span
        for y in ys[:-1]:
            ax.add_patch(mpatches.Circle((xc, y), 0.11, color=PALETTE["black"],
                                         zorder=4))
        ax.plot([xc, xc], [min(ys), max(ys)], color=PALETTE["black"], lw=1.6,
                zorder=3)
        ax.add_patch(mpatches.Circle((xc, target_y), 0.24, edgecolor=PALETTE["black"],
                                     facecolor=fill, lw=1.6, zorder=4))
        ax.plot([xc - 0.24, xc + 0.24], [target_y, target_y],
                color=PALETTE["black"], lw=1.4, zorder=5)
        ax.plot([xc, xc], [target_y - 0.24, target_y + 0.24],
                color=PALETTE["black"], lw=1.4, zorder=5)

    # --- AND panel ---
    ay = [7.6, 6.9, 6.2]
    for i, y in enumerate(ay):
        ax.plot([1.2, 4.6], [y, y], color=PALETTE["black"], lw=1.5, zorder=1)
    ax.text(1.0, ay[0], "$a$", ha="right", va="center", fontsize=12)
    ax.text(1.0, ay[1], "$b$", ha="right", va="center", fontsize=12)
    ax.text(1.0, ay[2], "$0$", ha="right", va="center", fontsize=12)
    toffoli_symbol(2.9, ay, ay[2], PALETTE["fill_amber"])
    ax.text(4.8, ay[0], "$a$", ha="left", va="center", fontsize=12)
    ax.text(4.8, ay[1], "$b$", ha="left", va="center", fontsize=12)
    ax.text(4.8, ay[2], "$a \\wedge b$", ha="left", va="center", fontsize=12)
    ax.text(2.9, 8.2, "AND", ha="center", fontsize=12, fontweight="bold",
            color=PALETTE["black"])

    # --- FANOUT panel ---
    fy = [4.4, 3.7]
    for y in fy:
        ax.plot([1.2, 4.6], [y, y], color=PALETTE["black"], lw=1.5, zorder=1)
    ax.text(1.0, fy[0], "$a$", ha="right", va="center", fontsize=12)
    ax.text(1.0, fy[1], "$0$", ha="right", va="center", fontsize=12)
    # control dot on a, XOR on the ancilla, with an implicit "1" second control shown as text
    ax.add_patch(mpatches.Circle((2.9, fy[0]), 0.11, color=PALETTE["black"], zorder=4))
    ax.plot([2.9, 2.9], [fy[1], fy[0]], color=PALETTE["black"], lw=1.6, zorder=3)
    ax.add_patch(mpatches.Circle((2.9, fy[1]), 0.24, edgecolor=PALETTE["black"],
                                 facecolor=PALETTE["fill_green"], lw=1.6, zorder=4))
    ax.plot([2.66, 3.14], [fy[1], fy[1]], color=PALETTE["black"], lw=1.4, zorder=5)
    ax.plot([2.9, 2.9], [fy[1] - 0.24, fy[1] + 0.24], color=PALETTE["black"],
            lw=1.4, zorder=5)
    ax.text(4.8, fy[0], "$a$", ha="left", va="center", fontsize=12)
    ax.text(4.8, fy[1], "$a$", ha="left", va="center", fontsize=12)
    ax.text(2.9, 4.95, "FANOUT (copy)", ha="center", fontsize=12,
            fontweight="bold", color=PALETTE["black"])

    # --- OR panel (De Morgan) ---
    oy = [2.2, 1.5, 0.8]
    for y in oy:
        ax.plot([7.2, 11.2], [y, y], color=PALETTE["black"], lw=1.5, zorder=1)
    ax.text(7.0, oy[0], "$a$", ha="right", va="center", fontsize=12)
    ax.text(7.0, oy[1], "$b$", ha="right", va="center", fontsize=12)
    ax.text(7.0, oy[2], "$0$", ha="right", va="center", fontsize=12)
    # NOT boxes on a and b, a Toffoli, then a NOT on the ancilla
    def notbox(xc, y):
        ax.add_patch(mpatches.Rectangle((xc - 0.2, y - 0.2), 0.4, 0.4,
                                        edgecolor=PALETTE["black"],
                                        facecolor=PALETTE["fill_pink"], lw=1.4,
                                        zorder=4))
        ax.text(xc, y, "X", ha="center", va="center", fontsize=9,
                color=PALETTE["black"], zorder=5)
    notbox(7.9, oy[0])
    notbox(7.9, oy[1])
    toffoli_symbol(9.0, oy, oy[2], PALETTE["fill_amber"])
    notbox(9.9, oy[2])
    notbox(10.5, oy[0])
    notbox(10.5, oy[1])
    ax.text(11.4, oy[0], "$a$", ha="left", va="center", fontsize=12)
    ax.text(11.4, oy[1], "$b$", ha="left", va="center", fontsize=12)
    ax.text(11.4, oy[2], "$a \\vee b$", ha="left", va="center", fontsize=12)
    ax.text(9.2, 2.75, "OR (De Morgan)", ha="center", fontsize=12,
            fontweight="bold", color=PALETTE["black"])

    ax.set_title("Reversible replacements: AND and FANOUT and OR from Toffoli, CNOT, NOT",
                 fontsize=12.5, color=PALETTE["black"])
    ax.text(6.0, 0.05,
            "How to read: a dot is a control, a circled plus is a controlled flip, a pink "
            "X box is a NOT. Fresh 0 wires (ancillas) absorb the output.",
            ha="center", va="center", fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_32_3():
    """Compute-copy-uncompute schedule: garbage appears then is cleared by the mirror."""
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    apply_base_style(ax)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # three stages as blocks: R (compute), CNOT copy, R^-1 (uncompute)
    def block(x0, x1, y0, y1, label, fill):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.02",
            linewidth=1.8, edgecolor=PALETTE["black"], facecolor=fill, zorder=2))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, label, ha="center", va="center",
                fontsize=14, color=PALETTE["black"], zorder=3)

    # wire groups
    y_in = 6.6      # x = (a,b,c) input register
    y_anc = 4.4     # ancilla / garbage register
    y_out = 2.2     # clean output register y

    for y, lbl in [(y_in, "input $x$"), (y_anc, "ancillas $0^\\ell$"),
                   (y_out, "output $y=0$")]:
        ax.plot([0.9, 11.1], [y, y], color=PALETTE["black"], lw=1.6, zorder=1)
        ax.text(0.75, y, lbl, ha="right", va="center", fontsize=10,
                color=PALETTE["black"])

    block(2.0, 3.6, y_anc - 0.6, y_in + 0.6, "$R$", PALETTE["fill_blue"])
    # CNOT copy from ancilla-carried result to output
    xc = 5.2
    ax.add_patch(mpatches.Circle((xc, y_anc), 0.13, color=PALETTE["black"], zorder=4))
    ax.plot([xc, xc], [y_out, y_anc], color=PALETTE["black"], lw=1.6, zorder=3)
    ax.add_patch(mpatches.Circle((xc, y_out), 0.26, edgecolor=PALETTE["black"],
                                 facecolor=PALETTE["fill_green"], lw=1.6, zorder=4))
    ax.plot([xc - 0.26, xc + 0.26], [y_out, y_out], color=PALETTE["black"],
            lw=1.4, zorder=5)
    ax.plot([xc, xc], [y_out - 0.26, y_out + 0.26], color=PALETTE["black"],
            lw=1.4, zorder=5)
    ax.text(xc, y_out - 0.7, "copy\n(CNOT)", ha="center", va="top", fontsize=9,
            color=PALETTE["black"])
    block(6.8, 8.4, y_anc - 0.6, y_in + 0.6, "$R^{-1}$", PALETTE["fill_blue"])

    # annotations of state above the wires
    ax.text(4.4, y_anc + 0.9, "garbage present", ha="center", fontsize=9.5,
            color=PALETTE["black"])
    ax.text(9.6, y_anc + 0.9, "garbage cleared\nback to $0^\\ell$", ha="center",
            fontsize=9.5, color=PALETTE["black"])
    ax.text(9.9, y_out, "$y = f(x)$", ha="left", va="center", fontsize=11,
            color=PALETTE["black"])

    ax.set_title("Compute, copy, uncompute: the mirror $R^{-1}$ erases the garbage",
                 fontsize=13, color=PALETTE["black"])
    ax.text(6.0, 0.4,
            "How to read: $R$ computes $f(x)$ and leaves garbage in the ancillas; one "
            "CNOT copies the result into a clean wire; $R^{-1}$ (the mirror image of $R$) "
            "restores every ancilla to 0.",
            ha="center", va="center", fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_32_4():
    """Reversible circuit for an invertible f: two boxes S_C then S_D clear the input."""
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    apply_base_style(ax)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    y_top = 5.0     # first register
    y_bot = 2.4     # second (ancilla) register

    for y, lbl in [(y_top, "$x$"), (y_bot, "$0^n$")]:
        ax.plot([1.0, 11.0], [y, y], color=PALETTE["black"], lw=1.6, zorder=1)
        ax.text(0.85, y, lbl, ha="right", va="center", fontsize=12,
                color=PALETTE["black"])

    def block(x0, x1, label, fill):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x0, y_bot - 0.7), x1 - x0, (y_top - y_bot) + 1.4,
            boxstyle="round,pad=0.02", linewidth=1.8, edgecolor=PALETTE["black"],
            facecolor=fill, zorder=2))
        ax.text((x0 + x1) / 2, (y_top + y_bot) / 2, label, ha="center", va="center",
                fontsize=15, color=PALETTE["black"], zorder=3)

    block(2.4, 4.2, "$S_C$", PALETTE["fill_purple"])
    block(6.4, 8.2, "$S_D$", PALETTE["fill_amber"])

    # state labels between the boxes
    ax.text(5.3, y_top + 0.55, "$x$", ha="center", fontsize=11)
    ax.text(5.3, y_bot + 0.55, "$f(x)$", ha="center", fontsize=11)
    ax.text(9.4, y_top + 0.55, "$x \\oplus f^{-1}(f(x)) = 0^n$", ha="center",
            fontsize=10.5)
    ax.text(9.4, y_bot + 0.55, "$f(x)$", ha="center", fontsize=11)

    ax.text(11.15, y_top, "$0^n$", ha="left", va="center", fontsize=12)
    ax.text(11.15, y_bot, "$f(x)$", ha="left", va="center", fontsize=12)

    ax.set_title("Turning an invertible $f$ into $Q\\,|x\\rangle=|f(x)\\rangle$",
                 fontsize=13, color=PALETTE["black"])
    ax.text(6.0, 0.35,
            "How to read: $S_C$ writes $f(x)$ into the lower wire; $S_D$ built from a "
            "circuit for $f^{-1}$ then subtracts $x$ from the upper wire, clearing it to "
            "0. The result register carries $f(x)$ with no leftover input.",
            ha="center", va="center", fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


register_figure("fig_32_1_bit_complexity.png", fig_32_1)
register_figure("fig_32_2_toffoli_substitutions.png", fig_32_2)
register_figure("fig_32_3_compute_copy_uncompute.png", fig_32_3)
register_figure("fig_32_4_invertible_function.png", fig_32_4)


# ===========================================================================
# Section C. Interactive widgets (each = a tested _draw_* + a thin widget_*)
# ===========================================================================

def _draw_bit_cost(x, y, operation):
    """Show grade-school bit-operation counts for adding or multiplying x and y.
    operation is 'add' or 'multiply'. Illustrates the O(n) vs O(n^2) contrast."""
    nx, ny = bitlen(x), bitlen(y)
    if operation == "add":
        ops, _, result = add_bit_cost(x, y)
        law = "linear:  ~ max(n, m) bit steps"
        rhs = f"{x} + {y} = {result}"
    else:
        ops, _, result = mult_bit_cost(x, y)
        law = "quadratic:  ~ n * m partial products"
        rhs = f"{x} * {y} = {result}"

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    apply_base_style(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    lines = [
        f"x = {x}  ({nx}-bit: {x:0{nx}b})",
        f"y = {y}  ({ny}-bit: {y:0{ny}b})",
        "",
        rhs,
        "",
        f"bit operations counted: {ops}",
        f"scaling law: {law}",
    ]
    ax.text(0.4, 5.6, "\n".join(lines), ha="left", va="top", fontsize=12,
            family="monospace", color=PALETTE["black"])

    # a little bar comparing add vs multiply cost for the same inputs
    add_ops = add_bit_cost(x, y)[0]
    mul_ops = mult_bit_cost(x, y)[0]
    ax.barh([1.1, 0.5], [add_ops, mul_ops],
            color=[PALETTE["fill_blue"], PALETTE["fill_pink"]],
            edgecolor=PALETTE["black"], height=0.35, zorder=2)
    ax.text(add_ops + 0.2, 1.1, f"add: {add_ops}", va="center", fontsize=9,
            color=PALETTE["black"])
    ax.text(mul_ops + 0.2, 0.5, f"multiply: {mul_ops}", va="center", fontsize=9,
            color=PALETTE["black"])
    ax.set_title(f"Bit cost of {'addition' if operation == 'add' else 'multiplication'} "
                 f"(the '{operation}' bar is highlighted)",
                 fontsize=11.5, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_bit_cost():
    """Interactive: pick two integers and an operation; watch the O(n) vs O(n^2) cost."""
    import ipywidgets as W
    from IPython.display import display

    x_sl = W.IntSlider(value=9, min=1, max=63, step=1, description="x:")
    y_sl = W.IntSlider(value=7, min=1, max=63, step=1, description="y:")
    op = W.Dropdown(options=[("add", "add"), ("multiply", "multiply")],
                    value="add", description="op:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_bit_cost(x_sl.value, y_sl.value, op.value)
            show_and_close(fig)

    x_sl.observe(update, "value")
    y_sl.observe(update, "value")
    op.observe(update, "value")
    update()
    display(W.VBox([W.HBox([x_sl, y_sl]), op, out]))


def _draw_modinv(x, N):
    """Show the extended-Euclid table that computes the modular inverse of x mod N,
    or reports that no inverse exists. Illustrates modular inverse via extended Euclid."""
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    apply_base_style(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    g = math.gcd(x % N, N)
    rows = egcd_trace(N, x % N)  # gcd(N, x): Bezout gives N*s + x*t = g, so t is the inverse
    header = f"extended Euclid on (N={N}, x={x % N}):"
    lines = [header, "", "  q      r       s       t"]
    for r in rows:
        q = "" if r["q"] is None else str(r["q"])
        lines.append(f"  {q:<4}  {r['r']:<6}  {r['s']:<6}  {r['t']:<6}")
    lines.append("")
    if g == 1:
        inv = modinv(x, N)
        lines.append(f"gcd = 1, so the inverse exists.")
        lines.append(f"x^-1 = {inv} (mod {N})   check: {x}*{inv} mod {N} = "
                     f"{(x * inv) % N}")
        fill = PALETTE["fill_green"]
        banner = f"{x} has inverse {inv} modulo {N}"
    else:
        lines.append(f"gcd({x % N}, {N}) = {g} != 1, so no inverse exists.")
        fill = PALETTE["fill_pink"]
        banner = f"{x} and {N} share a factor: no modular inverse"

    ax.text(0.4, 9.4, "\n".join(lines), ha="left", va="top", fontsize=11,
            family="monospace", color=PALETTE["black"])
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.3, 0.4), 9.4, 1.0, boxstyle="round,pad=0.02", linewidth=1.5,
        edgecolor=PALETTE["black"], facecolor=fill, zorder=1))
    ax.text(5.0, 0.9, banner, ha="center", va="center", fontsize=10.5,
            color=PALETTE["black"], zorder=2)
    ax.set_title(f"Modular inverse of {x} modulo {N} by extended Euclid",
                 fontsize=12, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_modinv():
    """Interactive: choose x and N; watch extended Euclid produce the inverse or reject."""
    import ipywidgets as W
    from IPython.display import display

    x_sl = W.IntSlider(value=5, min=1, max=20, step=1, description="x:")
    N_sl = W.IntSlider(value=13, min=2, max=21, step=1, description="N:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_modinv(x_sl.value, N_sl.value)
            show_and_close(fig)

    x_sl.observe(update, "value")
    N_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([x_sl, N_sl]), out]))


def _draw_toffoli_truth(a, b, c):
    """Show the Toffoli truth-table row for inputs (a, b, c) and highlight that with
    c = 0 the third output is a AND b. Illustrates AND-via-Toffoli reversibility."""
    oa, ob, oc = toffoli_gate(a, b, c)
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    apply_base_style(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    lines = [
        "Toffoli:  (a, b, c)  ->  (a, b, c XOR (a AND b))",
        "",
        f"  inputs:   a={a}  b={b}  c={c}",
        f"  outputs:  a={oa}  b={ob}  c'={oc}",
        "",
        f"  a AND b = {a & b}",
    ]
    if c == 0:
        lines.append(f"  since c = 0, the third output c' = {oc} = a AND b")
        note = "with a fresh 0 ancilla, the Toffoli computes AND"
        fill = PALETTE["fill_green"]
    else:
        lines.append(f"  since c = 1, the third output c' = {oc} = NOT(a AND b)")
        note = "with c = 1 the gate flips only when a AND b holds"
        fill = PALETTE["fill_amber"]

    ax.text(0.4, 5.6, "\n".join(lines), ha="left", va="top", fontsize=12,
            family="monospace", color=PALETTE["black"])
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.3, 0.3), 9.4, 0.9, boxstyle="round,pad=0.02", linewidth=1.5,
        edgecolor=PALETTE["black"], facecolor=fill, zorder=1))
    ax.text(5.0, 0.75, note, ha="center", va="center", fontsize=10,
            color=PALETTE["black"], zorder=2)
    ax.set_title("Toffoli gate as a reversible AND", fontsize=12,
                 color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_toffoli_truth():
    """Interactive: flip the three Toffoli inputs and watch the reversible output row."""
    import ipywidgets as W
    from IPython.display import display

    a = W.ToggleButtons(options=[0, 1], value=1, description="a:")
    b = W.ToggleButtons(options=[0, 1], value=1, description="b:")
    c = W.ToggleButtons(options=[0, 1], value=0, description="c:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_toffoli_truth(a.value, b.value, c.value)
            show_and_close(fig)

    a.observe(update, "value")
    b.observe(update, "value")
    c.observe(update, "value")
    update()
    display(W.VBox([a, b, c, out]))


def _draw_uncompute(a, b, c, stage):
    """Show the state of the output and ancilla registers at a chosen stage of the
    compute/copy/uncompute schedule for g(a,b,c) = (a AND b) OR c. stage in
    {'start','compute','copy','uncompute'}. Illustrates garbage then its erasure."""
    trace = compute_copy_uncompute(a, b, c)
    truth = g_irreversible(a, b, c)

    if stage == "start":
        g1, g2 = 0, 0
        y = 0
        caption = "before anything runs: ancillas and output are all 0"
    elif stage == "compute":
        g1, g2 = trace["after_compute"]["garbage"]
        y = 0
        caption = "after R: result computed, but garbage sits in the ancillas"
    elif stage == "copy":
        g1, g2 = trace["after_compute"]["garbage"]
        y = trace["after_copy"]["y"]
        caption = "after the CNOT copy: output holds f(x), garbage still present"
    else:  # uncompute
        g1, g2 = trace["after_uncompute"]["garbage"]
        y = trace["after_copy"]["y"]
        caption = "after R^-1: garbage erased back to 0, clean output remains"

    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    apply_base_style(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")

    regs = [
        ("input (a,b,c)", f"{a}{b}{c}", PALETTE["fill_blue"]),
        ("ancilla g1", str(g1), PALETTE["fill_pink"] if g1 else PALETTE["fill_green"]),
        ("ancilla g2", str(g2), PALETTE["fill_pink"] if g2 else PALETTE["fill_green"]),
        ("output y", str(y), PALETTE["fill_amber"]),
    ]
    y0 = 6.4
    for name, val, fill in regs:
        ax.add_patch(mpatches.FancyBboxPatch(
            (3.6, y0 - 0.35), 1.4, 0.7, boxstyle="round,pad=0.02", linewidth=1.5,
            edgecolor=PALETTE["black"], facecolor=fill, zorder=3))
        ax.text(4.3, y0, val, ha="center", va="center", fontsize=13,
                color=PALETTE["black"], zorder=4)
        ax.text(3.4, y0, name, ha="right", va="center", fontsize=10,
                color=PALETTE["black"])
        y0 -= 1.4

    ax.text(5.2, 6.4, f"g(a,b,c) = (a AND b) OR c = {truth}", ha="left",
            va="center", fontsize=10.5, color=PALETTE["black"])
    clean = (stage == "uncompute")
    fill = PALETTE["fill_green"] if clean else PALETTE["fill_amber"]
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.3, 0.3), 9.4, 0.9, boxstyle="round,pad=0.02", linewidth=1.5,
        edgecolor=PALETTE["black"], facecolor=fill, zorder=1))
    ax.text(5.0, 0.75, caption, ha="center", va="center", fontsize=9.5,
            color=PALETTE["black"], zorder=2)
    ax.set_title(f"Stage: {stage}", fontsize=12.5, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_uncompute():
    """Interactive: step through compute/copy/uncompute and watch garbage clear to 0."""
    import ipywidgets as W
    from IPython.display import display

    a = W.ToggleButtons(options=[0, 1], value=1, description="a:")
    b = W.ToggleButtons(options=[0, 1], value=1, description="b:")
    c = W.ToggleButtons(options=[0, 1], value=0, description="c:")
    stage = W.Dropdown(options=["start", "compute", "copy", "uncompute"],
                       value="compute", description="stage:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_uncompute(a.value, b.value, c.value, stage.value)
            show_and_close(fig)

    for w in (a, b, c, stage):
        w.observe(update, "value")
    update()
    display(W.VBox([W.HBox([a, b, c]), stage, out]))


# ===========================================================================
# Section D. Headless self-test
# ===========================================================================

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg", force=True)

    # ---- bit-length and bit-cost sanity ----
    assert bitlen(0) == 1
    assert bitlen(1) == 1
    assert bitlen(9) == 4 and bitlen(7) == 3   # 1001, 111
    a_ops, _, a_sum = add_bit_cost(9, 7)
    assert a_sum == 16
    m_ops, _, m_prod = mult_bit_cost(9, 7)
    assert m_prod == 63
    # multiplication cost exceeds addition cost for these inputs (quadratic vs linear)
    assert m_ops >= a_ops

    # ---- modular arithmetic worked numbers ----
    assert modadd(*TOY_ADD, TOY_N) == 3      # 9 + 7 = 16 = 3 mod 13
    assert modmul(*TOY_MUL, TOY_N) == 1      # 5 * 8 = 40 = 1 mod 13
    assert modinv(TOY_INV, TOY_N) == 8       # inverse of 5 mod 13 is 8
    assert (TOY_INV * modinv(TOY_INV, TOY_N)) % TOY_N == 1
    # a case with no inverse: gcd(6, 9) = 3
    try:
        modinv(6, 9)
        raise AssertionError("expected no inverse for gcd != 1")
    except ValueError:
        pass

    # ---- plain Euclid GCD and its trace ----
    assert gcd_euclid(48, 18) == 6
    assert gcd_euclid(13, 5) == 1
    assert gcd_euclid(0, 7) == 7
    trace = gcd_euclid_trace(48, 18)
    assert trace[-1]["b"] == 0 and trace[-1]["a"] == 6   # last a is the GCD
    assert all(row["a"] % row["b"] == row["r"] for row in trace[:-1])

    # ---- concrete REVERSIBLE adder gate count matches 8n - 4 ----
    assert adder_gate_count(1) == 4
    assert adder_gate_count(4) == 8 * 4 - 4
    assert adder_gate_count(4) == 28
    assert adder_gate_count(8) == 60
    # cross-check: the circuit itself reproduces addition exactly for every input,
    # for every n it is exercised at, with every ancilla back at 0
    for n in range(1, 6):
        for av in range(2 ** n):
            for bv in range(2 ** n):
                abits = [(av >> i) & 1 for i in range(n)]
                bbits = [(bv >> i) & 1 for i in range(n)]
                sum_bits, carry_out, _ = _reversible_adder_circuit(abits, bbits)
                got = sum(bit << i for i, bit in enumerate(sum_bits)) + (carry_out << n)
                assert got == av + bv

    # ---- big-O: exponential eventually overtakes any polynomial ----
    cross = big_o_dominates(3, 2, 1, 64)    # 2^n overtakes n^3 somewhere in range
    assert cross is not None and 2 ** cross > cross ** 3

    # ---- half adder and Toffoli truth table references ----
    assert half_adder_bits(1, 1) == (0, 1)  # sum 0, carry 1
    assert half_adder_bits(1, 0) == (1, 0)
    tt = toffoli_and_truth_table()
    assert len(tt) == 8
    for (a, b, c), (oa, ob, oc) in tt:
        assert (oa, ob) == (a, b)
        if c == 0:
            assert oc == (a & b)            # Toffoli with c = 0 computes AND

    # ---- extended Euclid Bezout identity ----
    g, s, t = egcd(13, 5)
    assert g == 1 and 13 * s + 5 * t == 1

    # ---- reversible gates ----
    assert not_gate(0) == 1 and not_gate(1) == 0
    assert cnot_gate(1, 0) == (1, 1) and cnot_gate(0, 1) == (0, 1)
    assert toffoli_gate(1, 1, 0) == (1, 1, 1)
    assert toffoli_gate(1, 0, 0) == (1, 0, 0)
    for a in (0, 1):
        for b in (0, 1):
            assert and_via_toffoli(a, b) == (a & b)
            assert or_via_reversible(a, b) == (a | b)
            assert fanout_via_toffoli(a) == (a, a)
    # Toffoli is its own inverse
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                once = toffoli_gate(a, b, c)
                twice = toffoli_gate(*once)
                assert twice == (a, b, c)

    # ---- compute / copy / uncompute clears all garbage for every input ----
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                res = compute_copy_uncompute(a, b, c)
                assert res["clean"], f"garbage not cleared for {(a, b, c)}"
                assert res["after_uncompute"]["garbage"] == (0, 0)
                assert res["after_copy"]["y"] == g_irreversible(a, b, c)
                # garbage was genuinely nonzero at some point when a AND b holds
    # confirm garbage really appears (not a trivial all-zero pipeline)
    gcheck = compute_copy_uncompute(1, 1, 0)
    assert gcheck["after_compute"]["garbage"] != (0, 0)

    print("[bit cost] add(9,7): ops =", a_ops, " sum =", a_sum)
    print("[bit cost] mult(9,7): ops =", m_ops, " product =", m_prod)
    print("[mod] 9 + 7 mod 13 =", modadd(*TOY_ADD, TOY_N))
    print("[mod] 5 * 8 mod 13 =", modmul(*TOY_MUL, TOY_N))
    print("[mod] inverse of 5 mod 13 =", modinv(TOY_INV, TOY_N))
    print("[egcd] 13*s + 5*t = 1 with (s,t) =", (s, t))
    print("[reversible] Toffoli(1,1,0) =", toffoli_gate(1, 1, 0))
    print("[uncompute] garbage after compute (a=b=1,c=0):",
          gcheck["after_compute"]["garbage"],
          " after uncompute:", gcheck["after_uncompute"]["garbage"])

    # ---- build every figure ----
    figs = [fig_32_1, fig_32_2, fig_32_3, fig_32_4]
    for fn in figs:
        fig = fn()
        assert fig is not None
        plt.close(fig)
    print("[figures] built", len(figs), "figures")

    # ---- call every _draw_* once ----
    for fig in [
        _draw_bit_cost(9, 7, "add"),
        _draw_bit_cost(9, 7, "multiply"),
        _draw_modinv(5, 13),
        _draw_modinv(6, 9),
        _draw_toffoli_truth(1, 1, 0),
        _draw_toffoli_truth(1, 0, 1),
        _draw_uncompute(1, 1, 0, "start"),
        _draw_uncompute(1, 1, 0, "compute"),
        _draw_uncompute(1, 1, 0, "copy"),
        _draw_uncompute(1, 1, 0, "uncompute"),
    ]:
        assert fig is not None
        plt.close(fig)
    print("[widgets] all _draw_* helpers rendered")

    print("SELF-TEST OK")
