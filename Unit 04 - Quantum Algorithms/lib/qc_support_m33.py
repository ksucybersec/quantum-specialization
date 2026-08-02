"""qc_support_m33.py -- figures, widgets, and toy code for Module 6
(Phase Estimation and the Quantum Fourier Transform).

Merged from the two original per-module libraries for old modules 8 and 9. Begins with
`from qc_support import *` so it reuses the shared palette and figure infrastructure and
can be tested headless.

Run the headless self-test:  cd v2_merged && python3 qc_support_m33.py
(builds every figure, calls each _draw_* once, prints a short report, exits 0).

Toy conventions for this module. Two consistent worked settings run through the chapter:

  * The exact / phase-kickback examples (old module 8) use m = 3 control qubits and a
    single-qubit unitary U = diag(1, e^{2 pi i phi}) acting on the eigenvector |1>. The
    clean (exact) worked phase is phi = 3/8 = 0.375 (so j = 3, since j/2^m = 3/8); a
    representative non-exact worked phase is phi = 0.3.
  * The error-analysis and QFT examples (old module 9) use m = 4 counting qubits and a
    target phase theta = 0.7, an off-grid value.

All quoted numbers in the notebook come from the tested functions below.
"""

from qc_support import *

import math
import cmath
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ===========================================================================
# Section A. Tested toy kit: phase estimation, the DFT, the error analysis,
#            and the quantum Fourier transform.
# ===========================================================================

# --- A.1 The target unitary and the phase-kickback superposition -----------

def phase_unitary(phi):
    """A single-qubit diagonal unitary U = diag(1, e^{2 pi i phi}).

    Its eigenvector |1> has eigenvalue e^{2 pi i phi}, so U supplies a clean phase-
    estimation target: run the estimator on |psi> = |1> and it should report phi.
    """
    return np.array([[1.0, 0.0],
                     [0.0, cmath.exp(2j * math.pi * phi)]], dtype=complex)


def control_register_state(phi, m):
    """State of the m control qubits after the Hadamards and the controlled-U powers,
    with the eigenvector register discarded.

    Returns the column vector (1/2^{m/2}) sum_{k=0}^{2^m - 1} e^{2 pi i k phi} |k>.
    This is the raw phase-kickback superposition, before the inverse Fourier transform.
    """
    M = 2 ** m
    col = np.array([[cmath.exp(2j * math.pi * k * phi)] for k in range(M)], dtype=complex)
    return col / math.sqrt(M)


# --- A.2 The discrete / quantum Fourier transform --------------------------

def omega(N, power=1):
    """The N-th root of unity omega_N = e^{2 pi i / N}, raised to an integer power."""
    return cmath.exp(2j * math.pi * power / N)


def dft_matrix(M):
    """The M x M discrete Fourier transform matrix F with entries
    F[j, k] = omega^{j k} / sqrt(M), where omega = e^{2 pi i / M}.

    This is the transform whose columns are the states |phi_j>; the phase-estimation
    circuit applies its inverse (conjugate transpose) to the control register. It is the
    same matrix returned by qft_matrix; both names are kept because the two halves of the
    chapter call it by its two conventional names.
    """
    omg = cmath.exp(2j * math.pi / M)
    F = np.zeros((M, M), dtype=complex)
    for j in range(M):
        for k in range(M):
            F[j, k] = omg ** (j * k)
    return F / math.sqrt(M)


def qft_matrix(M):
    """The M x M quantum Fourier transform matrix, entry (j,k) = omega_M^{jk} / sqrt(M).

    Numerically identical to dft_matrix(M); built with a vectorized expression.
    """
    j = np.arange(M).reshape(-1, 1)
    k = np.arange(M).reshape(1, -1)
    return np.exp(2j * math.pi * j * k / M) / math.sqrt(M)


def qft_apply(state):
    """Apply the QFT to a length-M column-vector (or 1-D) state. Returns a column vector."""
    v = np.asarray(state, dtype=complex).reshape(-1, 1)
    M = v.shape[0]
    return qft_matrix(M) @ v


def qft_basis_state(j, M):
    """The Fourier basis state |phi_j> = (1/sqrt(M)) sum_k omega^{j k} |k>,
    omega = e^{2 pi i / M}. This is column j of the DFT matrix, and is the exact state
    of the control register when phi = j / M before the inverse transform is applied.
    """
    omg = cmath.exp(2j * math.pi / M)
    col = np.array([[omg ** (j * k)] for k in range(M)], dtype=complex)
    return col / math.sqrt(M)


# --- A.3 Phase-estimation outcome distributions ----------------------------

def phase_estimation_probs(phi, m):
    """Exact readout distribution of the m-qubit phase estimator on eigenphase phi.

    Applies the inverse DFT to the control-register state and returns a dict mapping the
    integer outcome j (0 .. 2^m - 1) to its probability. When phi = j0 / 2^m exactly, all
    the weight lands on j0; otherwise it spreads and peaks at the nearest integer to
    2^m * phi.
    """
    M = 2 ** m
    state = control_register_state(phi, m)
    Finv = dft_matrix(M).conj().T           # inverse DFT = conjugate transpose
    out = Finv @ state
    p = np.abs(out.flatten()) ** 2
    return {j: float(p[j]) for j in range(M)}


def pe_outcome_probs(theta, m):
    """Exact phase-estimation outcome distribution p_j for a target phase theta, as a
    numpy array of length 2^m.

    Entry j is the probability of measuring outcome j after the standard estimation
    circuit, using the closed form
        p_j = | (1/2^m) sum_{k=0}^{2^m - 1} exp(2 pi i k (theta - j/2^m)) |^2.
    The sum is evaluated directly (no geometric-series shortcut), so it is valid even
    when theta = j/2^m makes the ratio form singular. Cross-checks phase_estimation_probs.
    """
    M = 2 ** m
    ks = np.arange(M)
    probs = np.empty(M)
    for j in range(M):
        delta = theta - j / M
        amp = np.sum(np.exp(2j * math.pi * ks * delta)) / M
        probs[j] = abs(amp) ** 2
    return probs


def closed_form_prob(phi, m, j):
    """The lecture's closed-form outcome probability p_j via the geometric-series ratio.

    p_j = (1 / 2^{2m}) * | (e^{2 pi i (2^m phi - j)} - 1) / (e^{2 pi i (phi - j/2^m)} - 1) |^2,
    valid when e^{2 pi i (phi - j / 2^m)} != 1. Returns the exact value 1 in the removable
    case phi = j / 2^m. Cross-checks phase_estimation_probs, which sums the geometric
    series directly. (Same math as pe_prob_closed, kept for the module-8-style API.)
    """
    M = 2 ** m
    denom_angle = phi - j / M
    if abs(denom_angle - round(denom_angle)) < 1e-15:
        # removable singularity: phi = j / 2^m (mod 1) -> probability 1
        return 1.0
    num = cmath.exp(2j * math.pi * (M * phi - j)) - 1.0
    den = cmath.exp(2j * math.pi * denom_angle) - 1.0
    return abs(num / den) ** 2 / (M ** 2)


def pe_prob_closed(theta, j, m):
    """Single outcome probability p_j via the geometric-series ratio form.

    p_j = (1/2^{2m}) | (e^{2 pi i (theta 2^m - j)} - 1) / (e^{2 pi i (theta - j/2^m)} - 1) |^2.
    Falls back to the exact value 1 when theta = j/2^m (the removable singularity).
    """
    M = 2 ** m
    delta = theta - j / M
    denom = cmath.exp(2j * math.pi * delta) - 1.0
    if abs(denom) < 1e-15:
        return 1.0
    numer = cmath.exp(2j * math.pi * delta * M) - 1.0
    return (abs(numer) ** 2) / (abs(denom) ** 2) / (M ** 2)


def best_estimate(phi, m):
    """Return (j_star, phi_hat, error) for the most likely outcome of the m-qubit estimator.

    j_star is the argmax outcome, phi_hat = j_star / 2^m is the reported phase, and error is
    |phi_hat - phi| reduced onto the circle (so a phase near 1 and one near 0 are close).
    """
    probs = phase_estimation_probs(phi, m)
    j_star = max(probs, key=probs.get)
    phi_hat = j_star / (2 ** m)
    err = abs(phi_hat - phi)
    err = min(err, 1.0 - err)
    return j_star, phi_hat, err


def closest_outcome(theta, m):
    """Index j of the closest m-bit grid point to theta (rounding j/2^m to theta)."""
    M = 2 ** m
    return int(round(theta * M)) % M


def epsilon_of(theta, m):
    """Signed error eps in theta = j*/2^m + eps (mod 1), reduced to (-1/2^{m+1}, 1/2^{m+1}].

    j* is the closest grid point, so |eps| <= 1/2^{m+1}, matching the lecture's best-case
    assumption |eps| <= 2^{-(m+1)}.
    """
    M = 2 ** m
    j = closest_outcome(theta, m)
    eps = theta - j / M
    # reduce mod 1 into (-1/2, 1/2]
    eps = (eps + 0.5) % 1.0 - 0.5
    return eps


def best_case_bound():
    """The lecture's lower bound on hitting the closest grid point: 4 / pi^2."""
    return 4.0 / (math.pi ** 2)


# --- A.4 The QFT circuit: controlled phases and gate count -----------------

def controlled_phase_matrix(angle):
    """Two-qubit controlled phase gate: multiplies |11> by e^{i angle}, else identity.

    Basis order 00, 01, 10, 11. In the QFT the k-th control uses angle = 2 pi / 2^k,
    i.e. a phase of omega_{2^k} applied to the target when both qubits are 1.
    """
    mat = np.eye(4, dtype=complex)
    mat[3, 3] = cmath.exp(1j * angle)
    return mat


def qft_gate_count(m):
    """Gate count g(m) for the recursive QFT circuit on m qubits: m(m+1)/2 = C(m+1, 2).

    Satisfies g(1) = 1 and g(m+1) = g(m) + (m+1); one Hadamard plus the controlled
    phase rotations at each recursion level.
    """
    return m * (m + 1) // 2


# --- A.4b The two-qubit warm-up example (IBM's m = 2 case) ------------------

def two_qubit_phi_states():
    """The four orthonormal states |phi_0>, |phi_1>, |phi_2>, |phi_3> of the m = 2
    warm-up: |phi_y> = (1/2) sum_{x=0}^{3} e^{2 pi i x y / 4} |x>.

    Returns a 4 x 4 complex array whose column y is |phi_y>. These columns are exactly
    the columns of QFT_4, so the array equals dft_matrix(4); the function exists to make
    the m = 2 special case explicit and gradable on its own.
    """
    return dft_matrix(4)


def phase_gate_phi(angle):
    """The phase-estimation target phase phi for a single-qubit phase gate P(angle).

    P(angle) = diag(1, e^{i angle}) has |1> as an eigenvector with eigenvalue e^{i angle},
    so in the estimator's convention e^{2 pi i phi} the recovered phase is phi = angle/(2 pi)
    reduced into [0, 1). For the T gate, angle = pi/4, this returns 1/8. This gives the lab a
    numpy ground truth to grade the Qiskit phase-estimation circuit against.
    """
    return (angle / (2.0 * math.pi)) % 1.0


def two_qubit_readout_probs(theta):
    """Outcome distribution of the two-qubit (m = 2) phase estimator for any phase theta.

    Runs the exact m = 2 circuit: build the phase-kicked control state
    (1/2) sum_x e^{2 pi i x theta} |x>, apply the inverse of QFT_4, and return the length-4
    numpy array of outcome probabilities. On theta = y/4 it lands on outcome y with
    certainty; off-grid the most likely outcome is the closest y/4 to theta, with the
    winning probability always just above 4/pi^2. Same math as pe_outcome_probs(theta, 2).
    """
    return pe_outcome_probs(theta, 2)


# --- A.5 Canonical worked toys ---------------------------------------------

# Old-module-8 toys (exact case and phase kickback): m = 3 control qubits.
TOY_M_PE = 3               # three control qubits, so 2^m = 8 possible readouts
TOY_PHI_EXACT = 3 / 8      # exact phase j/2^m with j = 3
TOY_J_EXACT = 3
TOY_PHI_GENERAL = 0.3      # a phase that is NOT a multiple of 1/8

# Old-module-9 toys (error analysis and QFT): m = 4 counting qubits.
TOY_M_QFT = 4
TOY_THETA = 0.7


# ===========================================================================
# Section B. Static figures (single sequential series fig_33_1 .. fig_33_8)
# ===========================================================================

def fig_33_1():
    """The phase-estimation circuit: m control qubits, Hadamards, controlled-U powers,
    inverse Fourier transform, then measurement of the control register."""
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    apply_base_style(ax)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 8)
    ax.axis("off")

    ys_ctrl = [6.7, 5.8, 4.9]      # three control qubits
    y_eig = 2.4                    # eigenvector register (drawn as one wire)

    # wires
    for y in ys_ctrl:
        ax.plot([0.7, 10.3], [y, y], color=PALETTE["black"], lw=1.6, zorder=1)
    ax.plot([0.7, 10.3], [y_eig, y_eig], color=PALETTE["black"], lw=2.4, zorder=1)

    # left labels
    ax.text(0.45, sum(ys_ctrl) / 3, r"$|0\rangle^{\otimes m}$",
            ha="right", va="center", fontsize=13, color=PALETTE["black"])
    ax.text(0.45, y_eig, r"$|\psi\rangle$",
            ha="right", va="center", fontsize=13, color=PALETTE["black"])

    def gate(xc, y, label, fill, w=0.72, h=0.6, fs=12):
        ax.add_patch(mpatches.FancyBboxPatch(
            (xc - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.02", linewidth=1.6,
            edgecolor=PALETTE["black"], facecolor=fill, zorder=3))
        ax.text(xc, y, label, ha="center", va="center",
                fontsize=fs, color=PALETTE["black"], zorder=4)

    # Hadamard layer on every control qubit
    for y in ys_ctrl:
        gate(1.8, y, "H", PALETTE["fill_amber"])

    # controlled-U^{2^k} column: one target box on the eigenvector wire, control dots above
    powers = ["$U^{4}$", "$U^{2}$", "$U^{1}$"]   # top control drives the highest power
    xctrl = [3.4, 4.6, 5.8]
    for x, y, lbl in zip(xctrl, ys_ctrl, powers):
        # control dot
        ax.add_patch(plt.Circle((x, y), 0.10, color=PALETTE["black"], zorder=5))
        # vertical line down to the target box
        ax.plot([x, x], [y, y_eig], color=PALETTE["black"], lw=1.5, zorder=2)
        gate(x, y_eig, lbl, PALETTE["fill_blue"], w=0.9, h=0.7, fs=11)

    # inverse Fourier transform spanning the control register
    fx0, fx1 = 6.9, 8.5
    ax.add_patch(mpatches.FancyBboxPatch(
        (fx0, ys_ctrl[-1] - 0.5), fx1 - fx0, ys_ctrl[0] - ys_ctrl[-1] + 1.0,
        boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_purple"], zorder=2))
    ax.text((fx0 + fx1) / 2, sum(ys_ctrl) / 3, r"$F^{\dagger}$",
            ha="center", va="center", fontsize=15, color=PALETTE["black"], zorder=4)

    # measurement on each control qubit
    for y in ys_ctrl:
        gate(9.6, y, "M", PALETTE["fill_green"])

    ax.text(10.55, sum(ys_ctrl) / 3, "read m\nphase bits",
            ha="left", va="center", fontsize=9.5, color=PALETTE["black"])
    ax.text(10.55, y_eig, "unchanged\neigenvector",
            ha="left", va="center", fontsize=9.5, color=PALETTE["black"])

    ax.set_title("Phase-estimation circuit (m = 3 control qubits)",
                 fontsize=13, color=PALETTE["black"])
    ax.text(5.5, 0.6,
            "How to read: left to right. Amber H = Hadamard; a black dot on control qubit "
            r"$k$ applies $U^{2^k}$ to $|\psi\rangle$; purple $F^{\dagger}$ = inverse Fourier "
            "transform; green M = measure.",
            ha="center", va="center", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_33_2():
    """The DFT / QFT matrix as a heat map of the phases of its entries (m = 3, M = 8),
    the transform whose columns are the Fourier basis states |phi_j>."""
    m = TOY_M_PE
    M = 2 ** m
    F = dft_matrix(M)
    # phase of each entry in [0, 2 pi); magnitude is constant 1/sqrt(M)
    ang = np.angle(F) % (2 * math.pi)

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    apply_base_style(ax)
    im = ax.imshow(ang, cmap="twilight", vmin=0, vmax=2 * math.pi, origin="upper")
    ax.set_xticks(range(M))
    ax.set_yticks(range(M))
    ax.set_xticklabels(range(M), fontsize=9, color=PALETTE["black"])
    ax.set_yticklabels(range(M), fontsize=9, color=PALETTE["black"])
    ax.set_xlabel("column k", color=PALETTE["black"])
    ax.set_ylabel("row j", color=PALETTE["black"])
    # annotate each cell with the integer power of omega, j*k mod M
    for j in range(M):
        for k in range(M):
            ax.text(k, j, str((j * k) % M), ha="center", va="center",
                    fontsize=8, color=PALETTE["black"])
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("phase angle of the entry (radians)", color=PALETTE["black"])
    cb.ax.tick_params(colors=PALETTE["black"])
    ax.set_title(r"The $8\times 8$ Fourier matrix $F$: entry $(j,k)=\omega^{jk}/\sqrt{8}$",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0.5, -0.16,
            "How to read: every entry has the same size $1/\\sqrt{8}$; only its phase "
            "varies. The number in each cell is (jk) mod 8, the power of "
            "$\\omega=e^{2\\pi i/8}$.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_33_3():
    """Exact case phi = j/2^m: the control register lands on a single clean basis label
    after the inverse Fourier transform. Bars before and after the transform."""
    m = TOY_M_PE
    M = 2 ** m
    phi = TOY_PHI_EXACT
    j0 = TOY_J_EXACT

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.2))
    for ax in (ax1, ax2):
        apply_base_style(ax)

    # before inverse transform: uniform magnitudes, phase e^{2 pi i k phi}
    pre = control_register_state(phi, m).flatten()
    mags = np.abs(pre) ** 2
    ax1.bar(range(M), mags, color=PALETTE["fill_amber"],
            edgecolor=PALETTE["black"], linewidth=1.1)
    ax1.set_xticks(range(M))
    ax1.set_xticklabels([format(k, f"0{m}b") for k in range(M)],
                        rotation=45, fontsize=8, color=PALETTE["black"])
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("probability", color=PALETTE["black"])
    ax1.set_title("Before  $F^{\\dagger}$: flat, all phase",
                  fontsize=11, color=PALETTE["black"])

    # after inverse transform: a spike at j0
    post = phase_estimation_probs(phi, m)
    vals = [post[k] for k in range(M)]
    colors = [PALETTE["fill_green"] if k == j0 else PALETTE["fill_blue"]
              for k in range(M)]
    ax2.bar(range(M), vals, color=colors,
            edgecolor=PALETTE["black"], linewidth=1.1)
    ax2.set_xticks(range(M))
    ax2.set_xticklabels([format(k, f"0{m}b") for k in range(M)],
                        rotation=45, fontsize=8, color=PALETTE["black"])
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("probability", color=PALETTE["black"])
    ax2.set_title("After  $F^{\\dagger}$: one clean label", fontsize=11,
                  color=PALETTE["black"])
    ax2.text(j0, post[j0] + 0.03, f"j = {j0}", ha="center", va="bottom",
             fontsize=10, color=PALETTE["black"])

    fig.suptitle(r"Exact phase $\varphi = 3/8$: the inverse transform collapses the "
                 "spread-out phases to $|011\\rangle$",
                 fontsize=12, color=PALETTE["black"])
    fig.text(0.5, 0.005,
             "How to read: left panel is the phase-kicked superposition (equal heights, "
             "hidden in the phases); the right panel reads j = 3, i.e. binary 011, and 3/8 "
             "is exactly phi.",
             ha="center", va="bottom", fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    return fig


def fig_33_4():
    """General (non-exact) phi: the readout distribution peaks at the nearest integer to
    2^m phi and decays away from it (m = 3, phi = 0.3)."""
    m = TOY_M_PE
    M = 2 ** m
    phi = TOY_PHI_GENERAL
    probs = phase_estimation_probs(phi, m)
    vals = [probs[j] for j in range(M)]
    nearest = round(2 ** m * phi) % M
    colors = [PALETTE["fill_pink"] if j == nearest else PALETTE["fill_blue"]
              for j in range(M)]

    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    apply_base_style(ax)
    ax.bar(range(M), vals, color=colors, edgecolor=PALETTE["black"], linewidth=1.1)
    ax.set_xticks(range(M))
    ax.set_xticklabels([f"{j}\n({j}/8={j/8:.3f})" for j in range(M)],
                       fontsize=8, color=PALETTE["black"])
    ax.set_xlabel("outcome j  (estimate j / 8 of phi)", color=PALETTE["black"])
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.set_ylim(0, max(vals) * 1.28)
    ax.axvline(2 ** m * phi, color=PALETTE["black"], linestyle="--", linewidth=1.3)
    ax.text(2 ** m * phi + 0.08, max(vals) * 1.15,
            r"$2^m\varphi = 2.4$", ha="left", va="center",
            fontsize=10, color=PALETTE["black"])
    ax.set_title(r"Non-exact phase $\varphi = 0.3$: the distribution peaks at the nearest "
                 "integer",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0.5, -0.30,
            "How to read: 0.3 is not a multiple of 1/8, so no single bar is certain; the "
            "most likely outcome j = 2 gives 2/8 = 0.25, the closest 3-bit estimate.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_33_5():
    """Phase-estimation outcome distribution p_j for the toy theta on 2^m grid points,
    with the 4/pi^2 floor drawn (error-analysis half, m = 4, theta = 0.7)."""
    m = TOY_M_QFT
    theta = TOY_THETA
    M = 2 ** m
    probs = pe_outcome_probs(theta, m)
    jstar = closest_outcome(theta, m)

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    apply_base_style(ax)
    xs = np.arange(M)
    colors = [PALETTE["fill_green"] if j == jstar else PALETTE["fill_blue"] for j in xs]
    ax.bar(xs, probs, color=colors, edgecolor=PALETTE["black"], linewidth=1.1)
    ax.axhline(best_case_bound(), color=PALETTE["red"], linestyle="--", linewidth=1.6)
    ax.text(M - 0.5, best_case_bound() + 0.01, r"$4/\pi^2 \approx 0.405$",
            ha="right", va="bottom", fontsize=10, color=PALETTE["black"])
    ax.set_xticks(xs)
    ax.set_xticklabels([format(j, f"0{m}b") for j in xs], rotation=90, fontsize=7.5,
                       color=PALETTE["black"])
    ax.set_xlabel(r"outcome $j$ (as an $m$-bit string), estimate $j/2^m$",
                  color=PALETTE["black"])
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.set_ylim(0, max(probs) * 1.25 + 0.02)
    ax.set_title(r"Phase-estimation distribution ($\theta=0.7$, $m=4$): "
                 "the closest grid point dominates",
                 fontsize=12, color=PALETTE["black"])
    green = mpatches.Patch(facecolor=PALETTE["fill_green"], edgecolor=PALETTE["black"],
                           label=f"closest j* = {format(jstar, f'0{m}b')}")
    blue = mpatches.Patch(facecolor=PALETTE["fill_blue"], edgecolor=PALETTE["black"],
                          label="other outcomes")
    ax.legend(handles=[green, blue], loc="upper left", fontsize=9)
    ax.text(0.5, -0.42,
            "How to read: bars are the chance of each measured integer j; the tallest "
            "sits at the grid point nearest theta and stays above the red 4/pi^2 line.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_33_6():
    """The minor-arc vs chord geometry: arc/chord ratio bounds giving a >= 4|eps|2^m."""
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    apply_base_style(ax)
    ax.set_aspect("equal")
    ax.axis("off")

    # unit circle
    tt = np.linspace(0, 2 * math.pi, 400)
    ax.plot(np.cos(tt), np.sin(tt), color=PALETTE["black"], lw=1.4, zorder=1)

    # two points on the circle at +/- phi about angle 0, where phi is the half-angle
    phi = math.radians(55)  # illustrative angle for the "a" chord
    p1 = np.array([math.cos(phi), math.sin(phi)])
    p0 = np.array([1.0, 0.0])

    # highlight the minor arc between angle 0 and angle phi
    arc = np.linspace(0, phi, 60)
    ax.plot(np.cos(arc), np.sin(arc), color=PALETTE["orange"], lw=4.0, zorder=3,
            solid_capstyle="round")
    # the chord (straight distance a = |e^{i phi} - 1|)
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=PALETTE["blue"], lw=3.0, zorder=3)

    ax.scatter([p0[0], p1[0]], [p0[1], p1[1]], color=PALETTE["black"], zorder=4, s=30)
    ax.text(1.06, 0.02, "1", fontsize=12, color=PALETTE["black"])
    ax.text(p1[0] + 0.05, p1[1] + 0.03, r"$e^{2\pi i\,\varepsilon 2^m}$",
            fontsize=12, color=PALETTE["black"])

    # labels for arc and chord
    mid_arc_ang = phi / 2
    ax.annotate("minor arc\nlength "
                r"$2\pi|\varepsilon|2^m$",
                xy=(math.cos(mid_arc_ang) * 1.02, math.sin(mid_arc_ang) * 1.02),
                xytext=(1.35, 0.95), fontsize=10, color=PALETTE["black"],
                ha="left",
                arrowprops=dict(arrowstyle="->", color=PALETTE["black"], lw=1.3))
    ax.annotate("chord length "
                r"$a=|e^{2\pi i\varepsilon 2^m}-1|$",
                xy=((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2),
                xytext=(-1.1, 0.35), fontsize=10, color=PALETTE["black"], ha="left",
                arrowprops=dict(arrowstyle="->", color=PALETTE["black"], lw=1.3))

    ax.set_xlim(-1.5, 2.4)
    ax.set_ylim(-1.3, 1.5)
    ax.set_title("Minor arc versus chord on the unit circle",
                 fontsize=13, color=PALETTE["black"])
    ax.text(0.45, -1.2,
            "How to read: the arc (orange) is never longer than pi/2 times the chord "
            "(blue), which turns\nan angle bound into the amplitude bound "
            r"$a \geq 4|\varepsilon|2^m$; a similar chord bound gives $b \leq 2\pi|\varepsilon|$.",
            ha="center", va="top", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_33_7():
    """The recursive QFT-tilde circuit for m+1 qubits: H then controlled phases into QFT_2m."""
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    apply_base_style(ax)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ys = [8.4, 6.9, 4.2, 2.7]     # top qubit j_m, then j_{m-1}, gap, j_1, j_0
    labels = [r"$|j_m\rangle$", r"$|j_{m-1}\rangle$", r"$|j_1\rangle$", r"$|j_0\rangle$"]

    for y in ys:
        ax.plot([0.8, 11.2], [y, y], color=PALETTE["black"], lw=1.5, zorder=1)
    for y, lab in zip(ys, labels):
        ax.text(0.55, y, lab, ha="right", va="center", fontsize=12,
                color=PALETTE["black"])
    # vertical dots for the omitted middle wires
    ax.text(0.9, 5.55, r"$\vdots$", fontsize=16, color=PALETTE["black"])

    def gate(xc, y, label, fill, w=0.85, h=0.7):
        ax.add_patch(mpatches.FancyBboxPatch(
            (xc - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02", linewidth=1.6,
            edgecolor=PALETTE["black"], facecolor=fill, zorder=4))
        ax.text(xc, y, label, ha="center", va="center", fontsize=11,
                color=PALETTE["black"], zorder=5)

    # Hadamard on the top (most significant) qubit
    gate(2.0, ys[0], "H", PALETTE["fill_amber"])

    # controlled-phase gates: control on each lower wire, target the top wire
    ctrl_x = [3.4, 4.7, 6.4]
    ctrl_targets_y = [ys[1], ys[2], ys[3]]
    phase_labels = [r"$\omega_4$", r"$\omega_{2^m}$", r"$\omega_{2^{m+1}}$"]
    for cx, cy, pl in zip(ctrl_x, ctrl_targets_y, phase_labels):
        ax.plot([cx, cx], [ys[0], cy], color=PALETTE["black"], lw=1.5, zorder=2)
        ax.scatter([cx], [cy], color=PALETTE["black"], s=45, zorder=3)
        gate(cx, ys[0], pl, PALETTE["fill_purple"], w=1.0, h=0.7)

    # big box for the recursive QFT-tilde on the remaining m qubits
    bx0, bx1 = 8.0, 10.4
    ax.add_patch(mpatches.FancyBboxPatch(
        (bx0, ys[3] - 0.6), bx1 - bx0, ys[1] - ys[3] + 1.2,
        boxstyle="round,pad=0.02", linewidth=1.8,
        edgecolor=PALETTE["black"], facecolor=PALETTE["fill_green"], zorder=2))
    ax.text((bx0 + bx1) / 2, (ys[1] + ys[3]) / 2,
            r"$\widetilde{\mathrm{QFT}}_{2^m}$",
            ha="center", va="center", fontsize=13, color=PALETTE["black"], zorder=5)

    ax.set_title(r"Recursive circuit for $\widetilde{\mathrm{QFT}}_{2^{m+1}}$",
                 fontsize=13, color=PALETTE["black"])
    ax.text(6.0, 0.7,
            "How to read: a Hadamard (amber) on the top qubit, then controlled phase gates "
            "(purple) from the lower\nwires, then the same transform on the remaining m "
            r"qubits (green). Level $k$ applies the phase $\omega_{2^k}$.",
            ha="center", va="top", fontsize=8.6, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def fig_33_8():
    """Gate count g(m) = m(m+1)/2, an O(m^2) curve for the QFT circuit."""
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    apply_base_style(ax)
    ms = np.arange(1, 13)
    g = np.array([qft_gate_count(int(m)) for m in ms])
    ax.plot(ms, g, marker="o", color=PALETTE["blue"], lw=2.2, markersize=6,
            label=r"$g(m)=m(m+1)/2$")
    ax.plot(ms, ms ** 2, color=PALETTE["orange"], lw=2.0, linestyle="--",
            label=r"$m^2$ (reference)")
    for x, y in zip(ms, g):
        ax.text(x, y + 2.5, str(int(y)), ha="center", va="bottom", fontsize=8,
                color=PALETTE["black"])
    ax.set_xlabel("number of qubits m", color=PALETTE["black"])
    ax.set_ylabel("gates in the QFT circuit", color=PALETTE["black"])
    ax.set_xticks(ms)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title(r"QFT gate count grows as $O(m^2)$",
                 fontsize=13, color=PALETTE["black"])
    ax.text(0.5, -0.28,
            "How to read: each recursion level adds one Hadamard plus a batch of "
            "controlled phase gates, summing to m(m+1)/2.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


register_figure("fig_33_1_pe_circuit.png", fig_33_1)
register_figure("fig_33_2_fourier_matrix.png", fig_33_2)
register_figure("fig_33_3_exact_case.png", fig_33_3)
register_figure("fig_33_4_general_phase.png", fig_33_4)
register_figure("fig_33_5_pe_distribution.png", fig_33_5)
register_figure("fig_33_6_arc_chord.png", fig_33_6)
register_figure("fig_33_7_qft_recursion.png", fig_33_7)
register_figure("fig_33_8_gate_count.png", fig_33_8)


# ===========================================================================
# Section C. Interactive widgets (each = a tested _draw_* + a thin widget_*)
# ===========================================================================

def _draw_phase_kickback(phi_x100, m):
    """Show the phase-kicked control-register amplitudes on the unit circle for a chosen
    phase and register size. Illustrates that the Hadamards + controlled powers leave
    equal magnitudes and phases advancing by 2 pi phi per step. phi_x100 is phi * 100."""
    phi = phi_x100 / 100.0
    M = 2 ** m
    amps = control_register_state(phi, m).flatten()

    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    apply_base_style(ax)
    # unit circle
    th = np.linspace(0, 2 * math.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color=PALETTE["black"], lw=1.2, zorder=1)
    ax.set_aspect("equal")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.axhline(0, color=PALETTE["black"], lw=0.8)
    ax.axvline(0, color=PALETTE["black"], lw=0.8)

    for k in range(M):
        a = amps[k] * math.sqrt(M)   # unit-length phasor e^{2 pi i k phi}
        x, y = a.real, a.imag
        col = LINE_COLORS[k % len(LINE_COLORS)]
        ax.annotate("", xy=(x, y), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=col, lw=2.0))
        ax.text(x * 1.14, y * 1.14, f"k={k}", ha="center", va="center",
                fontsize=9, color=PALETTE["black"])

    ax.set_title(f"Phase kickback: phasors $e^{{2\\pi i k\\varphi}}$, "
                 f"phi = {phi:.2f}, m = {m}",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0, -1.55,
            "Each control basis state |k> carries the same magnitude and a phase that "
            "advances by 2 pi phi per step; the inverse transform decodes this rotation.",
            ha="center", va="center", fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_phase_kickback():
    """Interactive: vary the eigenphase phi and the number of control qubits m; watch the
    control-register phasors spread evenly around the unit circle."""
    import ipywidgets as W
    from IPython.display import display

    phi_sl = W.IntSlider(value=25, min=0, max=99, step=1, description="phi*100:")
    m_sl = W.IntSlider(value=3, min=1, max=4, step=1, description="m:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_phase_kickback(phi_sl.value, m_sl.value)
            show_and_close(fig)

    phi_sl.observe(update, "value")
    m_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([phi_sl, m_sl]), out]))


def _draw_readout(phi_x1000, m):
    """Recompute and plot the m-qubit phase-estimation readout distribution for a chosen
    phi. Highlights the exact hit when phi is a multiple of 1/2^m, otherwise the peak at
    the nearest integer. phi_x1000 is phi * 1000."""
    phi = phi_x1000 / 1000.0
    M = 2 ** m
    probs = phase_estimation_probs(phi, m)
    vals = [probs[j] for j in range(M)]
    j_star, phi_hat, err = best_estimate(phi, m)
    exact = err < 1e-9
    colors = [(PALETTE["fill_green"] if exact else PALETTE["fill_pink"])
              if j == j_star else PALETTE["fill_blue"] for j in range(M)]

    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    apply_base_style(ax)
    ax.bar(range(M), vals, color=colors, edgecolor=PALETTE["black"], linewidth=1.1)
    ax.set_xticks(range(M))
    ax.set_xticklabels([format(j, f"0{m}b") for j in range(M)],
                       rotation=45 if m >= 4 else 0, fontsize=8,
                       color=PALETTE["black"])
    ax.set_xlabel("outcome j (binary phase bits)", color=PALETTE["black"])
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.set_ylim(0, max(1.0, max(vals)) * 1.05)
    verdict = ("EXACT: phi = j/2^m" if exact
               else f"nearest estimate {phi_hat:.3f}, error {err:.3f}")
    ax.set_title(f"Readout for phi = {phi:.3f}, m = {m}   ({verdict})",
                 fontsize=11, color=PALETTE["black"])
    ax.text(0.5, -0.32,
            "Green: an exact multiple of 1/2^m lands with certainty. Pink: the most likely "
            "outcome when phi falls between grid points.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.4, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_readout():
    """Interactive: sweep phi and m and watch the readout switch between a certain single
    label (exact multiples of 1/2^m) and a spread peaked at the nearest grid point."""
    import ipywidgets as W
    from IPython.display import display

    phi_sl = W.IntSlider(value=375, min=0, max=999, step=5, description="phi*1000:")
    m_sl = W.IntSlider(value=3, min=1, max=5, step=1, description="m:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_readout(phi_sl.value, m_sl.value)
            show_and_close(fig)

    phi_sl.observe(update, "value")
    m_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([phi_sl, m_sl]), out]))


def _draw_precision(m):
    """Show how adding control qubits refines the phase grid j/2^m for a fixed phi. Plots
    the readout for the chosen m and marks the reachable estimates on a phase axis.
    Illustrates that each extra control qubit halves the grid spacing."""
    phi = TOY_PHI_GENERAL
    M = 2 ** m
    probs = phase_estimation_probs(phi, m)
    j_star, phi_hat, err = best_estimate(phi, m)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.8, 5.0),
                                   gridspec_kw={"height_ratios": [3, 1]})
    apply_base_style(ax1)
    apply_base_style(ax2)

    vals = [probs[j] for j in range(M)]
    colors = [PALETTE["fill_pink"] if j == j_star else PALETTE["fill_blue"]
              for j in range(M)]
    ax1.bar([j / M for j in range(M)], vals, width=0.9 / M, color=colors,
            edgecolor=PALETTE["black"], linewidth=0.9, align="edge")
    ax1.axvline(phi, color=PALETTE["black"], linestyle="--", linewidth=1.4)
    ax1.text(phi + 0.01, max(vals) * 0.9, f"true phi = {phi}",
             ha="left", va="center", fontsize=9, color=PALETTE["black"])
    ax1.set_xlim(0, 1)
    ax1.set_ylabel("probability", color=PALETTE["black"])
    ax1.set_title(f"Estimating phi = {phi} with m = {m} control qubits "
                  f"(best j/2^m = {phi_hat:.3f}, error {err:.3f})",
                  fontsize=11, color=PALETTE["black"])

    # grid axis of reachable estimates
    grid = [j / M for j in range(M)]
    ax2.plot([0, 1], [0, 0], color=PALETTE["black"], lw=1.2)
    ax2.scatter(grid, [0] * len(grid), color=PALETTE["blue"], s=28, zorder=3)
    ax2.scatter([phi_hat], [0], color=PALETTE["red"], s=70, zorder=4,
                label="chosen estimate")
    ax2.scatter([phi], [0], marker="v", color=PALETTE["black"], s=60, zorder=5,
                label="true phi")
    ax2.set_yticks([])
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("phase axis: reachable estimates j / 2^m (blue dots)",
                   color=PALETTE["black"])
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def widget_precision():
    """Interactive: increase the number of control qubits m and watch the estimation grid
    j/2^m refine so the best reachable estimate closes in on the true phi."""
    import ipywidgets as W
    from IPython.display import display

    m_sl = W.IntSlider(value=3, min=1, max=7, step=1, description="m:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_precision(m_sl.value)
            show_and_close(fig)

    m_sl.observe(update, "value")
    update()
    display(W.VBox([m_sl, out]))


def _draw_pe_distribution(theta, m):
    """Recompute and plot the phase-estimation distribution for a chosen theta and m.
    The closest grid point is highlighted; the 4/pi^2 best-case floor is drawn as a line.
    Illustrates how sharply the distribution concentrates on the nearest m-bit value."""
    M = 2 ** m
    probs = pe_outcome_probs(theta, m)
    jstar = closest_outcome(theta, m)
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    apply_base_style(ax)
    xs = np.arange(M)
    colors = [PALETTE["fill_green"] if j == jstar else PALETTE["fill_blue"] for j in xs]
    ax.bar(xs, probs, color=colors, edgecolor=PALETTE["black"], linewidth=0.9)
    ax.axhline(best_case_bound(), color=PALETTE["red"], linestyle="--", linewidth=1.4)
    if M <= 32:
        ax.set_xticks(xs)
        ax.set_xticklabels([format(j, f"0{m}b") for j in xs], rotation=90,
                           fontsize=max(5, 9 - m), color=PALETTE["black"])
    else:
        ax.set_xlabel("outcome j", color=PALETTE["black"])
    ax.set_ylabel("probability", color=PALETTE["black"])
    ax.set_ylim(0, max(probs) * 1.25 + 0.02)
    pj = probs[jstar]
    ax.set_title(f"theta = {theta:.3f}, m = {m}: P(closest j*={format(jstar, f'0{m}b')}) "
                 f"= {pj:.3f}",
                 fontsize=11.5, color=PALETTE["black"])
    ax.text(0.5, -0.34,
            "Green bar is the nearest m-bit estimate; the red line is the guaranteed "
            "4/pi^2 floor when theta is off-grid.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.2, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_pe_distribution():
    """Interactive: vary the true phase theta and the qubit count m, watch the outcome
    distribution concentrate on the closest m-bit grid point."""
    import ipywidgets as W
    from IPython.display import display

    theta_sl = W.FloatSlider(value=0.7, min=0.0, max=0.999, step=0.001,
                             description="theta:", readout_format=".3f")
    m_sl = W.IntSlider(value=4, min=2, max=6, step=1, description="m:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_pe_distribution(theta_sl.value, m_sl.value)
            show_and_close(fig)

    theta_sl.observe(update, "value")
    m_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([theta_sl, m_sl]), out]))


def _draw_bound_explorer(theta, m):
    """Show the geometric-series building blocks a, b and the resulting bound on p_{j*}.
    For the chosen theta and m, report eps, the chord magnitudes a = |e^{2 pi i eps 2^m}-1|
    and b = |e^{2 pi i eps}-1|, the exact p_{j*}, and the 4/pi^2 lower bound. Illustrates
    where the >0.405 guarantee comes from."""
    M = 2 ** m
    jstar = closest_outcome(theta, m)
    eps = epsilon_of(theta, m)
    a = abs(cmath.exp(2j * math.pi * eps * M) - 1.0)
    b = abs(cmath.exp(2j * math.pi * eps) - 1.0)
    if b < 1e-15:
        pj = 1.0
    else:
        pj = (1.0 / M ** 2) * (a ** 2) / (b ** 2)
    a_lb = 4.0 * abs(eps) * M            # a >= 4|eps|2^m
    b_ub = 2.0 * math.pi * abs(eps)      # b <= 2 pi |eps|
    bound = best_case_bound()

    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    apply_base_style(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    lines = [
        f"theta = {theta:.4f},   m = {m},   2^m = {M}",
        f"closest grid point j* = {format(jstar, f'0{m}b')}  (estimate {jstar}/{M} = "
        f"{jstar / M:.4f})",
        f"signed error eps = theta - j*/2^m = {eps:+.5f}   (|eps| <= 2^-(m+1) = "
        f"{2.0 ** (-(m + 1)):.5f})",
        "",
        f"chord a = |e^(2 pi i eps 2^m) - 1| = {a:.5f}    lower bound 4|eps|2^m = "
        f"{a_lb:.5f}",
        f"chord b = |e^(2 pi i eps) - 1|     = {b:.5f}    upper bound 2 pi |eps|  = "
        f"{b_ub:.5f}",
        "",
        f"p_(j*) = (1/2^2m) a^2 / b^2 = {pj:.5f}",
        f"guaranteed lower bound 4/pi^2 = {bound:.5f}",
    ]
    ax.text(0.3, 9.5, "\n".join(lines), ha="left", va="top", fontsize=10.5,
            family="monospace", color=PALETTE["black"])

    ok = pj >= bound - 1e-9
    fill = PALETTE["fill_green"] if ok else PALETTE["fill_pink"]
    banner = ("p_(j*) sits above the 4/pi^2 floor: the closest estimate is likely"
              if ok else "on-grid: theta = j*/2^m exactly, p_(j*) = 1")
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.3, 0.4), 9.4, 1.0, boxstyle="round,pad=0.02", linewidth=1.5,
        edgecolor=PALETTE["black"], facecolor=fill, zorder=1))
    ax.text(5.0, 0.9, banner, ha="center", va="center", fontsize=10,
            color=PALETTE["black"], zorder=2)
    ax.set_title("Where the 4/pi^2 bound comes from: the a and b chord estimates",
                 fontsize=11.5, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_bound_explorer():
    """Interactive: vary theta and m; watch eps, the two chord magnitudes a and b, and
    the resulting probability of the closest outcome staying above 4/pi^2."""
    import ipywidgets as W
    from IPython.display import display

    theta_sl = W.FloatSlider(value=0.7, min=0.001, max=0.999, step=0.001,
                             description="theta:", readout_format=".3f")
    m_sl = W.IntSlider(value=4, min=2, max=8, step=1, description="m:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_bound_explorer(theta_sl.value, m_sl.value)
            show_and_close(fig)

    theta_sl.observe(update, "value")
    m_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([theta_sl, m_sl]), out]))


def _draw_roots_of_unity(N, power):
    """Plot the N-th roots of unity on the unit circle, highlighting omega_N^power.
    Illustrates the geometry behind omega_N = e^{2 pi i / N} and its powers used in the QFT."""
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    apply_base_style(ax)
    ax.set_aspect("equal")
    tt = np.linspace(0, 2 * math.pi, 400)
    ax.plot(np.cos(tt), np.sin(tt), color=PALETTE["black"], lw=1.2, zorder=1)
    ax.axhline(0, color=PALETTE["black"], lw=0.8)
    ax.axvline(0, color=PALETTE["black"], lw=0.8)

    for k in range(N):
        z = omega(N, k)
        hl = (k == power % N)
        ax.scatter([z.real], [z.imag],
                   color=PALETTE["orange"] if hl else PALETTE["blue"],
                   s=140 if hl else 70, zorder=4, edgecolor=PALETTE["black"],
                   linewidth=1.0)
        if hl:
            ax.plot([0, z.real], [0, z.imag], color=PALETTE["orange"], lw=2.2, zorder=3)
        lab = f"$\\omega^{{{k}}}$"
        ax.text(z.real * 1.16, z.imag * 1.16, lab, ha="center", va="center",
                fontsize=10, color=PALETTE["black"])

    z = omega(N, power)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_title(f"The {N}-th roots of unity; highlighted "
                 f"omega_{N}^{power % N} = {z.real:+.3f}{z.imag:+.3f}i",
                 fontsize=11, color=PALETTE["black"])
    ax.text(0.5, -0.13,
            "Each dot is a power of omega_N = e^(2 pi i / N); the QFT sums states weighted "
            "by these phases.",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.3, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_roots_of_unity():
    """Interactive: pick N and a power; watch the highlighted root omega_N^power move
    around the unit circle, the phases the QFT is built from."""
    import ipywidgets as W
    from IPython.display import display

    N_sl = W.IntSlider(value=8, min=2, max=16, step=1, description="N:")
    p_sl = W.IntSlider(value=3, min=0, max=15, step=1, description="power:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            fig = _draw_roots_of_unity(N_sl.value, p_sl.value)
            show_and_close(fig)

    N_sl.observe(update, "value")
    p_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([N_sl, p_sl]), out]))


def _draw_qft_roundtrip(m, basis_j):
    """Apply the QFT to a chosen basis state |basis_j> on m qubits and show the amplitude
    magnitudes and phases of the resulting uniform superposition. Illustrates that the QFT
    of a basis state is a flat spread with phases omega_{2^m}^{j k}."""
    M = 2 ** m
    v = np.zeros((M, 1), dtype=complex)
    v[basis_j % M, 0] = 1.0
    out = qft_apply(v).flatten()
    mags = np.abs(out)
    phases = np.angle(out)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.9))
    apply_base_style(ax1)
    apply_base_style(ax2)
    xs = np.arange(M)
    ax1.bar(xs, mags, color=PALETTE["fill_blue"], edgecolor=PALETTE["black"],
            linewidth=1.0)
    ax1.axhline(1.0 / math.sqrt(M), color=PALETTE["red"], linestyle="--", linewidth=1.4)
    ax1.set_title(f"|amplitude| of QFT|{basis_j}> (m={m})", fontsize=11,
                  color=PALETTE["black"])
    ax1.set_xlabel("basis k", color=PALETTE["black"])
    ax1.set_ylabel("magnitude", color=PALETTE["black"])
    ax1.text(M - 0.5, 1.0 / math.sqrt(M) + 0.005, r"$1/\sqrt{2^m}$", ha="right",
             va="bottom", fontsize=9, color=PALETTE["black"])

    ax2.bar(xs, phases, color=PALETTE["fill_amber"], edgecolor=PALETTE["black"],
            linewidth=1.0)
    ax2.set_title(r"phase of each amplitude $\propto \omega_{2^m}^{jk}$", fontsize=11,
                  color=PALETTE["black"])
    ax2.set_xlabel("basis k", color=PALETTE["black"])
    ax2.set_ylabel("phase (radians)", color=PALETTE["black"])
    if M <= 16:
        ax1.set_xticks(xs)
        ax2.set_xticks(xs)
    fig.suptitle("QFT of a basis state: flat magnitudes, phases that wind with k",
                 fontsize=11.5, color=PALETTE["black"])
    fig.tight_layout()
    return fig


def widget_qft_roundtrip():
    """Interactive: choose m and an input basis state |j>; watch the QFT produce a uniform
    superposition whose phases wind at a rate set by j."""
    import ipywidgets as W
    from IPython.display import display

    m_sl = W.IntSlider(value=3, min=1, max=4, step=1, description="m:")
    j_sl = W.IntSlider(value=1, min=0, max=15, step=1, description="input j:")
    out = W.Output()

    def update(*_):
        with out:
            out.clear_output(wait=True)
            j = min(j_sl.value, 2 ** m_sl.value - 1)
            fig = _draw_qft_roundtrip(m_sl.value, j)
            show_and_close(fig)

    m_sl.observe(update, "value")
    j_sl.observe(update, "value")
    update()
    display(W.VBox([W.HBox([m_sl, j_sl]), out]))


# ===========================================================================
# Section D. Headless self-test
# ===========================================================================

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg", force=True)

    # -------------------------------------------------------------------
    # D.1 Phase-estimation toy kit (old module 8 code paths): m = 3.
    # -------------------------------------------------------------------
    m = TOY_M_PE
    M = 2 ** m

    # U has |1> as eigenvector with eigenvalue e^{2 pi i phi}
    for phi in (TOY_PHI_EXACT, TOY_PHI_GENERAL, 0.71):
        U = phase_unitary(phi)
        v = ket("1")
        Uv = U @ v
        expected = cmath.exp(2j * math.pi * phi) * v
        assert np.allclose(Uv, expected), "eigenvector relation failed"

    # DFT matrix is unitary; its columns are the |phi_j> states
    F = dft_matrix(M)
    assert np.allclose(F.conj().T @ F, np.eye(M)), "DFT matrix not unitary"
    for j in range(M):
        assert np.allclose(F[:, j:j + 1], qft_basis_state(j, M)), \
            "column j of F is not |phi_j>"

    # dft_matrix and qft_matrix agree
    assert np.allclose(dft_matrix(M), qft_matrix(M)), "dft_matrix != qft_matrix"

    # the |phi_j> are orthonormal
    for a in range(M):
        for b in range(M):
            ip = (qft_basis_state(a, M).conj().T @ qft_basis_state(b, M))[0, 0]
            assert abs(ip - (1.0 if a == b else 0.0)) < 1e-9, "phi_j not orthonormal"

    # exact case phi = j0/2^m collapses to a single label j0
    probs = phase_estimation_probs(TOY_PHI_EXACT, m)
    assert abs(sum(probs.values()) - 1.0) < 1e-9, "distribution not normalized"
    assert abs(probs[TOY_J_EXACT] - 1.0) < 1e-9, "exact case did not collapse to j0"
    for j in range(M):
        if j != TOY_J_EXACT:
            assert probs[j] < 1e-12, f"exact case leaks probability to j={j}"

    # in the exact case, the pre-transform state equals |phi_{j0}>
    pre = control_register_state(TOY_PHI_EXACT, m)
    assert np.allclose(pre, qft_basis_state(TOY_J_EXACT, M)), \
        "exact-case control state is not the Fourier basis state |phi_j0>"

    # general case: closed form matches the direct inverse-DFT probabilities
    for phi in (TOY_PHI_GENERAL, 0.71, 0.123):
        pdirect = phase_estimation_probs(phi, m)
        for j in range(M):
            cf = closed_form_prob(phi, m, j)
            assert abs(cf - pdirect[j]) < 1e-9, \
                f"closed form disagrees at phi={phi}, j={j}: {cf} vs {pdirect[j]}"

    # best estimate for phi = 0.3, m = 3 is j=2 (2/8 = 0.25)
    j_star, phi_hat, err = best_estimate(TOY_PHI_GENERAL, m)
    assert j_star == 2 and abs(phi_hat - 0.25) < 1e-12, \
        f"expected j=2 (0.25) for phi=0.3, got j={j_star} ({phi_hat})"

    # adding qubits shrinks the estimation error for phi = 0.3
    errs = [best_estimate(TOY_PHI_GENERAL, mm)[2] for mm in range(2, 8)]
    assert errs[-1] <= errs[0] + 1e-12, "more control qubits did not help"

    # two-qubit warm-up: the four |phi_y> are orthonormal and equal the QFT_4 columns
    Vphi = two_qubit_phi_states()
    assert np.allclose(Vphi.conj().T @ Vphi, np.eye(4)), "|phi_y> not orthonormal"
    assert np.allclose(Vphi, qft_matrix(4)), "warm-up states are not the QFT_4 columns"
    # on-grid theta = y/4 lands on outcome y with certainty
    for y in range(4):
        pw = two_qubit_readout_probs(y / 4)
        assert abs(pw[y] - 1.0) < 1e-9, f"warm-up on-grid theta={y}/4 not certain"
    # off-grid warm-up: closest y/4 wins and clears the 4/pi^2 floor
    pw = two_qubit_readout_probs(0.3)
    assert int(np.argmax(pw)) == 1, "warm-up off-grid winner should be y=1 (1/4)"
    assert pw[1] > best_case_bound(), "warm-up winner below 4/pi^2 floor"

    # phase-gate target phase: T gate (pi/4) -> phi = 1/8
    assert abs(phase_gate_phi(math.pi / 4) - 1 / 8) < 1e-12, "T-gate phi should be 1/8"
    assert abs(phase_gate_phi(2 * math.pi * 0.3) - 0.3) < 1e-12, "P(2 pi*0.3) phi wrong"
    # with m = 3 the T-gate outcome is the exact grid point j = 2^m/8 = 1
    assert closest_outcome(phase_gate_phi(math.pi / 4), 3) == 1, "T-gate m=3 outcome"

    print("[pe kit] m =", m, " 2^m =", M)
    print("[pe kit] exact phi = 3/8 -> outcome j =", TOY_J_EXACT,
          "=", format(TOY_J_EXACT, f"0{m}b"), " P =", round(probs[TOY_J_EXACT], 6))
    print("[pe kit] general phi = 0.3 -> best j =", j_star,
          " estimate", phi_hat, " error", round(err, 6))
    print("[pe kit] P(j=2) at phi=0.3 =",
          round(phase_estimation_probs(TOY_PHI_GENERAL, m)[2], 6))
    print("[pe kit] closed_form_prob(0.3, 3, 2) =",
          round(closed_form_prob(TOY_PHI_GENERAL, m, 2), 6))
    print("[pe kit] errors for m=2..7 at phi=0.3 =",
          [round(e, 4) for e in errs])

    # -------------------------------------------------------------------
    # D.2 Error analysis + QFT toy kit (old module 9 code paths): m = 4.
    # -------------------------------------------------------------------
    m = TOY_M_QFT
    theta = TOY_THETA
    M = 2 ** m

    # distribution is a valid probability distribution
    probs2 = pe_outcome_probs(theta, m)
    assert abs(probs2.sum() - 1.0) < 1e-9, "PE distribution not normalized"

    # closed form ratio agrees with the direct sum, off-grid
    for j in range(M):
        assert abs(pe_prob_closed(theta, j, m) - probs2[j]) < 1e-9, \
            f"closed form disagrees at j={j}"

    # exact on-grid case: theta = j/2^m gives p_j = 1
    j_on = 6
    theta_on = j_on / M
    p_on = pe_outcome_probs(theta_on, m)
    assert abs(p_on[j_on] - 1.0) < 1e-9, "on-grid outcome not certain"
    assert abs(p_on.sum() - p_on[j_on]) < 1e-9, "on-grid leakage to other outcomes"

    # closest outcome and best-case bound
    jstar = closest_outcome(theta, m)
    assert jstar == round(theta * M) % M
    eps = epsilon_of(theta, m)
    assert abs(eps) <= 2.0 ** (-(m + 1)) + 1e-12, "eps exceeds 2^-(m+1)"
    assert probs2[jstar] > best_case_bound(), \
        f"closest prob {probs2[jstar]} not above 4/pi^2"
    assert abs(best_case_bound() - 0.405284735) < 1e-6, "4/pi^2 value off"

    # chord bounds a >= 4|eps|2^m and b <= 2 pi |eps|
    a = abs(cmath.exp(2j * math.pi * eps * M) - 1.0)
    b = abs(cmath.exp(2j * math.pi * eps) - 1.0)
    assert a >= 4.0 * abs(eps) * M - 1e-9, "arc/chord lower bound on a violated"
    assert b <= 2.0 * math.pi * abs(eps) + 1e-9, "chord upper bound on b violated"

    # QFT is unitary and matches numpy FFT convention
    Q = qft_matrix(M)
    assert np.allclose(Q.conj().T @ Q, np.eye(M)), "QFT matrix not unitary"
    v0 = np.zeros((M, 1), dtype=complex)
    v0[0, 0] = 1.0
    o0 = qft_apply(v0).flatten()
    assert np.allclose(np.abs(o0), 1.0 / math.sqrt(M)), "QFT|0> not uniform"
    for jb in [1, 3, 5]:
        vb = np.zeros((M, 1), dtype=complex)
        vb[jb, 0] = 1.0
        ob = qft_apply(vb).flatten()
        assert np.allclose(np.abs(ob), 1.0 / math.sqrt(M)), f"QFT|{jb}> not flat"

    # root of unity: omega_N^N = 1, base case QFT_2 = Hadamard up to convention
    assert abs(omega(8, 8) - 1.0) < 1e-12, "omega_N^N != 1"
    Q2 = qft_matrix(2)
    assert np.allclose(Q2, H), "QFT_2 should equal the Hadamard matrix"

    # gate count recurrence g(1)=1, g(m+1)=g(m)+(m+1), closed form m(m+1)/2
    assert qft_gate_count(1) == 1
    for mm in range(1, 12):
        assert qft_gate_count(mm + 1) == qft_gate_count(mm) + (mm + 1), \
            "gate recurrence broken"
        assert qft_gate_count(mm) == mm * (mm + 1) // 2, "gate closed form wrong"

    # controlled phase gate
    cp = controlled_phase_matrix(math.pi)
    assert abs(cp[3, 3] - cmath.exp(1j * math.pi)) < 1e-12
    assert np.allclose(cp[:3, :3], np.eye(3)), "controlled phase touched wrong basis"

    print("[qft kit] theta =", theta, " m =", m, " 2^m =", M)
    print("[qft kit] closest j* =", format(jstar, f"0{m}b"),
          " estimate =", round(jstar / M, 4))
    print("[qft kit] eps =", round(eps, 5),
          " P(closest) =", round(float(probs2[jstar]), 5),
          " (>= 4/pi^2 =", round(best_case_bound(), 5), ")")
    print("[qft kit] on-grid theta =", theta_on, " P(j=", j_on, ") =",
          round(float(p_on[j_on]), 5))
    print("[qft kit] QFT_2 == H:", np.allclose(Q2, H))
    print("[qft kit] gate counts g(1..8) =", [qft_gate_count(i) for i in range(1, 9)])

    # -------------------------------------------------------------------
    # D.3 Build every figure and render the PNGs.
    # -------------------------------------------------------------------
    figs = [fig_33_1, fig_33_2, fig_33_3, fig_33_4,
            fig_33_5, fig_33_6, fig_33_7, fig_33_8]
    for fn in figs:
        fig = fn()
        assert fig is not None
        plt.close(fig)
    print("[figures] built", len(figs), "figures")

    written = render_all()
    written = [w for w in written if "fig_33_" in w]
    print("[figures] rendered", len(written), "PNGs into images/")

    # -------------------------------------------------------------------
    # D.4 Call every _draw_* once.
    # -------------------------------------------------------------------
    for fig in [
        _draw_phase_kickback(25, 3),
        _draw_phase_kickback(0, 2),
        _draw_readout(375, 3),
        _draw_readout(300, 3),
        _draw_readout(375, 5),
        _draw_precision(3),
        _draw_precision(6),
        _draw_pe_distribution(0.7, 4),
        _draw_pe_distribution(0.375, 3),
        _draw_bound_explorer(0.7, 4),
        _draw_bound_explorer(0.375, 3),
        _draw_roots_of_unity(8, 3),
        _draw_roots_of_unity(5, 0),
        _draw_qft_roundtrip(3, 1),
        _draw_qft_roundtrip(2, 0),
    ]:
        assert fig is not None
        plt.close(fig)
    print("[widgets] all _draw_* helpers rendered")

    print("SELF-TEST OK")
