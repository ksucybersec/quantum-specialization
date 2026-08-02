"""
Auto-checkers ("the referee") for Vibe Coding 12 - Visualizing a Qubit.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds circuits and runs them on a
local AerSimulator. Student state returns are normalized with np.asarray(...),
numeric returns with float(...); angle comparisons are tolerant (phi is
compared mod 2*pi, and skipped where it is geometrically meaningless);
shot-based results get statistical tolerances.
"""
import numpy as np

_S2 = 1 / np.sqrt(2)
_KET0 = np.array([1, 0], dtype=complex)
_KET1 = np.array([0, 1], dtype=complex)
_PLUS = np.array([_S2, _S2], dtype=complex)
_MINUS = np.array([_S2, -_S2], dtype=complex)
_CIRC_R = np.array([_S2, 1j * _S2], dtype=complex)    # [1,  i]/sqrt(2)
_CIRC_L = np.array([_S2, -1j * _S2], dtype=complex)   # [1, -i]/sqrt(2)


def _ok(msg):
    print("  ✅ " + msg)


def _no(msg):
    print("  ❌ " + msg)


def _summary(passed, total, name):
    print()
    if passed == total:
        print(f"\U0001f389 {name}: all {total} checks passed! Immaculate vibes.")
    else:
        print(f"\U0001f501 {name}: {passed}/{total} checks passed. "
              "Refine your prompt (or the code) and re-run this cell.")


def _run(tests, name):
    passed = 0
    for desc, fn, hint in tests:
        try:
            if fn():
                _ok(desc)
                passed += 1
            else:
                _no(desc + ("" if not hint else f"  \U0001f4a1 Hint: {hint}"))
        except Exception as e:
            msg = f"{desc}, your code raised {type(e).__name__}: {e}"
            if hint:
                msg += f"  \U0001f4a1 Hint: {hint}"
            _no(msg)
    _summary(passed, len(tests), name)


def _vec(x):
    """Normalize a state to a flat complex array. Works on lists, arrays,
    tuples of numbers, and the statevector objects Aer returns alike."""
    return np.asarray(x, dtype=complex).ravel()


def _angles(x):
    """Normalize a returned (theta, phi) pair to two plain floats."""
    a = np.asarray(x, dtype=float).ravel()
    return float(a[0]), float(a[1])


def _phi_close(a, b, tol=1e-6):
    """Angle equality mod 2*pi: 0 and 2*pi are the same phi."""
    d = abs((float(a) - float(b)) % (2 * np.pi))
    return min(d, 2 * np.pi - d) < tol


def _xyz(x):
    """Normalize a returned coordinate triple to a flat float array."""
    return np.asarray(x, dtype=float).ravel()


def _ref_xyz(psi):
    """Internal NumPy reference for the Bloch coordinates of psi (equivalent
    to section 12.1's formulas, and global-phase invariant by construction)."""
    psi = _vec(psi)
    psi = psi / np.linalg.norm(psi)
    a, b = psi
    return np.array([2 * np.real(np.conj(a) * b),
                     2 * np.imag(np.conj(a) * b),
                     np.abs(a) ** 2 - np.abs(b) ** 2])


# ----------------------------------------------------------------------
def check12_1(angles_to_state, state_to_angles):
    """Exercise 12.1 - from angles to amplitudes and back."""
    rng = np.random.default_rng(1202)

    def state_close(got, expect):
        return np.allclose(_vec(got), np.asarray(expect, dtype=complex),
                           atol=1e-6)

    def roundtrip():
        for _ in range(5):
            th = rng.uniform(0.1, 1.4)
            ph = rng.uniform(0.0, 2 * np.pi)
            t2, p2 = _angles(state_to_angles(angles_to_state(th, ph)))
            if abs(t2 - th) > 1e-6 or not _phi_close(p2, ph):
                return False
        return True

    def phase_trap():
        t, p = _angles(state_to_angles(np.exp(1j * np.pi / 3) * _PLUS))
        return abs(t - np.pi / 4) < 1e-6 and _phi_close(p, 0.0)

    tests = [
        ("angles_to_state(0, anything) is |0>, theta 0 is the north pole",
         lambda: state_close(angles_to_state(0.0, 2.5), _KET0),
         "the formula is [np.cos(theta), np.exp(1j*phi)*np.sin(theta)], at "
         "theta = 0 the |1> amplitude vanishes, so phi has nothing to act on"),
        ("angles_to_state(pi/2, 0) is |1>, the south pole",
         lambda: state_close(angles_to_state(np.pi / 2, 0.0), _KET1), None),
        ("angles_to_state(pi/4, 0) is |+>",
         lambda: state_close(angles_to_state(np.pi / 4, 0.0), _PLUS),
         "the angles are in RADIANS, np.cos already expects radians, so no "
         "degree conversion anywhere"),
        ("angles_to_state(pi/4, pi/2) is [1, i]/sqrt2, phi puts the i on |1>",
         lambda: state_close(angles_to_state(np.pi / 4, np.pi / 2), _CIRC_R),
         "the phase e^{i phi} multiplies ONLY the |1> amplitude: "
         "np.exp(1j*phi) * np.sin(theta)"),
        ("state_to_angles(|0>) has theta = 0",
         lambda: abs(_angles(state_to_angles(_KET0))[0]) < 1e-6,
         "theta = np.arccos(np.clip(np.abs(alpha), 0, 1)), and return "
         "phi = 0.0 when the |1> amplitude is (near) zero"),
        ("round-trip: state_to_angles(angles_to_state(theta, phi)) returns "
         "the same (theta, phi), for 5 random pairs",
         roundtrip,
         "after stripping the global phase, theta = "
         "np.arccos(np.clip(np.abs(alpha), 0, 1)) and "
         "phi = np.angle(beta) % (2*np.pi)"),
        ("GLOBAL-PHASE TRAP: state_to_angles(e^{i pi/3} |+>) is (pi/4, 0), "
         "a global phase must NOT leak into phi",
         phase_trap,
         "strip the global phase first: multiply psi by "
         "np.exp(-1j*np.angle(alpha)) so alpha becomes real and non-negative. "
         "e^{i pi/3}|+> IS |+> (section 11.3), phi records only the RELATIVE "
         "phase between the two amplitudes"),
    ]
    _run(tests, "Exercise 12.1")


# ----------------------------------------------------------------------
def check12_2(bloch_coordinates):
    """Exercise 12.2 - the Bloch-sphere coordinates (section 12.1 formulas)."""
    rng = np.random.default_rng(1203)
    _FHINT = ("get (theta, phi) from state_to_angles, then apply the lesson's "
              "formulas: x = cos(phi)*sin(2*theta), y = sin(2*theta)*sin(phi), "
              "z = cos(2*theta), note the 2*theta in all three")

    def coords_close(psi, expect):
        return np.allclose(_xyz(bloch_coordinates(psi)),
                           np.asarray(expect, dtype=float), atol=1e-6)

    def phase_invariant():
        return np.allclose(_xyz(bloch_coordinates(-1j * _PLUS)),
                           _xyz(bloch_coordinates(_PLUS)), atol=1e-6)

    def unit_length():
        v = rng.normal(size=2) + 1j * rng.normal(size=2)
        v = v / np.linalg.norm(v)
        return abs(float(np.sum(_xyz(bloch_coordinates(v)) ** 2)) - 1) < 1e-6

    tests = [
        ("|0> sits at the NORTH pole (0, 0, 1)",
         lambda: coords_close(_KET0, [0, 0, 1]), _FHINT),
        ("|1> sits at the SOUTH pole (0, 0, -1)",
         lambda: coords_close(_KET1, [0, 0, -1]), _FHINT),
        ("|+> sits ON THE EQUATOR at (1, 0, 0), not halfway up the sphere",
         lambda: coords_close(_PLUS, [1, 0, 0]),
         "the formulas use 2*theta: with theta = pi/4, sin(2*theta) = 1 and "
         "cos(2*theta) = 0. If you got (0.707, 0, 0.707), the factor of 2 "
         "went missing, theta tops out at pi/2, and the doubling stretches "
         "it to cover the sphere's full range of latitudes"),
        ("|-> is at (-1, 0, 0), diametrically opposite |+>",
         lambda: coords_close(_MINUS, [-1, 0, 0]),
         "phi = pi for |->, and cos(pi) = -1"),
        ("[1, i]/sqrt2 is at (0, 1, 0), the relative phase i points along +y",
         lambda: coords_close(_CIRC_R, [0, 1, 0]), _FHINT),
        ("[1, -i]/sqrt2 is at (0, -1, 0)",
         lambda: coords_close(_CIRC_L, [0, -1, 0]), None),
        ("global phase is invisible: -i|+> lands exactly where |+> does",
         phase_invariant,
         "if these differ, a global phase leaked into phi, Exercise 12.1's "
         "state_to_angles must strip it before reading the angles"),
        ("every qubit is ON the sphere: x^2 + y^2 + z^2 = 1 for a random state",
         unit_length,
         "cos^2 + sin^2 = 1 guarantees this, if it fails, the same angle "
         "must feed all three formulas"),
    ]
    _run(tests, "Exercise 12.2")


# ----------------------------------------------------------------------
def check12_3(z_from_counts):
    """Exercise 12.3 - the z-coordinate as a measurement statistic."""
    _ZHINT = ("QuantumCircuit(1, 1) -> initialize(psi, 0) -> measure(0, 0) -> "
              "run on AerSimulator() with shots -> from get_counts() return "
              "counts.get('0', 0)/shots - counts.get('1', 0)/shots "
              "(get_counts omits outcomes that never occurred)")

    def z(psi, shots=20000):
        return float(z_from_counts(psi, shots))

    tests = [
        ("z(|0>) = 1, the north pole answers '0' every time",
         lambda: abs(z(_KET0) - 1) < 0.01, _ZHINT),
        ("z(|1>) = -1, NEGATIVE one, the south pole",
         lambda: abs(z(_KET1) + 1) < 0.01,
         "return P('0') - P('1'), not P('0') alone, plain P('0') gives 0 "
         "for |1>, but the south pole sits at z = -1"),
        ("z(|+>) is about 0, the equator",
         lambda: abs(z(_PLUS)) < 0.03, _ZHINT),
        ("z([0.6, 0.8]) is about -0.28",
         lambda: abs(z([0.6, 0.8]) + 0.28) < 0.03,
         "P('0') = |0.6|^2 = 0.36 and P('1') = 0.64, so z = 0.36 - 0.64 = "
         "-0.28, the difference, not the '0'-fraction"),
        ("z([1, i]/sqrt2) is about 0, matching Exercise 12.2's math exactly",
         lambda: abs(z(_CIRC_R)) < 0.03,
         "this state lives on the equator: cos(2*theta) = 0 at theta = pi/4"),
    ]
    _run(tests, "Exercise 12.3")


# ----------------------------------------------------------------------
def check12_4(x_from_counts, y_from_counts):
    """Exercise 12.4 - x and y as measurement statistics (rotate first)."""
    _XHINT = ("same pipeline as z_from_counts, but apply qc.h(0) BEFORE the "
              "measurement, H maps |+> to |0> and |-> to |1>, so "
              "P('0') - P('1') after H estimates x")
    _YHINT = ("the gate ORDER matters: qc.sdg(0) FIRST, THEN qc.h(0), then "
              "measure. Reversed (H then Sdg) leaves Sdg last, a diagonal "
              "phase gate cannot change the counts, so you would be "
              "measuring x again")

    def x(psi, shots=20000):
        return float(x_from_counts(psi, shots))

    def y(psi, shots=20000):
        return float(y_from_counts(psi, shots))

    tests = [
        ("x(|+>) = 1, after H, |+> answers '0' every time",
         lambda: abs(x(_PLUS) - 1) < 0.01, _XHINT),
        ("x(|->) = -1",
         lambda: abs(x(_MINUS) + 1) < 0.01, _XHINT),
        ("x(|0>) is about 0, the pole has no sideways lean",
         lambda: abs(x(_KET0)) < 0.03, _XHINT),
        ("x([0.6, 0.8]) is about 0.96, that is 2 * 0.6 * 0.8",
         lambda: abs(x([0.6, 0.8]) - 0.96) < 0.03, _XHINT),
        ("y([1, i]/sqrt2) = 1, the +y pole of the sphere",
         lambda: abs(y(_CIRC_R) - 1) < 0.01,
         "Sdg turns [1, i]/sqrt2 into |+>, then H turns |+> into |0>: all "
         "'0's. If you got about 0 instead, your gates are in the wrong "
         "order (H then Sdg measures x, and x = 0 here), " + _YHINT),
        ("y([1, -i]/sqrt2) = -1",
         lambda: abs(y(_CIRC_L) + 1) < 0.01, _YHINT),
        ("y(|0>) is about 0",
         lambda: abs(y(_KET0)) < 0.03, _YHINT),
        ("y([0.6, 0.8]) is about 0, a REAL state has no y-component",
         lambda: abs(y([0.6, 0.8])) < 0.03,
         "if you got about 0.96, you measured x again, " + _YHINT),
    ]
    _run(tests, "Exercise 12.4")


# ----------------------------------------------------------------------
def check12_5(bloch_tomography):
    """Exercise 12.5 - full Bloch tomography from three experiments."""
    _THINT = ("three experiments, one axis each: x_from_counts, y_from_counts "
              "and z_from_counts from Exercises 12.3-12.4, returned as the "
              "tuple (x, y, z)")
    generic = np.array([np.cos(0.5), np.exp(0.8j) * np.sin(0.5)])

    def match(psi):
        return bool(np.all(np.abs(_xyz(bloch_tomography(psi, 20000))
                                  - _ref_xyz(psi)) < 0.04))

    def phase_pair():
        a = _xyz(bloch_tomography(generic, 20000))
        b = _xyz(bloch_tomography(np.exp(1j * np.pi / 4) * generic, 20000))
        return bool(np.all(np.abs(a - b) < 0.05))

    def unit_length():
        v = _xyz(bloch_tomography(_CIRC_R, 20000))
        return abs(float(np.sum(v ** 2)) - 1) < 0.06

    tests = [
        ("|+> reconstructs to about (1, 0, 0)",
         lambda: match(_PLUS), _THINT),
        ("[1, i]/sqrt2 reconstructs to about (0, 1, 0)",
         lambda: match(_CIRC_R),
         "if y came back 0 here, revisit the Sdg-then-H gate order of "
         "Exercise 12.4"),
        ("[0.6, 0.8] reconstructs to about (0.96, 0, -0.28)",
         lambda: match([0.6, 0.8]), _THINT),
        ("the generic state [cos(0.5), e^{0.8i} sin(0.5)] matches the "
         "Exercise 12.2 math on all three axes",
         lambda: match(generic), _THINT),
        ("global phase leaves no trace: e^{i pi/4} psi tomographs identically "
         "to psi",
         phase_pair,
         "each of the three experiments ends in |amplitude|^2 counts, a "
         "global phase rides through every gate untouched and the modulus "
         "squared kills it, in all three at once"),
        ("the reconstructed point lies ON the sphere: x^2 + y^2 + z^2 is "
         "about 1",
         unit_length, _THINT),
    ]
    _run(tests, "Exercise 12.5")


# ----------------------------------------------------------------------
def check12_6(bloch_points):
    """Exercise 12.6 (finale) - a list of measured Bloch points."""
    _PHINT = ("loop over `states`, call bloch_tomography(psi, shots) on each, "
              "and collect the (x, y, z) tuples in a list, one per state, "
              "in the same order")
    cache = {}

    def pts():
        if 'p' not in cache:
            got = bloch_points([_KET0, _KET1, _PLUS, _CIRC_R], 20000)
            cache['p'] = [np.asarray(p, dtype=float).ravel() for p in got]
        return cache['p']

    def point_ok(i, expect):
        p = pts()
        return (len(p) == 4 and
                bool(np.all(np.abs(p[i] - np.asarray(expect, dtype=float))
                            < 0.05)))

    tests = [
        ("four states in, four (x, y, z) points out",
         lambda: len(pts()) == 4 and all(len(p) == 3 for p in pts()), _PHINT),
        ("point 1 is the north pole (0, 0, 1), that was |0>",
         lambda: point_ok(0, [0, 0, 1]), _PHINT),
        ("point 2 is the south pole (0, 0, -1), that was |1>",
         lambda: point_ok(1, [0, 0, -1]), _PHINT),
        ("point 3 is (1, 0, 0), |+> on the equator",
         lambda: point_ok(2, [1, 0, 0]), _PHINT),
        ("point 4 is (0, 1, 0), [1, i]/sqrt2 on the +y axis",
         lambda: point_ok(3, [0, 1, 0]), _PHINT),
    ]
    _run(tests, "Exercise 12.6 (finale)")
