"""
Auto-checkers ("the referee") for Vibe Coding 03 - Complex Numbers on a Plane.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never import qiskit or Aer, even
though the finale (Exercise 3.6) grades code that builds a circuit and runs
it on a local AerSimulator. Tuple returns are normalized with a size-2 float
cast; the finale's single-amplitude return with complex(...). Angle
comparisons respect the (−π, π] convention: the ±π seam accepts both answers
(check03_1 test 6), and the finale's angle test compares angles modulo 2π.
"""
import numpy as np

_S2 = np.sqrt(2) / 2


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


def _pair(x):
    """Normalize an (a, b) tuple return to a flat float array.
    A correct return has exactly 2 entries, two real numbers."""
    return np.asarray(x, dtype=float).ravel()


def _pair_is(x, a, b):
    """True iff x normalizes to a size-2 real pair close to (a, b).
    (A wrong size means the function did not return a 2-tuple.)"""
    p = _pair(x)
    if p.size != 2:
        return False
    return bool(np.allclose(p, [a, b]))


def _polar_is(x, rho, theta):
    """True iff x is a size-2 (rho, theta) pair close to the expected one.
    theta is compared directly, expected values live in (−π, π] and stay
    away from the ±π seam (the seam case is handled separately)."""
    p = _pair(x)
    if p.size != 2:
        return False
    return bool(np.isclose(p[0], rho) and np.isclose(p[1], theta))


# ----------------------------------------------------------------------
def check03_1(to_polar):
    """Exercise 3.1 - cartesian (a, b) -> polar (rho, theta), theta via
    np.arctan2 in RADIANS (section 3.2)."""

    def seam_pi():
        # theta = pi exactly: the one angle on the ±π seam, accept both
        # np.isclose(theta, pi) and np.isclose(theta, -pi).
        p = _pair(to_polar((-1, 0)))
        if p.size != 2:
            return False
        return bool(np.isclose(p[0], 1.0)
                    and (np.isclose(p[1], np.pi) or np.isclose(p[1], -np.pi)))

    tests = [
        ("to_polar((1, 1)) is (√2, π/4), Quiz 3.1",
         lambda: _polar_is(to_polar((1, 1)), np.sqrt(2), np.pi / 4),
         "rho = sqrt(2) ≈ 1.414, theta = pi/4 ≈ 0.785 RADIANS, return "
         "(rho, theta) in that order"),
        ("to_polar((-2, 2)) is (√8, 3π/4), the lesson's own example, §3.2",
         lambda: _polar_is(to_polar((-2, 2)), np.sqrt(8), 3 * np.pi / 4),
         "if your theta is -pi/4 ≈ -0.785, you used arctan(b/a), it cannot "
         "see the quadrant; np.arctan2(b, a) can, and the lesson's answer is "
         "3π/4 ≈ 2.356"),
        ("to_polar((21, 48)) is (52.392748, 1.158386), Quiz 3.1",
         lambda: _polar_is(to_polar((21, 48)), 52.392748, 1.158386),
         None),
        ("to_polar((3, -45)) is (45.099889, -1.504228), Quiz 3.1",
         lambda: _polar_is(to_polar((3, -45)), 45.099889, -1.504228),
         None),
        ("to_polar((0, 1)) is (1, π/2), i sits one unit up, at 90 degrees",
         lambda: _polar_is(to_polar((0, 1)), 1.0, np.pi / 2),
         "arctan2 handles a = 0 without dividing by zero, another reason it "
         "beats b/a"),
        ("to_polar((-1, 0)) is (1, π), the number −1 sits at angle π",
         seam_pi,
         None),
    ]
    _run(tests, "Exercise 3.1")


# ----------------------------------------------------------------------
def check03_2(to_cartesian):
    """Exercise 3.2 - polar (rho, theta) -> cartesian (a, b), theta in
    RADIANS (section 3.2)."""
    tests = [
        ("to_cartesian((25, deg2rad(60))) is (12.5, 21.650635), Quiz 3.1 Q2",
         lambda: _pair_is(to_cartesian((25, np.deg2rad(60))), 12.5,
                          21.650635),
         "cos(60°) = 1/2 exactly, so a = 12.5, if you got (-23.81, -7.62), "
         "60 DEGREES went into cos/sin, which expect RADIANS: convert with "
         "np.deg2rad first"),
        ("to_cartesian((15, π/4)) is (10.606602, 10.606602), Quiz 3.1 Q2: "
         "45° splits evenly",
         lambda: _pair_is(to_cartesian((15, np.pi / 4)), 10.606602,
                          10.606602),
         None),
        ("to_cartesian((45, deg2rad(30))) is (38.971143, 22.5), Quiz 3.1 Q2",
         lambda: _pair_is(to_cartesian((45, np.deg2rad(30))), 38.971143,
                          22.5),
         None),
        ("to_cartesian((√8, 3π/4)) is (-2, 2), §3.2's example, inverted",
         lambda: _pair_is(to_cartesian((np.sqrt(8), 3 * np.pi / 4)), -2, 2),
         "a = rho*cos(theta) may be negative, that is the point: the angle "
         "carries the quadrant"),
        ("to_cartesian((1, π)) is (-1, 0)",
         lambda: _pair_is(to_cartesian((1, np.pi)), -1, 0),
         None),
        ("roundtrip: to_cartesian((5, arctan2(4, 3))) is (3, 4), polar in, "
         "the original point back out",
         lambda: _pair_is(to_cartesian((5, np.arctan2(4, 3))), 3, 4),
         "(rho*cos, rho*sin), in that order, as a tuple"),
    ]
    _run(tests, "Exercise 3.2")


# ----------------------------------------------------------------------
def check03_3(polar_mult):
    """Exercise 3.3 - multiplication the polar way: moduli MULTIPLY, angles
    ADD (section 3.3). Outputs are cartesian, so the ±π seam never bites."""
    tests = [
        ("polar_mult((1, 2), (0, 4)) is (-8, 4), Quiz 3.1 Q3: (1+2i)(4i)",
         lambda: _pair_is(polar_mult((1, 2), (0, 4)), -8, 4),
         "lengths MULTIPLY (sqrt(5)·4), angles ADD (arctan2(2,1) + pi/2); "
         "convert back to cartesian at the end"),
        ("polar_mult((2, -4), (3, -2)) is (-2, -16), Quiz 3.1 Q3",
         lambda: _pair_is(polar_mult((2, -4), (3, -2)), -2, -16),
         None),
        ("polar_mult((0, 1), (0, 1)) is (-1, 0), i×i as 90° + 90° = 180°",
         lambda: _pair_is(polar_mult((0, 1), (0, 1)), -1, 0),
         "two quarter-turns make a half-turn: the point lands on the "
         "negative real axis"),
        ("polar_mult((5, 11), (3, 8)) is (-73, 73), module 1's worked "
         "example, by the polar route",
         lambda: _pair_is(polar_mult((5, 11), (3, 8)), -73, 73),
         "if the sign pattern is off, check that angles were ADDED, not "
         "multiplied"),
        ("polar_mult((3, 4), (0.6, 0.8)) is (-1.4, 4.8), multiplying by a "
         "MODULUS-1 number: the length stays 5",
         lambda: _pair_is(polar_mult((3, 4), (0.6, 0.8)), -1.4, 4.8),
         "|(0.6, 0.8)| = 1, so only the angle moves, the product must "
         "still have length 5"),
        ("polar_mult((0.5, 0), (4, 0)) is (2, 0), plain real numbers still "
         "multiply like real numbers",
         lambda: _pair_is(polar_mult((0.5, 0), (4, 0)), 2, 0),
         None),
    ]
    _run(tests, "Exercise 3.3")


# ----------------------------------------------------------------------
def check03_4(rotate):
    """Exercise 3.4 - rotation by phi RADIANS = multiplication by the
    modulus-1 number (cos phi, sin phi) (section 3.3)."""

    def length_kept():
        p = _pair(rotate((3, 4), 1.234))
        if p.size != 2:
            return False
        return bool(abs(np.hypot(p[0], p[1]) - 5.0) < 1e-9)

    tests = [
        ("rotate((1, 0), π/2) is (0, 1), the number 1 becomes i: a "
         "quarter-turn",
         lambda: _pair_is(rotate((1, 0), np.pi / 2), 0, 1),
         "multiplying by (cos φ, sin φ) with φ = π/2 is multiplying by i"),
        ("rotate((0, 1), π/2) is (-1, 0), and i becomes −1: i·i = −1, "
         "geometrically",
         lambda: _pair_is(rotate((0, 1), np.pi / 2), -1, 0),
         None),
        ("rotate((3, 4), π) is (-3, -4), a half-turn is negation (§2.3 "
         "meets §3.3)",
         lambda: _pair_is(rotate((3, 4), np.pi), -3, -4),
         None),
        ("rotate((3, 4), 2π) is (3, 4), a full turn is nothing",
         lambda: _pair_is(rotate((3, 4), 2 * np.pi), 3, 4),
         "cos(2π) = 1, sin(2π) = 0, you multiplied by the number 1"),
        ("length preserved: |rotate((3, 4), 1.234)| is 5 to 1e-9",
         length_kept,
         "the rotator (cos φ, sin φ) has modulus exactly 1, if the length "
         "changed, your multiplier does not"),
        ("rotate((1, 0), deg2rad(60)) is (0.5, 0.866025), 60° lands at "
         "(cos 60°, sin 60°)",
         lambda: _pair_is(rotate((1, 0), np.deg2rad(60)), 0.5,
                          np.sqrt(3) / 2),
         "phi arrives in RADIANS, convert degree inputs with np.deg2rad "
         "before calling (or inside your experiment, not inside rotate)"),
    ]
    _run(tests, "Exercise 3.4")


# ----------------------------------------------------------------------
def check03_5(power_polar):
    """Exercise 3.5 - c**n the polar way: (rho**n, n*theta), no loop
    (section 3.3 iterated)."""
    _z12 = (0.9 + 0.3j) ** 12  # (-0.399746..., -0.350190...)

    tests = [
        ("power_polar((1, 1), 2) is (0, 2), (1+i)²: module 1's answer, "
         "polar route",
         lambda: _pair_is(power_polar((1, 1), 2), 0, 2),
         "rho² = 2, angle doubles to 90°, that IS (0, 2)"),
        ("power_polar((1, 1), 8) is (16, 0), ρ⁸ = 16, θ = 360°: home on "
         "the real line",
         lambda: _pair_is(power_polar((1, 1), 8), 16, 0),
         None),
        ("power_polar((0, 1), 225) is (0, 1), i²²⁵ = i: 56 full turns plus "
         "a quarter",
         lambda: _pair_is(power_polar((0, 1), 225), 0, 1),
         "225·(π/2) radians is 56 whole circles + π/2, cos/sin only see "
         "the leftover"),
        ("power_polar((2, 0), 10) is (1024, 0)",
         lambda: _pair_is(power_polar((2, 0), 10), 1024, 0),
         None),
        ("power_polar((3, 4), 2) is (-7, 24), module 1's check, polar route",
         lambda: _pair_is(power_polar((3, 4), 2), -7, 24),
         None),
        ("power_polar((0.9, 0.3), 12) is (-0.399746, -0.350190), the "
         "inward spiral, 12 steps in",
         lambda: _pair_is(power_polar((0.9, 0.3), 12), _z12.real, _z12.imag),
         "rho**12 first, THEN cos/sin of 12*theta, if you looped c_mult "
         "you got the right answer the wrong way; no loop needed"),
        ("power_polar((3, 4), 0) is (1, 0), n = 0: ρ⁰ = 1, angle 0",
         lambda: _pair_is(power_polar((3, 4), 0), 1, 0),
         "anything to the 0th is the number 1 = (1, 0)"),
    ]
    _run(tests, "Exercise 3.5")


# ----------------------------------------------------------------------
def check03_6(second_amplitude):
    """Exercise 3.6 (finale) - H then p(phi): second amplitude is
    (√2/2)·(cos φ + i sin φ). Graded purely on the returned numbers,
    this file never imports qiskit."""
    _QNOTE = ("the finale needs qiskit + qiskit-aer (pip install qiskit "
              "qiskit-aer, then restart the kernel); it is OPTIONAL for "
              "unit 1")

    def amp(phi):
        return complex(second_amplitude(phi))

    def close(phi, expect):
        return bool(np.isclose(amp(phi), expect, atol=1e-6))

    def angle_tracks():
        # compare angles modulo 2π: wrap the difference through the unit
        # circle so phi = 3.0 and an answer wrapped into (−π, π] both pass.
        return all(abs(np.angle(np.exp(1j * (np.angle(amp(phi)) - phi))))
                   < 1e-6 for phi in [0.5, 2.0, 3.0])

    tests = [
        ("second_amplitude(0) is √2/2, no rotation: H's plain √2/2",
         lambda: close(0, _S2),
         "with phi = 0 the phase gate multiplies by (cos 0, sin 0) = 1; "
         "and " + _QNOTE),
        ("second_amplitude(π/2) is i·√2/2, p(π/2) IS module 1's S gate: a "
         "quarter-turn",
         lambda: close(np.pi / 2, _S2 * 1j),
         "(cos π/2, sin π/2) = (0, 1) = i; and " + _QNOTE),
        ("second_amplitude(π) is -√2/2, a half-turn: multiplication by −1",
         lambda: close(np.pi, -_S2),
         _QNOTE),
        ("second_amplitude(π/4) is 0.5 + 0.5i, 45°: the amplitude splits "
         "evenly",
         lambda: close(np.pi / 4, 0.5 + 0.5j),
         "√2/2 · (cos 45°, sin 45°) = (0.5, 0.5); and " + _QNOTE),
        ("modulus frozen: |second_amplitude(1.234)| is √2/2 to 1e-6, "
         "rotation changes no length",
         lambda: bool(np.isclose(abs(amp(1.234)), _S2, atol=1e-6)),
         "the phase gate multiplies by a MODULUS-1 number, Exercise 3.4's "
         "law, in hardware; and " + _QNOTE),
        ("angle tracks phi: np.angle(second_amplitude(phi)) is phi (wrapped "
         "to (−π, π]) for phi in [0.5, 2.0, 3.0]",
         angle_tracks,
         "the second amplitude is (√2/2)·(cos φ + i sin φ), its polar "
         "angle IS φ; and " + _QNOTE),
    ]
    _run(tests, "Exercise 3.6 (finale)")
