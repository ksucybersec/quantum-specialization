"""
Auto-checkers ("the referee") for Vibe Coding 33 - Phase Estimation and QFT.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, and never raises on student mistakes.

Shared conventions:
  * The control register is qubits 0 .. m-1 and the eigenvector sits on
    qubit m. Only the control register is measured; the eigenvector is
    discarded (section 33.2).
  * Counts are returned keyed by the INTEGER outcome, not a bit string.
    Because the true QFT ends with a wire reversal, int(key, 2) on qiskit's
    counts key is already the integer j -- no manual reversal is needed. If
    you drop the swaps the readout does not just come out relabeled -- it
    stops being deterministic for nearly every j, which is exactly the
    BIT-ORDER trap in Exercise 33.2.
  * The estimator applies the INVERSE transform before measuring. Using the
    forward transform sends outcome j to (2^m - j) mod 2^m, which looks
    plausible and is wrong.
  * Shot-based tests use generous tolerances; a genuinely correct circuit
    passes comfortably at the suggested shot counts.
"""
import math
import numpy as np

FLOOR = 4.0 / math.pi ** 2          # 0.4052847... the section 33.6 bound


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


def _memo_call(fn, *args):
    """Call fn(*args) exactly once and cache the outcome, so several tests can
    share one shot-based result without re-running the simulation, but a
    raising fn still raises on every access, so _run's per-test
    hint-and-continue path fires normally for each test that touches it."""
    cache = {}

    def call():
        if "exc" in cache:
            raise cache["exc"]
        if "val" not in cache:
            try:
                cache["val"] = fn(*args)
            except Exception as e:
                cache["exc"] = e
                raise
        return cache["val"]
    return call


def _scalar(x):
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size != 1:
        raise ValueError(f"expected a single number, got shape {arr.shape}")
    return float(arr[0])


def _triple(x):
    if not isinstance(x, (tuple, list, np.ndarray)) or len(x) != 3:
        raise ValueError("expected a 3-tuple, got %r" % (x,))
    return tuple(x)


def _quad(x):
    if not isinstance(x, (tuple, list, np.ndarray)) or len(x) != 4:
        raise ValueError("expected a 4-tuple, got %r" % (x,))
    return tuple(float(_scalar(v)) for v in x)


def _counts(x):
    """Normalize a counts return to {int outcome: int count}. Accepts integer
    keys directly, and also tolerates bit-string keys so a near-miss gets a
    useful hint instead of a type error."""
    if not isinstance(x, dict):
        raise ValueError("expected a dict of counts, got %s" % type(x).__name__)
    out = {}
    for k, v in x.items():
        key = int(k, 2) if isinstance(k, str) else int(k)
        out[key] = out.get(key, 0) + int(v)
    if not out:
        raise ValueError("the counts dict is empty, did the circuit measure anything?")
    return out


def _peak(d):
    return max(d, key=d.get)


def _frac(d, j):
    total = sum(d.values())
    return d.get(j, 0) / total if total else 0.0


# ----------------------------------------------------------------------
def check33_1(kickback_counts):
    """Exercise 33.1 - phase kickback with no inverse transform (section
    33.2). Returns {integer outcome: count} over the m control qubits."""
    _SHAPE = ("return a dict keyed by the integer outcome, with the shot "
              "counts as values, summing to `shots`")
    _FLAT = ("before the inverse transform the control-register magnitudes "
             "are all 1/2^(m/2), so the measured distribution is UNIFORM. A "
             "peak here means you already applied the inverse transform, "
             "that belongs in Exercise 33.2")
    _COVER = ("a uniform distribution over m qubits hits all 2^m outcomes, "
              "not a handful. Check that you measured every control qubit "
              "and only the control qubits")
    _PHASE = ("the distribution must not depend on the phase at all: the "
              "information is in the phases, and measuring in the "
              "computational basis destroys exactly that")

    c3 = _memo_call(kickback_counts, 3, 3, 8000)
    c0 = _memo_call(kickback_counts, 0, 3, 8000)
    c4 = _memo_call(kickback_counts, 5, 4, 8000)

    def flat(call, m, slack=0.35):
        d = _counts(call())
        exp = sum(d.values()) / 2 ** m
        return all(abs(v - exp) <= slack * exp for v in d.values())

    tests = [
        ("returns a counts dict whose values sum to the shot count",
         lambda: sum(_counts(c3()).values()) == 8000, _SHAPE),
        ("all 2^m = 8 outcomes appear for m = 3",
         lambda: len(_counts(c3())) == 8, _COVER),
        ("FLATNESS TRAP: the m = 3 distribution is uniform, not peaked",
         lambda: flat(c3, 3), _FLAT),
        ("the peak carries roughly 1/8 of the shots, not most of them",
         lambda: _frac(_counts(c3()), _peak(_counts(c3()))) < 0.25, _FLAT),
        ("PHASE-BLIND TRAP: j = 0 and j = 3 give the same flat picture",
         lambda: flat(c0, 3) and len(_counts(c0())) == 8, _PHASE),
        ("m = 4 gives all 16 outcomes, still uniform",
         lambda: len(_counts(c4())) == 16 and flat(c4, 4, 0.45), _COVER),
    ]
    _run(tests, "Exercise 33.1")


# ----------------------------------------------------------------------
def check33_2(phase_estimate_counts):
    """Exercise 33.2 - the full estimator on an exact phase j/2^m (section
    33.4). Every shot must land on the single outcome j."""
    _SHAPE = ("return {integer outcome: count}; on an exact phase there "
              "should be exactly one key")
    _EXACT = ("when phi = j/2^m the control register holds the Fourier basis "
              "state |phi_j>, and the inverse transform maps it to the plain "
              "label |j> with certainty. Any spread means the transform is "
              "wrong or the kickback angles are")
    _INV = ("apply the INVERSE transform, not the forward one. The forward "
            "transform sends outcome j to (2^m - j) mod 2^m, for j = 3 with "
            "m = 3 you would read 5 instead of 3")
    _ORDER = ("include the final wire-reversal swaps in the QFT. Without "
              "them the readout is not just relabeled -- it stops being "
              "deterministic: j = 11 with m = 4 peaks at 5 (p=0.35), not "
              "a clean 13")
    _ZERO = ("j = 0 is a legal exact phase: phi = 0 means U is the identity "
             "on the eigenvector and every shot must read 0")

    c33 = _memo_call(phase_estimate_counts, 3, 3, 400)
    c11 = _memo_call(phase_estimate_counts, 11, 4, 400)
    c0 = _memo_call(phase_estimate_counts, 0, 3, 400)
    c5 = _memo_call(phase_estimate_counts, 5, 3, 400)

    tests = [
        ("returns a counts dict summing to the shot count",
         lambda: sum(_counts(c33()).values()) == 400, _SHAPE),
        ("EXACTNESS TRAP: phi = 3/8 with m = 3 puts every shot on one outcome",
         lambda: len(_counts(c33())) == 1, _EXACT),
        ("INVERSE-TRANSFORM TRAP: that outcome is 3, not 5",
         lambda: _peak(_counts(c33())) == 3, _INV),
        ("BIT-ORDER TRAP: phi = 11/16 with m = 4 reads a clean 11, not a smear peaking at 5",
         lambda: _peak(_counts(c11())) == 11 and len(_counts(c11())) == 1, _ORDER),
        ("ZERO CASE: phi = 0 reads 0 on every shot",
         lambda: _peak(_counts(c0())) == 0 and len(_counts(c0())) == 1, _ZERO),
        ("phi = 5/8 reads 5 with probability 1, the readout is exact for "
         "every grid point, not just convenient ones",
         lambda: _peak(_counts(c5())) == 5 and _frac(_counts(c5()), 5) == 1.0,
         _EXACT),
    ]
    _run(tests, "Exercise 33.2")


# ----------------------------------------------------------------------
def check33_3(readout_distribution):
    """Exercise 33.3 - the readout for a phase that is not on the grid
    (sections 33.5, 33.6)."""
    _SHAPE = "return {integer outcome: count} for an arbitrary real phase"
    _NEAR = ("off the grid the distribution peaks at the grid point CLOSEST "
             "to theta: round(theta * 2^m). For theta = 0.3 with m = 3 that "
             "is j = 2, since 2^m theta = 2.4")
    _FLOOR = ("section 33.6 guarantees the closest grid point carries at "
              "least 4/pi^2 = 0.405 of the probability. Falling below that "
              "means the transform is not concentrating the phase")
    _SPREAD = ("off the grid the weight SPREADS: more than one outcome must "
               "appear. A single outcome means you rounded theta onto the "
               "grid before running the circuit")
    _GRID = ("an on-grid phase must still be exact, the same code has to "
             "handle both cases, with no special-casing")

    d3 = _memo_call(readout_distribution, 0.3, 3, 20000)
    d7 = _memo_call(readout_distribution, 0.7, 4, 20000)
    dr = _memo_call(readout_distribution, 0.7, 3, 20000)
    dg = _memo_call(readout_distribution, 0.375, 3, 400)

    tests = [
        ("returns a counts dict summing to the shot count",
         lambda: sum(_counts(d3()).values()) == 20000, _SHAPE),
        ("SPREAD CHECK: theta = 0.3 with m = 3 hits several outcomes",
         lambda: len(_counts(d3())) >= 4, _SPREAD),
        ("NEAREST-GRID TRAP: theta = 0.7 with m = 3 peaks at j = 6, since "
         "2^m theta = 5.6 rounds UP, truncating would give 5",
         lambda: _peak(_counts(dr())) == 6, _NEAR),
        ("theta = 0.3 with m = 3 peaks at j = 2, and that peak carries at "
         "least 4/pi^2 of the shots",
         lambda: _peak(_counts(d3())) == 2
                 and _frac(_counts(d3()), 2) >= FLOOR - 0.02, _FLOOR),
        ("FLOOR TRAP: theta = 0.7 with m = 4 peaks at j = 11 with about 0.88 "
         "of the shots, and the m = 3 peak clears 4/pi^2 too",
         lambda: _peak(_counts(d7())) == 11 and _frac(_counts(d7()), 11) >= 0.80
                 and _frac(_counts(dr()), 6) >= FLOOR - 0.02, _FLOOR),
        ("ON-GRID CHECK: theta = 0.375 with m = 3 is still exact, all shots "
         "on j = 3",
         lambda: len(_counts(dg())) == 1 and _peak(_counts(dg())) == 3, _GRID),
    ]
    _run(tests, "Exercise 33.3")


# ----------------------------------------------------------------------
def check33_4(bound_ingredients):
    """Exercise 33.4 - the pieces of the 4/pi^2 argument (section 33.6).
    Returns (eps, a, b, p_star)."""
    _SHAPE = "return the 4-tuple (eps, a, b, p_star), all floats"
    _EPS = ("eps is the SIGNED distance from theta to its closest grid point, "
            "so |eps| <= 2^-(m+1), at most half a grid spacing. A larger "
            "value means you rounded to the wrong grid point, or forgot to "
            "fold the result onto the circle")
    _CHORDS = ("a is the NUMERATOR chord |e^{2 pi i eps 2^m} - 1| and b is "
               "the DENOMINATOR chord |e^{2 pi i eps} - 1|. Swapping them "
               "inverts the ratio and the bound collapses")
    _ARC = ("the arc bounds are a >= 4|eps|2^m and b <= 2 pi |eps|. If yours "
            "violate either, the chord you computed is not the one the "
            "derivation names")
    _P = ("p_star = a^2 / b^2 / 2^{2m}, and section 33.6 proves it never "
          "drops below 4/pi^2 = 0.405")
    _GRID = ("on the grid eps = 0 and both chords vanish. The ratio has a "
             "removable singularity there and p_star must come out as 1, not "
             "NaN, guard the division")

    CASES = [(0.7, 4), (0.3, 3), (0.9, 5), (0.123, 6)]
    calls = {c: _memo_call(bound_ingredients, *c) for c in CASES}
    grid = _memo_call(bound_ingredients, 0.375, 3)

    def q(c):
        return _quad(calls[c]())

    def exact(theta, m, j):
        M = 2 ** m
        z = theta - j / M
        if abs(z - round(z)) < 1e-15:
            return 1.0
        num = abs(np.exp(2j * np.pi * (theta * M - j)) - 1)
        den = abs(np.exp(2j * np.pi * z) - 1)
        return (num / den) ** 2 / M ** 2

    tests = [
        ("returns a 4-tuple of numbers",
         lambda: len(q((0.7, 4))) == 4, _SHAPE),
        ("EPS-RANGE TRAP: |eps| <= 2^-(m+1) on every case",
         lambda: all(abs(q(c)[0]) <= 2.0 ** -(c[1] + 1) + 1e-12 for c in CASES),
         _EPS),
        ("the arc bound a >= 4|eps|2^m holds on every case",
         lambda: all(q(c)[1] >= 4 * abs(q(c)[0]) * 2 ** c[1] - 1e-9
                     for c in CASES), _ARC),
        ("CHORD-ORDER TRAP: the arc bound b <= 2 pi |eps| holds on every case",
         lambda: all(q(c)[2] <= 2 * np.pi * abs(q(c)[0]) + 1e-9
                     for c in CASES), _CHORDS),
        ("p_star matches the exact closed form, and never dips below 4/pi^2",
         lambda: all(abs(q(c)[3] - exact(c[0], c[1],
                                         round(c[0] * 2 ** c[1]) % 2 ** c[1])) < 1e-9
                     and q(c)[3] >= FLOOR - 1e-9 for c in CASES), _P),
        ("REMOVABLE-SINGULARITY CASE: theta = 0.375 with m = 3 gives eps = 0 "
         "and p_star = 1",
         lambda: abs(_quad(grid())[0]) < 1e-12 and abs(_quad(grid())[3] - 1) < 1e-9,
         _GRID),
    ]
    _run(tests, "Exercise 33.4")


# ----------------------------------------------------------------------
def check33_5(qft_gate_tally):
    """Exercise 33.5 - counting the recursive QFT circuit (section 33.7).
    Returns (n_hadamards, n_controlled_phases, total)."""
    _SHAPE = ("return the 3-tuple (n_hadamards, n_controlled_phases, total) "
              "counted from a circuit you actually built, not from a formula")
    _H = ("the recursion puts exactly ONE Hadamard on each of the m qubits, "
          "so n_hadamards = m regardless of anything else")
    _CP = ("qubit j receives a controlled phase from each of the j qubits "
           "below it, so the total is 0 + 1 + ... + (m-1) = m(m-1)/2")
    _TOT = ("the lecture's count is g(m) = m(m+1)/2. Getting a larger number "
            "usually means you counted the final wire-reversal swaps: g(m) "
            "counts the TILDE version, which has no swaps")
    _REC = ("the counts must satisfy g(m+1) = g(m) + (m+1), one Hadamard "
            "plus m+1 controlled phases per level")
    _BASE = "the base case is m = 1: one Hadamard, no controlled phases"

    calls = {m: _memo_call(qft_gate_tally, m) for m in range(1, 8)}

    def t(m):
        h, cp, tot = _triple(calls[m]())
        return int(h), int(cp), int(tot)

    tests = [
        ("returns a 3-tuple of integers",
         lambda: len(t(4)) == 3, _SHAPE),
        ("BASE CASE: m = 1 is a single Hadamard",
         lambda: t(1) == (1, 0, 1), _BASE),
        ("one Hadamard per qubit: n_hadamards = m for every m up to 7",
         lambda: all(t(m)[0] == m for m in range(1, 8)), _H),
        ("controlled phases number m(m-1)/2",
         lambda: all(t(m)[1] == m * (m - 1) // 2 for m in range(1, 8)), _CP),
        ("SWAP-COUNTING TRAP: the total is m(m+1)/2, 10 for m = 4, 15 for "
         "m = 5, not more",
         lambda: all(t(m)[2] == m * (m + 1) // 2 for m in range(1, 8)), _TOT),
        ("the recurrence g(m+1) = g(m) + (m+1) holds across the range",
         lambda: all(t(m + 1)[2] == t(m)[2] + (m + 1) for m in range(1, 7)),
         _REC),
    ]
    _run(tests, "Exercise 33.5")


# ----------------------------------------------------------------------
def check33_6(boosted_estimate):
    """Exercise 33.6 (finale) - precision boosting (section 33.6). With
    m = k + 2 control qubits and a majority vote, returns
    (j_star, phi_hat, error)."""
    _SHAPE = "return the 3-tuple (j_star, phi_hat, error)"
    _SPARE = ("spend m = k + 2 control qubits, not m = k. The two spare bits "
              "are what make the k reported bits reliable, with m = k the "
              "grid for theta = 0.3 and k = 3 is 1/8 and j_star would be 2, "
              "not 10")
    _HAT = ("phi_hat must be j_star / 2^m with m = k + 2, so it lies on the "
            "finer grid the extra qubits bought you")
    _ERR = ("the error is the distance from theta to phi_hat, measured on the "
            "circle, and landing on the closest grid point means it is at "
            "most 2^-(m+1)")
    _VOTE = ("take the MOST FREQUENT outcome across the repetitions, not the "
             "last one or the average. Averaging integer labels is "
             "meaningless when the distribution straddles a wrap-around")
    _GRID = ("an on-grid theta must come back exact: every shot agrees and "
             "the error is 0")

    C3 = _memo_call(boosted_estimate, 0.3, 3, 3, 400)
    C7 = _memo_call(boosted_estimate, 0.7, 4, 3, 400)
    CG = _memo_call(boosted_estimate, 0.375, 3, 3, 400)
    C1 = _memo_call(boosted_estimate, 0.123, 4, 3, 400)

    def tri(call):
        j, ph, e = _triple(call())
        return int(_scalar(j)), float(_scalar(ph)), float(_scalar(e))

    tests = [
        ("returns a 3-tuple (j_star, phi_hat, error)",
         lambda: len(tri(C3)) == 3, _SHAPE),
        ("SPARE-QUBIT TRAP: theta = 0.3 with k = 3 uses m = 5, so j_star = 10",
         lambda: tri(C3)[0] == 10, _SPARE),
        ("phi_hat is j_star / 2^(k+2): 10/32 = 0.3125",
         lambda: abs(tri(C3)[1] - 10 / 32) < 1e-12, _HAT),
        ("MAJORITY-VOTE CHECK: theta = 0.7 with k = 4 lands on j_star = 45, "
         "phi_hat = 0.703125",
         lambda: tri(C7)[0] == 45 and abs(tri(C7)[1] - 45 / 64) < 1e-12, _VOTE),
        ("every error is within half a grid spacing, 2^-(k+3)",
         lambda: all(tri(c)[2] <= 2.0 ** -(k + 3) + 1e-12
                     for c, k in ((C3, 3), (C7, 4), (C1, 4))), _ERR),
        ("ON-GRID CASE: theta = 0.375 with k = 3 returns j_star = 12 and "
         "error exactly 0",
         lambda: tri(CG)[0] == 12 and tri(CG)[2] < 1e-12, _GRID),
    ]
    _run(tests, "Exercise 33.6")
