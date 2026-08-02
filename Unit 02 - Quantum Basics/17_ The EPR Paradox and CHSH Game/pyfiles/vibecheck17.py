"""
Auto-checkers ("the referee") for Vibe Coding 17 - The EPR Paradox and CHSH Game.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs,
so they run on pure NumPy internally and never need qiskit or Aer themselves,
even though the student code they grade builds Bell pairs and runs them on a
local AerSimulator. Everything this module measures is a FREQUENCY, so every
comparison is a shot-noise comparison: ±0.02 at 20,000 shots for the generic
case, ±0.005 where the physics is deterministic (P[agree] exactly 0 or 1),
looser for the finale's one-shot rounds. Return values are read leniently:
numbers are cast with float(), and a "curve" may come back as a list, a tuple
or a NumPy array.

The two numbers the whole module orbits:
    cos^2(pi/8)  = 0.8535533905932737    (the quantum win rate)
    cos^2(3pi/8) = 0.1464466094067263    (its complement)
and the classical ceiling 3/4 that sits between them.
"""
import itertools

import numpy as np

_PI = np.pi
_C1 = float(np.cos(_PI / 8) ** 2)        # cos^2(pi/8)  = 0.853553...
_C3 = float(np.cos(3 * _PI / 8) ** 2)    # cos^2(3pi/8) = 0.146447...
_TSIRELSON = float(2 * np.sqrt(2))       # 2.828427...

# the CHSH strategy angles of section 17.3
_A = {0: 0.0, 1: _PI / 4}                # Alice's two measurement bases
_B = {0: _PI / 8, 1: -_PI / 8}           # Bob's two, offset by pi/8

# the four deterministic classical strategies the checks name explicitly
_ALWAYS0 = ({0: 0, 1: 0}, {0: 0, 1: 0})
_ALWAYS1 = ({0: 1, 1: 1}, {0: 1, 1: 1})
_MIXED75 = ({0: 0, 1: 1}, {0: 0, 1: 0})
_ECHO25 = ({0: 0, 1: 1}, {0: 0, 1: 1})   # both players echo their own input
_FLIP25 = ({0: 1, 1: 0}, {0: 0, 1: 0})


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


def _f(x):
    """A student's number as a plain float, digests NumPy scalars, 0-d arrays
    and one-element containers alike."""
    a = np.asarray(x, dtype=float).ravel()
    if a.size != 1:
        raise ValueError(f"expected a single number, got {a.size} values")
    return float(a[0])


def _lst(x):
    """A student's curve as a flat float array, list, tuple or array alike."""
    return np.asarray(x, dtype=float).ravel()


def _frac(x):
    """True iff x is a single number in [0, 1] (a fraction, not a raw count)."""
    v = _f(x)
    return bool(np.isfinite(v) and -1e-12 <= v <= 1 + 1e-12)


# the factor-of-2 hint, quoted by three different checkers
_RY2 = ("measuring in the basis rotated by angle a means qc.ry(-2 * a, qubit) "
        "before a standard measurement, MIND THE FACTOR OF 2: ry(theta) turns "
        "the state by theta/2, so ry(-a) rotates only half as far and turns "
        "cos^2(pi/8) = 0.8536 into cos^2(pi/16) = 0.9619")


# ----------------------------------------------------------------------
def check17_1(bell_agreement):
    """Exercise 17.1 - the Bell pair has no favourite basis (sections
    17.1-17.2): P[agree] = cos^2(alpha - beta)."""
    SHOTS = 20000
    _BHINT = ("QuantumCircuit(2, 2) -> qc.h(1); qc.cx(1, 0) for "
              "|phi+> = (|00> + |11>)/sqrt2 -> qc.ry(-2 * alpha, 1) and "
              "qc.ry(-2 * beta, 0) -> qc.measure([0, 1], [0, 1]) -> run on "
              "AerSimulator() -> return (counts '00' + counts '11') / shots")

    def agr(alpha, beta):
        return _f(bell_agreement(alpha, beta, SHOTS))

    def near(alpha, beta, expect, tol=0.02):
        return abs(agr(alpha, beta) - expect) < tol

    tests = [
        ("the return value is a FRACTION in [0, 1], not a raw count",
         lambda: _frac(bell_agreement(0.0, 0.0, SHOTS)),
         "divide by shots, and count BOTH agreeing outcomes: "
         "(counts.get('00', 0) + counts.get('11', 0)) / shots"),
        ("same basis, alpha = beta = 0: agreement 1.0, the two halves of "
         "|phi+> match on every single shot (section 17.1)",
         lambda: near(0.0, 0.0, 1.0, tol=0.005),
         "counting only '00' gives 0.5 here, 'agree' means '00' PLUS '11'. " +
         _BHINT),
        ("alpha = beta = pi/8: STILL 1.0, rotational invariance (section "
         "17.2): the SAME basis on both sides always agrees, whatever the angle",
         lambda: near(_PI / 8, _PI / 8, 1.0, tol=0.005),
         "|phi+> = (|aa> + |a_perp a_perp>)/sqrt2 for ANY orthonormal basis, "
         "so equal angles must agree perfectly. If this one fails but "
         "alpha = beta = 0 passed, your two rotations are not the same size, "
         "check that both use the same -2 * angle convention"),
        ("alpha = beta = pi/4: STILL 1.0, rotational invariance (section "
         "17.2): the SAME basis on both sides always agrees, whatever the angle",
         lambda: near(_PI / 4, _PI / 4, 1.0, tol=0.005),
         "this is section 17.1's punchline: the Bell pair looks the same in "
         "the standard basis, the Hadamard basis and every basis in between, "
         "which is why 'it was secretly |00> or |11> all along' cannot be the "
         "story"),
        ("alpha = 0, beta = pi/8: agreement cos^2(pi/8) = 0.8536, the number "
         "the whole CHSH game is built on",
         lambda: near(0.0, _PI / 8, _C1),
         "got about 0.9619? That is cos^2(pi/16): your rotation is half the "
         "size it should be. " + _RY2),
        ("alpha = pi/4, beta = -pi/8: agreement cos^2(3pi/8) = 0.1464, the "
         "bases are 3pi/8 apart, so they mostly DISagree (the x = y = 1 row "
         "of section 17.3's table)",
         lambda: near(_PI / 4, -_PI / 8, _C3),
         "the angle that matters is the DIFFERENCE alpha - beta = 3pi/8; a "
         "negative beta is a rotation the other way. " + _RY2),
        ("alpha = 0, beta = pi/4: agreement 0.5, bases 45 degrees apart: the "
         "correlation is gone",
         lambda: near(0.0, _PI / 4, 0.5),
         "cos^2(pi/4) = 1/2, two coins. If you got 0.8536 here, your angle "
         "is halved. " + _RY2),
        ("an off-grid pair alpha = 0.3, beta = 1.1: agreement "
         "cos^2(0.8) = 0.4854, the law is not just true at the nice angles",
         lambda: near(0.3, 1.1, float(np.cos(0.8) ** 2)),
         "P[agree] = cos^2(alpha - beta) exactly, for every pair of angles "
         "(section 17.2). " + _RY2),
    ]
    _run(tests, "Exercise 17.1")


# ----------------------------------------------------------------------
def check17_2(agreement_curve):
    """Exercise 17.2 - the cos^2 law of section 17.2, measured point by
    point."""
    SHOTS = 20000
    _CHINT = ("loop over deltas, call bell_agreement(0, delta, shots) for each "
              "one, and return the list of fractions in the SAME order")
    grid = [0.0, _PI / 8, _PI / 4, 3 * _PI / 8, _PI / 2]
    want = [1.0, _C1, 0.5, _C3, 0.0]

    cache = {}

    def curve(deltas):
        key = tuple(np.round(deltas, 12))
        if key not in cache:
            cache[key] = _lst(agreement_curve(list(deltas), SHOTS))
        return cache[key]

    def right_shape():
        c = curve(grid)
        return c.size == len(grid) and bool(np.all(np.isfinite(c)))

    def grid_values():
        c = curve(grid)
        if c.size != len(grid):
            return False
        tols = [0.005, 0.02, 0.02, 0.02, 0.005]
        return all(abs(c[i] - want[i]) < tols[i] for i in range(5))

    def monotone():
        c = curve(grid)
        return c.size == len(grid) and all(c[i + 1] <= c[i] + 0.01
                                           for i in range(4))

    def random_angles():
        deltas = list(np.random.uniform(0.0, _PI / 2, size=4))
        c = curve(deltas)
        if c.size != len(deltas):
            return False
        return all(abs(c[i] - np.cos(deltas[i]) ** 2) < 0.03
                   for i in range(len(deltas)))

    def fractions():
        c = curve(grid)
        return bool(np.all(c >= -1e-12) and np.all(c <= 1 + 1e-12))

    tests = [
        ("returns one finite number per delta, in order (a list, tuple or "
         "array of the same length as the input)",
         right_shape, _CHINT),
        ("every entry is a FRACTION in [0, 1], not a raw count",
         fractions, "divide the agreeing counts by shots"),
        ("deltas [0, pi/8, pi/4, 3pi/8, pi/2] give "
         "[1.0, 0.8536, 0.5, 0.1464, 0.0], section 17.2's cos^2 law, "
         "sampled at five angles",
         grid_values,
         "got [1.0, 0.9619, 0.8536, 0.6913, 0.5] instead? That is "
         "cos^2(delta/2): every rotation is half the size it should be. " +
         _RY2),
        ("the curve only ever goes DOWN across that grid, agreement decays "
         "as the bases separate",
         monotone,
         "the entries must come back in the same order as the input deltas; "
         "if they look shuffled, you are building the list out of a dict or "
         "a set instead of appending in order"),
        ("four angles drawn at random: every point matches cos^2(delta), the "
         "law holds everywhere, not just on the nice grid",
         random_angles,
         "P[agree] = cos^2(delta) for Alice at 0 and Bob at delta (section "
         "17.2). " + _RY2),
        ("the two ends are exact: delta = 0 agrees ALWAYS and delta = pi/2 "
         "agrees NEVER (orthogonal bases)",
         lambda: (abs(curve(grid)[0] - 1.0) < 0.005
                  and abs(curve(grid)[4] - 0.0) < 0.005),
         "these two are deterministic, not statistical: cos^2(0) = 1 and "
         "cos^2(pi/2) = 0, so shot noise cannot excuse a miss"),
    ]
    _run(tests, "Exercise 17.2")


# ----------------------------------------------------------------------
def check17_3(classical_win_rate):
    """Exercise 17.3 - the classical ceiling of 3/4 (section 17.3)."""
    ROUNDS = 20000
    SWEEP = 4000
    _WHINT = ("a win means (x & y) == (a ^ b): the outputs must AGREE for the "
              "inputs 00, 01 and 10, and DIFFER when x = y = 1 (section 17.3)")
    _TWIST = ("the game demands DIFFERENT outputs when x = y = 1: the "
              "condition is x·y = a ⊕ b (section 17.3), not simply a == b. "
              "Scoring a == b hands 'always output 0' a perfect 1.0, which "
              "would make the whole module pointless")

    def rate(strategy, rounds=ROUNDS):
        return _f(classical_win_rate(strategy[0], strategy[1], rounds))

    def near(strategy, expect, tol=0.02, rounds=ROUNDS):
        return abs(rate(strategy, rounds) - expect) < tol

    def all_sixteen():
        """Every deterministic strategy there is, at a coarser round count."""
        out = []
        for a0, a1, b0, b1 in itertools.product((0, 1), repeat=4):
            out.append(rate(({0: a0, 1: a1}, {0: b0, 1: b1}), SWEEP))
        return out

    sweep_cache = {}

    def sweep():
        if 'v' not in sweep_cache:
            sweep_cache['v'] = all_sixteen()
        return sweep_cache['v']

    tests = [
        ("the return value is a FRACTION in [0, 1]",
         lambda: _frac(classical_win_rate({0: 0, 1: 0}, {0: 0, 1: 0}, 1000)),
         "return wins / rounds"),
        ("'always output 0' wins 3/4 of the time, section 17.3's own example "
         "of the classical optimum",
         lambda: near(_ALWAYS0, 0.75),
         "three of the four input pairs want a == b, and this strategy "
         "delivers; only x = y = 1 is lost. Got 1.0? " + _TWIST),
        ("'always output 1' also wins 3/4, the outputs agree either way",
         lambda: near(_ALWAYS1, 0.75),
         "a ^ b = 0 whenever a == b, whatever the shared bit is. Got 1.0? " +
         _TWIST),
        ("Alice echoes her input, Bob always says 0 "
         "({0:0, 1:1} vs {0:0, 1:0}): also 3/4, the optimum is not unique",
         lambda: near(_MIXED75, 0.75),
         _WHINT + ". Enumerate the four pairs by hand: 00 wins, 01 wins, "
         "10 loses (a=1, b=0, but x·y=0), 11 wins (a=1, b=0, x·y=1)"),
        ("BOTH players echo their own input ({0:0, 1:1} vs {0:0, 1:1}): only "
         "1/4, a strategy can be as wrong as it is right",
         lambda: near(_ECHO25, 0.25),
         _WHINT + ". Here 00 wins and 01, 10, 11 all lose. Got 0.5? " +
         _TWIST),
        ("Alice inverts her input, Bob always says 0 "
         "({0:1, 1:0} vs {0:0, 1:0}): 1/4 as well",
         lambda: near(_FLIP25, 0.25), _WHINT),
        ("no deterministic table beats 3/4, all 16 of them, brute-forced: "
         "that is the classical ceiling section 17.3 promises",
         lambda: max(sweep()) < 0.78,
         "if some strategy scores above 3/4 your win condition is too "
         "generous. " + _TWIST),
        ("and every one of the 16 scores either 3/4 or 1/4, never 1/2: the "
         "four win/lose verdicts have odd parity, so a deterministic pair "
         "cannot land in the middle",
         lambda: all(min(abs(v - 0.75), abs(v - 0.25)) < 0.05
                     for v in sweep()),
         "XOR the four values of a ^ b and you get 0, but XOR the four "
         "targets x·y and you get 1, so the number of losses is always odd. " +
         _WHINT),
    ]
    _run(tests, "Exercise 17.3")


# ----------------------------------------------------------------------
def check17_4(quantum_win_rate):
    """Exercise 17.4 - the quantum strategy beats the classical ceiling
    (section 17.3)."""
    SHOTS = 20000
    _QHINT = ("for each of the four (x, y) pairs measure |phi+> at "
              "A = {0: 0, 1: pi/4} and B = {0: pi/8, 1: -pi/8}; the pair wins "
              "on AGREEMENT except at x = y = 1, where it wins on "
              "DISAGREEMENT; average the four win fractions")
    _FLIPPED = ("scoring all four pairs as 'agree' gives "
                "(3 * 0.8536 + 0.1464) / 4 = 0.6768, worse than the "
                "classical 3/4. At x = y = 1 the bases are 3pi/8 apart on "
                "purpose, and the game asks for DIFFERENT outputs there "
                "(x·y = a ⊕ b, section 17.3)")
    cache = {}

    def rate(tag='v'):
        if tag not in cache:
            cache[tag] = _f(quantum_win_rate(SHOTS))
        return cache[tag]

    tests = [
        ("the return value is a FRACTION in [0, 1]",
         lambda: _frac(quantum_win_rate(2000)),
         "average the four per-input win fractions, one number, not four"),
        ("the win rate is cos^2(pi/8) = 0.8536, the same number in all four "
         "input cases, so the average is that number too (section 17.3)",
         lambda: abs(rate() - _C1) < 0.01,
         "got about 0.6768? " + _FLIPPED + ". " + _QHINT),
        ("0.8536 > 3/4: the quantum strategy BEATS the classical ceiling by a "
         "margin no sampling error can explain",
         lambda: rate() > 0.78,
         "0.8536 - 0.75 = 0.1036, about 40 standard deviations at 20,000 "
         "shots per input. If you are below 0.78 the strategy is not the one "
         "section 17.3 describes. " + _QHINT),
        ("not 0.6768, the x = y = 1 pair is scored on DISAGREEMENT, not "
         "agreement",
         lambda: abs(rate() - (3 * _C1 + _C3) / 4) > 0.02, _FLIPPED),
        ("and not 1.0 either, entanglement buys 0.8536, not certainty "
         "(quantum mechanics has its own ceiling)",
         lambda: rate() < 0.95,
         "if you get 1.0, the win condition is being evaluated on the same "
         "bit twice, or the two rotations cancel; the pi/8 offsets are what "
         "make this a 0.8536 game and not a perfect one"),
        ("two independent runs land on the same number to within shot noise",
         lambda: abs(rate() - _f(quantum_win_rate(SHOTS))) < 0.02,
         "each call should run fresh shots on the four circuits and average "
         "the four win fractions"),
    ]
    _run(tests, "Exercise 17.4")


# ----------------------------------------------------------------------
def check17_5(chsh_S):
    """Exercise 17.5 - the CHSH inequality itself: S = 2*sqrt(2) > 2."""
    SHOTS = 20000
    _SHINT = ("S = E(0,0) + E(0,1) + E(1,0) - E(1,1) with "
              "E(x, y) = 2 * P[agree at A[x], B[y]] - 1, A = {0: 0, 1: pi/4} "
              "and B = {0: pi/8, 1: -pi/8} (section 17.3)")
    cache = {}

    def S():
        if 'v' not in cache:
            cache['v'] = _f(chsh_S(SHOTS))
        return cache['v']

    tests = [
        ("returns a single finite number",
         lambda: bool(np.isfinite(_f(chsh_S(2000)))), _SHINT),
        ("S = 2*sqrt(2) = 2.8284, Tsirelson's bound, the most quantum "
         "mechanics can do",
         lambda: abs(S() - _TSIRELSON) < 0.05,
         "three correlators are +0.7071 and E(1,1) is -0.7071, so "
         "3(0.7071) - (-0.7071) = 2.8284. " + _SHINT),
        ("S > 2: Bell's inequality says |S| <= 2 for ANY local hidden-variable "
         "theory, you just measured more",
         lambda: S() > 2.2,
         "|S| <= 2 is what every prearranged-coins story predicts; the whole "
         "point is to exceed it. " + _SHINT),
        ("not 1.4142, the MINUS sign in front of E(1,1) is not decoration",
         lambda: abs(S() - np.sqrt(2)) > 0.1,
         "adding all four correlators gives 3(0.7071) + (-0.7071) = 1.4142, "
         "which violates nothing at all. The inequality is "
         "E(0,0) + E(0,1) + E(1,0) - E(1,1): the LAST term is subtracted"),
        ("not ~0 either, subtracting one of the first three terms instead of "
         "E(1,1) collapses S to zero: WHICH term carries the minus matters",
         lambda: abs(S()) > 0.5,
         "put the minus on E(0,0), E(0,1) or E(1,0) and the four ±0.7071 "
         "cancel exactly. Only -E(1,1) lines the signs up, because "
         "E(1,1) is the one negative correlator (its bases are 3pi/8 apart)"),
        ("|S| does not exceed 2*sqrt(2), quantum mechanics violates Bell's "
         "bound but obeys Tsirelson's",
         lambda: abs(S()) < _TSIRELSON + 0.06,
         "a value near 4 means E is not 2P - 1 (E must live in [-1, 1]): "
         "E(x, y) = 2 * P[agree] - 1, so E = +1 for perfect agreement and "
         "-1 for perfect disagreement"),
        ("consistent across runs: a second call agrees to within shot noise",
         lambda: abs(S() - _f(chsh_S(SHOTS))) < 0.06,
         "each call should re-run the four circuits with the given shots"),
    ]
    _run(tests, "Exercise 17.5")


# ----------------------------------------------------------------------
def check17_6(play_chsh):
    """Exercise 17.6 (finale) - play the actual game, round by round, with
    fresh coins and one-shot circuits."""
    ROUNDS = 4000
    SHORT = 1200
    _PHINT = ("each round: draw fresh x and y with np.random, build the "
              "circuit for A[x] and B[y], run it with shots=1, read Alice's "
              "and Bob's single bits, and score the round with "
              "(x & y) == (a ^ b); return wins / rounds")
    cache = {}

    def main():
        if 'v' not in cache:
            cache['v'] = _f(play_chsh(ROUNDS))
        return cache['v']

    def shorts():
        if 's' not in cache:
            cache['s'] = [_f(play_chsh(SHORT)) for _ in range(3)]
        return cache['s']

    def four_rounds():
        v = _f(play_chsh(4))      # ONE four-round game, then check its value
        return min(abs(v - k / 4) for k in range(5)) < 1e-9

    tests = [
        ("the return value is a FRACTION in [0, 1]",
         lambda: _frac(play_chsh(100)),
         "return wins / rounds, not the raw win count. " + _PHINT),
        (f"{ROUNDS} rounds of the real game: win fraction "
         "cos^2(pi/8) = 0.8536, the same physics as Exercise 17.4, now "
         "one photon pair at a time",
         lambda: abs(main() - _C1) < 0.03,
         "got about 0.6768? The x = y = 1 round is won by DISAGREEING "
         "(x·y = a ⊕ b, section 17.3). Got 0.9619? Your rotations are half "
         "the size they should be: " + _RY2),
        ("and it beats the classical 3/4 ceiling, Alice and Bob win a game "
         "no prearrangement can win this often",
         lambda: main() > 0.78,
         "0.8536 versus 0.75, over 4000 rounds: about 6 standard deviations. " +
         _PHINT),
        ("three separate calls do NOT all return the identical number, fresh "
         "x, y coins every round, as in the real protocol",
         lambda: len(set(shorts())) >= 2,
         "draw new x, y every round (np.random.randint(2) inside the loop). "
         "If the coins are drawn once and reused, or if a seed is set at the "
         "top of the function, every call returns the same number and you "
         "are replaying one recording, not playing a game"),
        (f"the shorter runs of {SHORT} rounds land near 0.8536 too, the win "
         "rate is a property of the strategy, not of how long you play",
         lambda: all(abs(v - _C1) < 0.05 for v in shorts()), _PHINT),
        ("play_chsh(4) returns one of 0, 1/4, 1/2, 3/4, 1, the answer really "
         "is wins/rounds, counted round by round",
         four_rounds,
         "with 4 rounds there are only 5 possible win fractions; a value in "
         "between means the number is not being counted from the rounds "
         "actually played"),
    ]
    _run(tests, "Exercise 17.6 (finale)")
