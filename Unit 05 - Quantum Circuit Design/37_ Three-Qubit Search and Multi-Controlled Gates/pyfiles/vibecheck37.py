"""
Auto-checkers ("the referee") for Vibe Coding 37 - Three-Qubit Search and
Multi-Controlled Gates. Students run these to verify their AI-generated code.
Each checker prints pass/fail per test with hints, and never raises on student
mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs, so
they run on pure NumPy internally and never need qiskit or Aer themselves -
even though the student code they grade builds eight-qubit circuits and runs
them on a local AerSimulator.

Shared conventions every exercise here follows:
  * Qubits 0,1,2 are the index register, 3,4,5 the database register, 6 the
    marking qubit and 7 the work qubit. Qubit 0 is the LEFTMOST character of an
    index string. In Exercises 37.1 and 37.2 the smaller five-qubit circuit uses
    0,1,2 as controls, 3 as the work qubit and 4 as the target.
  * `codes` is a list of eight integers: codes[i] is the color-code stored at
    index i. Unlike module 36 these need NOT be distinct - repeats are the point.
  * Counts keys read x0 x1 x2. qiskit prints the highest-numbered clbit first,
    so measure qubit 0 into clbit 2, qubit 1 into clbit 1 and qubit 2 into
    clbit 0 - or reverse the key afterwards.
  * get_counts() omits zero-count outcomes entirely.

Tolerances: unlike module 36, three-qubit search is genuinely probabilistic.
The exact values are 121/128 = 0.9453 for a single target at k = 2, exactly 1
for two targets at k = 1, 27/32 = 0.84375 for three targets at k = 1 and
0.9902 for three targets at k = 3. All are graded at +/- 0.02 with several
thousand shots, which is loose enough not to be flaky and tight enough that a
wrong circuit cannot slip through.
"""
import numpy as np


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
    share one shot-based result without re-running the simulation - but a
    raising fn still raises on every access."""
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


def _pair(x):
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size != 2:
        raise ValueError(f"expected 2 values, got shape {arr.shape}")
    return float(arr[0]), float(arr[1])


def _vector(x):
    arr = np.asarray(x, dtype=float).ravel()
    return [float(v) for v in arr]


def _counts(x):
    if not isinstance(x, dict):
        raise ValueError("expected a counts dict, got %s" % type(x).__name__)
    out = {}
    for k, v in x.items():
        key = k if isinstance(k, str) else format(int(k), "b")
        out[str(key).replace(" ", "")] = int(v)
    return out


def _frac(counts, keys):
    total = sum(counts.values())
    if total == 0:
        raise ValueError("counts dict is empty")
    return sum(counts.get(k, 0) for k in keys) / total


TABLE_II = [0b100, 0b011, 0b000, 0b011, 0b001, 0b000, 0b010, 0b011]
ALT = [0b011, 0b000, 0b100, 0b010, 0b011, 0b001, 0b000, 0b011]


def _targets(codes, code):
    return [format(i, "03b") for i, c in enumerate(codes) if c == code]


# ----------------------------------------------------------------------
def check37_1(c3x_truth_table):
    """Exercise 37.1 - C^3(X) from three Toffolis and a work qubit (section
    37.2.1). Returns {controls: work + target}."""
    _SHAPE = ("return a dict with all eight three-character control settings as "
              "keys and two-character 'work then target' strings as values")
    _AND = ("the target must flip for '111' and for nothing else. If '110' also "
            "flips, the third control is not actually controlling anything - "
            "the usual cause is targeting the marking wire straight from a "
            "single Toffoli instead of routing through the work qubit")
    _CLEAN = ("every work bit must read 0. If '110' and '111' come back dirty, "
              "the third Toffoli is missing. The gate still has the right truth "
              "table without it, which is exactly why this is worth measuring - "
              "section 37.2.2")
    _ORDER = ("the value string is work first, target second. Getting it the "
              "other way round makes a correct gate look broken and a broken "
              "one look correct")

    call = _memo_call(c3x_truth_table, 400)

    def t():
        r = call()
        if not isinstance(r, dict):
            raise ValueError("expected a dict, got %s" % type(r).__name__)
        return {str(a): str(b) for a, b in r.items()}

    tests = [
        ("returns all eight control settings",
         lambda: sorted(t()) == [format(i, "03b") for i in range(8)], _SHAPE),
        ("every value is a two-character bit string",
         lambda: all(len(v) == 2 and set(v) <= {"0", "1"} for v in t().values()),
         _SHAPE),
        ("AND TRAP: the target flips for 111 and for nothing else",
         lambda: t()["111"][1] == "1"
                 and all(t()[k][1] == "0" for k in t() if k != "111"), _AND),
        ("CLEAN-SCRATCH TRAP: the work qubit reads 0 on every one of the eight "
         "settings",
         lambda: all(v[0] == "0" for v in t().values()), _CLEAN),
        ("the 110 setting in particular is clean - that is where a missing "
         "uncompute shows up first",
         lambda: t()["110"] == "00", _CLEAN),
        ("the value order is (work, target), so 111 reads 01 and not 10",
         lambda: t()["111"] == "01", _ORDER),
    ]
    _run(tests, "Exercise 37.1")


# ----------------------------------------------------------------------
def check37_2(work_qubit_ablation):
    """Exercise 37.2 - dropping the uncomputing Toffoli (section 37.2.2).
    Returns (dirty fraction with it, dirty fraction without)."""
    _SHAPE = "return two floats, in the order (with the gate, without it)"
    _WITH = ("with the third Toffoli the work qubit is clean on all eight "
             "settings, so the dirty fraction is exactly 0")
    _WITHOUT = ("without it, the work qubit is left holding c0 AND c1, which is "
                "1 on exactly two of the eight settings - 110 and 111. That is "
                "0.25. If you got 0 for both, the ablation branch is probably "
                "still applying the gate")
    _ORDER = ("first the WITH case, then the WITHOUT case. Reversed, this "
              "exercise reports that uncomputation causes the problem it solves")

    call = _memo_call(work_qubit_ablation, 400)

    tests = [
        ("returns two numbers",
         lambda: len(_pair(call())) == 2, _SHAPE),
        ("with the uncomputing gate, nothing is left dirty",
         lambda: abs(_pair(call())[0] - 0.0) < 0.01, _WITH),
        ("ABLATION TRAP: without it, exactly a quarter of the settings are dirty",
         lambda: abs(_pair(call())[1] - 0.25) < 0.01, _WITHOUT),
        ("the two numbers are in the order (with, without)",
         lambda: _pair(call())[0] < _pair(call())[1], _ORDER),
        ("the dirty fraction is 2/8 and not 1/8 or 1/2 - both controls of the "
         "first Toffoli have to be satisfied",
         lambda: abs(_pair(call())[1] - 0.25) < 0.01
                 and abs(_pair(call())[1] - 0.125) > 0.05, _WITHOUT),
    ]
    _run(tests, "Exercise 37.2")


# ----------------------------------------------------------------------
def check37_3(search3_run):
    """Exercise 37.3 - the full eight-qubit search (section 37.3). Returns a
    counts dict over the three index qubits."""
    _SHAPE = ("return the counts dict over the three index qubits only, with "
              "three-character keys")
    _PEAK = ("searching Table II for orange should put about 0.945 on index 110 "
             "after two iterations - that is 121/128, not 1. Three-qubit search "
             "never reaches certainty for a single target (section 37.4.1)")
    _UNIFORM = ("a flat 0.125 everywhere means no iterations ran, or the oracle "
                "is not marking. A flat 0.125 at k = 0 is correct and expected")
    _ORDER = ("the key came out reversed. Measure qubit 0 into clbit 2, qubit 1 "
              "into clbit 1 and qubit 2 into clbit 0, or reverse the key with "
              "key[::-1]. Index 110 reported as 011 is this bug, not a physics "
              "problem")
    _UNCOMPUTE = ("if every k gives a uniform result, check that the database "
                  "circuit runs a second time inside the oracle AND that every "
                  "C^3(X) restores the work qubit. Either one left dirty kills "
                  "the interference (sections 36.3.3 and 37.2.2)")
    _TWO = ("blue sits at two indexes, and two targets among eight is the "
            "special case where a single iteration is exactly certain")

    orange = _memo_call(search3_run, TABLE_II, 0b010, 2, 8000)
    zero = _memo_call(search3_run, TABLE_II, 0b010, 0, 8000)
    blue = _memo_call(search3_run, TABLE_II, 0b000, 1, 8000)
    alt = _memo_call(search3_run, ALT, 0b010, 2, 8000)

    tests = [
        ("returns a counts dict with three-character keys",
         lambda: all(len(k) == 3 for k in _counts(orange())), _SHAPE),
        ("at k = 0 the distribution is uniform, about 1/8 each",
         lambda: all(abs(v / 8000 - 0.125) < 0.02
                     for v in _counts(zero()).values()), _UNIFORM),
        ("PEAK TRAP: orange at k = 2 gives about 0.945 on index 110, not 1.0",
         lambda: abs(_frac(_counts(orange()), ["110"]) - 0.9453) < 0.02, _PEAK),
        ("BIT-ORDER TRAP: the winning key is 110, not 011",
         lambda: max(_counts(orange()), key=_counts(orange()).get) == "110",
         _ORDER),
        ("each of the seven wrong indexes keeps about 1/128",
         lambda: all(abs(v / 8000 - 1 / 128) < 0.015
                     for k, v in _counts(orange()).items() if k != "110"),
         _UNCOMPUTE),
        ("blue, which sits at two indexes, is found with certainty after ONE "
         "iteration",
         lambda: abs(_frac(_counts(blue()), _targets(TABLE_II, 0b000)) - 1.0)
                 < 0.01, _TWO),
        ("a different arrangement of the same records moves the answer with them",
         lambda: abs(_frac(_counts(alt()), _targets(ALT, 0b010)) - 0.9453) < 0.02,
         _UNCOMPUTE),
    ]
    _run(tests, "Exercise 37.3")


# ----------------------------------------------------------------------
def check37_4(success_curve):
    """Exercise 37.4 - success probability against iteration count (section
    37.4). Returns a list of kmax+1 floats."""
    _SHAPE = "return a list of kmax+1 floats, starting at k = 0"
    _START = ("the k = 0 entry is the probability before any iteration runs, "
              "which is just the fraction of records that are targets - 1/8 for "
              "a single target. If your list starts at k = 1 everything is "
              "shifted by one")
    _FALL = ("the curve must come back DOWN after its peak. A curve that only "
             "rises means the iterations are not being applied cumulatively - "
             "check that the loop repeats the oracle and diffusion inside one "
             "circuit rather than rebuilding from scratch each time")
    _VALUES = ("the exact values for a single target among eight are 0.125, "
               "0.781, 0.945, 0.330, 0.012. Being close to those matters more "
               "than the shape alone")
    _MULTI = ("for a color that appears at several indexes, sum the probability "
              "over ALL of them - any one of them is a correct answer")

    orange = _memo_call(success_curve, TABLE_II, 0b010, 4, 8000)
    red = _memo_call(success_curve, TABLE_II, 0b011, 3, 8000)
    blue = _memo_call(success_curve, TABLE_II, 0b000, 2, 8000)

    EXPECT = [0.125, 0.78125, 0.9453125, 0.330078125, 0.0122]

    tests = [
        ("returns kmax+1 numbers",
         lambda: len(_vector(orange())) == 5, _SHAPE),
        ("the list starts at k = 0, whose value is 1/8",
         lambda: abs(_vector(orange())[0] - 0.125) < 0.02, _START),
        ("OVERSHOOT TRAP: the curve peaks at k = 2 and then falls",
         lambda: _vector(orange())[2] > _vector(orange())[1]
                 and _vector(orange())[3] < _vector(orange())[2] - 0.3, _FALL),
        ("every value matches the sin^2((2k+1)theta) prediction",
         lambda: all(abs(a - b) < 0.02
                     for a, b in zip(_vector(orange()), EXPECT)), _VALUES),
        ("MULTI-TARGET TRAP: red has three targets, so k = 1 gives 0.844 and "
         "k = 2 collapses to 0.023",
         lambda: abs(_vector(red())[1] - 0.84375) < 0.02
                 and _vector(red())[2] < 0.06, _MULTI),
        ("blue's two targets reach exactly 1.0 at k = 1",
         lambda: abs(_vector(blue())[1] - 1.0) < 0.01, _MULTI),
    ]
    _run(tests, "Exercise 37.4")


# ----------------------------------------------------------------------
def check37_5(best_iteration):
    """Exercise 37.5 - find the peak by measuring it. Returns (best k, its
    probability)."""
    _SHAPE = "return a 2-tuple: the integer k and the probability there"
    _ARGMAX = ("return the k that scored highest, not the last k you tried. A "
               "solution that returns kmax happens to be right for a single "
               "target with kmax = 2 and wrong everywhere else")
    _ONE = "a single target among eight peaks at k = 2, with about 0.945"
    _TWO = ("two targets among eight peak at k = 1, with exactly 1.0 - more "
            "targets means fewer iterations, not more")
    _ORDER = "the order is (k, probability), not (probability, k)"

    orange = _memo_call(best_iteration, TABLE_II, 0b010, 3, 8000)
    blue = _memo_call(best_iteration, TABLE_II, 0b000, 3, 8000)
    yellow = _memo_call(best_iteration, TABLE_II, 0b100, 3, 8000)

    tests = [
        ("returns two values",
         lambda: len(_pair(orange())) == 2, _SHAPE),
        ("the order is (k, probability)",
         lambda: float(_pair(orange())[0]).is_integer()
                 and 0.0 <= _pair(orange())[1] <= 1.0, _ORDER),
        ("ARGMAX TRAP: orange peaks at k = 2, with about 0.945",
         lambda: int(_pair(orange())[0]) == 2
                 and abs(_pair(orange())[1] - 0.9453) < 0.02, _ONE),
        ("blue, with two targets, peaks at k = 1 with certainty",
         lambda: int(_pair(blue())[0]) == 1
                 and abs(_pair(blue())[1] - 1.0) < 0.01, _TWO),
        ("yellow, another single target, also peaks at k = 2",
         lambda: int(_pair(yellow())[0]) == 2, _ONE),
        ("the returned k is never kmax here - if it always is, you are "
         "returning the last value rather than the best",
         lambda: not all(int(_pair(c())[0]) == 3
                         for c in (orange, blue, yellow)), _ARGMAX),
    ]
    _run(tests, "Exercise 37.5")


# ----------------------------------------------------------------------
def check37_6(multi_target_report):
    """Exercise 37.6 - one line per distinct color-code. Returns
    {color-code string: (targets, best k, best probability)}."""
    _SHAPE = ("return a dict keyed by three-character color-code strings, each "
              "value a triple (number of targets, best k, best probability)")
    _COUNT = ("the first entry is how many records carry that color-code: blue "
              "2, red 3, and one each for yellow, green and orange in Table II")
    _COVER = ("Table II uses five distinct color-codes, so the report has five "
              "entries - one per colour, not one per record")
    _MEASURED = ("red's best measured k is 3, not the 1 that floor(pi/4 theta) "
                 "predicts. This is not a bug: section 37.4.3 points out that "
                 "the rotation wraps past a full turn and comes back near the "
                 "top, reaching 0.990 at k = 3 against 0.844 at k = 1. If you "
                 "got 1 here, you computed the answer from the formula instead "
                 "of measuring it - which is the one thing this exercise asks "
                 "you not to do")
    _SINGLE = ("every single-target colour should agree: best k = 2, about 0.945")

    call = _memo_call(multi_target_report, TABLE_II, 6000, 3)

    def r():
        d = call()
        if not isinstance(d, dict):
            raise ValueError("expected a dict, got %s" % type(d).__name__)
        return {str(k): tuple(float(x) for x in v) for k, v in d.items()}

    tests = [
        ("returns five entries, one per distinct color-code",
         lambda: len(r()) == 5, _COVER),
        ("keys are the three-character color-codes in Table II",
         lambda: sorted(r()) == ["000", "001", "010", "011", "100"], _SHAPE),
        ("TARGET-COUNT TRAP: blue has 2 targets and red has 3",
         lambda: int(r()["000"][0]) == 2 and int(r()["011"][0]) == 3, _COUNT),
        ("blue's best is one iteration at probability 1.0",
         lambda: int(r()["000"][1]) == 1 and abs(r()["000"][2] - 1.0) < 0.01,
         _COUNT),
        ("MEASURED-NOT-PREDICTED TRAP: red's best measured k is 3, at about "
         "0.990",
         lambda: int(r()["011"][1]) == 3 and abs(r()["011"][2] - 0.9902) < 0.02,
         _MEASURED),
        ("the three single-target colors all peak at k = 2 near 0.945",
         lambda: all(int(r()[c][0]) == 1 and int(r()[c][1]) == 2
                     and abs(r()[c][2] - 0.9453) < 0.02
                     for c in ("001", "010", "100")), _SINGLE),
    ]
    _run(tests, "Exercise 37.6")
