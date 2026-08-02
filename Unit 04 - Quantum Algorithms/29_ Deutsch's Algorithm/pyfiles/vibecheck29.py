"""
Auto-checkers ("the referee") for Vibe Coding 29 - Deutsch's Algorithm.
Students run these to verify their AI-generated code. Each checker prints
pass/fail per test with hints, never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and
outputs, so they run on pure NumPy internally and never need qiskit or Aer
themselves - even though the student code they grade builds two-qubit
oracle circuits, runs them shot by shot on a local AerSimulator, and (in
Exercise 29.3 only) reads amplitudes off a statevector simulation because
no measurement can reveal a phase.

Graded functions return a counts dict (string keys, integer values,
zero-count outcomes ABSENT exactly as get_counts() leaves them), a plain
float, a 2-tuple of signs, or a dict keyed by function name. Normalization
below copes with all of that plus None, wrong shapes, numeric strings,
numpy scalars and student functions that raise outright - every test runs
inside `_run`'s try/except, and `_memo_call` runs each student function
once per argument set.

Shared conventions this module's exercises all follow:
  * The four one-bit functions are DEUTSCH_FUNCS = {'f0': (0, 0),
    'f1': (0, 1), 'f2': (1, 0), 'f3': (1, 1)}, each given as
    (f(0), f(1)); f0 and f3 are constant, f1 and f2 are balanced.
  * The oracle is B_f |a>|b> = |a>|b XOR f(a)>, qubit 0 = the input
    register a, qubit 1 = the target register b.
  * Deutsch's circuit starts from |0>|1> (so x(1) before the Hadamards),
    applies h to both, calls B_f ONCE, applies h to qubit 0, and measures
    qubit 0 only.
  * qiskit's counts key prints the HIGHEST-numbered clbit first; exercises
    reporting a two-bit pair must reverse the key (key[::-1]).

Global phase is not physical, so Exercise 29.3's two kickback signs are
graded on their RELATIVE sign - the quantity Deutsch's algorithm actually
extracts - and accepted with either overall sign.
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
    """Call fn(*args) exactly once and cache the outcome, so several tests
    can share one (possibly expensive, shot-based) result without
    re-running the simulation, but a raising fn still raises on every
    access, so _run's per-test hint-and-continue path fires normally for
    each test that touches it."""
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
    """Normalize a single-number return to a plain float. Tolerates ints,
    numpy scalars, 0-d/1-element arrays and numeric strings alike."""
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size != 1:
        raise ValueError(f"expected a single number, got shape {arr.shape}")
    return float(arr[0])


def _pair(x):
    """Normalize a 2-tuple/list/array return to two plain floats."""
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size != 2:
        raise ValueError(f"expected 2 values, got shape {arr.shape}")
    return float(arr[0]), float(arr[1])


def _quad(x):
    """Normalize a 4-tuple/list/array return to four plain floats."""
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size != 4:
        raise ValueError(f"expected 4 values, got shape {arr.shape}")
    return tuple(float(v) for v in arr)

DEUTSCH_FUNCS = {"f0": (0, 0), "f1": (0, 1), "f2": (1, 0), "f3": (1, 1)}
_CONSTANT = ("f0", "f3")
_BALANCED = ("f1", "f2")


def _counts(x):
    """Normalize a counts-dict return: string keys, integer values."""
    if not isinstance(x, dict):
        raise ValueError(f"expected a counts dict, got {type(x).__name__}")
    out = {}
    for k, v in x.items():
        key = k if isinstance(k, str) else format(int(k), "b")
        out[str(key).replace(" ", "")] = int(v)
    return out


def _frac(counts, key):
    total = sum(counts.values())
    if total == 0:
        raise ValueError("counts dict is empty - did you return the counts?")
    return counts.get(key, 0) / total


def _bitdict(x):
    """Normalize a {function name -> measured bit} dict to plain ints."""
    if not isinstance(x, dict):
        raise ValueError(f"expected a dict keyed by function name, "
                         f"got {type(x).__name__}")
    return {str(k): int(_scalar(v)) for k, v in x.items()}


# ----------------------------------------------------------------------
def check29_1(oracle_truth_table):
    """Exercise 29.1 - build B_f as a circuit and read its truth table off
    the simulator (section 29.2). Returns {'ab': 'a(b XOR f(a))'}."""
    _SHAPEHINT = ("return a dict with all four inputs '00' '01' '10' '11' "
                  "as keys, each mapped to the two-character output "
                  "string the circuit produced")
    _INPUTHINT = ("the input register must come back UNCHANGED - B_f "
                  "never touches qubit 0, it only XORs f(a) into qubit 1. "
                  "If the first character of your output differs from the "
                  "first character of the input, the two wires are swapped")
    _REVERSEHINT = ("qiskit's counts key prints the HIGHEST-numbered clbit "
                    "FIRST, so the raw key reads 'c1c0'. Reverse it with "
                    "key[::-1] so the string reads 'ab' with the input "
                    "register first")
    _XORHINT = ("the target is b XOR f(a), not f(a) - when b = 1 the "
                "output bit is FLIPPED relative to the b = 0 case. "
                "Overwriting the target with f(a) instead of XOR-ing into "
                "it is the classic mistake, and it is exactly the "
                "non-invertible gate section 29.2 rules out")

    calls = {name: _memo_call(oracle_truth_table, name) for name in DEUTSCH_FUNCS}

    def table(name):
        t = calls[name]()
        if not isinstance(t, dict):
            raise ValueError(f"expected a dict, got {type(t).__name__}")
        return {str(k): str(v) for k, v in t.items()}

    def correct(name):
        f = DEUTSCH_FUNCS[name]
        for a in (0, 1):
            for b in (0, 1):
                if table(name).get(f"{a}{b}") != f"{a}{b ^ f[a]}":
                    return False
        return True

    tests = [
        ("returns a dict covering all four basis inputs",
         lambda: all(k in table("f1") for k in ("00", "01", "10", "11")),
         _SHAPEHINT),
        ("INPUT-PRESERVED TRAP: the first bit of every output equals the "
         "first bit of its input - B_f leaves the input register alone",
         lambda: all(table(n)[k][0] == k[0]
                     for n in DEUTSCH_FUNCS for k in ("00", "01", "10", "11")),
         _INPUTHINT),
        ("f0 (constant 0) is the identity - it changes nothing at all",
         lambda: correct("f0"), _XORHINT),
        ("f1 (balanced) matches |a>|b XOR f(a)> on all four inputs",
         lambda: correct("f1"), _REVERSEHINT),
        ("XOR TRAP: f2 matches on all four inputs - including b = 1, "
         "where the target must be FLIPPED, not overwritten with f(a)",
         lambda: correct("f2"), _XORHINT),
        ("f3 (constant 1) flips the target on both inputs",
         lambda: correct("f3"), _XORHINT),
    ]
    _run(tests, "Exercise 29.1")


# ----------------------------------------------------------------------
def check29_2(oracle_is_reversible):
    """Exercise 29.2 - applying B_f twice is the identity (section 29.2),
    which is why the oracle is a legal unitary. Exhaustive over the four
    basis inputs, `shots` shots each. Returns a fraction."""
    _SHAPEHINT = ("return a single float: the fraction of shots on which "
                  "applying B_f twice reproduced the original basis input, "
                  "pooled over all four inputs")
    _EXACTHINT = ("b XOR f(a) XOR f(a) = b for every a and b, so this is "
                  "exactly 1.0 by algebra, not a statistical trend. "
                  "Anything below 1 means the second application is not "
                  "the same oracle as the first, or a measurement is "
                  "sitting between the two and collapsing the state")
    _ONCEHINT = ("a fraction near 0.5 (or 0.0 for f3) usually means B_f is "
                 "being applied only ONCE - count your applications. With a "
                 "single application f0 scores 1.0, f1 and f2 score 0.5, "
                 "and f3 scores 0.0, because each flips the target on a "
                 "different number of the two a-branches")
    _SLOWHINT = ("if this cell is taking minutes rather than a second, you "
                 "have transpile/run inside a per-shot Python loop. There "
                 "are only FOUR basis inputs: build four circuits and pass "
                 "shots=shots to each, rather than running one circuit per "
                 "shot")

    calls = {name: _memo_call(oracle_is_reversible, name, 4000)
             for name in DEUTSCH_FUNCS}

    tests = [
        ("returns a single number",
         lambda: isinstance(_scalar(calls["f1"]()), float), _SHAPEHINT),
        ("the fraction is a valid probability in [0, 1]",
         lambda: all(0.0 <= _scalar(calls[n]()) <= 1.0 for n in DEUTSCH_FUNCS),
         _SHAPEHINT),
        ("f0: applying the oracle twice restores the input on every shot",
         lambda: _scalar(calls["f0"]()) > 0.999, _EXACTHINT),
        ("APPLIED-ONCE TRAP: f1 restores the input on every shot, not "
         "merely half of them",
         lambda: _scalar(calls["f1"]()) > 0.999, _ONCEHINT),
        ("f2 restores the input on every shot",
         lambda: _scalar(calls["f2"]()) > 0.999, _SLOWHINT),
        ("f3 restores the input on every shot - B_f is its own inverse for "
         "ALL four functions, which is what makes it unitary",
         lambda: _scalar(calls["f3"]()) > 0.999, _EXACTHINT),
    ]
    _run(tests, "Exercise 29.2")


# ----------------------------------------------------------------------
def check29_3(phase_kickback_signs):
    """Exercise 29.3 - phase kickback (section 29.3.1): with the target in
    |->, B_f stamps (-1)^f(a) onto each branch of the control. Returns
    (s0, s1), graded up to a common overall sign."""
    _SHAPEHINT = ("return a 2-tuple (s0, s1) of the two branch signs, "
                  "each +1.0 or -1.0")
    _MEASUREHINT = ("returning (1, 1) for every function means the signs "
                    "were lost - a measurement can NEVER reveal a phase, "
                    "which is exactly why this one exercise reads "
                    "amplitudes off a statevector simulation instead of "
                    "counting shots")
    _MINUSHINT = ("the target must be prepared in |-> = (|0> - |1>)/sqrt2 "
                  "for the kickback to happen at all. With the target in "
                  "|0> or |+> the oracle leaves no sign behind and every "
                  "function looks constant - that is the finale, Exercise "
                  "29.6, and it should NOT be happening here")
    _RELHINT = ("what matters physically is the RELATIVE sign s0*s1, "
                "which equals (-1)^(f(0) XOR f(1)): +1 for the constant "
                "functions and -1 for the balanced ones. An overall sign "
                "on both is just a global phase and is accepted either way")

    calls = {name: _memo_call(phase_kickback_signs, name) for name in DEUTSCH_FUNCS}

    def rel(name):
        s0, s1 = _pair(calls[name]())
        return s0 * s1

    tests = [
        ("returns two numbers",
         lambda: len(_pair(calls["f1"]())) == 2, _SHAPEHINT),
        ("both signs are +1 or -1 for every function",
         lambda: all(abs(abs(v) - 1.0) < 1e-6
                     for n in DEUTSCH_FUNCS for v in _pair(calls[n]())),
         _SHAPEHINT),
        ("PHASE-LOST TRAP: the four functions do NOT all return the same "
         "pair of signs - if they do, the phases were measured away",
         lambda: len({tuple(round(v, 6) for v in _pair(calls[n]()))
                      for n in DEUTSCH_FUNCS}) > 1, _MEASUREHINT),
        ("the constant functions f0 and f3 have relative sign +1 - both "
         "branches picked up the SAME sign",
         lambda: all(rel(n) > 0.999 for n in _CONSTANT), _RELHINT),
        ("the balanced functions f1 and f2 have relative sign -1 - the "
         "two branches disagree, and that disagreement is the answer",
         lambda: all(rel(n) < -0.999 for n in _BALANCED), _MINUSHINT),
        ("the relative sign separates constant from balanced for all four "
         "functions at once",
         lambda: all(rel(n) > 0 for n in _CONSTANT)
                 and all(rel(n) < 0 for n in _BALANCED), _RELHINT),
    ]
    _run(tests, "Exercise 29.3")


# ----------------------------------------------------------------------
def check29_4(deutsch_run):
    """Exercise 29.4 - the full five-step circuit (section 29.3), one
    oracle call, measuring the top qubit only. Returns a counts dict."""
    _SHAPEHINT = ("return the counts dict for the TOP qubit only - one "
                  "clbit, so the keys are '0' and '1'")
    _FINALHHINT = ("a 50/50 split means the final h(0) is missing. "
                   "Without it the answer is still sitting in the phases, "
                   "where no measurement can see it - the last Hadamard is "
                   "what converts that phase difference into a bit")
    _XHINT = ("the target register must start in |1> (an x(1) before the "
              "Hadamards) so that h turns it into |->. Starting it in |0> "
              "kills the kickback and makes every function read 0")
    _DETHINT = ("Deutsch's algorithm is exact - all the probability sits "
                "on a single outcome, with no spread at all")

    calls = {name: _memo_call(deutsch_run, name, 20000) for name in DEUTSCH_FUNCS}

    def reads(name):
        expected = str(DEUTSCH_FUNCS[name][0] ^ DEUTSCH_FUNCS[name][1])
        return _frac(_counts(calls[name]()), expected) > 0.99

    tests = [
        ("returns a counts dict over a single measured qubit",
         lambda: set(_counts(calls["f1"]())) <= {"0", "1"}, _SHAPEHINT),
        ("f0 (constant) reads 0 on essentially every shot",
         lambda: reads("f0"), _XHINT),
        ("f1 (balanced) reads 1 on essentially every shot",
         lambda: reads("f1"), _FINALHHINT),
        ("COIN-FLIP TRAP: f2 gives a single deterministic answer, not a "
         "50/50 split - one oracle call settles it with certainty",
         lambda: reads("f2") and len(_counts(calls["f2"]())) == 1, _FINALHHINT),
        ("f3 (constant) reads 0 on essentially every shot",
         lambda: reads("f3"), _XHINT),
        ("every one of the four functions produces exactly ONE outcome - "
         "the algorithm never has to guess",
         lambda: all(len(_counts(calls[n]())) == 1 for n in DEUTSCH_FUNCS),
         _DETHINT),
    ]
    _run(tests, "Exercise 29.4")


# ----------------------------------------------------------------------
def check29_5(classify_all):
    """Exercise 29.5 - classify all four functions with one oracle call
    each (section 29.3) and report the verdict. Returns
    {name: 'constant' | 'balanced'}."""
    _SHAPEHINT = ("return a dict keyed by the four function names, each "
                  "mapped to the string 'constant' or 'balanced'")
    _INVERTHINT = ("the measured bit is f(0) XOR f(1): 0 means the two "
                   "outputs AGREE, so the function is constant; 1 means "
                   "they differ, so it is balanced. Reading 0 as "
                   "'balanced' inverts every verdict")

    call = _memo_call(classify_all, 20000)

    def verdicts():
        r = call()
        if not isinstance(r, dict):
            raise ValueError(f"expected a dict, got {type(r).__name__}")
        return {str(k): str(v).strip().lower() for k, v in r.items()}

    tests = [
        ("returns a dict covering all four functions",
         lambda: all(n in verdicts() for n in DEUTSCH_FUNCS), _SHAPEHINT),
        ("every value is the string 'constant' or 'balanced'",
         lambda: all(v in ("constant", "balanced") for v in verdicts().values()),
         _SHAPEHINT),
        ("f0 is classified constant",
         lambda: verdicts()["f0"] == "constant", _INVERTHINT),
        ("INVERTED-VERDICT TRAP: f1 is classified balanced, not constant",
         lambda: verdicts()["f1"] == "balanced", _INVERTHINT),
        ("f2 is classified balanced",
         lambda: verdicts()["f2"] == "balanced", _INVERTHINT),
        ("f3 is classified constant - two constant, two balanced, exactly "
         "as section 29.1's table says",
         lambda: verdicts()["f3"] == "constant", _INVERTHINT),
    ]
    _run(tests, "Exercise 29.5")


# ----------------------------------------------------------------------
def check29_6(deutsch_broken_target):
    """Exercise 29.6 (finale) - break the kickback by starting the target
    in |0> instead of |1> (section 29.3.1) and watch the algorithm quietly
    answer 'constant' every time. Returns {name: measured bit}."""
    _SHAPEHINT = ("return a dict keyed by the four function names, each "
                  "mapped to the measured top-qubit bit (0 or 1)")
    _STILLWORKSHINT = ("if the balanced functions still read 1, the "
                       "target is still being prepared in |-> somewhere - "
                       "this exercise REMOVES the x(1), so the target "
                       "starts |0> and h makes it |+>, not |->")
    _WHYHINT = ("with the target in |+>, X|+> = |+>: the oracle's flip "
                "does nothing observable, no sign is kicked back, and the "
                "control stays in |+>. The final Hadamard then returns it "
                "to |0> for EVERY function - so the circuit reports "
                "'constant' whatever is in the box, and is silently wrong "
                "on exactly the balanced half")

    call = _memo_call(deutsch_broken_target, 20000)

    tests = [
        ("returns a dict covering all four functions",
         lambda: all(n in _bitdict(call()) for n in DEUTSCH_FUNCS), _SHAPEHINT),
        ("every returned value is a bit, 0 or 1",
         lambda: all(v in (0, 1) for v in _bitdict(call()).values()), _SHAPEHINT),
        ("the constant functions still read 0 - they were never the "
         "problem",
         lambda: all(_bitdict(call())[n] == 0 for n in _CONSTANT), _WHYHINT),
        ("STILL-WORKS TRAP: f1 now reads 0 instead of 1 - the broken "
         "circuit misclassifies it as constant",
         lambda: _bitdict(call())["f1"] == 0, _STILLWORKSHINT),
        ("f2 also now reads 0 - the second balanced function is "
         "misclassified too",
         lambda: _bitdict(call())["f2"] == 0, _STILLWORKSHINT),
        ("ALL FOUR functions read 0 - the broken circuit is not merely "
         "noisy, it is confidently and consistently wrong",
         lambda: all(v == 0 for v in _bitdict(call()).values()), _WHYHINT),
    ]
    _run(tests, "Exercise 29.6")
