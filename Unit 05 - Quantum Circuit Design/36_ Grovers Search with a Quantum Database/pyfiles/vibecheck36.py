"""
Auto-checkers ("the referee") for Vibe Coding 36 - Grover's Search with a
Quantum Database. Students run these to verify their AI-generated code. Each
checker prints pass/fail per test with hints, and never raises on student
mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs, so
they run on pure NumPy internally and never need qiskit or Aer themselves -
even though the student code they grade builds five-qubit circuits and runs
them on a local AerSimulator.

Shared conventions every exercise here follows:
  * Qubits 0 and 1 are the index register, 2 and 3 the database register, and
    4 the marking qubit. Qubit 0 is the LEFTMOST character of an index string.
  * `codes` is a list of four integers: codes[i] is the color-code stored at
    index i. It is always a permutation of 0,1,2,3 in these exercises.
  * Counts keys read x0 x1 (index) and, where the database is measured too,
    x0 x1 d0 d1. qiskit prints the HIGHEST-numbered clbit first, so getting
    this right means either measuring qubit 0 into clbit 1 and qubit 1 into
    clbit 0, or reversing the key afterwards.
  * get_counts() omits zero-count outcomes entirely - a missing key means zero,
    not an error.

Tolerances: every quantity these exercises measure is exactly 0, 0.25 or 1 by
construction, so they are graded tightly (within 0.01, or 0.02 for the 0.25
plateau in Exercise 36.5). Nothing here is genuinely statistical; a value in
between means the circuit is wrong, not that more shots are needed.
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
    share one (possibly expensive, shot-based) result without re-running the
    simulation - but a raising fn still raises on every access, so _run's
    per-test hint-and-continue path fires normally for each test."""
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
    """Normalize a single-number return to a plain float."""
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


def _counts(x):
    """Normalize a counts dict: string keys, int values, spaces stripped."""
    if not isinstance(x, dict):
        raise ValueError("expected a counts dict, got %s" % type(x).__name__)
    out = {}
    for k, v in x.items():
        key = k if isinstance(k, str) else format(int(k), "b")
        out[str(key).replace(" ", "")] = int(v)
    return out


def _frac(counts, key):
    """Fraction of shots on `key`, tolerating a missing zero-count key."""
    total = sum(counts.values())
    if total == 0:
        raise ValueError("counts dict is empty")
    return counts.get(key, 0) / total


def _bits(x, n=2):
    return format(int(x), f"0{n}b")


TABLE_I = [0b11, 0b10, 0b00, 0b01]      # red, orange, blue, green
SHUFFLED = [0b01, 0b11, 0b10, 0b00]
ALSO = [0b00, 0b01, 0b11, 0b10]


# ----------------------------------------------------------------------
def check36_1(grover_standard):
    """Exercise 36.1 - the textbook two-qubit search (section 36.2). Returns a
    counts dict over the two index qubits."""
    _SHAPE = ("return the counts dict straight from get_counts(), with two-"
              "character keys covering the index register only")
    _CERTAIN = ("with four records and one target the Grover operator runs once "
                "and lands on the answer with certainty - every single shot. A "
                "spread over several keys means the diffusion step is wrong; the "
                "usual cause is a missing Hadamard layer around the phase gate")
    _ORDER = ("the key came out reversed. qiskit prints the highest-numbered "
              "clbit FIRST, so measuring qubit 0 into clbit 0 gives you x1 x0. "
              "Measure qubit 0 into clbit 1 and qubit 1 into clbit 0 - or "
              "reverse the key with key[::-1]")
    _MARK = ("if the marking qubit is not put into |1> before its Hadamard it "
             "ends up in |+> instead of |->, the oracle's NOT gate stops "
             "producing a sign flip, and the result is uniform over all four "
             "indexes")

    calls = {t: _memo_call(grover_standard, t, 4000) for t in range(4)}

    def c(t):
        return _counts(calls[t]())

    tests = [
        ("returns a counts dict with two-character keys",
         lambda: all(len(k) == 2 for k in c(1)), _SHAPE),
        ("CERTAINTY TRAP: target 01 is found on every shot, not most of them",
         lambda: abs(_frac(c(1), "01") - 1.0) < 0.01, _CERTAIN),
        ("BIT-ORDER TRAP: target 01 reports 01, not 10",
         lambda: _frac(c(1), "01") > _frac(c(1), "10"), _ORDER),
        ("the asymmetric target 10 also reports 10",
         lambda: abs(_frac(c(2), "10") - 1.0) < 0.01, _ORDER),
        ("all four targets are found with certainty",
         lambda: all(abs(_frac(c(t), _bits(t)) - 1.0) < 0.01 for t in range(4)),
         _MARK),
        ("no probability is left anywhere else - exactly one key appears",
         lambda: all(len(c(t)) == 1 for t in range(4)), _CERTAIN),
    ]
    _run(tests, "Exercise 36.1")


# ----------------------------------------------------------------------
def check36_2(marking_qubit_check):
    """Exercise 36.2 - the marking qubit is unchanged (section 36.2.2).
    Returns (P(correct index), P(marking reads 1))."""
    _SHAPE = "return two floats: the index success rate and the marking-qubit rate"
    _BASIS = ("0.5 is what you get measuring |-> in the computational basis, "
              "which proves nothing at all - |+> and |-> both give 50/50. Apply "
              "a Hadamard to the marking qubit first: it sends |-> back to |1>, "
              "so a clean 1.0 is real evidence the qubit is where it started")
    _INDEX = ("the index register should still be found with certainty - adding "
              "a measurement of the marking qubit must not disturb it")
    _ORDER = ("return (index, marking) in that order")

    calls = {t: _memo_call(marking_qubit_check, t, 4000) for t in range(4)}

    tests = [
        ("returns two numbers",
         lambda: len(_pair(calls[1]())) == 2, _SHAPE),
        ("the index is still found with certainty",
         lambda: abs(_pair(calls[1]())[0] - 1.0) < 0.01, _INDEX),
        ("WRONG-BASIS TRAP: the marking qubit reads 1 every time, not half the "
         "time",
         lambda: abs(_pair(calls[1]())[1] - 1.0) < 0.01, _BASIS),
        ("both numbers are 1.0, and in the order (index, marking)",
         lambda: all(abs(v - 1.0) < 0.01 for v in _pair(calls[1]())), _ORDER),
        ("the same holds for every target index",
         lambda: all(abs(_pair(calls[t]())[0] - 1.0) < 0.01
                     and abs(_pair(calls[t]())[1] - 1.0) < 0.01 for t in range(4)),
         _BASIS),
    ]
    _run(tests, "Exercise 36.2")


# ----------------------------------------------------------------------
def check36_3(database_load):
    """Exercise 36.3 - the database circuit (section 36.3.1). Returns counts
    over four wires, keys reading x0 x1 d0 d1."""
    _SHAPE = ("return counts over all four measured wires, keys four characters "
              "long reading x0 x1 d0 d1")
    _PAIR = ("every key must pair an index with ITS OWN color-code. If the "
             "pairing is wrong the loads are firing on the wrong indexes - the "
             "usual cause is forgetting that a 0 bit needs an OPEN control, "
             "which means an X gate before AND after the ccx")
    _FOUR = ("exactly four keys should appear, one per record. More than four "
             "means some branch loaded two color-codes; fewer means a load did "
             "not fire at all")
    _UNIFORM = ("the four branches are equally likely - the Hadamards put an "
                "even superposition on the index register and the database "
                "circuit does not change any amplitude, only which wires carry "
                "which value")
    _EMPTY = ("the record whose color-code is 00 needs NO gate: the database "
              "register already starts in |00>. Writing one anyway flips it to "
              "something else")

    calls = {i: _memo_call(database_load, t, 8000)
             for i, t in enumerate((TABLE_I, SHUFFLED, ALSO))}
    tabs = (TABLE_I, SHUFFLED, ALSO)

    def keys(i):
        return _counts(calls[i]())

    def pairs_ok(i):
        return all(len(k) == 4 and int(k[2:], 2) == tabs[i][int(k[:2], 2)]
                   for k in keys(i))

    tests = [
        ("returns a counts dict with four-character keys",
         lambda: all(len(k) == 4 for k in keys(0)), _SHAPE),
        ("exactly four keys appear, one per record",
         lambda: len(keys(0)) == 4, _FOUR),
        ("PAIRING TRAP: every key pairs an index with its own color-code",
         lambda: pairs_ok(0), _PAIR),
        ("the four branches are near-uniform, each about 1/4",
         lambda: all(abs(v / sum(keys(0).values()) - 0.25) < 0.03
                     for v in keys(0).values()), _UNIFORM),
        ("EMPTY-LOAD TRAP: the record whose color-code is 00 comes back as 00",
         lambda: any(k[2:] == "00" for k in keys(0)), _EMPTY),
        ("the pairing survives two different shuffles of the same four codes",
         lambda: pairs_ok(1) and pairs_ok(2), _PAIR),
    ]
    _run(tests, "Exercise 36.3")


# ----------------------------------------------------------------------
def check36_4(quantum_database_search):
    """Exercise 36.4 - the full five-qubit algorithm (section 36.3). Returns a
    counts dict over the two index qubits."""
    _SHAPE = "return the counts dict over the two index qubits only"
    _CERTAIN = ("this circuit finds the answer with certainty, exactly as the "
                "textbook version did. Anything less means the oracle is not "
                "delivering a clean sign flip on one index")
    _UNIFORM = ("a flat 0.25 across all four indexes is the signature of a "
                "missing second database call: the sign is applied, but the "
                "database register is still entangled with the index register, "
                "so the diffusion step has nothing to interfere. See section "
                "36.3.3")
    _MARKWIRE = ("the marking gate's controls belong on the DATABASE qubits (2 "
                 "and 3), not on the index qubits. Putting them on the index "
                 "register rebuilds the very circularity this module exists to "
                 "remove - and marks the wrong record")
    _SHUFFLE = ("the answer must follow the data. If the same index comes back "
                "for a given color-code no matter how the records are shuffled, "
                "the circuit is not reading the database at all")

    cases = [(TABLE_I, 0b10), (TABLE_I, 0b00), (SHUFFLED, 0b10), (ALSO, 0b11)]
    calls = {i: _memo_call(quantum_database_search, t, c, 4000)
             for i, (t, c) in enumerate(cases)}

    def hit(i):
        tab, code = cases[i]
        return _frac(_counts(calls[i]()), _bits(tab.index(code)))

    tests = [
        ("returns a counts dict with two-character keys",
         lambda: all(len(k) == 2 for k in _counts(calls[0]())), _SHAPE),
        ("searching Table I for orange returns index 01 on every shot",
         lambda: abs(hit(0) - 1.0) < 0.01, _CERTAIN),
        ("UNCOMPUTE TRAP: the distribution is not flat - one index takes "
         "everything",
         lambda: len(_counts(calls[0]())) == 1, _UNIFORM),
        ("the color-code 00 works too, even though its load is the empty circuit",
         lambda: abs(hit(1) - 1.0) < 0.01, _MARKWIRE),
        ("SHUFFLE TRAP: reshuffling the records moves the answer with them",
         lambda: abs(hit(2) - 1.0) < 0.01
                 and TABLE_I.index(0b10) != SHUFFLED.index(0b10), _SHUFFLE),
        ("a third arrangement and a fourth color-code also come back correct",
         lambda: abs(hit(3) - 1.0) < 0.01, _SHUFFLE),
    ]
    _run(tests, "Exercise 36.4")


# ----------------------------------------------------------------------
def check36_5(uncompute_ablation):
    """Exercise 36.5 - uncomputation on and off (section 36.3.3). Returns
    (P(correct) with, P(correct) without)."""
    _SHAPE = "return two floats, in the order (with uncompute, without)"
    _WITH = "with the second database call the answer is certain: 1.0"
    _WITHOUT = ("without it the answer is exactly 0.25 - a uniform guess. If you "
                "got 1.0 for both, the second call is probably still in the "
                "circuit; check that the ablation branch really omits it")
    _ORDER = ("the first number is the WITH case and the second the WITHOUT "
              "case. Returning them the other way round makes the module's "
              "headline result read backwards")
    _NOTHALF = ("0.5 is not one of the possible answers here. If you see it, "
                "you are probably averaging the two runs together rather than "
                "reporting them separately")

    calls = {i: _memo_call(uncompute_ablation, t, c, 8000)
             for i, (t, c) in enumerate([(TABLE_I, 0b10), (SHUFFLED, 0b01),
                                         (ALSO, 0b00)])}

    tests = [
        ("returns two numbers",
         lambda: len(_pair(calls[0]())) == 2, _SHAPE),
        ("with uncomputation the answer is certain",
         lambda: abs(_pair(calls[0]())[0] - 1.0) < 0.01, _WITH),
        ("ABLATION TRAP: without it the answer is exactly 0.25, not merely worse",
         lambda: abs(_pair(calls[0]())[1] - 0.25) < 0.02, _WITHOUT),
        ("the two numbers are in the order (with, without)",
         lambda: _pair(calls[0]())[0] > _pair(calls[0]())[1], _ORDER),
        ("neither number is 0.5",
         lambda: all(abs(v - 0.5) > 0.05 for v in _pair(calls[0]())), _NOTHALF),
        ("the same 1.0 / 0.25 split appears for two other databases",
         lambda: all(abs(_pair(calls[i]())[0] - 1.0) < 0.01
                     and abs(_pair(calls[i]())[1] - 0.25) < 0.02
                     for i in (1, 2)), _WITHOUT),
    ]
    _run(tests, "Exercise 36.5")


# ----------------------------------------------------------------------
def check36_6(search_all):
    """Exercise 36.6 - search the same database for every color-code it holds.
    Returns {color-code string: recovered index string}."""
    _SHAPE = ("return a dict whose keys are the four two-character color-code "
              "strings and whose values are the two-character index strings")
    _DIR = ("the mapping runs color-code -> index. The other direction is the "
            "easy lookup the module opened with; inverting it here means you "
            "have reported the question as the answer")
    _CORRECT = ("each recovered index must be the one whose record actually "
                "holds that color-code. Check the mapping against `codes` by "
                "hand for one entry if this fails")
    _COVER = ("all four color-codes should appear as keys, each exactly once")
    _SHUFFLE = ("run it on a reshuffled database and the answers must move. If "
                "they do not, something in the construction is keyed on the "
                "index rather than on the color-code")

    calls = {i: _memo_call(search_all, t, 2000)
             for i, t in enumerate((TABLE_I, SHUFFLED, ALSO))}
    tabs = (TABLE_I, SHUFFLED, ALSO)

    def d(i):
        r = calls[i]()
        if not isinstance(r, dict):
            raise ValueError("expected a dict, got %s" % type(r).__name__)
        return {str(a): str(b) for a, b in r.items()}

    def correct(i):
        return all(tabs[i][int(v, 2)] == int(k, 2) for k, v in d(i).items())

    tests = [
        ("returns a dict of four entries",
         lambda: len(d(0)) == 4, _SHAPE),
        ("keys and values are two-character binary strings",
         lambda: all(len(k) == 2 and len(v) == 2 and set(k + v) <= {"0", "1"}
                     for k, v in d(0).items()), _SHAPE),
        ("DIRECTION TRAP: keys are color-codes and values are indexes",
         lambda: sorted(d(0)) == ["00", "01", "10", "11"] and correct(0), _DIR),
        ("every recovered index really holds that color-code",
         lambda: correct(0), _CORRECT),
        ("all four color-codes are covered",
         lambda: sorted(d(0)) == ["00", "01", "10", "11"], _COVER),
        ("SHUFFLE TRAP: two other arrangements also come back correct, with "
         "different answers",
         lambda: correct(1) and correct(2) and d(1) != d(0), _SHUFFLE),
    ]
    _run(tests, "Exercise 36.6")
