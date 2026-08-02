"""
Auto-checkers ("the referee") for Vibe Coding 38 - Designing Deutsch's
Algorithm. Students run these to verify their AI-generated code. Each checker
prints pass/fail per test with hints, and never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs, so
they run on pure NumPy internally and never need qiskit or Aer themselves -
even though the student code they grade builds two-qubit circuits and runs them
on a local AerSimulator.

Shared conventions every exercise here follows:
  * Two wires. Qubit 0 is the TOP wire (the input x); qubit 1 is the BOTTOM
    wire (the ancilla y that U_f writes onto). This matches the book's
    |x, y> ordering throughout module 38 (section 38.2.3).
  * `name` is one of "constant-0", "identity", "negation", "constant-1", and
    FUNCTIONS[name] = (f(0), f(1)).
  * Counts keys read TOP then BOTTOM. qiskit prints the HIGHEST-numbered clbit
    first, so getting this right means measuring qubit 0 into clbit 1 and
    qubit 1 into clbit 0 - or reversing the key afterwards (section 38.2.3).
  * Statevector amplitudes are indexed with qubit 0 as the LEAST significant
    bit, so |top=x, bottom=y> sits at index 2*y + x.
  * get_counts() omits zero-count outcomes entirely - a missing key means zero,
    not an error.

Tolerances: most quantities here are exactly 0, 0.5 or 1 by construction.
Deterministic outcomes are graded within 0.01; the 0.5 coin-flip plateau that
attempt 1, attempt 2 and the broken variants all produce is graded within 0.02
at the shot counts these checkers request. A value in between means the circuit
is wrong, not that more shots are needed.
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


def _triple(x):
    """Normalize a 3-tuple/list/array return to three plain floats. (Same shape
    discipline as _pair; Exercise 38.5 returns three numbers.)"""
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size != 3:
        raise ValueError(f"expected 3 values, got shape {arr.shape}")
    return float(arr[0]), float(arr[1]), float(arr[2])


# The four functions from {0,1} to {0,1}, as (f(0), f(1)) -- section 38.1.
FUNCTIONS = {
    "constant-0": (0, 0),
    "identity":   (0, 1),
    "negation":   (1, 0),
    "constant-1": (1, 1),
}
FUNC_ORDER = ["constant-0", "identity", "negation", "constant-1"]
CONSTANT = ["constant-0", "constant-1"]
BALANCED = ["identity", "negation"]
INPUTS = [(x, y) for x in (0, 1) for y in (0, 1)]


def _f(name, x):
    return FUNCTIONS[name][x]


def _is_constant(name):
    return FUNCTIONS[name][0] == FUNCTIONS[name][1]


# ----------------------------------------------------------------------
def check38_1(uf_once, uf_twice):
    """Exercise 38.1 - build U_f for all four functions (section 38.2.3) and
    confirm U_f U_f = I (section 38.2.4). uf_once returns the counts after one
    application, uf_twice the counts after two; keys read top then bottom."""
    _SHAPE = ("return the counts dict straight from get_counts(), with two-"
              "character keys reading the TOP wire then the BOTTOM wire")
    _XOR = ("U_f |x, y> = |x, y XOR f(x)> (equation 6.6). The top wire comes "
            "back untouched and only the bottom wire changes, and it changes by "
            "XOR - not by assignment. Writing f(x) onto the bottom wire with a "
            "plain X gate is right only when y happened to be 0")
    _ORDER = ("the key came out reversed. qiskit prints the highest-numbered "
              "clbit FIRST, so measuring qubit 0 into clbit 0 gives you "
              "bottom-then-top. Measure qubit 0 into clbit 1 and qubit 1 into "
              "clbit 0 - or reverse the key with key[::-1]")
    _OPEN = ("negation is a controlled-NOT with an OPEN control: it fires when "
             "the top wire reads 0 (section 38.2.3). Build it as x(0), cx(0,1), "
             "x(0). Forgetting the SECOND x(0) leaves the top wire flipped, so "
             "the input you get back is wrong even though the bottom wire looks "
             "right")
    _EMPTY = ("constant-0 is the EMPTY circuit - no gates at all. XOR-ing 0 "
              "into a wire is doing nothing to it (section 38.2.3). An X gate "
              "here builds constant-1 instead")
    _SELF = ("U_f is its own inverse because a XOR a = 0 (equation 6.8), so two "
             "copies back to back must return the original |x, y> exactly. If "
             "the second copy is not identical to the first - a stray gate, a "
             "missing closing X - the input does not come back")

    once = {(n, x, y): _memo_call(uf_once, n, x, y, 400)
            for n in FUNC_ORDER for (x, y) in INPUTS}
    twice = {(n, x, y): _memo_call(uf_twice, n, x, y, 400)
             for n in FUNC_ORDER for (x, y) in INPUTS}

    def want_once(n, x, y):
        return f"{x}{y ^ _f(n, x)}"

    def hit1(n, x, y):
        return _frac(_counts(once[(n, x, y)]()), want_once(n, x, y))

    def hit2(n, x, y):
        return _frac(_counts(twice[(n, x, y)]()), f"{x}{y}")

    tests = [
        ("returns a counts dict with two-character keys",
         lambda: all(len(k) == 2 for k in _counts(once[("identity", 0, 0)]())),
         _SHAPE),
        ("identity on |1,0> writes f(1) = 1 onto the bottom wire: key 11",
         lambda: abs(hit1("identity", 1, 0) - 1.0) < 0.01, _XOR),
        ("BIT-ORDER TRAP: constant-0 on |1,0> comes back 10 (top first), not 01",
         lambda: abs(hit1("constant-0", 1, 0) - 1.0) < 0.01, _ORDER),
        ("EMPTY-CIRCUIT TRAP: constant-0 leaves all four inputs untouched",
         lambda: all(abs(hit1("constant-0", x, y) - 1.0) < 0.01
                     for (x, y) in INPUTS), _EMPTY),
        ("OPEN-CONTROL TRAP: negation flips the bottom wire when the top reads 0",
         lambda: abs(hit1("negation", 0, 0) - 1.0) < 0.01
                 and abs(hit1("negation", 1, 0) - 1.0) < 0.01, _OPEN),
        ("all four functions write y XOR f(x) for all four inputs",
         lambda: all(abs(hit1(n, x, y) - 1.0) < 0.01
                     for n in FUNC_ORDER for (x, y) in INPUTS), _XOR),
        ("SELF-INVERSE TRAP: two copies of U_f return the input, every function, "
         "every input",
         lambda: all(abs(hit2(n, x, y) - 1.0) < 0.01
                     for n in FUNC_ORDER for (x, y) in INPUTS), _SELF),
        ("the doubled circuit is deterministic - exactly one key appears",
         lambda: all(len(_counts(twice[(n, 0, 1)]())) == 1 for n in FUNC_ORDER),
         _SELF),
    ]
    _run(tests, "Exercise 38.1")


# ----------------------------------------------------------------------
def check38_2(attempt1_counts):
    """Exercise 38.2 - attempt 1, the obvious circuit (section 38.3). H on the
    top wire, |0> on the bottom, U_f, measure both. Returns a counts dict whose
    keys read top then bottom."""
    _SHAPE = ("return the counts dict over both wires, keys two characters long "
              "reading TOP then BOTTOM")
    _COIN = ("the top wire is a fair coin for every one of the four functions - "
             "that is the entire result of section 38.3.2. If it is not 50/50 "
             "the Hadamard on the top wire is missing, or U_f is acting on the "
             "wrong wire")
    _PAIR = ("with the bottom wire starting in |0>, U_f writes f(x) straight "
             "onto it, so |phi_2> = (|0,f(0)> + |1,f(1)>)/sqrt(2), equation "
             "(6.18). Each key must pair an input with ITS OWN function value")
    _ORDER = ("the keys came out reversed. constant-1 sends both inputs to 1, so "
              "the BOTTOM character is 1 in both keys: 01 and 11. Getting 10 and "
              "11 means the key reads bottom-then-top - measure qubit 0 into "
              "clbit 1 and qubit 1 into clbit 0")
    _TWO = ("exactly two keys should appear. One key means the Hadamard on the "
            "top wire never ran; four keys means something is randomising the "
            "bottom wire as well")
    _SAME = ("the four functions must produce the SAME top-wire distribution. If "
             "yours differ, you have accidentally built a circuit that is not "
             "attempt 1 - and attempt 1's whole point is that it decides nothing")

    calls = {n: _memo_call(attempt1_counts, n, 20000) for n in FUNC_ORDER}

    def c(n):
        return _counts(calls[n]())

    def top0(n):
        return sum(v for k, v in c(n).items() if k[0] == "0") / sum(c(n).values())

    def want_keys(n):
        return sorted({f"{x}{_f(n, x)}" for x in (0, 1)})

    tests = [
        ("returns a counts dict with two-character keys",
         lambda: all(len(k) == 2 for k in c("identity")), _SHAPE),
        ("exactly two keys appear, for every function",
         lambda: all(len(c(n)) == 2 for n in FUNC_ORDER), _TWO),
        ("FIFTY-FIFTY: the top wire reads 0 half the time, for every function",
         lambda: all(abs(top0(n) - 0.5) < 0.02 for n in FUNC_ORDER), _COIN),
        ("the joint keys pair each input with its own function value",
         lambda: all(sorted(c(n)) == want_keys(n) for n in FUNC_ORDER), _PAIR),
        ("BIT-ORDER TRAP: constant-1 gives keys 01 and 11, not 10 and 11",
         lambda: sorted(c("constant-1")) == ["01", "11"], _ORDER),
        ("negation gives 01 and 10 - the two off-diagonal keys",
         lambda: sorted(c("negation")) == ["01", "10"], _PAIR),
        ("the top-wire distribution is identical across all four functions, so "
         "no shot count can separate them",
         lambda: max(abs(top0(a) - top0(b)) for a in FUNC_ORDER
                     for b in FUNC_ORDER) < 0.03, _SAME),
    ]
    _run(tests, "Exercise 38.2")


# ----------------------------------------------------------------------
def check38_3(attempt2_kickback):
    """Exercise 38.3 - attempt 2 and phase kickback (section 38.4). Returns
    (sign, P(top reads 1), P(bottom reads 1)) for a definite top input x."""
    _SHAPE = ("return three numbers: the sign read off the statevector, then "
              "P(top reads 1) and P(bottom reads 1) from a shot-based run")
    _SIGN = ("equation (6.27) says |phi_2> = (-1)^f(x) |x>|->. For negation, "
             "f(0) = 1, so the sign at x = 0 must be -1. Read the REAL part of "
             "the amplitude of |top=x, bottom=0> and take its sign")
    _SQUARE = ("a probability can never be negative, and neither can |amp|^2. If "
               "every sign comes back +1 you have squared the amplitude (or "
               "read a probability) somewhere - and squaring is exactly the "
               "operation that destroys the phase you are trying to see")
    _INDEX = ("qiskit indexes statevector amplitudes with qubit 0 as the LEAST "
              "significant bit, so |top=x, bottom=y> is at index 2*y + x. Using "
              "2*x + y instead reads an amplitude that is exactly zero here, and "
              "np.sign(0) is 0")
    _TOP = ("the top wire still reads x with certainty - U_f hands |x> back "
            "untouched (section 38.4.2). If this is not 0 or 1 exactly, you have "
            "put a Hadamard on the top wire, which is attempt 1's move, not "
            "attempt 2's")
    _BOT = ("the bottom wire is in |->, so it is a fair coin - before U_f and "
            "after it. |-> is an eigenvector of the XOR, which is why nothing "
            "about it changes")
    _BLIND = ("attempt 2's measurement statistics are the same for all four "
              "functions: a global phase is invisible to the Born rule "
              "(section 38.4.2). If yours differ, the circuit is not attempt 2")

    calls = {(n, x): _memo_call(attempt2_kickback, n, x, 20000)
             for n in FUNC_ORDER for x in (0, 1)}

    def sign(n, x):
        return _triple(calls[(n, x)]())[0]

    def ptop(n, x):
        return _triple(calls[(n, x)]())[1]

    def pbot(n, x):
        return _triple(calls[(n, x)]())[2]

    tests = [
        ("returns three numbers",
         lambda: len(_triple(calls[("identity", 0)]())) == 3, _SHAPE),
        ("KICKBACK: the sign is (-1)^f(x) for all four functions at x = 0",
         lambda: all(abs(sign(n, 0) - (-1) ** _f(n, 0)) < 0.01
                     for n in FUNC_ORDER), _SIGN),
        ("AMPLITUDE-VS-PROBABILITY TRAP: negation at x = 0 gives -1, not +1",
         lambda: abs(sign("negation", 0) + 1.0) < 0.01, _SQUARE),
        ("STATEVECTOR-INDEX TRAP: the sign at x = 1 also matches (-1)^f(1)",
         lambda: all(abs(sign(n, 1) - (-1) ** _f(n, 1)) < 0.01
                     for n in FUNC_ORDER), _INDEX),
        ("the top wire reads x with certainty, for every function",
         lambda: all(abs(ptop(n, x) - x) < 0.01
                     for n in FUNC_ORDER for x in (0, 1)), _TOP),
        ("the bottom wire is a fair coin, for every function",
         lambda: all(abs(pbot(n, x) - 0.5) < 0.02
                     for n in FUNC_ORDER for x in (0, 1)), _BOT),
        ("INVISIBLE-PHASE TRAP: the statistics are identical for all four "
         "functions even though the signs are not",
         lambda: max(abs(pbot(a, 0) - pbot(b, 0)) for a in FUNC_ORDER
                     for b in FUNC_ORDER) < 0.03
                 and len({sign(n, 0) for n in FUNC_ORDER}) == 2, _BLIND),
    ]
    _run(tests, "Exercise 38.3")


# ----------------------------------------------------------------------
def check38_4(deutsch):
    """Exercise 38.4 - the real circuit (section 38.5). Returns P(the top wire
    reads 0): 1.0 for a constant function, 0.0 for a balanced one."""
    _SHAPE = "return a single float, the probability that the TOP wire reads 0"
    _CERTAIN = ("Deutsch's algorithm is certain, not likely (section 38.8). "
                "Every amplitude that should cancel cancels exactly, so the "
                "answer is 1.0 or 0.0 - anything in between means a gate is in "
                "the wrong place")
    _COIN = ("a flat 0.5 is the signature of either the missing final Hadamard "
             "(section 38.7.1) or a measurement on the bottom wire "
             "(section 38.7.3). Both leave the answer sitting in a relative sign "
             "that the computational-basis measurement then throws away")
    _ANCILLA = ("everything reported constant is the |0>-ancilla bug of section "
                "38.7.2: with the bottom wire starting in |0> the Hadamard makes "
                "|+>, U_f becomes the identity, and the circuit answers "
                "'constant' for all four functions - right on half of them, "
                "silently wrong on the other half. Put an X on qubit 1 before "
                "its Hadamard")
    _INVERT = ("P(top = 0) = 1 means CONSTANT and P(top = 0) = 0 means BALANCED "
               "(equation 6.40). Getting the two backwards usually means the "
               "verdict was read off P(top = 1)")

    calls = {n: _memo_call(deutsch, n, 4000) for n in FUNC_ORDER}

    def p(n):
        return _scalar(calls[n]())

    tests = [
        ("returns a single number between 0 and 1",
         lambda: 0.0 <= p("identity") <= 1.0, _SHAPE),
        ("CERTAINTY TRAP: constant-0 reports P(top = 0) = 1 on every shot",
         lambda: abs(p("constant-0") - 1.0) < 0.01, _CERTAIN),
        ("the identity function reports exactly 0, not merely 'low'",
         lambda: abs(p("identity")) < 0.01, _CERTAIN),
        ("MISSING-HADAMARD TRAP: no function comes back at 0.5",
         lambda: all(abs(p(n) - 0.5) > 0.1 for n in FUNC_ORDER), _COIN),
        ("ANCILLA TRAP: the balanced functions are NOT reported constant",
         lambda: all(p(n) < 0.01 for n in BALANCED), _ANCILLA),
        ("all four functions land on the right side: 1.0 constant, 0.0 balanced",
         lambda: all(abs(p(n) - (1.0 if _is_constant(n) else 0.0)) < 0.01
                     for n in FUNC_ORDER), _INVERT),
    ]
    _run(tests, "Exercise 38.4")


# ----------------------------------------------------------------------
def check38_5(broken_variants):
    """Exercise 38.5 - break it on purpose (sections 38.7.1 and 38.7.2).
    Returns (P(top = 0) correct, P(top = 0) with no final Hadamard,
    P(top = 0) with the bottom wire started in |0>)."""
    _SHAPE = ("return three floats, in the order (correct, no final Hadamard, "
              "bottom wire in |0>)")
    _GOOD = ("the first number must reproduce Exercise 38.4 exactly: 1.0 for a "
             "constant function, 0.0 for a balanced one. If it does not, the "
             "'correct' branch of your function is broken too")
    _NOH = ("dropping the final Hadamard leaves the top wire in (|0> +/- |1>)/"
            "sqrt(2). Both of those are fair coins in the computational basis, "
            "so the answer is exactly 0.5 for all four functions - a total loss, "
            "not a degradation (section 38.7.1)")
    _ZERO = ("with the bottom wire started in |0> the Hadamard makes |+>, which "
             "is an eigenvector of the XOR, so U_f does nothing at all and the "
             "top wire returns to |0>. The circuit reports 'constant' with "
             "probability 1 for every function, including the balanced ones "
             "(section 38.7.2)")
    _ORDER = ("the triple is (correct, no final Hadamard, bottom in |0>). For a "
              "balanced function that reads (0.0, 0.5, 1.0); getting "
              "(1.0, 0.5, 0.0) means the order is reversed")
    _SAME = ("all three numbers agreeing means the three circuits you built are "
             "the same circuit - check that each variant really omits (or "
             "changes) the one gate it is supposed to")

    calls = {n: _memo_call(broken_variants, n, 8000) for n in FUNC_ORDER}

    def v(n):
        return _triple(calls[n]())

    tests = [
        ("returns three numbers",
         lambda: len(v("identity")) == 3, _SHAPE),
        ("the first number reproduces Exercise 38.4: 1.0 constant, 0.0 balanced",
         lambda: all(abs(v(n)[0] - (1.0 if _is_constant(n) else 0.0)) < 0.01
                     for n in FUNC_ORDER), _GOOD),
        ("MISSING-HADAMARD TRAP: variant 2 is exactly 0.5 for all four functions",
         lambda: all(abs(v(n)[1] - 0.5) < 0.02 for n in FUNC_ORDER), _NOH),
        ("ANCILLA TRAP: variant 3 reports 'constant' (1.0) even for the balanced "
         "functions",
         lambda: all(abs(v(n)[2] - 1.0) < 0.01 for n in FUNC_ORDER), _ZERO),
        ("ORDER TRAP: for the identity the triple increases, (0.0, 0.5, 1.0)",
         lambda: v("identity")[0] < v("identity")[1] < v("identity")[2], _ORDER),
        ("the three variants really are three different circuits",
         lambda: max(v("negation")) - min(v("negation")) > 0.9, _SAME),
        ("a constant function shows the same 0.5 in the middle slot, so the "
         "broken circuit is useless on every input",
         lambda: all(abs(v(n)[1] - 0.5) < 0.02 for n in CONSTANT), _NOH),
    ]
    _run(tests, "Exercise 38.5")


# ----------------------------------------------------------------------
def check38_6(classify):
    """Exercise 38.6 - the black-box harness (finale). classify(build_oracle,
    shots) appends the oracle to its own circuit, runs it once, and returns
    "constant" or "balanced"."""
    _SHAPE = ('return the lowercase string "constant" or "balanced" - nothing '
              "else, and not a boolean")
    _VERDICT = ("P(top = 0) = 1 means constant and P(top = 0) = 0 means "
                "balanced (equation 6.40). Nothing else about the counts matters")
    _BALANCED = ("both balanced functions must come back 'balanced'. Everything "
                 "reported 'constant' is the |0>-ancilla bug of section 38.7.2 - "
                 "put an X on qubit 1 before its Hadamard so the ancilla is |-> "
                 "and not |+>")
    _EMPTY = ("constant-0's oracle appends no gates at all. A harness that only "
              "works when the oracle emits something is testing the gate count, "
              "not the function")
    _ONCE = ("the whole claim of module 38 is that ONE query decides it. Call "
             "build_oracle exactly once, inside one circuit, and pass the shot "
             "count to sim.run(...) - do not rebuild the oracle per shot or run "
             "one circuit per input value")
    _BLIND = ("the harness must not inspect the oracle it is handed - it should "
              "give the right verdict for a function it has never seen, "
              "including one chosen at random")

    def _make(name):
        """A build_oracle callable for `name` that counts its own invocations.
        It only calls .x and .cx on whatever circuit object it is given, so this
        referee still never imports qiskit."""
        state = {"calls": 0}

        def build(qc):
            state["calls"] += 1
            if name == "identity":
                qc.cx(0, 1)
            elif name == "negation":
                qc.x(0)
                qc.cx(0, 1)
                qc.x(0)
            elif name == "constant-1":
                qc.x(1)
            # constant-0 emits nothing: XOR-ing 0 into a wire is doing nothing
        build.calls = state
        return build

    oracles = {n: _make(n) for n in FUNC_ORDER}
    calls = {n: _memo_call(classify, oracles[n], 2000) for n in FUNC_ORDER}

    def said(n):
        r = calls[n]()
        if not isinstance(r, str):
            raise ValueError("expected a string, got %s" % type(r).__name__)
        return r.strip().lower()

    def truth(n):
        return "constant" if _is_constant(n) else "balanced"

    def query_counts_ok():
        # Force one classification per function first: an earlier test's all()
        # may have short-circuited before every oracle was used, and a count of
        # zero would be an artefact of the referee rather than of the student.
        seen = []
        for n in FUNC_ORDER:
            try:
                calls[n]()
                seen.append(n)
            except Exception:
                pass
        if not seen:
            raise ValueError("classify never returned a value")
        return all(oracles[n].calls["calls"] == 1 for n in seen)

    def random_ok():
        rng = np.random.default_rng(38)
        for _ in range(6):
            n = FUNC_ORDER[int(rng.integers(0, 4))]
            o = _make(n)
            if classify(o, 2000).strip().lower() != truth(n):
                return False
        return True

    tests = [
        ('returns the string "constant" or "balanced"',
         lambda: said("identity") in ("constant", "balanced"), _SHAPE),
        ("EMPTY-ORACLE TRAP: constant-0, whose oracle appends no gates, is "
         "classified constant",
         lambda: said("constant-0") == "constant", _EMPTY),
        ("constant-1 is classified constant",
         lambda: said("constant-1") == "constant", _VERDICT),
        ("ANCILLA TRAP: both balanced functions are classified balanced",
         lambda: all(said(n) == "balanced" for n in BALANCED), _BALANCED),
        ("QUERY-COUNT TRAP: build_oracle was called exactly once per "
         "classification",
         lambda: query_counts_ok(), _ONCE),
        ("BLACK-BOX TRAP: six randomly chosen hidden functions are all "
         "classified correctly",
         lambda: random_ok(), _BLIND),
    ]
    _run(tests, "Exercise 38.6")
