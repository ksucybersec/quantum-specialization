"""
Auto-checkers ("the referee") for Vibe Coding 39 - Scaling Up: the
Deutsch-Jozsa Algorithm. Students run these to verify their AI-generated code.
Each checker prints pass/fail per test with hints, and never raises on student
mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs, so
they run on pure NumPy internally and never need qiskit or Aer themselves -
even though the student code they grade builds four- and six-qubit circuits and
runs them on a local AerSimulator.

Shared conventions every exercise here follows:
  * A Boolean function f : {0,1}^n -> {0,1} is a TRUTH TABLE: a tuple of 2^n
    bits, indexed by the integer value of the BIG-ENDIAN input string. So
    truth[4] is f(100) when n = 3.
  * Qubits 0 .. n-1 are the top register and qubit n is the ancilla. Qubit 0 is
    the LEFTMOST character of a top-register string, matching the way the
    lecture writes |x_0 x_1 ... x_{n-1}>.
  * Counts keys read left to right as x_0 x_1 ... x_{n-1} (and then y, where the
    ancilla is measured too). qiskit prints the HIGHEST-numbered clbit first, so
    getting this right means measuring qubit k into clbit n-1-k - or reversing
    the key afterwards.
  * get_counts() omits zero-count outcomes entirely - a missing key means zero,
    not an error.
  * <i,j> is the GF(2) inner product of section 39.3.5: AND the strings bit by
    bit, then take the PARITY of the result. It returns a bit, never a count.

Tolerances: almost everything these exercises measure is exactly 0, 1 or 1/8 by
construction, so it is graded within 0.01. The promise-breaking functions of
Exercise 39.5 land on ((N-2w)/N)^2 -- 0.5625, 0.25, 0.0625 -- which are genuinely
sampled, and are graded within 0.02 at 20,000 shots.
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


# ----------------------------------------------------------------------
# The functions the exercises are graded on. Truth tables are indexed by the
# integer value of the BIG-ENDIAN input string, exactly as the lecture does.
# ----------------------------------------------------------------------
CONST0 = (0, 0, 0, 0, 0, 0, 0, 0)
CONST1 = (1, 1, 1, 1, 1, 1, 1, 1)
BAL_FIRST = (0, 0, 0, 0, 1, 1, 1, 1)     # f(x) = x_0   -> lands on |100>
BAL_MIDDLE = (0, 0, 1, 1, 0, 0, 1, 1)    # f(x) = x_1   -> lands on |010>
BAL_LAST = (0, 1, 0, 1, 0, 1, 0, 1)      # f(x) = x_2   -> lands on |001>
BAL_PARITY = (0, 1, 1, 0, 1, 0, 0, 1)    # f(x) = x_0 xor x_1 xor x_2 -> |111>
BAL_LUMPY = (1, 0, 0, 1, 1, 1, 0, 0)     # balanced, but not a linear function
NEITHER_1 = (1, 0, 0, 0, 0, 0, 0, 0)     # w = 1 of 8
NEITHER_2 = (1, 1, 0, 0, 0, 0, 0, 0)     # w = 2 of 8
NEITHER_3 = (1, 1, 1, 0, 0, 0, 0, 0)     # w = 3 of 8

CONST0_2 = (0, 0, 0, 0)                  # n = 2, constant 0
BAL_2 = (0, 1, 1, 0)                     # n = 2, parity
CONST1_4 = (1,) * 16                     # n = 4, constant 1
BAL_4 = tuple(bin(x).count("1") % 2 for x in range(16))   # n = 4, parity


def _gf2(i, j):
    """The reference GF(2) inner product: parity of the shared 1 bits."""
    return bin(int(i) & int(j)).count("1") % 2


# ----------------------------------------------------------------------
def check39_1(oracle_truth_table, oracle_self_inverse):
    """Exercise 39.1 - build U_f as a circuit and confirm it is its own inverse
    (sections 39.2, 39.2.1). oracle_truth_table returns {input string: f value};
    oracle_self_inverse returns P(the ancilla reads 0 after two applications)."""
    _SHAPE = ("oracle_truth_table must return a dict with 2^n entries: keys are "
              "the n-character input strings, values are the single bit f(x) as "
              "an int")
    _EMPTY = ("the constant-0 function needs NO gate at all - every truth-table "
              "entry is 0, so no multi-controlled X is ever emitted. If you get "
              "1s here you are flipping the ancilla unconditionally")
    _ALLONE = ("the constant-1 function flips the ancilla on every branch. One "
               "X on the ancilla does it, and so do all 2^n multi-controlled "
               "X gates - both are correct, and both must give f(x) = 1 "
               "everywhere")
    _ORDER = ("BIT ORDER. truth[4] is f(100), because the truth table is indexed "
              "by the BIG-ENDIAN value of the input string and qubit 0 is the "
              "LEFTMOST character. qiskit prints the highest-numbered clbit "
              "first, so measure qubit k into clbit n-1-k (or reverse the key). "
              "Getting this backwards turns f(x) = x_0 into f(x) = x_2")
    _OPEN = ("a control that must read 0 needs an X before the gate AND ANOTHER "
             "AFTER it (section 39.2.1's block-by-block picture). Forget the "
             "closing X and the next branch's controls fire on the wrong input, "
             "so the recovered truth table is a permutation of the real one")
    _SELF = ("U_f is its own inverse (section 39.2): applying it twice sends "
             "y to y xor f(x) xor f(x) = y, so an ancilla that started in |0> "
             "must read 0 on EVERY shot. Anything less means the second copy of "
             "the oracle is not identical to the first")

    tt = {name: _memo_call(oracle_truth_table, t, 4000)
          for name, t in [("c0", CONST0), ("c1", CONST1), ("x0", BAL_FIRST),
                          ("lumpy", BAL_LUMPY)]}
    si = {name: _memo_call(oracle_self_inverse, t, 4000)
          for name, t in [("lumpy", BAL_LUMPY), ("c1", CONST1),
                          ("n3", NEITHER_3)]}

    def table(name):
        r = tt[name]()
        if not isinstance(r, dict):
            raise ValueError("expected a dict, got %s" % type(r).__name__)
        return {str(k): int(v) for k, v in r.items()}

    def matches(name, truth):
        d = table(name)
        return (len(d) == len(truth)
                and all(d[_bits(x, 3)] == truth[x] for x in range(len(truth))))

    tests = [
        ("oracle_truth_table returns eight entries with three-character keys",
         lambda: len(table("c0")) == 8 and all(len(k) == 3 for k in table("c0")),
         _SHAPE),
        ("EMPTY-ORACLE TRAP: constant 0 is the empty circuit and every f(x) reads 0",
         lambda: matches("c0", CONST0), _EMPTY),
        ("constant 1 sends every one of the eight inputs to 1",
         lambda: matches("c1", CONST1), _ALLONE),
        ("ENDIAN TRAP: for f(x) = x_0 the oracle reports f(100) = 1 and f(001) = 0",
         lambda: table("x0")["100"] == 1 and table("x0")["001"] == 0, _ORDER),
        ("OPEN-CONTROL TRAP: a lumpy balanced function comes back exactly right",
         lambda: matches("lumpy", BAL_LUMPY), _OPEN),
        ("SELF-INVERSE TRAP: two copies of U_f leave the ancilla reading 0 every shot",
         lambda: abs(_scalar(si["lumpy"]()) - 1.0) < 0.01, _SELF),
        ("the same holds for a constant function and a promise-breaking one",
         lambda: (abs(_scalar(si["c1"]()) - 1.0) < 0.01
                  and abs(_scalar(si["n3"]()) - 1.0) < 0.01), _SELF),
    ]
    _run(tests, "Exercise 39.1")


# ----------------------------------------------------------------------
def check39_2(gf2_inner, hadamard_column):
    """Exercise 39.2 - the sign rule (sections 39.3.2, 39.3.5, 39.3.6).
    gf2_inner returns one bit; hadamard_column(y, n) returns the 2^n signs of
    the y-th column of H^{tensor n}, indexed by the big-endian value of x."""
    _BIT = ("<i,j> is a BIT. It maps into {0,1}, never into the counting "
            "numbers - see the signature at the top of section 39.3.5")
    _ADD = ("ADDITION, not exclusive-or. <11,11> is (1 AND 1) + (1 AND 1) = 2 if "
            "you add and (1 AND 1) xor (1 AND 1) = 0 if you take the parity. "
            "Section 39.3.2: (-1)^k cannot tell k from k+2, so the right "
            "bookkeeping keeps the exponent inside {0,1}. Use % 2, or xor the "
            "AND bits together")
    _ZERO = ("property (6.58): <0,y> = 0 for every y, because the zero string "
             "shares no 1s with anything. That is exactly why the leftmost "
             "column of H^{tensor n} is all +1")
    _SCALE = ("return the SIGNS, +1 and -1 as ints - the 2^{-n/2} scalar is "
              "stripped off (section 39.3.3). Returning raw amplitudes gives "
              "+-0.3536 at n = 3; returning |amplitude| or 0/1 throws away the "
              "only thing the column carries")
    _COL0 = ("H^{tensor n}|0...0> is the uniform superposition (6.63): every "
             "amplitude positive, so column 0 is all +1")
    _ORDER = ("BIT ORDER. The entry at position x must be (-1)^<x,y> with BOTH "
              "labels read big-endian, qubit 0 leftmost. qiskit's statevector "
              "index puts qubit 0 in the LEAST significant position, so the raw "
              "amplitude array comes out bit-reversed: read index int(bits[::-1], "
              "2), or reverse the array's index labels. For y = 100 the correct "
              "column is +,+,+,+,-,-,-,- and the reversed one alternates")
    _FORM = ("the closed form (6.61) says H^{tensor n}[x,y] = 2^{-n/2}(-1)^<x,y>, "
             "so every entry of the circuit-built column must agree with the "
             "parity rule for every x and every y")

    def g(i, j):
        return int(_scalar(gf2_inner(i, j)))

    def col(y, n):
        arr = np.asarray(hadamard_column(y, n)).ravel()
        return [int(round(float(v))) for v in arr], arr

    cols3 = {y: _memo_call(hadamard_column, y, 3) for y in range(8)}
    cols2 = {y: _memo_call(hadamard_column, y, 2) for y in range(4)}

    def signs(cache, y):
        arr = np.asarray(cache[y]()).ravel()
        return [int(round(float(np.real(v)))) for v in arr], arr

    tests = [
        ("gf2_inner returns a single bit for every pair of three-bit strings",
         lambda: all(g(i, j) in (0, 1) for i in range(8) for j in range(8)), _BIT),
        ("ADDITION TRAP: <11,11> = 0, not 2, the exponents combine with XOR",
         lambda: g(0b11, 0b11) == 0, _ADD),
        ("<111,111> = 1, because three shared 1s is odd parity",
         lambda: g(0b111, 0b111) == 1 and g(0b101, 0b111) == 0, _ADD),
        ("ZERO TRAP: <0,y> = 0 for every y, and <x,0> = 0 for every x",
         lambda: all(g(0, y) == 0 and g(y, 0) == 0 for y in range(8)), _ZERO),
        ("hadamard_column(y, 3) returns eight entries, each exactly +1 or -1",
         lambda: (len(signs(cols3, 5)[0]) == 8
                  and all(abs(abs(v) - 1.0) < 0.01 for v in signs(cols3, 5)[1])),
         _SCALE),
        ("column 0 is all +1, the uniform superposition of equation (6.63)",
         lambda: signs(cols3, 0)[0] == [1] * 8, _COL0),
        ("ENDIAN TRAP: column y = 100 reads +,+,+,+,-,-,-,- and does not alternate",
         lambda: signs(cols3, 4)[0] == [1, 1, 1, 1, -1, -1, -1, -1], _ORDER),
        ("every entry matches the closed form (-1)^<x,y>, at n = 3 and at n = 2",
         lambda: (all(signs(cols3, y)[0][x] == (-1) ** _gf2(x, y)
                      for y in range(8) for x in range(8))
                  and all(signs(cols2, y)[0][x] == (-1) ** _gf2(x, y)
                          for y in range(4) for x in range(4))), _FORM),
    ]
    _run(tests, "Exercise 39.2")


# ----------------------------------------------------------------------
def check39_3(failed_attempt, failed_gap):
    """Exercise 39.3 - the failed attempt of section 39.4. failed_attempt
    returns the top-register counts; failed_gap returns the largest gap between
    the top-register distributions of two different functions."""
    _SHAPE = ("return the counts dict straight from get_counts(), with "
              "three-character keys covering the TOP register only - the ancilla "
              "is not measured here")
    _ECHO = ("section 39.4: the top register comes out exactly as it went in, "
             "with probability 1. Equation (6.70) leaves |phi_2> = "
             "(-1)^f(x) |x>|->, and a scalar in front of the whole state is a "
             "global phase")
    _NOTOPH = ("this circuit does NOT Hadamard the top register - that is the "
               "whole point of the failed attempt. Eight keys spread over the "
               "register means you have built section 39.5's circuit instead")
    _ORDER = ("BIT ORDER. Input 100 must come back as 100. qiskit prints the "
              "highest-numbered clbit first, so measure qubit k into clbit "
              "n-1-k, or reverse each key with key[::-1]")
    _BLIND = ("the two end states differ by a global factor of -1 and are "
              "therefore the same physical state, so NO measurement separates "
              "them. The gap must be exactly 0, not merely small (section 39.4)")
    _TOTAL = ("the counts should account for every shot you asked for; "
              "get_counts() omits zero-count outcomes but never loses shots")

    fa = {k: _memo_call(failed_attempt, t, x, 2000)
          for k, (t, x) in {"par101": (BAL_PARITY, "101"),
                            "par100": (BAL_PARITY, "100"),
                            "c0_100": (CONST0, "100"),
                            "lumpy000": (BAL_LUMPY, "000")}.items()}
    gaps = {k: _memo_call(failed_gap, a, b, x, 2000)
            for k, (a, b, x) in {"cc": (CONST0, CONST1, "101"),
                                 "bb": (BAL_FIRST, BAL_MIDDLE, "000"),
                                 "cb": (CONST1, BAL_LUMPY, "011")}.items()}

    def c(k):
        return _counts(fa[k]())

    tests = [
        ("returns a counts dict with three-character keys",
         lambda: all(len(k) == 3 for k in c("par101")), _SHAPE),
        ("INPUT-ECHO TRAP: input 101 comes back as 101 on every shot",
         lambda: abs(_frac(c("par101"), "101") - 1.0) < 0.01, _ECHO),
        ("TOP-HADAMARD TRAP: exactly one key appears, not eight",
         lambda: len(c("par101")) == 1 and len(c("lumpy000")) == 1, _NOTOPH),
        ("ENDIAN TRAP: input 100 comes back as 100, not 001",
         lambda: abs(_frac(c("par100"), "100") - 1.0) < 0.01, _ORDER),
        ("the constant-0 function echoes the same input just as faithfully",
         lambda: abs(_frac(c("c0_100"), "100") - 1.0) < 0.01, _ECHO),
        ("FUNCTION-BLIND TRAP: constant 0 and constant 1 give a gap of exactly 0",
         lambda: abs(_scalar(gaps["cc"]())) < 0.01, _BLIND),
        ("two different balanced functions, and a constant against a balanced "
         "one, also give 0",
         lambda: (abs(_scalar(gaps["bb"]())) < 0.01
                  and abs(_scalar(gaps["cb"]())) < 0.01), _BLIND),
        ("every shot is accounted for in the counts",
         lambda: sum(c("par101").values()) == 2000, _TOTAL),
    ]
    _run(tests, "Exercise 39.3")


# ----------------------------------------------------------------------
def check39_4(deutsch_jozsa_zero_prob):
    """Exercise 39.4 - the real circuit (sections 39.5, 39.6). Returns the
    probability that the whole top register reads all zeros."""
    _SHAPE = "return one float between 0 and 1"
    _CONST = ("a constant function puts amplitude +-1 on |0...0> and zero "
              "everywhere else (section 39.6), so the top register reads all "
              "zeros with certainty. A flat 1/2^n instead is the signature of a "
              "MISSING FINAL H^{tensor n}: without it |phi_2> has every "
              "amplitude at magnitude 2^{-n/2} and the Born rule throws the "
              "signs away (section 39.8.1)")
    _WHICH = ("constant 0 and constant 1 both give 1.0. The amplitude is +1 in "
              "one case and -1 in the other, and that sign is a global phase - "
              "the algorithm cannot tell you WHICH constant it is (section 39.6)")
    _CANCEL = ("exactly zero, not small. Half the terms of the sum are +1 and "
               "half are -1, so they cancel completely (section 39.6). A value "
               "near 1/2 on a balanced function means the ancilla started in "
               "|0> rather than |1>-then-Hadamard: U_f then writes f(x) into the "
               "bottom wire instead of kicking a phase back (section 39.8.3)")
    _ANC = ("0.5 on a balanced function is the |0>-ancilla bug of section "
            "39.8.3; 1.0 on a balanced function is the |+>-ancilla bug, where "
            "the second Hadamard layer simply undoes the first. The ancilla must "
            "be prepared in |1> and THEN Hadamarded, giving |->")
    _FLAT = ("1/8 for every function is the missing-final-Hadamard signature at "
             "n = 3: the circuit has become an expensive random number generator "
             "(section 39.8.1)")
    _SCALE = ("the function must read n off the truth table - n = log2(len(truth)) "
              "- and build n+1 qubits accordingly. Hard-coding three top qubits "
              "breaks at every other size")

    p = {name: _memo_call(deutsch_jozsa_zero_prob, t, 4000)
         for name, t in [("c0", CONST0), ("c1", CONST1), ("x0", BAL_FIRST),
                         ("x1", BAL_MIDDLE), ("par", BAL_PARITY),
                         ("lumpy", BAL_LUMPY), ("c0_2", CONST0_2),
                         ("bal2", BAL_2), ("c1_4", CONST1_4), ("bal4", BAL_4)]}

    def v(name):
        return _scalar(p[name]())

    tests = [
        ("returns a single number between 0 and 1",
         lambda: 0.0 <= v("c0") <= 1.0, _SHAPE),
        ("MISSING-HADAMARD TRAP: constant 0 reads all zeros with certainty (1.0)",
         lambda: abs(v("c0") - 1.0) < 0.01, _CONST),
        ("constant 1 also gives 1.0, the algorithm cannot say which constant",
         lambda: abs(v("c1") - 1.0) < 0.01, _WHICH),
        ("CANCELLATION TRAP: the balanced function f = x_0 gives exactly 0.0",
         lambda: abs(v("x0")) < 0.01, _CANCEL),
        ("ANCILLA TRAP: three more balanced functions all give exactly 0.0",
         lambda: all(abs(v(k)) < 0.01 for k in ("x1", "par", "lumpy")), _ANC),
        ("FLAT-DISTRIBUTION TRAP: no answer sits at 1/8",
         lambda: all(abs(v(k) - 0.125) > 0.02
                     for k in ("c0", "c1", "x0", "par")), _FLAT),
        ("it works at n = 2 as well: constant 1.0, balanced 0.0",
         lambda: abs(v("c0_2") - 1.0) < 0.01 and abs(v("bal2")) < 0.01, _SCALE),
        ("and at n = 4, where the classical worst case is already nine queries",
         lambda: abs(v("c1_4") - 1.0) < 0.01 and abs(v("bal4")) < 0.01, _SCALE),
    ]
    _run(tests, "Exercise 39.4")


# ----------------------------------------------------------------------
def check39_5(broken_readings):
    """Exercise 39.5 - the two ways to be confidently wrong (sections 39.7,
    39.8.2). Returns (P(the whole top register reads all zeros),
    P(only the first top qubit reads zero))."""
    _SHAPE = ("return two floats: the whole-register probability first, the "
              "first-qubit-only probability second")
    _CONST = ("on a constant function both readings pass with certainty - which "
              "is exactly why the truncated test survives casual testing")
    _PARTIAL = ("PARTIAL TEST. f(x) = x_1 is balanced, so the correct reading "
                "gives 0. But section 39.3.6 sends the state to the single basis "
                "state |010>, whose FIRST qubit is 0, so a test that looks only "
                "at qubit 0 passes every single time and reports 'constant' about "
                "a balanced function (section 39.8.2)")
    _ORDER = ("BIT ORDER. The 'first' top qubit is qubit 0, the LEFTMOST "
              "character of the counts key. f(x) = x_2 lands on |001>, so qubit "
              "0 reads 0 and the truncated test passes; reading the LAST "
              "character instead gives 0 and hides the bug")
    _HIDES = ("f(x) = x_0 lands on |100>, whose first qubit is 1, so here the "
              "truncated test happens to give the right answer. A designer who "
              "tries this function first concludes the circuit works - that is "
              "the point of section 39.8.2")
    _PAIR = ("the all-zeros event is contained in the first-qubit-reads-zero "
             "event, so the second number can never be smaller than the first. "
             "If it is, the two are swapped")
    _OFF = ("off the promise the amplitude of |0> is the average of (-1)^f(x), "
            "which is (N-2w)/N with w the number of inputs sent to 1. For w = 1 "
            "of 8 that is (6/8)^2 = 0.5625 - a confident, wrong 'constant' "
            "(section 39.7)")
    _OFF2 = ("w = 3 of 8 gives (2/8)^2 = 0.0625 and w = 2 gives (4/8)^2 = 0.25. "
             "Neither is 0 nor 1, and nothing in the output says the promise was "
             "broken (section 39.7)")

    r = {name: _memo_call(broken_readings, t, 20000)
         for name, t in [("c1", CONST1), ("x1", BAL_MIDDLE), ("x2", BAL_LAST),
                         ("x0", BAL_FIRST), ("par", BAL_PARITY),
                         ("n1", NEITHER_1), ("n2", NEITHER_2),
                         ("n3", NEITHER_3)]}

    def v(name):
        return _pair(r[name]())

    tests = [
        ("returns two numbers",
         lambda: len(v("c1")) == 2, _SHAPE),
        ("on a constant function both readings pass: (1.0, 1.0)",
         lambda: all(abs(a - 1.0) < 0.01 for a in v("c1")), _CONST),
        ("PARTIAL-TEST TRAP: f(x) = x_1 gives (0.0, 1.0), balanced, yet the "
         "truncated test passes every time",
         lambda: abs(v("x1")[0]) < 0.01 and abs(v("x1")[1] - 1.0) < 0.01,
         _PARTIAL),
        ("ENDIAN TRAP: f(x) = x_2 lands on |001> and also gives (0.0, 1.0)",
         lambda: abs(v("x2")[0]) < 0.01 and abs(v("x2")[1] - 1.0) < 0.01, _ORDER),
        ("the bug hides on f(x) = x_0 and on parity, which both give (0.0, 0.0)",
         lambda: all(abs(a) < 0.01 for a in v("x0") + v("par")), _HIDES),
        ("PAIR-ORDER TRAP: the first-qubit number is never below the "
         "whole-register number",
         lambda: all(v(k)[1] >= v(k)[0] - 0.01
                     for k in ("c1", "x1", "x2", "x0", "n1", "n3")), _PAIR),
        ("OFF-PROMISE TRAP: w = 1 of 8 gives P(all zeros) = 0.5625, neither 0 nor 1",
         lambda: abs(v("n1")[0] - 0.5625) < 0.02, _OFF),
        ("w = 3 gives 0.0625 and w = 2 gives 0.25, the closed form ((N-2w)/N)^2",
         lambda: (abs(v("n3")[0] - 0.0625) < 0.02
                  and abs(v("n2")[0] - 0.25) < 0.02), _OFF2),
    ]
    _run(tests, "Exercise 39.5")


# ----------------------------------------------------------------------
def check39_6(scaling_study):
    """Exercise 39.6 - the finale (sections 39.1.2, 39.6, 39.9). Returns
    {n: (P(zero | constant), P(zero | balanced), classical worst case,
    quantum queries)}."""
    _SHAPE = ("return a dict keyed by the n values you were handed, each value a "
              "4-tuple (P(zero|constant), P(zero|balanced), classical worst "
              "case, quantum queries)")
    _CONST = ("the constant function must give 1.0 at every n - the algorithm's "
              "certainty does not decay with size (section 39.6)")
    _CANCEL = ("the balanced function must give exactly 0.0 at every n. The "
               "cancellation is algebraic, not statistical: half the terms are "
               "+1 and half are -1 whatever n is")
    _OFFBY1 = ("OFF BY ONE. The deterministic classical worst case is "
               "2^(n-1) + 1, not 2^(n-1) and not 2^n. You must go one input PAST "
               "halfway, because a balanced function can agree with a constant "
               "one on exactly half the domain (section 39.1.2)")
    _ONEQ = ("the quantum query count is 1 at every n, and it is not the number "
             "of shots. One run is conclusive because the outcome is "
             "deterministic; the extra shots are for your own reassurance, not "
             "for the algorithm (section 39.9)")
    _N1 = ("n = 1 is Deutsch's own problem from module 38: two classical queries "
           "against one quantum query, and no promise needed because a one-bit "
           "function has no third option (section 39.1)")
    _BIG = ("at n = 5 the classical worst case is 17 and the quantum cost is "
            "still 1 - that gap is the whole headline, and section 39.9 is where "
            "it gets qualified")

    ns = [1, 2, 3, 4, 5]
    call = _memo_call(scaling_study, ns, 4000)

    def d():
        r = call()
        if not isinstance(r, dict):
            raise ValueError("expected a dict, got %s" % type(r).__name__)
        return {int(k): tuple(np.asarray(v, dtype=float).ravel())
                for k, v in r.items()}

    tests = [
        ("returns a dict with one entry per requested n",
         lambda: sorted(d()) == ns, _SHAPE),
        ("each entry is a 4-tuple",
         lambda: all(len(t) == 4 for t in d().values()), _SHAPE),
        ("the constant function is identified with certainty at every n",
         lambda: all(abs(t[0] - 1.0) < 0.01 for t in d().values()), _CONST),
        ("CANCELLATION TRAP: the balanced function gives exactly 0.0 at every n",
         lambda: all(abs(t[1]) < 0.01 for t in d().values()), _CANCEL),
        ("OFF-BY-ONE TRAP: the classical worst case is 2^(n-1) + 1",
         lambda: all(abs(d()[n][2] - (2 ** (n - 1) + 1)) < 0.5 for n in ns),
         _OFFBY1),
        ("ONE-QUERY TRAP: the quantum query count is 1 at every n, not the shot count",
         lambda: all(abs(t[3] - 1.0) < 0.01 for t in d().values()), _ONEQ),
        ("n = 1 reproduces Deutsch's problem: 2 classical against 1 quantum",
         lambda: abs(d()[1][2] - 2) < 0.5 and abs(d()[1][3] - 1) < 0.01, _N1),
        ("n = 5 still costs one query, against a classical worst case of 17",
         lambda: (abs(d()[5][2] - 17) < 0.5 and abs(d()[5][0] - 1.0) < 0.01
                  and abs(d()[5][1]) < 0.01), _BIG),
    ]
    _run(tests, "Exercise 39.6")
