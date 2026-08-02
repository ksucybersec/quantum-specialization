"""
Auto-checkers ("the referee") for Vibe Coding 40 - Simon's Periodicity
Algorithm. Students run these to verify their AI-generated code. Each checker
prints pass/fail per test with hints, and never raises on student mistakes.

The checkers are implementation-agnostic: they test only inputs and outputs, so
they run on pure NumPy internally and never need qiskit or Aer themselves -
even though the student code they grade builds six-qubit circuits and runs them
on a local AerSimulator. The GF(2) linear algebra in here is genuinely
classical mathematics, which is exactly why the module calls Simon's algorithm
a hybrid: the referee can grade half of it without a simulator at all.

Shared conventions every exercise here follows:
  * The circuit has 2n wires. Qubits 0 .. n-1 are the TOP register (Hadamarded,
    then measured); qubits n .. 2n-1 are the BOTTOM register (start in |0^n>,
    receive f(x)). Qubit 0 is the LEFTMOST character of a bit string.
  * `f` is a dict mapping an n-character bit string to an n-character bit
    string - the whole function table, handed over as data.
  * `zs` is a list of n-character bit strings, one per run of the circuit.
    Each one is an equation: <z, c> = 0 over GF(2).
  * Counts keys read x0 x1 ... left to right. qiskit prints the HIGHEST-numbered
    clbit first, so getting this right means measuring top qubit i into clbit
    n-1-i (and, where the bottom register is measured too, qubit i into clbit
    2n-1-i) - or reversing the key afterwards.
  * get_counts() omits zero-count outcomes entirely - a missing key means zero,
    not an error. In Exercise 40.2 four of the eight outcomes are missing BY
    DESIGN, and that is the result.

Tolerances: outcomes that are 0 or 1 by construction are graded within 0.01;
the uniform plateaus (1/8 in Exercise 40.1, 1/4 in Exercise 40.2) within 0.02;
the three-number failure fingerprint of Exercise 40.5, which is genuinely
statistical, within 0.03 at the trial counts the referee asks for.
"""
import numpy as np
from collections import Counter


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
# Module-40 helpers: bit strings and exact GF(2) linear algebra.
# ----------------------------------------------------------------------

def _bxor(a, b):
    """Bitwise exclusive-or of two equal-length bit strings."""
    return "".join("1" if p != q else "0" for p, q in zip(a, b))


def _inner(z, x):
    """The GF(2) inner product <z, x>, an integer 0 or 1."""
    return sum(int(p) * int(q) for p, q in zip(z, x)) % 2


def _strings(n):
    return [format(i, f"0{n}b") for i in range(2 ** n)]


def _rank2(rows, n):
    """Rank over GF(2). NOT the same as np.linalg.matrix_rank - see the
    REAL-RANK TRAP in Exercise 40.3."""
    m = [[int(ch) for ch in r] for r in rows]
    piv, r = 0, 0
    for col in range(n):
        if r >= len(m):
            break
        p = next((i for i in range(r, len(m)) if m[i][col]), None)
        if p is None:
            continue
        m[r], m[p] = m[p], m[r]
        for i in range(len(m)):
            if i != r and m[i][col]:
                m[i] = [a ^ b for a, b in zip(m[i], m[r])]
        piv += 1
        r += 1
    return piv


def _solutions(rows, n):
    """Every nonzero c with <z, c> = 0 for every z in rows, sorted."""
    return [c for c in _strings(n)
            if c != "0" * n and all(_inner(z, c) == 0 for z in rows)]


def _period_of(f):
    """Brute-force the period out of a function table. Used only to score."""
    n = len(next(iter(f)))
    seen = {}
    for x in _strings(n):
        if f[x] in seen:
            return _bxor(x, seen[f[x]])
        seen[f[x]] = x
    return "0" * n


def _make_f(n, c, seed=0):
    """A function table obeying Simon's promise for the period c. When c is the
    all-zero string the result is a permutation, i.e. one-to-one."""
    rng = np.random.default_rng(seed)
    pool = [format(int(v), f"0{n}b") for v in rng.permutation(2 ** n)]
    xs = _strings(n)
    if c == "0" * n:
        return dict(zip(xs, pool))
    f, k = {}, 0
    for x in xs:
        if x in f:
            continue
        f[x] = pool[k]
        f[_bxor(x, c)] = pool[k]
        k += 1
    return f


def _strlist(x, n):
    """Normalize a returned list of measured strings."""
    if isinstance(x, dict):
        raise ValueError("expected a list of bit strings, got a counts dict")
    out = [str(z).replace(" ", "") for z in list(x)]
    for z in out:
        if len(z) != n or set(z) - {"0", "1"}:
            raise ValueError(f"{z!r} is not an {n}-character bit string")
    return out


def _verdict_pair(x):
    """Normalize a (verdict, c) return to (lowercase str, str or None)."""
    seq = list(x)
    if len(seq) != 2:
        raise ValueError(f"expected a 2-tuple (verdict, c), got {len(seq)} items")
    verdict = str(seq[0]).strip().lower()
    c = seq[1]
    c = None if c is None else str(c).replace(" ", "")
    return verdict, c


# ----------------------------------------------------------------------
# The functions the exercises are graded on.
# ----------------------------------------------------------------------

# Equation (6.94), the book's worked example: n = 3, period 101.
BOOK_F = {"000": "100", "001": "001", "010": "101", "011": "111",
          "100": "001", "101": "100", "110": "111", "111": "101"}
BOOK_C = "101"

# A second n = 3 function whose period is 110. Its orthogonal complement,
# {000, 001, 110, 111}, is NOT closed under reversing the string - which is
# what makes it able to catch a bit-order bug that 101 cannot.
F110 = {"000": "011", "110": "011", "001": "110", "111": "110",
        "010": "000", "100": "000", "011": "101", "101": "101"}

# Exercise 6.3.2's function, period 011.
F011 = {"000": "000", "011": "000", "001": "100", "010": "100",
        "100": "010", "111": "010", "101": "110", "110": "110"}

# A one-to-one n = 3 function: the period is 000 and there is no pairing.
PERM_3 = {"000": "011", "001": "110", "010": "000", "011": "101",
          "100": "111", "101": "010", "110": "100", "111": "001"}

F4 = _make_f(4, "1011", seed=7)          # n = 4, period 1011
PERM_4 = _make_f(4, "0000", seed=3)      # n = 4, one-to-one

# Example 6.3.2 and Exercise 6.3.3 from the book, used in Exercise 40.3.
EXAMPLE_N7_ROWS = ["1010110", "0010001", "1100101", "0011011",
                   "0101001", "0011010", "0110111"]
EXERCISE_633_ROWS = ["11110000", "01101001", "10010110", "00111100",
                     "11111111", "11000011", "10001110", "01110001"]


# ----------------------------------------------------------------------
def check40_1(oracle_pairing):
    """Exercise 40.1 - the 2n-wire U_f block (sections 40.1.1, 40.2.1).
    Returns counts over all 2n wires, keys reading x0..x_{n-1} y0..y_{n-1}."""
    _SHAPE = ("return the counts dict straight from get_counts(), with six-"
              "character keys covering both registers")
    _SUPER = ("only one key means the top register was never Hadamarded - you "
              "ran the oracle on |000> alone. Section 40.3.2's |phi_1> puts an "
              "equal superposition of all eight inputs on the top wires before "
              "U_f ever fires")
    _ORDER = ("the key must read the INPUT first and the value second. qiskit "
              "prints the highest-numbered clbit first, so measure qubit i into "
              "clbit 2n-1-i - or reverse the whole key with key[::-1]. A "
              "reversed key looks like a broken oracle and is not one")
    _DIRTY = ("every key's second half must equal f of its first half. If it "
              "does not, either the bottom register did not start in |000> or "
              "the controlled writes are firing on the wrong inputs. Remember "
              "that an index bit of 0 needs an OPEN control: an X before the "
              "gate AND another after it")
    _TWO = ("Equation (6.82) makes f exactly two-to-one: every value it takes "
            "is taken by exactly two inputs. Three inputs sharing a value, or "
            "a value taken only once, means the table you built is not the "
            "table you were handed")
    _PAIR = ("the two inputs sharing a value must differ by the SAME string "
             "every time - that string is the period c (Equation 6.85). If the "
             "differences vary, the pairing is an accident rather than a period")
    _UNIFORM = ("the eight branches are equally likely: U_f is a permutation "
                "matrix, so it moves amplitude between basis states without "
                "changing any magnitude (section 40.2.1)")

    calls = {i: _memo_call(oracle_pairing, f, 8000)
             for i, f in enumerate((BOOK_F, F110))}
    fs = (BOOK_F, F110)

    def c(i):
        return _counts(calls[i]())

    def pairs_ok(i):
        return all(len(k) == 6 and k[3:] == fs[i][k[:3]] for k in c(i))

    def two_to_one(i):
        tally = Counter(k[3:] for k in c(i))
        return len(tally) == 4 and all(v == 2 for v in tally.values())

    def one_period(i):
        groups = {}
        for k in c(i):
            groups.setdefault(k[3:], []).append(k[:3])
        diffs = {_bxor(*sorted(v)) for v in groups.values() if len(v) == 2}
        return len(diffs) == 1 and diffs != {"000"}

    tests = [
        ("returns a counts dict with six-character keys",
         lambda: all(len(k) == 6 for k in c(0)), _SHAPE),
        ("SUPERPOSITION TRAP: all eight inputs appear, not just |000>",
         lambda: len(c(0)) == 8, _SUPER),
        ("BIT-ORDER TRAP: every key reads x first and f(x) second",
         lambda: pairs_ok(0), _ORDER),
        ("the eight branches are near-uniform, each about 1/8",
         lambda: all(abs(v / sum(c(0).values()) - 0.125) < 0.02
                     for v in c(0).values()), _UNIFORM),
        ("TWO-TO-ONE TRAP: every value that appears is shared by exactly two "
         "inputs",
         lambda: two_to_one(0), _TWO),
        ("the two inputs sharing a value always differ by the same string",
         lambda: one_period(0), _PAIR),
        ("a second function, with a different period, pairs up the same way",
         lambda: pairs_ok(1) and two_to_one(1) and one_period(1), _DIRTY),
    ]
    _run(tests, "Exercise 40.1")


# ----------------------------------------------------------------------
def check40_2(simon_sample):
    """Exercise 40.2 - the quantum subroutine of Equation (6.86). Returns
    counts over the top register only, keys n characters long."""
    _SHAPE = ("return counts over the TOP register only - three-character keys, "
              "not six. The bottom register is measured by nobody (section 40.3)")
    _FOUR = ("MISSING second Hadamard layer. Without it you are measuring "
             "|phi_2>, whose top register is still the uniform superposition "
             "over all eight strings - nothing has interfered, so nothing has "
             "been filtered (section 40.6.4). Exactly four strings should "
             "survive, and get_counts() omits the other four entirely")
    _ORTHO = ("every measured string must satisfy <z, c> = 0. A string with "
              "<z, c> = 1 got through, which means the coefficient cancellation "
              "of Equation (6.93) did not happen - check that the second "
              "H^{tensor n} is on the TOP register and applied after U_f")
    _UNIFORM = ("the four survivors are equally likely: each keeps four "
                "amplitudes of magnitude 1/4, so each carries probability "
                "exactly 0.25 (section 40.4.3)")
    _ZERO = ("the all-zero string is a legal, expected outcome - it is "
             "orthogonal to every c there is. Filtering it out of the counts "
             "is a decision for the classical half, not for the circuit "
             "(section 40.6.2)")
    _ORDER = ("with period 110 the measurable strings are 000, 001, 110, 111. "
              "If you got 000, 100, 011, 111 you have the key reversed: qiskit "
              "prints the highest-numbered clbit first, so measure top qubit i "
              "into clbit n-1-i. The period 101 cannot catch this bug, because "
              "its four survivors happen to be palindromes")

    calls = {i: _memo_call(simon_sample, f, 8000)
             for i, f in enumerate((BOOK_F, F110, F011))}
    fs = (BOOK_F, F110, F011)
    cs = (BOOK_C, "110", "011")

    def c(i):
        return _counts(calls[i]())

    def ortho(i):
        return all(_inner(z, cs[i]) == 0 for z in c(i))

    tests = [
        ("returns a counts dict with three-character keys",
         lambda: all(len(k) == 3 for k in c(0)), _SHAPE),
        ("MISSING-HADAMARD TRAP: exactly four strings appear, not all eight",
         lambda: len(c(0)) == 4, _FOUR),
        ("ORTHOGONALITY TRAP: every measured string satisfies <z, 101> = 0",
         lambda: ortho(0), _ORTHO),
        ("the four survivors are near-uniform, each about 0.25",
         lambda: all(abs(v / sum(c(0).values()) - 0.25) < 0.02
                     for v in c(0).values()), _UNIFORM),
        ("the all-zero string is among them - it is a legal outcome, not a bug",
         lambda: _frac(c(0), "000") > 0.2, _ZERO),
        ("BIT-ORDER TRAP: period 110 gives {000, 001, 110, 111}, not its "
         "reversal",
         lambda: sorted(c(1)) == ["000", "001", "110", "111"], _ORDER),
        ("a third function, period 011, also yields only orthogonal strings",
         lambda: ortho(2) and len(c(2)) == 4, _ORTHO),
    ]
    _run(tests, "Exercise 40.2")


# ----------------------------------------------------------------------
def check40_3(gf2_rank, solve_period):
    """Exercise 40.3 - the classical half (section 40.5). gf2_rank returns an
    int; solve_period returns the unique nonzero period, or None."""
    _RANK = ("gf2_rank counts independent equations over GF(2), where 'adding' "
             "two rows means bitwise exclusive-or")
    _REAL = ("REAL-RANK TRAP: np.linalg.matrix_rank works over the real "
             "numbers and says 3 here. Over GF(2), 110 XOR 011 = 101, so the "
             "third row is the sum of the first two and the rank is 2. Getting "
             "this wrong makes a broken system look solvable (section 40.5)")
    _ZEROROW = ("the all-zero string reads 0 = 0. It is always satisfied, it "
                "adds nothing to the rank, and counting it as an equation is "
                "the failure of section 40.6.2")
    _EMPTY = "the rank of no equations at all is 0"
    _UNIQUE = ("with rank n-1 the nullspace has exactly two elements, 0^n and "
               "one other. Return that other one, as a bit string")
    _NONE = ("with rank below n-1 more than one nonzero c is still consistent, "
             "so there is no answer to give yet. Return None rather than "
             "guessing - guessing is precisely the bug of section 40.6.1")
    _FULL = ("rank n means the only solution is c = 0^n, so there is no nonzero "
             "period at all. Return None here too: 0^n is not a nonzero answer, "
             "and Exercise 40.6 is where you learn to report it properly")
    _BOOK = ("this is Example 6.3.2 from the book: seven equations, rank 6, and "
             "the period is 1101010 (section 40.5.1)")
    _633 = ("this is the book's Exercise 6.3.3, and it is rank-deficient: eight "
            "equations of rank 5, so seven different nonzero strings satisfy "
            "all of them - including the 10011001 the book's hint states. There "
            "is no unique answer, so return None (section 40.5.2)")

    r, s = gf2_rank, solve_period

    tests = [
        ("rank of three independent rows is 3",
         lambda: int(r(["100", "010", "001"], 3)) == 3, _RANK),
        ("REAL-RANK TRAP: rank of ['110','011','101'] is 2 over GF(2), not 3",
         lambda: int(r(["110", "011", "101"], 3)) == 2, _REAL),
        ("ZERO-ROW TRAP: the all-zero string adds nothing to the rank",
         lambda: int(r(["000", "010", "101"], 3)) == 2
                 and int(r(["000"], 3)) == 0
                 and int(r([], 3)) == 0, _ZEROROW),
        ("solve_period returns the unique nonzero solution when there is one",
         lambda: s(["010", "101"], 3) == "101" and s(["001", "010"], 3) == "100",
         _UNIQUE),
        ("UNDERDETERMINED TRAP: too few independent rows returns None, not a "
         "guess",
         lambda: s(["010"], 3) is None and s(["000", "010", "010"], 3) is None,
         _NONE),
        ("FULL-RANK TRAP: rank n has only the all-zero solution, so return None",
         lambda: int(r(["001", "010", "100"], 3)) == 3
                 and s(["001", "010", "100"], 3) is None, _FULL),
        ("the book's Example 6.3.2 comes out at rank 6 with period 1101010",
         lambda: int(r(EXAMPLE_N7_ROWS, 7)) == 6
                 and s(EXAMPLE_N7_ROWS, 7) == "1101010", _BOOK),
        ("the book's Exercise 6.3.3 is rank 5, so there is no unique answer",
         lambda: int(r(EXERCISE_633_ROWS, 8)) == 5
                 and s(EXERCISE_633_ROWS, 8) is None, _633),
    ]
    _run(tests, "Exercise 40.3")


# ----------------------------------------------------------------------
def check40_4(simon_hybrid):
    """Exercise 40.4 - the hybrid loop (sections 40.3.1, 40.6.1). Returns
    (period, runs_used)."""
    _SHAPE = ("return a 2-tuple: the recovered period as a bit string, and the "
              "number of times you ran the circuit, as an int")
    _RIGHT = ("the recovered period must be the one the black box was really "
              "built from. Check it yourself: f(x) should equal f(x XOR c) for "
              "every x")
    _FLOOR = ("you cannot pin down c with fewer than n-1 independent equations, "
              "so runs can never be below n-1 (section 40.6.1)")
    _FIXED = ("FIXED-BUDGET TRAP: the number of runs came back identical every "
              "single time, which means the loop is not adaptive - it takes a "
              "fixed budget and hopes. The circuit returns a UNIFORMLY RANDOM "
              "member of the orthogonal complement, so how many runs you need "
              "is itself random. Sample until the rank reaches n-1; do not "
              "count equations (section 40.6.1)")
    _LASVEGAS = ("this is a Las Vegas algorithm: always right when it answers, "
                 "random in how long it takes. Twenty calls should give twenty "
                 "correct periods and a spread of run counts (section 40.7)")
    _MEAN = ("for n = 3 the expected number of runs is about 3.3, and it should "
             "sit comfortably between 2 and 8. A mean of exactly n-1 means the "
             "loop is not counting the wasted draws; a huge mean means it is "
             "not stopping when it should")
    _WIDTH = ("this test uses an n = 4 function, so every piece of the pipeline "
              "has to read its width off the data - n = len(next(iter(f))) - "
              "rather than hardcoding 3. A circuit built with QuantumCircuit(6, 3) "
              "and qc.mcx([0, 1, 2], ...) passes Exercises 40.1 and 40.2 and "
              "fails here")

    twenty = [_memo_call(simon_hybrid, BOOK_F, 64) for _ in range(20)]

    def res(i):
        c, k = twenty[i]()
        return str(c).replace(" ", ""), int(k)

    other = _memo_call(simon_hybrid, F110, 64)
    four = _memo_call(simon_hybrid, F4, 64)

    tests = [
        ("returns (period string, number of runs)",
         lambda: len(res(0)[0]) == 3 and isinstance(res(0)[1], int), _SHAPE),
        ("the book's function gives back its period, 101",
         lambda: res(0)[0] == BOOK_C, _RIGHT),
        ("it never claims to be done in fewer than n-1 = 2 runs",
         lambda: all(res(i)[1] >= 2 for i in range(20)), _FLOOR),
        ("FIXED-BUDGET TRAP: the run count varies from call to call",
         lambda: len({res(i)[1] for i in range(20)}) > 1, _FIXED),
        ("LAS VEGAS TRAP: all twenty calls return the correct period",
         lambda: all(res(i)[0] == BOOK_C for i in range(20)), _LASVEGAS),
        ("the mean run count for n = 3 lands in the plausible band 2 to 8",
         lambda: 2.0 <= sum(res(i)[1] for i in range(20)) / 20 <= 8.0, _MEAN),
        ("WIDTH TRAP: a period of 110, and an n = 4 function, also come back "
         "correct",
         lambda: str(other()[0]).replace(" ", "") == "110"
                 and str(four()[0]).replace(" ", "") == _period_of(F4)
                 and int(four()[1]) >= 3, _WIDTH),
    ]
    _run(tests, "Exercise 40.4")


# ----------------------------------------------------------------------
def check40_5(stop_at_n_failure):
    """Exercise 40.5 - break it on purpose: stop after exactly n runs
    (sections 40.6.1, 40.6.2). Returns three fractions."""
    _SHAPE = ("return three floats in this order: (underdetermined, wrong "
              "period, contained the all-zero string)")
    _UNDER = ("for n = 3 the answer is 0.344, not something negligible. Three "
              "uniform draws from a four-element space are linearly dependent "
              "far more often than intuition suggests, and section 40.6.1 says "
              "the rate does not shrink as n grows")
    _WRONG = ("the naive solver reports the first nonzero string consistent "
              "with what it collected, without asking whether it was the only "
              "one. For the book's function that is wrong exactly as often as "
              "the system is underdetermined - about 0.344. Reporting 0 here "
              "means you checked the rank before answering, which is the FIX, "
              "not the failure this exercise is measuring")
    _ZERO = ("0^n is in the orthogonal complement of every c, so the circuit "
             "returns it about one run in 2^{n-1} - and over three runs that "
             "compounds to 0.578 for n = 3. Filtering it out before counting "
             "reports 0 and hides the point of section 40.6.2")
    _NOTZERO = ("none of these three numbers is zero. If one is, some part of "
                "the broken pipeline was quietly repaired before it could fail")
    _SECOND = ("a period of 110 has the same shaped orthogonal complement as "
               "101, so the three numbers should come out the same. If they "
               "move, something in the counting depends on the period rather "
               "than on the geometry")

    a = _memo_call(stop_at_n_failure, BOOK_F, 4000)
    b = _memo_call(stop_at_n_failure, F110, 4000)

    def tri(call):
        arr = np.asarray(call(), dtype=float).ravel()
        if arr.size != 3:
            raise ValueError(f"expected 3 fractions, got {arr.size}")
        return [float(v) for v in arr]

    tests = [
        ("returns three fractions",
         lambda: len(tri(a)) == 3, _SHAPE),
        ("STOP-AT-N TRAP: about 0.344 of the trials are underdetermined",
         lambda: abs(tri(a)[0] - 0.344) < 0.03, _UNDER),
        ("NAIVE-SOLVER TRAP: about 0.344 of the trials report a wrong period",
         lambda: abs(tri(a)[1] - 0.344) < 0.03, _WRONG),
        ("ZERO-STRING TRAP: about 0.578 of the trials collected 000 at least "
         "once",
         lambda: abs(tri(a)[2] - 0.578) < 0.03, _ZERO),
        ("none of the three numbers is zero",
         lambda: all(v > 0.05 for v in tri(a)), _NOTZERO),
        ("a second period, 110, gives the same three numbers",
         lambda: all(abs(x - y) < 0.04 for x, y in zip(tri(a), tri(b))),
         _SECOND),
    ]
    _run(tests, "Exercise 40.5")


# ----------------------------------------------------------------------
def check40_6(simon_report):
    """Exercise 40.6 - the finale: report honestly, including 'there is no
    period' (section 40.6.3). Returns (verdict, period)."""
    _SHAPE = ("return a 2-tuple (verdict, period). verdict is one of 'solved', "
              "'one-to-one', 'underdetermined'; period is the bit string, or "
              "'0'*n for one-to-one, or None when there is no answer yet")
    _SOLVED = ("a genuine period should come back as ('solved', c) with c "
               "correct. Rank n-1 is the signature: exactly one nonzero string "
               "is consistent")
    _INVENT = ("INVENTED-PERIOD TRAP: this function is one-to-one, so its "
               "period is 0^n and there is no pairing to find. A solver that "
               "assumes c is nonzero finds a one-dimensional solution space, "
               "reports the nonzero vector in it, and is entirely confident - "
               "about a period that does not exist. Rank n and rank n-1 are "
               "DIFFERENT findings and the return value has to say so "
               "(section 40.6.3)")
    _ZEROC = ("for the one-to-one case report the period as '0'*n. A solver "
              "whose return type cannot express 'there is no period' will "
              "invent one")
    _EARLY = ("with a budget of one run the rank cannot reach n-1, so the "
              "honest verdict is 'underdetermined' and the period is None. "
              "Answering anyway is section 40.6.1's failure")
    _N4 = ("the same three verdicts have to work at n = 4, where 'solved' needs "
           "rank 3 and 'one-to-one' needs rank 4 - so every piece of the "
           "pipeline has to read its width off the data, n = len(next(iter(f))), "
           "rather than hardcoding 3")
    _NOTALL = ("the three verdicts must actually be distinguished - returning "
               "the same verdict for a periodic and a one-to-one function means "
               "the rank test is not being consulted")

    good3 = _memo_call(simon_report, BOOK_F, 64)
    other3 = _memo_call(simon_report, F110, 64)
    perm3 = _memo_call(simon_report, PERM_3, 64)
    good4 = _memo_call(simon_report, F4, 96)
    perm4 = _memo_call(simon_report, PERM_4, 96)
    early = _memo_call(simon_report, BOOK_F, 1)

    tests = [
        ("returns (verdict, period)",
         lambda: _verdict_pair(good3())[0] in
                 ("solved", "one-to-one", "underdetermined"), _SHAPE),
        ("the book's function reports ('solved', '101')",
         lambda: _verdict_pair(good3()) == ("solved", "101"), _SOLVED),
        ("a period of 110 reports ('solved', '110')",
         lambda: _verdict_pair(other3()) == ("solved", "110"), _SOLVED),
        ("INVENTED-PERIOD TRAP: a one-to-one function is not reported as solved",
         lambda: _verdict_pair(perm3())[0] == "one-to-one", _INVENT),
        ("and its period comes back as 000, the honest answer",
         lambda: _verdict_pair(perm3())[1] == "000", _ZEROC),
        ("EARLY-STOP TRAP: one run is not enough, and it says so",
         lambda: _verdict_pair(early()) == ("underdetermined", None), _EARLY),
        ("WIDTH TRAP: n = 4 works both ways - a real period solved, a "
         "permutation not",
         lambda: _verdict_pair(good4()) == ("solved", _period_of(F4))
                 and _verdict_pair(perm4()) == ("one-to-one", "0000"), _N4),
        ("the verdicts really are different for the two n = 3 functions",
         lambda: _verdict_pair(good3())[0] != _verdict_pair(perm3())[0],
         _NOTALL),
    ]
    _run(tests, "Exercise 40.6")
