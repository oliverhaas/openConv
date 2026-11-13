# M7e12: The Sums of Later Problems Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The shifts, Beta integrals and earlier-site corrections of later problems run in C, and `routes.expansion` keeps its binomials, so cold first plans with data points take less time.

**Architecture:** Three new functions in `_core/moments.pyx` (`shifted`, `beta`, `weighted_sums`) take exact Fractions and (mantissa, exponent) pairs, sum at prec + 20 bits in Arb and round to nearest at prec. `routes.shifted`, `routes.beta_moments` and `routes.weighted_sums` call them where `COMPILED` is on and within the limits of `moments`, and otherwise, or on `ArithmeticError`, run the mpmath code of `7b22674` unchanged. `routes.binomials` keeps `CTX.binomial` per exponent, count and precision.

**Tech Stack:** Python 3.14, Cython 3, FLINT/Arb, mpmath, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Section 8.36; main spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Section 9.1. Behavior reference: `routes.shifted`, `routes.value`, `routes.powers`, `routes.node_sums`, `routes.expansion`; `kinds.integral`, `kinds.correction`; `moments.node_sums`, `gap_weight`, `checked_rest`, `fill_rest`, `exact`, `set_pair`, `pair`, `nearest`; `solve.pair`.

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m7e12-later-sums` is a worktree at `$SP/wt-m7e12` with its own `.venv`. Facts probed on `7b22674`, 2026-11-13:
- A later problem at a gap of 250 runs at 359 bits. There `routes.shifted` takes 0.77 ms, 20 `CTX.beta` values 0.38 ms, a correction of 6 nodes 0.38 ms and `expansion(f, d, 8)` 0.23 ms, mostly `CTX.binomial`.
- `routes` cannot import `solve` (`solve` imports `routes`); `solve.pair` has no caller outside `solve.py`.
- `test_the_shipped_moments_are_those_computed_afresh` (slow) compares the archive with moments computed under `routes.reference()` as strings, so the mpmath code must keep its bits.
- Under `routes.reference()` at 359 bits the cases of the golden test below take 0.4 s together, with these sha256 prefixes of `repr([CTX.mpf(x)._mpf_ for x in values])`: shifted `6940458b8a3a1a72`, beta `9acb38443d2c5e47`, head `5dce6dee85d6be59`, correction `7f92541b8d8bcb42`, expansion `dff1fe8df1fd6bd9`.

Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev FL=$HOME/.local/opt/flint-dev
export CPATH=$FL/usr/include:$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$FL/usr/lib/x86_64-linux-gnu:$GM/usr/lib/x86_64-linux-gnu LDFLAGS="-Wl,-rpath,$FL/usr/lib/x86_64-linux-gnu"
```

Commits need the same exports. Rebuild after each `.pyx` or `.pyi` change (`timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.moments"`) and never during a pytest run. Run tests with `OPENCONV_TEST_CACHE=$SP/m7e12/cache PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q`.

## Global Constraints

- Pure mode (`OPENCONV_PURE=1`) and `routes.reference()` run the mpmath code of `7b22674` bit for bit; the shipped archive and table do not change.
- Every new `moments` function checks its inputs (`2 <= prec <= MAX_PREC`, at most `COUNT` values, at most `MAX_PARTS` factors, at most `MAX_NODES` nodes) and raises ValueError outside them; values that are not finite raise ArithmeticError.
- C results round to nearest at prec bits, as `nearest` does; the inputs enter exactly (Fractions through `exact` or fmpz quotients, pairs through `set_pair`).
- A stencil node on a singular point raises ValueError "a node at ... lies on a point with exponent ..., where the weight is infinite", in C as in mpmath.

## Review Focus

1. **Values that are not finite** (a NaN from Abel-Plana, an infinite weight): the routes give what the mpmath code gives. Test: `test_shifts_of_values_that_are_not_finite_take_mpmath` (Task 1).
2. **Exponents at poles of the Beta function** ($a_0 + a_1 + 2$ a non-positive integer, $a_0$ a negative integer): the integral is the mpmath one. Test: `test_beta_moments_at_a_pole_take_mpmath` (Task 2).
3. **Origins and nodes with large numerators and denominators** (mapped grids, far sites): exact inputs. Cases "large denominator" in `SHIFTS` and "far nodes" in `WEIGHTED` (Tasks 1 and 3).
4. **A stencil node on a point of the rest**: ValueError on a singular point, weight 0 on a point with a positive exponent. Tests: `test_weighted_sums_refuse_a_node_on_a_singular_point` and case "positive exponent hit" (Task 3).
5. **Pure mode keeps its bits**: `test_the_mpmath_sums_of_later_problems_keep_their_bits` (Task 1, cases for Tasks 2 and 3).

---

### Task 1: Shifts in C

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (new `shifted`), `src/openconv/_core/moments.pyi`
- Modify: `src/openconv/weights/routes.py` (`shifted`; `pair` moved here from `solve.py`)
- Modify: `src/openconv/weights/solve.py` (imports `pair` from `routes`)
- Test: `tests/weights/test_routes.py`, `tests/weights/test_later.py`

**Interfaces:**
- Produces: `moments.shifted(values: Sequence[tuple[int, int]], origin: Fraction | int, prec: int) -> list[tuple[int, int]]`: $\sum_{i \le m} \binom{m}{i} o^{m-i} t_i$ for $m <$ `len(values)`.
- Produces: `routes.pair(z: Mp) -> tuple[int, int]` (the body of `solve.pair`, ArithmeticError where `z` is not finite).
- Produces: `routes.shifted(t, origin)`: `list(t)` at origin 0; `moments.shifted` where `COMPILED`, `CTX.prec <= moments.MAX_PREC` and `len(t) <= COUNT`, with `contextlib.suppress(ArithmeticError)` around the pairs and the call; else the mpmath sum of `7b22674`.

- [ ] **Step 1: Write the golden test of the mpmath sums (passes on master; it guards pure mode)**

In `tests/weights/test_later.py`:

```python
GOLDEN = {
    "shifted": (lambda: routes.shifted([(-1) ** i * num(F(1, i + 1)) for i in range(COUNT)], F(-250, 3)), "6940458b8a3a1a72"),
    "beta": (lambda: kinds.integral([Factor(-HALF, F(-40)), Factor(F(-1, 3), F(0), odd=True)], F(-40), F(0)), "9acb38443d2c5e47"),
    "head": (lambda: kinds.integral([Factor(-HALF, F(-40), logs=1), Factor(HALF, F(0))], F(-40), F(0)), "5dce6dee85d6be59"),
    "correction": (lambda: kinds.correction(Problem(Factor(HALF), F(1, 3), (1, -1), earlier=(Earlier(Factor(-HALF, F(-40)), (1, -1), s_plus(6)),)), 0), "7f92541b8d8bcb42"),
    "expansion": (lambda: routes.expansion(Factor(F(-1, 3), logs=1, unit=F(7, 2)), num(F(7, 2)), 8), "dff1fe8df1fd6bd9"),
}

@pytest.mark.parametrize("name", GOLDEN)
def test_the_mpmath_sums_of_later_problems_keep_their_bits(name):
    found, want = GOLDEN[name]
    with routes.reference(), CTX.workprec(359):
        values = found()
    assert hashlib.sha256(repr([CTX.mpf(x)._mpf_ for x in values]).encode()).hexdigest()[:16] == want
```

`s_plus(k)` is `list(range(-((k - 1) // 2), k // 2 + 1))`; take it from the module if one exists, else define it there. The "expansion" case runs outside `reference()` too, as `expansion` has no C path: keep it in the same test.

- [ ] **Step 2: Run it**

Run: `... pytest tests/weights/test_later.py -k keep_their_bits`
Expected: 5 passed.

- [ ] **Step 3: Write the failing tests of `shifted`**

In `tests/weights/test_routes.py`, next to `NODES`:

```python
SHIFTS = {
    "positive": (lambda: [num(F(1, i + 1)) for i in range(COUNT)], F(7, 3)),
    "cancelling": (lambda: [(-1) ** i / CTX.factorial(i) for i in range(COUNT)], F(-250)),
    "large denominator": (lambda: [CTX.sqrt(i + 2) for i in range(COUNT)], F(123456789, 2**20)),
    "zeros": (lambda: [CTX.zero if i % 3 else num(i + 1) for i in range(COUNT)], F(-5, 7)),
    "short": (lambda: [num(3), num(-2)], F(9, 4)),
}

@pytest.mark.parametrize("name", SHIFTS)
@pytest.mark.parametrize("prec", [136, 359])
def test_the_compiled_shifts_are_as_accurate_as_mpmath(name, prec):
    values, origin = SHIFTS[name]
    with CTX.workprec(prec + 64):
        t = values()
    with CTX.workprec(prec):
        got = routes.shifted(t, origin)
        with routes.reference():
            want = routes.shifted(t, origin)
    with CTX.workprec(prec + 64):
        exact = routes.shifted(t, origin)
    assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - prec))
```

Plus, following the node_sums tests:
- `test_shifts_come_from_c` (skipped in pure mode): a spy on `moments.shifted` sees one call for `SHIFTS["positive"]`.
- `test_shifts_take_mpmath_past_the_limits`: with `MAX_PREC` monkeypatched to 100 and `moments.shifted` replaced by `fail`, `routes.shifted` equals the reference bit for bit.
- `test_shifts_of_values_that_are_not_finite_take_mpmath`: `t = [CTX.inf, *[num(1)] * 19]`, origin `F(-1, 3)`: the result equals the reference's and `CTX.isinf(got[m])` for every m.
- `test_the_compiled_shifts_reject_inputs_outside_their_rule`: `moments.shifted` with `prec` 1, `prec` `MAX_PREC + 1` and 21 values raises ValueError.
- `test_the_compiled_shifts_are_faster_than_mpmath` (skipped in pure mode): the best of 3 at 359 bits on `SHIFTS["cancelling"]` takes under a quarter of the reference's.

- [ ] **Step 4: Run them**

Run: `... pytest tests/weights/test_routes.py -k shift`
Expected: FAIL: `moments` has no attribute `shifted` (the spy, reject and faster tests), the accuracy tests pass already.

- [ ] **Step 5: Implement `moments.shifted`, its stub, `routes.pair` and `routes.shifted`**

In C: the origin through `exact` at p = prec + GUARD, its powers $o^k$, $k < n$, once; each $t_i$ through `set_pair` into the midpoint of an arb; the binomials as `ulong` by $\binom{m}{i} = \binom{m}{i-1}(m - i + 1)/i$; the sums with `arb_mul_ui` and `arb_addmul` inside `with nogil`; `nearest(prec)` and `pair` on each moment. `solve.py` imports `pair` from `routes` and drops its own.

- [ ] **Step 6: Run the tests**

Run: `... pytest tests/weights/test_routes.py tests/weights/test_later.py tests/weights/test_solve.py -x`
Expected: all pass.

- [ ] **Step 7: Commit**

```bash
git add src/openconv/_core/moments.pyx src/openconv/_core/moments.pyi src/openconv/weights/routes.py src/openconv/weights/solve.py tests/weights/test_routes.py tests/weights/test_later.py
git commit -m "perf: shift the moments of later problems in C"
```

### Task 2: Beta integrals in C

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (new `beta`), `src/openconv/_core/moments.pyi`
- Modify: `src/openconv/weights/routes.py` (new `beta_moments`), `src/openconv/weights/kinds.py` (`integral`)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Consumes: `routes.shifted` (Task 1).
- Produces: `moments.beta(a0: Fraction | int, a1: Fraction | int, length: Fraction | int, prec: int) -> list[tuple[int, int]]`: $t_i = L^{a_0 + a_1 + 1 + i} B(a_0 + 1 + i, a_1 + 1)$, $i < 20$; ValueError for `length <= 0` or prec outside 2 to `MAX_PREC`; ArithmeticError where a value is not finite.
- Produces: `routes.beta_moments(a0: Fraction, a1: Fraction, length: Fraction) -> list[Mp] | None`: the values of `moments.beta` where `COMPILED` and `CTX.prec <= MAX_PREC`; None in pure mode, past the limit or on ArithmeticError.
- Produces: `kinds.integral`'s plain path: `t = beta_moments(...)`; where it is not None, `shifted([sign * x for x in t], b0)` with `sign = -1 if ends[1].odd else 1`; else the code of `7b22674`.

- [ ] **Step 1: Write the failing tests**

```python
INTEGRALS = {
    "constant": ([], F(-3), F(5, 2)),
    "abel ends": ([Factor(-HALF, F(0)), Factor(-HALF, F(7))], F(0), F(7)),
    "odd end": ([Factor(-THIRD, F(-2)), Factor(-HALF, F(3), odd=True)], F(-2), F(3)),
    "far": ([Factor(F(3, 2), F(1, 4)), Factor(F(-2, 3), F(250))], F(1, 4), F(250)),
}

@pytest.mark.parametrize("name", INTEGRALS)
def test_the_compiled_beta_integrals_are_as_accurate_as_mpmath(name):
    with CTX.workprec(359):
        got = kinds.integral(*INTEGRALS[name])
        with routes.reference():
            want = kinds.integral(*INTEGRALS[name])
            with CTX.workprec(359 + 64):
                exact = kinds.integral(*INTEGRALS[name])
    assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - 359))
```

Plus:
- `test_beta_moments_come_from_c` (skipped in pure mode): a spy on `moments.beta` sees one call for "abel ends".
- `test_beta_moments_at_a_pole_take_mpmath`: `kinds.integral([Factor(-HALF, F(0)), Factor(F(-3, 2), F(1))], F(0), F(1))` equals the reference bit for bit ($a_0 + a_1 + 2 = 0$).
- `test_the_compiled_beta_rejects_inputs_outside_its_rule`: `moments.beta` with `length` 0 and -1, `prec` 1 and `MAX_PREC + 1` raises ValueError.

- [ ] **Step 2: Run them**

Run: `... pytest tests/weights/test_routes.py -k beta`
Expected: FAIL: `moments` has no attribute `beta`.

- [ ] **Step 3: Implement `moments.beta`, its stub, `routes.beta_moments` and the plain path of `kinds.integral`**

In C at p = prec + GUARD: $A_0 = a_0 + 1$, $A_1 = a_1 + 1$ exact; $B_0 = \Gamma(A_0)\Gamma(A_1)/\Gamma(A_0 + A_1)$ by `arb_gamma` and `arb_rgamma`; $L^{a_0 + a_1 + 1}$ by `arb_pow`; then per $i$ the product, `nearest(prec)` and `pair`, $B \mathrel{*}= (A_0 + i)/(A_0 + A_1 + i)$ and the power times $L$. A division by an exact 0 leaves an indeterminate ball, which `pair` turns into ArithmeticError.

- [ ] **Step 4: Run the tests**

Run: `... pytest tests/weights/test_routes.py tests/weights/test_later.py`
Expected: all pass, the golden "beta" case too.

- [ ] **Step 5: Commit**

```bash
git commit -am "perf: take the Beta integrals of later problems in C"
```

### Task 3: Corrections in C and the binomials of an exponent

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (new `weighted_sums`), `src/openconv/_core/moments.pyi`
- Modify: `src/openconv/weights/routes.py` (new `weighted_sums`, `binomials`, `MAX_BINOMIALS`; `expansion`), `src/openconv/weights/kinds.py` (`correction`)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Consumes: `routes.pair` (Task 1).
- Produces: `moments.weighted_sums(rest, xs: Sequence[Fraction | int], weights: Sequence[tuple[int, int]], prec: int) -> list[tuple[int, int]]`: $\sum_k w_k W(x_k) x_k^m$, $m < 20$, `rest` as in `node_sums`; ValueError where the inputs leave `checked_rest`, the lengths differ, there are more than `MAX_NODES` nodes, prec is outside 2 to `MAX_PREC`, or a node lies on a singular point.
- Produces: `routes.weighted_sums(factors: Sequence[Factor], xs: Sequence[Fraction], weights: Sequence[Mp]) -> list[Mp]`: C within the limits of `node_sums`, else (or on ArithmeticError) `powers(total, w * value(factors, num(x)), num(x))` per node.
- Produces: `kinds.correction` returns `weighted_sums(problem.rest(idx), [p + j + theta for j in e.stencil], found)`.
- Produces: `routes.binomials(alpha: Fraction, count: int, prec: int) -> tuple[Mp, ...]` under `functools.lru_cache(maxsize=MAX_BINOMIALS)`, `MAX_BINOMIALS = 256`: `CTX.binomial(num(alpha), r)`, `r < count`, at prec bits; `expansion` takes `binomials(f.alpha, count, CTX.prec)` where `f.lift` is 0.

- [ ] **Step 1: Write the failing tests**

```python
WEIGHTED = {
    "powers": ([Factor(-HALF), Factor(HALF, 7)], [F(1, 3) + j for j in range(-2, 4)]),
    "logs and odd": ([Factor(-HALF, logs=1, unit=THIRD), Factor(F(-3, 10), 9, odd=True)], [F(2, 5) + j for j in range(1, 7)]),
    "lifted": ([Factor(-2, F(1, 4), logs=1, lift=F(3, 10))], [THIRD + j for j in range(6)]),
    "positive exponent hit": ([Factor(HALF, 2), Factor(-HALF, -1)], [F(j) for j in range(6)]),
    "far nodes": ([Factor(-HALF, F(1, 2)), Factor(-HALF, 10**6 + F(2, 5))], [10**6 + THIRD - j for j in range(6)]),
}

def weights_of(xs):
    return [(-1) ** k * CTX.sqrt(k + 2) for k in range(len(xs))]

@pytest.mark.parametrize("name", WEIGHTED)
def test_the_compiled_weighted_sums_are_as_accurate_as_mpmath(name):
    factors, xs = WEIGHTED[name]
    with CTX.workprec(359):
        w = weights_of(xs)
        got = routes.weighted_sums(factors, xs, w)
        with routes.reference():
            want = routes.weighted_sums(factors, xs, w)
            with CTX.workprec(359 + 64):
                exact = routes.weighted_sums(factors, xs, w)
    assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - 359))
```

Plus:
- `test_weighted_sums_come_from_c` (skipped in pure mode): a spy on `moments.weighted_sums` sees one call for "powers".
- `test_weighted_sums_refuse_a_node_on_a_singular_point` with `COMPILED` True and False: `routes.weighted_sums([Factor(-HALF, F(2, 3))], [F(-1, 3), F(2, 3)], [CTX.one] * 2)` raises ValueError matching "where the weight is infinite".
- `test_weighted_sums_take_mpmath_past_the_limits`, parametrized over `MAX_NODES` 4 (6 nodes), `MAX_PARTS` 1 and `MAX_PREC` 100, with `moments.weighted_sums` replaced by `fail`: the result equals the reference bit for bit.
- `test_the_compiled_weighted_sums_give_the_same_bits_from_threads`: 8 calls of `moments.weighted_sums` at 136, 170, 203 and 236 bits in a pool of 4 equal those made alone.
- `test_the_compiled_weighted_sums_reject_inputs_outside_their_rule`: a unit 0, `MAX_PARTS + 1` factors, 2 nodes and 1 weight, `prec` 1 and `MAX_PREC + 1` raise ValueError.
- `test_expansion_takes_the_binomials_of_an_exponent_once(monkeypatch)`: with `CTX.binomial` wrapped by a counter on the instance and `routes.binomials.cache_clear()`, `expansion(Factor(F(-2, 7)), num(3), 8)` then `expansion(Factor(F(-2, 7), 5), num(5), 8)` call it 8 times, and the first result equals `[CTX.binomial(num(F(-2, 7)), r) / 3**r for r in range(8)]`.

- [ ] **Step 2: Run them**

Run: `... pytest tests/weights/test_routes.py -k "weighted or binomials"`
Expected: FAIL: `routes` has no attribute `weighted_sums`, and 16 calls of `CTX.binomial`.

- [ ] **Step 3: Implement `moments.weighted_sums`, its stub, `routes.weighted_sums`, `routes.binomials` and the changes to `correction` and `expansion`**

In C, as `node_sums`: `checked_rest`, `open_rest`, `fill_rest`, `clear_rest`; per node the gaps $x_k - a_j$ as exact Fractions into fmpz quotients, rounded once at p and taken at their midpoints; `gap_weight`; the weight $w_k$ by `set_pair`; the powers of $x_k$ into the 20 sums. The singular-node message names $x_k$ as a Fraction and the exponent of `rest[S.hit - 1]`.

- [ ] **Step 4: Run the tests**

Run: `... pytest tests/weights -x`
Expected: all pass, the golden "correction" and "expansion" cases too.

- [ ] **Step 5: Commit**

```bash
git commit -am "perf: take the corrections of later problems in C and keep the binomials of an exponent"
```

### Task 4: Timings and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Section 8.36: table and gate)
- Modify: `docs/reference/changelog.md` (one line under "### Plans and backends", after the M7e11 line)

- [ ] **Step 1: Time cold first plans, master against the branch, in two interleaved rounds**

Run `$SP/m7e11/cold.py` with each tree's `.venv` and `PYTHONPATH` on: log-data, riesz-data and exp-data at 500, abel-data at 500 and 2000.
Expected: log-data at most 0.65 of master's, abel-data at 2000 at most 0.85.

- [ ] **Step 2: Write the table and the gate's result into Section 8.36 and the changelog line**

The line names the symptom (cold first plans with data points, on kernels whose later problems take shifts, Beta integrals and corrections), the timings with their conditions, "Results agree with those before to about 1e-30 relative" or the measured bound, and "No action is needed."

- [ ] **Step 3: Check the docs build and the full suite**

Run: `NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs build --strict -q -d $SP/m7e12/site`, then the full suite with `-n 4 -rf` under `MemoryMax=6G`.
Expected: no warnings; all pass.

- [ ] **Step 4: Commit**

```bash
git commit -am "docs: time the sums of later problems in C"
```
