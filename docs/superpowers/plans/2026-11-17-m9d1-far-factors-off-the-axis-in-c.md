# M9d1 Far Factors off the Axis in C Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A side whose far factors lie off the axis takes its moments in C, so that M9d2 can hold every preimage of $-y$ within end reach without cold plans that take seconds.

**Architecture:** `moments.series` takes a lift per far factor (Gegenbauer coefficients in Arb), and `routes.side` takes the large-gap series for far factors off the axis that lie far enough from the summed range. The Euler-Maclaurin route keeps its nodes and head, and takes its Taylor products and Bernoulli tail from a new `moments.em_tail`. Pure mode and `routes.reference()` keep the mpmath code unchanged.

**Tech Stack:** Cython 3, FLINT/Arb (`arb_hypot`, `arb_atan2`, `arb_sin_cos`, `arb_bernoulli_ui`, `_arb_poly_mullow`), mpmath reference, pytest.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 8.27, 8.37; this plan adds 8.38) and `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (M9b in Section 8: the range end leaves $-y$ in $u$; this plan adds the M9d line).

## Global Constraints

- Python 3.14; build with `source $SP/flint.env` and the uv `setup.py build_ext --inplace` command of the ledger; run with `PYTHONPATH=<worktree>/src`.
- Every count gets a `MAX_` with a clear `ValueError` (user rule 2026-09-30).
- Docstrings at most 3 lines, lines at most 120 characters, comment sentences at most 25 words, no comments in test files.
- `OPENCONV_PURE=1`, `routes.reference()` and the shipped archive keep the mpmath code bit for bit.
- C results need not equal mpmath's bits: they stay within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$.
- Probes and timings with the probe prefix, interleaved, on a quiet machine (load < 2).
- `.venv/bin/ty check src tests` clean before the merge.

## Review Focus

- A far factor ahead of the site (d < 0) and off the axis by less than `SERIES_GAP` steps: the series misses a term of size $e^{-2\pi\,\text{lift}}$ that no cut sum shows, so `side` must not take it there.
- A lifted far factor with logs whose $|d + i\,\text{lift}|$ equals its unit: its log series starts at $x^\text{logs}$, as on the axis where $d$ equals the unit.
- A series with a None next to a lifted far factor: `plana` cannot take lifted factors, so Euler-Maclaurin fills it.
- `em_tail` near its limits: `terms` past `MAX_EM_TERMS`, more than `MAX_PARTS` factors, `prec` past `MAX_PREC`; `routes` falls back to mpmath there.
- Threads: `em_tail` and the lifted series release the GIL and give the same bits from several threads.

---

### Task 1: The series for far factors off the axis

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (`checked_series`, `series`, a new `lifted_expansion` next to `expansion`)
- Modify: `src/openconv/weights/routes.py` (`series`, `side`, a new `serves`)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Produces: `moments.series(parts, a, alpha, logs, sgn, prec)` with `parts` of 5-tuples `(d, e, logs, unit, lift)`, `lift >= 0`; `d > 0` where `lift == 0`, any `d` where `lift > 0`.
- Produces: `routes.serves(d: Fraction, f: Factor) -> bool`.
- Produces: `routes.lifted_sums(own, far, a, sgn) -> list[Mp]`, the present Euler-Maclaurin block of `side` (extra digits for the points ahead, then `euler_maclaurin`), unshifted.

- [ ] **Step 1: Write the failing tests**

Add to `SERIES` in `tests/weights/test_routes.py`, so that `test_the_compiled_series_is_as_accurate_as_mpmath` covers them (default set: raise `default` from 4 to 6 for the first two new ones):

```python
"far point off the axis behind": (Factor(-HALF), [(F(5), Factor(-1, lift=30))], F(1), 1),
"far point off the axis ahead": (Factor(0), [(F(-20), Factor(-HALF, lift=31))], HALF, -1),
"lifted log at its unit": (Factor(0), [(F(30), Factor(-HALF, logs=1, unit=50, lift=40))], HALF, 1),
"lifted and on the axis": (Factor(HALF, logs=1), [(F(1, 3), Factor(-2, lift=31)), (F(40), Factor(-HALF))], F(3, 4), 1),
```

`compiled_series` and every `parts` literal in the tests become 5-tuples `(d, e, logs, unit, lift)`. New tests:

```python
OFF_AXIS = [(F(30), F(1, 2)), (F(5), F(30)), (F(1, 3), F(31)), (F(-1, 2), F(31)), (F(-20), F(30))]


@pytest.mark.parametrize(("d", "lam"), both(*OFF_AXIS, default=3))
def test_series_matches_euler_maclaurin_off_the_axis(d, lam):
    own, far = Factor(-HALF), [(d, Factor(-1, lift=lam))]
    got = routes.series(own, far, F(1), 1)
    want = routes.lifted_sums(own, far, F(1), 1)
    assert None not in got
    assert worst(got, want) < 1e-38


@pytest.mark.parametrize(("d", "lam", "takes"), [(F(31), F(1, 2), True), (F(5), F(30), True), (F(-40), F(5), False), (F(3), F(12), False), (F(-1, 2), F(30), True)])
def test_side_takes_the_series_where_far_points_off_the_axis_serve(d, lam, takes, monkeypatch):
    calls = []
    monkeypatch.setattr(routes, "euler_maclaurin", lambda *args: calls.append(args) or [CTX.zero] * COUNT)
    routes.side(F(0), 1, F(1), Factor(-HALF), (Factor(-1, -d, lift=lam),))
    assert bool(calls) is not takes


def test_side_fills_a_series_of_lifted_factors_from_euler_maclaurin(monkeypatch):
    own, far = Factor(-HALF), (Factor(-1, -5, lift=30),)
    monkeypatch.setattr(routes, "series", lambda *_: [None] * COUNT)
    got = routes.side(F(0), 1, F(1), own, far)
    want = routes.lifted_sums(own, [(F(5), far[0])], F(1), 1)
    assert worst(got, want) < 1e-38
```

Add to `test_the_compiled_series_rejects_inputs_outside_its_rule`: `pytest.param({"parts": [(F(40), -HALF, 0, F(1), F(-1))]}, id="lift")`, and `pytest.param({"parts": [(F(-1), -HALF, 0, F(1), F(0))]}, id="d on the axis")`. The `"d"` case keeps `lift` 0.

- [ ] **Step 2: Run them to see them fail**

Run: `PYTHONPATH=$PWD/src /home/ohaas/phd/openConv/.venv/bin/python -m pytest tests/weights/test_routes.py -k "series or side" -q -x`
Expected: FAIL: `routes.lifted_sums` missing, 5-tuples rejected by `checked_series`.

- [ ] **Step 3: Implement**

In `moments.pyx`:
- `checked_series` takes 5-tuples, `lift >= 0` (else `ValueError`), `d > 0` only where `lift == 0`.
- `cdef void lifted_expansion(arb_ptr b, arb_ptr L, arb_ptr rev, arb_ptr out, const arb_t d, const arb_t lift, const arb_t e, const arb_t unit, int logs, slong p) noexcept nogil`: the coefficients of `routes.expansion` off the axis to `TERMS` terms: $\rho$ = `arb_hypot(d, lift)`, $\cos\varphi = d / \rho$, $\varphi$ = `arb_atan2(lift, d)`, $\mu = -e/2$, $c_0 = 1$, $c_1 = -2 \mu \cos\varphi$, $c_r = -(2 \cos\varphi\,(r + \mu - 1)\,c_{r-1} + (r + 2\mu - 2)\,c_{r-2}) / r$; for logs, $L_0 = \log(\rho / \text{unit})$, $L_r = (-1)^{r+1} \cos(r\varphi) / r$ by `arb_sin_cos` of $r\varphi$, multiplied in `logs` times with `product`; then $c_r \mathrel{/}= \rho^r$.
- `series` calls `lifted_expansion` where `lift > 0` and `expansion` as now where `lift == 0`; the scale takes $\rho^e$ off the axis and $d^e$ on it. `lead` sums the logs of the factors with $d = \text{unit}$ on the axis and $d^2 + \text{lift}^2 = \text{unit}^2$ off it, exactly in Fractions.

In `routes.py`:
- `serves(d, f)`: on the axis `d >= SERIES_GAP`; off it `f.lift >= SERIES_GAP or (d > 0 and d * d + f.lift**2 >= SERIES_GAP**2)`. Docstring: the large-gap series misses a term of about $e^{-2\pi\,\text{lift}}$ from a point ahead of the site.
- `series` sends lifted parts to C: the `on_axis` gate goes; `parts = [(d, f.alpha, f.logs, f.unit, f.lift) for d, f in far]`.
- `side`: `if all(serves(d, f) for d, f in far)`: the series; its Nones from `plana` where no far factor is lifted, else from `lifted_sums`. Lifted far factors that do not serve go to `lifted_sums` as now. `lifted_sums` holds the present block (`ahead`, `CTX.extradps(extra_digits(...))`, `euler_maclaurin`).

- [ ] **Step 4: Rebuild and run the tests**

Run: the build command of the ledger, then `PYTHONPATH=$PWD/src /home/ohaas/phd/openConv/.venv/bin/python -m pytest tests/weights/test_routes.py -q`
Expected: PASS, including `test_one_side_matches_the_lorentzian_closed_form` (its $c = -61/2$, $\lambda = 3$ case now takes the series).

- [ ] **Step 5: Run the weights, trapezoid and log tests**

Run: `PYTHONPATH=$PWD/src /home/ohaas/phd/openConv/.venv/bin/python -m pytest tests/weights tests/test_trapezoid.py tests/test_builtins_log.py tests/test_grids.py -q -n 8`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/moments.pyx src/openconv/weights/routes.py tests/weights/test_routes.py
git commit -m "perf: the large-gap series in C for far factors off the axis"
```

### Task 2: The Euler-Maclaurin tail in C

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (new `checked_em`, `em_tail`, `MAX_EM_TERMS`)
- Modify: `src/openconv/weights/routes.py` (`euler_maclaurin`)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Consumes: `lifted_expansion`, `expansion` and `product` of Task 1, generalized to a length `n` (`TERMS` stays the length of `series`).
- Produces: `moments.em_tail(parts, x0, terms, sgn, prec) -> list[tuple[int, int]]`, the 20 values `tail[i]` of `routes.euler_maclaurin` rounded to `prec` bits; `parts` holds `(dist, alpha, logs, unit, lift)` per local factor, `dist = x0 - at`, `dist > 0` where `lift == 0`. `MAX_EM_TERMS = 4096`.

- [ ] **Step 1: Write the failing tests**

```python
EM = {
    "lifted behind": (Factor(-HALF), [(F(3), Factor(-1, lift=F(5, 2)))], F(1), 1),
    "lifted ahead, sums past it": (Factor(0), [(F(-23, 10), Factor(-2, lift=1))], HALF, 1),
    "own logs, two lifted": (Factor(-HALF, logs=1), [(F(2), Factor(-HALF, lift=3)), (F(7), Factor(-1, lift=F(1, 10)))], F(1), -1),
    "lifted logs and on the axis": (Factor(HALF), [(F(4), Factor(-HALF, logs=1, lift=2)), (F(6), Factor(-HALF))], F(3, 4), 1),
}


def em(own, far, a, sgn):
    with CTX.extradps(routes.extra_digits(routes.EM_GAP + 3)):
        return [+x for x in routes.euler_maclaurin(own, far, a, sgn)]


@pytest.mark.parametrize(("own", "far", "a", "sgn"), both(*EM.values(), default=2), ids=list(EM))
def test_the_compiled_euler_maclaurin_is_as_accurate_as_mpmath(own, far, a, sgn):
    got = em(own, far, a, sgn)
    with routes.reference():
        want = em(own, far, a, sgn)
        with CTX.workprec(CTX.prec + 64):
            exact = em(own, far, a, sgn)
    bound = max(4 * worst(want, exact), 2.0 ** (10 - CTX.prec))
    assert worst(got, exact) <= bound


@pytest.mark.skipif(os.environ.get("OPENCONV_PURE") == "1", reason="the Python reference computes every moment")
def test_the_euler_maclaurin_tail_comes_from_c(monkeypatch):
    calls = []
    compiled = moments.em_tail
    monkeypatch.setattr(moments, "em_tail", lambda *args: calls.append(args) or compiled(*args))
    em(*EM["lifted behind"])
    assert len(calls) == 1


@pytest.mark.parametrize("change", ["parts", "terms", "error"])
def test_euler_maclaurin_takes_mpmath_past_the_limits(change, monkeypatch):
    if change == "parts":
        monkeypatch.setattr(moments, "MAX_PARTS", 0)
    if change == "terms":
        monkeypatch.setattr(moments, "MAX_EM_TERMS", 1)
    if change == "error":
        monkeypatch.setattr(moments, "em_tail", fail, raising=False)
    got = em(*EM["lifted behind"])
    with routes.reference():
        assert got == em(*EM["lifted behind"])


def compiled_tail(prec):
    return moments.em_tail([(F(41), -HALF, 1, F(1), F(3)), (F(38), -HALF, 0, F(1), F(0))], F(38), 120, 1, prec)


def test_the_compiled_tail_gives_the_same_bits_from_threads():
    precs = [236, 270, 303, 336] * 2
    alone = {p: compiled_tail(p) for p in precs}
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(compiled_tail, precs))
    assert found == [alone[p] for p in precs]


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"prec": moments.MAX_PREC + 1}, id="prec"),
        pytest.param({"terms": 0}, id="terms 0"),
        pytest.param({"terms": moments.MAX_EM_TERMS + 1}, id="terms"),
        pytest.param({"sgn": 2}, id="sgn"),
        pytest.param({"parts": [(F(40), -HALF, 0, F(1), F(0))] * (moments.MAX_PARTS + 1)}, id="parts"),
        pytest.param({"parts": [(F(40), -HALF, moments.MAX_LOGS + 1, F(1), F(0))]}, id="logs"),
        pytest.param({"parts": [(F(40), -HALF, 0, F(0), F(0))]}, id="unit"),
        pytest.param({"parts": [(F(40), -HALF, 0, F(1), F(-1))]}, id="lift"),
        pytest.param({"parts": [(F(0), -HALF, 0, F(1), F(0))]}, id="dist"),
    ],
)
def test_the_compiled_tail_rejects_inputs_outside_its_rule(change):
    args = {"parts": [(F(40), -HALF, 0, F(1), F(0))], "x0": F(40), "terms": 120, "sgn": 1, "prec": 236}
    with pytest.raises(ValueError):
        moments.em_tail(**(args | change))
```

- [ ] **Step 2: Run them to see them fail**

Run: `PYTHONPATH=$PWD/src /home/ohaas/phd/openConv/.venv/bin/python -m pytest tests/weights/test_routes.py -k "euler or tail" -q`
Expected: FAIL: `moments.em_tail` missing.

- [ ] **Step 3: Implement**

`em_tail` at $p$ = `prec + GUARD`, $n = 2\,\text{terms} + 20$, the GIL released past the inputs:
- $w$ = sgn, then for each part $w \leftarrow w \cdot \text{size} \cdot \text{expansion}$ to $n$ terms by `_arb_poly_mullow`; size is $|\text{dist} + i\,\text{lift}|^\alpha$, the expansion that of `expansion` (on the axis, $d$ = dist) or `lifted_expansion` (off it).
- `tail[i]`, $i < 20$: $w_0/2$ at $i = 0$, less $\sum_k B_{2k}/(2k)\,w_{2k-1-i}$ for $k$ from $\max(1, \lfloor (i + 2)/2 \rfloor)$ to terms, $B_{2k}$ from `arb_bernoulli_ui`, stopped as `routes.euler_maclaurin` stops: after the first term whose midpoint and the previous one's are both below $2^{1 - \text{prec}} |w_0|$.
- Ruling to ledger if `_arb_poly_mullow` misses the accuracy test: `product` by `arb_dot` instead.

`routes.euler_maclaurin` keeps its mpmath body for pure mode and past the limits (`CTX.prec > MAX_PREC`, more than `MAX_PARTS` local factors, `terms > MAX_EM_TERMS`, `nodes > MAX_NODES`, `ArithmeticError`). In C it takes `moments.em_tail`, then `shifted(tail, x0)`, `node_sums(local, a, 0, nodes)` times sgn, less `head` as now.

- [ ] **Step 4: Rebuild and run the tests**

Run: the build command, then `PYTHONPATH=$PWD/src /home/ohaas/phd/openConv/.venv/bin/python -m pytest tests/weights/test_routes.py -q`
Expected: PASS.

- [ ] **Step 5: Run the weights, trapezoid, log and grid tests in both modes**

Run: `PYTHONPATH=$PWD/src /home/ohaas/phd/openConv/.venv/bin/python -m pytest tests/weights tests/test_trapezoid.py tests/test_builtins_log.py tests/test_grids.py tests/test_plan_digests.py -q -n 8`, then the same with `OPENCONV_PURE=1` on `tests/weights/test_routes.py`.
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/moments.pyx src/openconv/weights/routes.py tests/weights/test_routes.py
git commit -m "perf: the Taylor products and Bernoulli tail of Euler-Maclaurin in C"
```

### Task 3: Gate, spec and changelog

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (new Section 8.38 before Section 9; the M9d1 pointer)
- Modify: `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (Section 8: an M9d line after M9c)
- Modify: `docs/reference/changelog.md` (Plans and backends)

- [ ] **Step 1: Time the gate**

Cold first plans of `oc.Conv(oc.kernels.abel(), grid)` from an empty cache folder, `grid_of` of `benchmarks/tables.py`, master (`731e80c`, a scratch worktree with its own build) against the branch, interleaved, two rounds, quiet machine: DoubleExp $n = 91$ and $256$, Atomic $n = 91$ and $256$, Log $n = 256$. Also the prototype rule of M9d2 (`$SP/m9d-proto.diff` applied in a scratch worktree on the branch) at DoubleExp 256 and Atomic 256, as the cost M9d2 will meet.
Gate: DoubleExp $n = 91$ at most 0.3 of master; no case slower than master by more than 5 %.

- [ ] **Step 2: Write the spec and changelog**

Spec 8.38 "Far factors off the axis at M9d1": the profile (15 Euler-Maclaurin calls take 3.19 of 3.24 s of the DoubleExp 91 plan under cProfile, the Taylor products 1.8 s of them), the probe of the series off the axis (1e-40 against Euler-Maclaurin at $|d + i\lambda| \ge 30$; None at 12 and at 16.8 ahead), the rule of `serves`, `em_tail`, the limits, the table of Step 1 and whether the gate holds. Chains spec Section 8: "M9d. Every preimage within reach." with M9d1 (Section 8.38 of the compiled-core spec), M9d2 (range ends and one-sided sites hold the far preimage of $-y$ within end reach) and M9d3 (the other preimages). Changelog: cold plans on mapped grids with complex points near the axis, symptom first.

- [ ] **Step 3: Commit**

```bash
git add docs/superpowers/specs docs/reference/changelog.md
git commit -m "docs: far factors off the axis in C (M9d1)"
```
