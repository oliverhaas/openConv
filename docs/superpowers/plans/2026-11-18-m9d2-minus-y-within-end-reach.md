# M9d2 The Far Preimage of −y within End Reach Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Range ends and one-sided sites hold a real point that the map sends off the axis, such as $r = -y$ of `abel()` and `stieltjes()`, within end reach, as they hold far complex points; and the folded series of range ends takes its Taylor products in C, so that this costs little.

**Architecture:** `Sites.positions` and the core's `positions` mark a far sent point distant, as they mark a far complex point, where W can hold it as the pair factor $|t - \tau|^{2\alpha}$ of M8e: no logs, no odd sign, no family that mixes (`Sites.pairable`). `tables.fold` takes the Taylor coefficients of its factors from a new `routes.taylor`, which calls a new `moments.taylor` in C (Arb) within its limits and keeps the mpmath code in pure mode, under `routes.reference()` and past the limits.

**Tech Stack:** Cython 3, FLINT/Arb (`expansion`, `lifted_expansion`, `product` of `moments.pyx`), mpmath reference, pytest.

**Spec:** `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (Section 8, M9b and M9d: the range end of the DoubleExp start leaves $-y$ in $u$, M9d2 holds it), `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 4.2 and the line on Log grids in Section 18 that kept $-y$ in $u$ at range ends; the folded class in Section 9.3), `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Section 8.18, distant points; this plan adds 8.39).

## Global Constraints

- Python 3.14; build with `source $SP/flint.env` and the uv `setup.py build_ext --inplace` command of the ledger; run with `PYTHONPATH=<worktree>/src`.
- Every count gets a `MAX_` with a clear `ValueError` (user rule 2026-09-30).
- Docstrings at most 3 lines, lines at most 120 characters, comment sentences at most 25 words, no comments in test files and no narrating test docstrings.
- `OPENCONV_PURE=1`, `routes.reference()` and the shipped archive keep the mpmath code bit for bit.
- C results need not equal mpmath's bits: they stay within 4 times mpmath's error against `prec + 64` bits, or $2^{10 - \text{prec}}$.
- The core and the Python planner find the same sites and plans (`same_sites`, `same_matrix` of `tests/test_core.py`).
- Probes and timings with the probe prefix, interleaved, on a quiet machine (load < 2).
- `.venv/bin/ty check src tests` clean before the merge.

## Review Focus

- A sent point straight above a range end (the site $y$ of `abel()` on a Log grid holds $-y$ at $d = 0$, lift $\pi/h$): `moments.taylor` must take $d = 0$ off the axis, as `lifted_expansion` does.
- A far sent point with logs, an odd sign or in a family that mixes: both planners leave it in $u$ at range ends and raise nothing (Task 2, Step 1).
- Order 0, where every lifted point is far: the core and Python agree (Task 2 adds an order-0 case to the core tests).
- A sent point whose position is not finite in steps, or past int64: Python leaves it out of `distant`; the core keeps it loose, so it continues, or falls back past int64, as for complex points.
- `moments.taylor` at its limits: `count` past `MAX_TAYLOR_TERMS`, more than `MAX_PARTS` factors, `prec` past `MAX_PREC`, a value that is not finite; `routes.taylor` takes mpmath there, and threads give the same bits.

---

### Task 1: The Taylor products of the folded series in C

**Files:**
- Modify: `src/openconv/_core/moments.pyx` (new `MAX_TAYLOR_TERMS`, `taylor`; the parts checks of `checked_series` shared with it)
- Modify: `src/openconv/_core/moments.pyi`
- Modify: `src/openconv/weights/routes.py` (new `taylor`)
- Modify: `src/openconv/weights/tables.py:347-360` (`fold`)
- Test: `tests/weights/test_routes.py`

**Interfaces:**
- Produces: `moments.taylor(parts, count, prec) -> list[tuple[int, int]]`, `parts` of 5-tuples `(d, e, logs, unit, lift)` as in `moments.series`; `MAX_TAYLOR_TERMS = 1024`.
- Produces: `routes.taylor(far: Sequence[tuple[Fraction, Factor]], count: int) -> list[Mp]`: the first `count` Taylor coefficients in $x$ of $\prod |x + d + i\,\text{lift}|^{\alpha} (\log(|x + d + i\,\text{lift}| / \text{unit}))^{\text{logs}}$ over the far factors $(d, f)$, sizes included.

- [ ] **Step 1: Write the failing tests** in `tests/weights/test_routes.py`

```python
TAYLOR = {
    "pair at the fold gap": [(F(12), Factor(-2, lift=F(1, 10**4)))],
    "straight above the end": [(F(0), Factor(-2, lift=12))],
    "logs": [(F(13), Factor(-1, logs=2, lift=HALF))],
    "pair and a real point": [(F(20), Factor(-2, lift=2)), (F(14), Factor(-HALF))],
    "sent log at its unit": [(F(30), Factor(-1, logs=1, unit=50, lift=40))],
}


@pytest.mark.parametrize("far", TAYLOR.values(), ids=TAYLOR.keys())
def test_the_compiled_taylor_series_is_as_accurate_as_mpmath(far):
    got = routes.taylor(far, tables.FOLD_TERMS)
    with routes.reference():
        want = routes.taylor(far, tables.FOLD_TERMS)
        with CTX.workprec(CTX.prec + 64):
            exact = routes.taylor(far, tables.FOLD_TERMS)
    assert worst(got, exact) <= max(4 * worst(want, exact), 2.0 ** (10 - CTX.prec))
```

Also, in the style of the `series` tests next to them: `test_taylor_comes_from_c` (a spy on `moments.taylor`, one call, skipped under `OPENCONV_PURE`), `test_taylor_takes_mpmath_past_the_limits` (`MAX_PARTS` 0, `MAX_TAYLOR_TERMS` 10 with count 40, `moments.taylor` raising `ArithmeticError`: the result equals the reference's), `test_the_compiled_taylor_gives_the_same_bits_from_threads` (precs 136, 170, 203, 236 twice, 4 threads) and `test_the_compiled_taylor_rejects_inputs_outside_its_rule` (`ValueError` for count 0 and `MAX_TAYLOR_TERMS + 1`, prec `MAX_PREC + 1`, `MAX_PARTS + 1` parts, logs `MAX_LOGS + 1`, unit 0, lift −1, $d = 0$ and $d = -1$ on the axis).

- [ ] **Step 2: Run them to see them fail**

Run: `PYTHONPATH=$PWD/src /home/ohaas/phd/openConv/.venv/bin/python -m pytest tests/weights/test_routes.py -k taylor -q`
Expected: FAIL: `routes` has no `taylor`.

- [ ] **Step 3: Implement**

`moments.taylor` at $p$ = `prec + GUARD`, the GIL released past the inputs: $c = 1$, then for each part $c \leftarrow c \cdot$ `expansion` (on the axis, with $\log(d/\text{unit})$) or `lifted_expansion` (off it) to `count` terms by `product`, and the scale $\prod |d + i\,\text{lift}|^{e}$ as in `series`; returns $c_r \cdot$ scale rounded by `nearest` to `prec` bits as pairs; `ArithmeticError` where one is not finite. Vectors of `count` entries.

`routes.taylor` calls it where `COMPILED`, `CTX.prec <= moments.MAX_PREC`, `len(far) <= moments.MAX_PARTS` and `count <= moments.MAX_TAYLOR_TERMS`, converting with `CTX.mpf`, and on `ArithmeticError` takes the mpmath code: `reduce(partial(product, count=count), (expansion(f, num(d), count) for d, f in far))` times `prod size(f, num(d))`.

`tables.fold`: `terms = routes.taylor([(-s * f.at, f) for f in problem.product], FOLD_TERMS)`, `c = -(s ** sum(f.odd for f in problem.product))`; the rest stays.

- [ ] **Step 4: Rebuild and run the tests**

Run: the build command, then `PYTHONPATH=$PWD/src /home/ohaas/phd/openConv/.venv/bin/python -m pytest tests/weights/test_routes.py tests/weights/test_rows.py -q -n 8`
Expected: PASS, `test_a_grid_end_after_far_complex_points_folds_their_series` among them.

- [ ] **Step 5: Run the weights, trapezoid, log and core tests, and the routes tests in pure mode**

Run: `PYTHONPATH=$PWD/src /home/ohaas/phd/openConv/.venv/bin/python -m pytest tests/weights tests/test_trapezoid.py tests/test_builtins_log.py tests/test_core.py tests/test_plan_digests.py -q -n 8`, then `OPENCONV_PURE=1` on `tests/weights/test_routes.py tests/weights/test_rows.py`.
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/moments.pyx src/openconv/_core/moments.pyi src/openconv/weights/routes.py src/openconv/weights/tables.py tests/weights/test_routes.py
git commit -m "perf: the Taylor products of folded range ends in C"
```

### Task 2: Range ends hold the far sent point within end reach

**Files:**
- Modify: `src/openconv/trapezoid.py` (`Sites.pairable` new; `located` uses it for the `NotImplementedError` of near points; `positions` and its docstring; the comment on `sent` in `located`)
- Modify: `src/openconv/_core/sites.pyx` (`plan_t.pairable`; the setup next to `called`; `positions`)
- Test: `tests/test_trapezoid.py`, `tests/test_builtins_log.py`, `tests/test_core.py`

**Interfaces:**
- Consumes: Task 1's `routes.taylor` through `tables.fold` (no call of its own).
- Produces: `Sites.pairable(power: Power) -> bool`: not `power.logs`, not `power.odd`, and `power not in self.mixing`.
- Produces: `plan_t.pairable`, `const uint8_t *`, one per located power plus one, filled from `sites.pairable`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_trapezoid.py`, replace `test_range_ends_leave_real_points_off_the_axis_in_u` by:

```python
def test_range_ends_hold_real_points_off_the_axis_within_end_reach():
    assert held(ABEL, 1 / 32, 6, 257) == set(range(256))
    assert held(ABEL, 1 / 64, 6, 513) == set()


def test_a_range_end_holds_minus_y_as_one_pair_factor():
    sites = every_site(ABEL, grids.Log(r0=0.01, h=1 / 32, n=257), order=6)
    assert {q.factor.alpha for s in sites for q in s.held if q.factor.lift} == {-1}


@pytest.mark.parametrize("flag", [{"logs": 1}, {"odd": True}], ids=["logs", "odd"])
def test_range_ends_leave_real_points_off_the_axis_with_logs_or_a_sign_in_u(flag):
    kernel = Kernel(Term(1.0, power(1, at=0), power(-0.5, at=lambda y: -y, **flag)), support="r > y")
    assert held(kernel, 1 / 32, 6, 257) == set()
```

In `tests/test_builtins_log.py`, next to `test_stieltjes_on_doubleexp_holds_minus_y_within_reach`:

```python
@pytest.mark.parametrize(
    ("grid", "bound"),
    [
        pytest.param(oc.grids.DoubleExp(r0=0.5, h=1 / 64, n=360), 2e-9, id="doubleexp"),
        pytest.param(oc.grids.Log(r0=1e-4, h=1 / 16, n=208), 5e-14, id="log"),
    ],
)
def test_stieltjes_holds_minus_y_within_end_reach(grid, bound):
    conv = oc.Conv(oc.kernels.stieltjes(), grid)
    pick = np.unique(np.r_[np.arange(12), np.linspace(0, conv.y.size - 1, 12).astype(int)])
    got = conv.execute(np.exp(-(grid.r**2)))[pick]
    with mp.workdps(30):
        start = mp.mpf(grid.r[0])
        want = [mp.quad(lambda r, v=v: mp.exp(-(r**2)) / (r + v), [start, v, 1, mp.inf]) for v in map(mp.mpf, conv.y[pick])]
    assert np.max(np.abs(got / np.array(want, float) - 1)) < bound
```

(Master: 7.3e-8 and 2.2e-12; the prototype rule: 4.2e-10 and 6.5e-15.)

In `tests/test_core.py`, add to `SENT_CASES`: `"abel-log-ends": (oc.kernels.abel(), oc.grids.Log(r0=0.01, h=1 / 32, n=129), {})` and `"stieltjes-de-ends": (oc.kernels.stieltjes(), oc.grids.DoubleExp(r0=0.5, h=1 / 64, n=200), {})`; and a test that the core finds the Python sites where range ends leave a sent point in $u$:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    ("flag", "order"),
    [({"logs": 1}, 6), ({"odd": True}, 6), ({}, 0)],
    ids=["logs", "odd", "order-0"],
)
def test_the_core_finds_the_sites_where_range_ends_leave_a_sent_point_in_u(flag, order):
    kernel = oc.Kernel(oc.Term(1.0, oc.power(1, at=0), oc.power(-0.5, at=lambda y: -y, **flag)), support="r > y")
    sites = Sites(kernel, oc.grids.Log(r0=0.01, h=1 / 32, n=129), order=order)
    same_sites(sites)
```

- [ ] **Step 2: Run them to see them fail**

Run: `PYTHONPATH=$PWD/src /home/ohaas/phd/openConv/.venv/bin/python -m pytest tests/test_trapezoid.py tests/test_builtins_log.py tests/test_core.py -q -n 8 -k "end_reach or pair_factor or logs_or_a_sign or sent or leave_a_sent"`
Expected: FAIL: `held(ABEL, ...)` is empty, the errors are 7.3e-8 and 2.2e-12, and the new `SENT_CASES` hold no `SENT` place. The logs and odd cases and the core's leave test pass already; they turn red under the naive rule in Step 3.

- [ ] **Step 3: Watch the naive rule fail, then implement**

First the naive rule, as `$SP/m9d-proto.diff` has it (`elif point[1]:` in `positions`, `P.pdist[loc] = P.pfar[loc] != 0 and lift != 0` in the core): the logs case holds 256 outputs and the odd case raises `ValueError` ("a lift must be 0 or more, and 0 for an odd factor"). Then the rule: `positions` puts a far point at a position into `distant` where `point[1] and (sigma.item(i).imag or self.pairable(power))`; `located` raises its `NotImplementedError` for near points where `not self.pairable(power)`, with the same messages. The core: `pairable = np.array([sites.pairable(p) for p in located] + [False], np.uint8)` next to `called`, and `P.pdist[loc] = P.pfar[loc] != 0 and lift != 0 and (P.sigma_im[loc * P.nout + i] != 0 or P.pairable[loc] != 0)`. Docstrings of `positions` and the `sent` comment of `located` say that range ends hold far sent points that W can pair.

- [ ] **Step 4: Rebuild and run the tests**

Run: the build command, then the command of Step 2.
Expected: PASS.

- [ ] **Step 5: Run the suite**

Run: the suite command of the ledger.
Expected: PASS, or digests of plans that hold $-y$ now changed: rule on each from what the plan holds, and update the stored digests only for plans on mapped grids with a sent point.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/trapezoid.py src/openconv/_core/sites.pyx tests/test_trapezoid.py tests/test_builtins_log.py tests/test_core.py
git commit -m "feat: range ends hold the far preimage of -y within end reach"
```

### Task 3: Gate, spec and changelog

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (new Section 8.39 before Section 9; the M9d2 pointer in Section 9)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (the paragraph on real points sent off the axis, line 154; the Log-grid line in Section 18, line 1069; the folded class, line 651)
- Modify: `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (M8e "Range ends still leave the point in $u$", M9b's last sentences, M9d)
- Modify: `docs/reference/changelog.md` (Plans and backends, after the M9d1 entry)

- [ ] **Step 1: Time the gate**

Cold first plans from an empty cache folder, `grid_of` of `benchmarks/tables.py`, master (`b91450c`, the main checkout) against the branch and against the prototype rule on Task 1's parent (`$SP/m9d-proto.diff`, scratch worktree), interleaved, two rounds, quiet machine: `abel()` on Log 256 and 2000 at order 2, Log 2000 and 10000 at order 6, DoubleExp 256 and 2000 at order 6, Atomic 2000 at order 6; `lorentzian()` on Log 2000 at order 2 (folds on master).
Gate: the cases the rule changes take at most 0.4 of the prototype's time; the cases it leaves (Log 2000 and 10000 at order 6, Atomic 2000) stay within 5 % of master; `lorentzian()` on Log 2000 at order 2 is faster than master.

- [ ] **Step 2: Write the spec and changelog**

Compiled-core spec 8.39 "The far preimage of $-y$ at M9d2": the rule (`pairable`, `pdist`), why logs, odd signs and families stay in $u$ ($\log|\varphi - \sigma| = 2\log|t - \tau| + $ a smooth part that W cannot hold), the accuracy (Stieltjes, the table of Task 2's test, and Abel on Log at order 2), the profile (`fold` 13.3 of 15.6 s of `abel()` on Log 2000 at order 2 under cProfile, its Taylor products 12.2 s), `moments.taylor` and its limits, and the gate table. Core spec: range ends and one-sided sites hold the far sent point within end reach since M9d2 where W can pair it; the Log line of Section 18 keeps its numbers and says M9d2 reversed it, and why. Chains spec: M8e and M9b point to M9d2; M9d2 done. Changelog: the errors of `stieltjes()` and `abel()` near grid ends on Log and DoubleExp grids, symptom first, and the cold-plan cost.

- [ ] **Step 3: Commit**

```bash
git add docs/superpowers/specs docs/reference/changelog.md
git commit -m "docs: the far preimage of -y within end reach (M9d2)"
```
