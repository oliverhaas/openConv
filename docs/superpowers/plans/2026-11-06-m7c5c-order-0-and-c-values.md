# M7c5c: Order 0 and C Values of Kernel 19 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The third plan of M7c5 (design Section 9): plans of order 0 run in the core, and the core computes the value of kernel 19 in C, which takes 85 % of its core plan at M7c2 (design Section 8.3).

**Architecture:** Task 1 lifts the rows "order 0" of `core.reason` and `analyse`: at order 0 the core's `term` adds the plain rule on the left-out nodes in $[lo, hi]$, half weights at the range ends, and finds no sites, as `Sites.term` does. Task 2 makes the value of kernel 19 a callable class, `Screened`, that the core recognizes: `Kern.values` computes it in C where the series of $_0F_1$ or the closed form of $i_l$ holds, and calls the class in Python on the other entries. Task 3 times both and updates the documents.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (the design), Sections 6.4, 7, 8.3 and 9 (M7c). The behavior reference is `src/openconv/trapezoid.py` (`Sites.term`, `:497-552`, the order-0 branch at `:536-541`) and `src/openconv/kernels/builtin.py` (`_log_i`, `_log_k` and `screened_multipole`, `:316-376`).

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. Facts probed on master after M7c4b:
- `Sites.term` at order 0 appends `(i, j, index, 0.5 if j in (lo, hi) else 1.0)` for each left-out node `j` in `[lo, hi]` that is neither a place of the term nor blocked, and runs no `correct`. Family nodes are not skipped at order 0 (the absorber that takes their weight exists only from order 1). The core's `term` (`sites.pyx`, `cdef int term`) has the same loop for order 1 and up, with `P.r.voids` for the blocked nodes (the plan has no own families in the core, so blocked is void).
- A difference kernel with complex points, such as `1 / ((r - y)^2 + a^2)` declared at $y \pm i a$, falls back with "a complex point" in `analyse` before `CoreFMM` reads its Toeplitz form, at every order. The row "a complex offset of the Toeplitz form" (`fmm.pyx:64-65`) is reached only once complex points plan in the core, so it moves to M7d with them.
- `Kern.values` (`kernel.pyx`) calls the kernel in Python once per block where it has a value; the M7c2 profile puts 85 % of the core plan of kernel 19 at $n = 2000$ there, at about 170 ns per entry in `scipy.special.hyp0f1`.
- `test_the_core_kernel_agrees_with_numpy` compares `describe(sites).outer` with the kernel at `rtol=1e-12` for the names of `KERNELS`, "19-1" among them; `test_the_core_kernel_of_several_terms_agrees_with_numpy` asserts equal arrays for kernels with a value, "19-1" among the names of `MULTI`.

Tests and scripts run throttled and in a memory cap, because the machine is shared and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-06-m7c5c-order-0-and-c-values
```

`P2` is for probes and single test files, `P4` for `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. `uv run` rebuilds the extensions where a `.pyx` or `.pxd` file changed; never run it while a pytest runs in the background. Rebuild with `timeout 900 uv run python -c "import openconv._core.sites"` and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan. The series region: $|x| \le$ `SERIES` = 40, where the positive series of $_0F_1(; l + 3/2; x^2 / 4)$ converges in at most about 60 terms. The closed region: $x \ge \max(40, l (l + 1))$, where the finite sum of $e^{-x} i_l(x)$ has terms that fall by at least half each and $e^{-2x}$ is below $10^{-34}$. The rest: every other entry, and every entry whose $y$ or $r$ is not finite.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10).
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself. The core never warns.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- No new build or runtime dependency: the C value of kernel 19 uses `libc.math` only.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: a hook checks each `git commit` against the lines the branch adds in `*.py` and `*.md` files: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7c5c-order-0-and-c-values` from an up-to-date master (after M7c5b), commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **Order 0 on a grid of two nodes, and with the output on a node** (Task 1): the range is one step, both nodes are range ends with half weights, and a kernel point on a node takes no weight. Expected: the plain rule of the Python planner. Tests: the n = 3 cases of `ORDER_ZERO` at shifts 0 and 0.5.
2. **Order 0 with data, result forms and extra families** (Task 1): the family nodes take the plain weight, a void node none, and limit rows come from `limits.rows`. Expected: the plain rule, the void nodes and the limit rows of the Python planner. Tests: the `DATA`, `RESULT` and family names of `ORDER_ZERO`.
3. **Kernel 19 where $\kappa r$ crosses the regions** (Task 2): entries in the series, closed and rest regions in one block, at $l$ from 0 to 1000 and $\kappa$ from 1 to 2000. Expected: the Python value within $10^{-11}$ relative, the accuracy that `test_screened_multipole_keeps_its_digits_where_the_bessels_overflow` holds it to at $l = 1000$ (`hyp0f1` takes `exp` of `gammaln(l + 3/2)` there), and NaN and infinity where it has them. Test: `test_the_core_value_of_kernel_19_agrees_with_numpy`.
4. **Kernel 19 at $y$ or $r$ of 0, negative or not finite** (Task 2): $0 / 0$ and the logs of negative numbers give NaN in C as in NumPy; infinite positions go to the rest. Expected: the NaN and infinity pattern of the Python value. Test: the same, with the grid points, 0 and negative positions in the block.
5. **Kernel 19 under threads** (Task 2): `Kern.values` keeps no state between calls beyond the Kern's fixed $l$ and $\kappa$. Expected: equal values from two threads. Test: the agreement tests, which plan in xdist workers; no new test.

**Spec changes for review:** plans of order 0 run in the core (Task 1, design 7 and 9); the value of kernel 19 is computed in C (Task 2, design 6.4 and 9); the row "a complex offset of the Toeplitz form" moves from M7c5 to M7d with the complex points (Task 3, design 7 and 9).

---

### Task 1: Order 0 in the core

**Files:**
- Modify: `src/openconv/core.py` (`reason`: drop the row "order 0"), `src/openconv/_core/sites.pyx` (`analyse`: drop the row "order 0"; `term`: the order-0 branch)
- Test: `tests/test_core.py`

**Interfaces:**
- Produces: `core.reason` without the row "order 0"; `analyse` plans order 0, with `Analysis.plain()` holding shares 0.5 and 1.0.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, drop the row `(K.abel, GRID, {"order": 0}, "planner: Python (order 0)")` from `test_summary_says_why_the_python_planner_took_a_plan`, and add after it:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_plan_of_order_0_plans_in_the_core():
    conv = oc.Conv(K.abel(), GRID, order=0, output_shift=0.5)
    rule = Sites(K.abel(), GRID, order=0, theta=0.5).rule()
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, rule.corrections)  # noqa: SLF001
```

After `FAMILY_PLANS`, add

```python
ORDER_ZERO = [
    pytest.param(name, 0, start, theta, n, id=f"{name}-k0-s{start}-t{theta}-n{n}")
    for name in (*PLANS, *MULTI, *LATER, *SINGULAR, *LOGS, *DATA, *RESULT, *FAMILIES, *MULTI_FAMILIES)
    for start in (0, 0.5)
    for theta in (0.0, 0.5)
    for n in (3, 60)
]
```

and `+ ORDER_ZERO` to the parameters of `test_the_core_plans_agree_with_the_python_plans`.

- [ ] **Step 2: Run them to make sure they fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -k "k0- or order_0 or why_the_python" > $WS/task1-red.txt 2>&1; tail -n 15 $WS/task1-red.txt`
Expected: FAIL. The `ORDER_ZERO` cases raise `Fallback("order 0")` and fail on `EXPECTED_FALLBACKS.get(...)`, and `test_a_plan_of_order_0_plans_in_the_core` fails on `planner: Python (order 0)`.

- [ ] **Step 3: Plan order 0**

Drop the row `(lambda: options["order"] == 0, "order 0")` from `core.reason` and the row `(not sites.order, "order 0")` from `analyse`. In `term`, at `P.k == 0` the loop over the left-out nodes skips a node that is void or a place of the term (not a family node) or outside `[lo, hi]` (not at its ends), writes the share 0.5 at `lo` and `hi` and 1.0 inside, and `term` returns 0 instead of calling `correct`. Rebuild.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -k "k0- or order_0 or why_the_python" > $WS/task1-green.txt 2>&1; tail -n 12 $WS/task1-green.txt`
Expected: PASS. A case where the Python planner raises takes the branch of the test that expects its error or a `Fallback`.

- [ ] **Step 5: Run `tests/test_core.py` and the tests of order 0 elsewhere**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py tests/test_builtins_log.py tests/test_trapezoid.py -n 4 -q > $WS/task1-suite.txt 2>&1; tail -n 5 $WS/task1-suite.txt`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/core.py src/openconv/_core/sites.pyx tests/test_core.py
git commit -m "feat(core): plan order 0 in the core"
```

### Task 2: The value of kernel 19 in C

**Files:**
- Modify: `src/openconv/kernels/builtin.py` (`Screened`; `screened_multipole` builds its value and its terms from it), `src/openconv/_core/kernel.pxd` and `kernel.pyx` (`Kern.screened`, `Kern.kappa`, `Kern.logdf`; `describe`; `Kern.values`; the C functions), `src/openconv/_core/kernel.pyi` if `Kern` gains a Python attribute (it does not: the new fields are `cdef`)
- Test: `tests/test_core.py`

**Interfaces:**
- Produces: `openconv.kernels.builtin.Screened(m: int, kappa: float)`, a frozen dataclass with `__call__(y, r) -> np.ndarray` (the value of kernel 19, as now) and `bessels(lo, hi) -> np.ndarray` (as now); `screened_multipole` passes `value=Screened(m, k)` and its terms call `Screened.bessels`. `Kern.screened` is $l$ where the kernel's value is a `Screened`, else -1.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, after `test_the_core_kernel_agrees_with_numpy`:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("l", [0, 1, 3, 8, 30, 1000])
@pytest.mark.parametrize("kappa", [1.0, 37.0, 2000.0])
def test_the_core_value_of_kernel_19_agrees_with_numpy(l, kappa):  # noqa: E741
    sites = Sites(K.screened_multipole(l, kappa), GRID, order=6)
    rng = np.random.default_rng(1)
    s = np.concatenate([rng.uniform(-0.5, 1.5, (40, 7)), np.tile(np.r_[GRID.t[:5], 0.0, np.inf], (5, 1))])
    t = np.concatenate([rng.uniform(-0.5, 1.5, (40, 9)), np.tile(np.r_[GRID.t[:7], 0.0, -GRID.t[3]], (5, 1))])
    got = describe(sites).outer(s, t)
    with np.errstate(all="ignore"):
        want = sites.kernel_in_t(s[:, :, None], t[:, None, :])
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_array_equal(np.isinf(got), np.isinf(want))
    ok = np.isfinite(want)
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-11, atol=np.finfo(float).tiny)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_takes_the_value_of_kernel_19_in_c(monkeypatch):
    sites = Sites(K.screened_multipole(1, 1.0), GRID, order=6)
    rng = np.random.default_rng(2)
    s, t = rng.uniform(0.01, 1.5, (40, 7)), rng.uniform(0.01, 1.5, (40, 9))
    want = sites.kernel_in_t(s[:, :, None], t[:, None, :])
    kern = describe(sites)
    monkeypatch.setattr(builtin.Screened, "__call__", lambda *_: pytest.fail("the Python value"))
    np.testing.assert_allclose(kern.outer(s, t), want, rtol=1e-13, atol=0)
```

with `from openconv.kernels import builtin` among the imports. The `atol` of `np.finfo(float).tiny` covers values past $e^{-708}$, where `exp` rounds to fewer digits than its argument has. In `test_the_core_kernel_of_several_terms_agrees_with_numpy`, the branch for kernels with a value asserts equal arrays for every name but "19-1", which takes `np.testing.assert_allclose(got, want, rtol=1e-13, atol=0)` (C and NumPy round the logs apart).

- [ ] **Step 2: Run them to make sure they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_core.py -q -k "kernel_19" > $WS/task2-red.txt 2>&1; tail -n 8 $WS/task2-red.txt`
Expected: FAIL in `test_the_core_takes_the_value_of_kernel_19_in_c` with "the Python value" (or an `AttributeError` on `builtin.Screened` before Step 3a); `test_the_core_value_of_kernel_19_agrees_with_numpy` passes, since the core still calls NumPy.

- [ ] **Step 3: `Screened` and the C value**

a. In `builtin.py`, move `bessels` and `value` of `screened_multipole` into a frozen dataclass `Screened(m: int, kappa: float)` with the same NumPy code, and build the terms' `inner` and `outer` from `Screened.bessels`. Run `pytest tests/test_builtins_radial.py -q -k screened`: it passes unchanged.

b. In `kernel.pxd`, `Kern` gains `cdef int screened` (-1 by default), `cdef double kappa` and `cdef double logdf`, the log of $(2l + 1)!!$, which `describe` computes as `math.log(math.prod(range(1, 2 * l + 2, 2)))`. `describe` sets them where `isinstance(kernel.value, Screened)` and the kernel's support is "all" (`Kernel.__call__` masks the value by the support).

c. In `kernel.pyx`, three `noexcept nogil` functions, each a port of the NumPy code where it can be:
- `log_k(int m, double x) -> double`: `_log_k`, the same recursion, rescale at `RESCALE` and logs.
- `log_i(int m, double x, double logdf, bint *rest) -> double`: in the series region, `log(S) - x` with `S` the sum of $t_0 = 1$, $t_k = t_{k-1} z / ((m + 1/2 + k) k)$, $z = x^2 / 4$, until $t_k \le 2^{-56} S$; in the closed region, `logdf - (m + 1) log(x) - log(2) + log(sum)` with `sum` the alternating sum of $u_0 = 1$, $u_k = u_{k-1} (m + k)(m - k + 1) / (2 k x)$ for $k = 1 \dots m$; elsewhere `rest[0] = True`.
- `screened_value(int m, double kappa, double logdf, double y, double r, bint *rest) -> double`: any `y` or `r` that is not finite sets `rest`; else `lo`, `hi` the smaller and larger, then `pow(lo / hi, m) / hi * exp(log_i(m, kappa * lo) + log_k(m, kappa * hi) - kappa * (hi - lo))` in that order, which is NumPy's (`pow`, not `npow`, as `**` calls it).

In `Kern.values`, where `self.screened >= 0`: a `nogil` loop writes every entry and gathers the indices of the rest, then one call of `self.value` on the rest's `y` and `r` as flat arrays fills them in. Rebuild.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_core.py -q -k "kernel_19 or kernel_agrees or several_terms_agrees" > $WS/task2-green.txt 2>&1; tail -n 8 $WS/task2-green.txt`
Expected: PASS.

- [ ] **Step 5: Run the kernel 19 plans and the radial tests**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py tests/test_builtins_radial.py tests/test_fmm.py -n 4 -q > $WS/task2-suite.txt 2>&1; tail -n 5 $WS/task2-suite.txt`
Expected: all pass, the "19-1" agreement cases among them.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/kernels/builtin.py src/openconv/_core/kernel.pxd src/openconv/_core/kernel.pyx tests/test_core.py
git commit -m "feat(core): compute the value of kernel 19 in C"
```

### Task 3: Times and documents

**Files:**
- Create: `$WS/timing.py` (scratch, not committed)
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 6.4, 7, 8.3, a new 8.10, 9), `docs/reference/changelog.md`, `docs/backends-and-accuracy.md`

- [ ] **Step 1: Time the plans**

`$WS/timing.py` follows the M7c5a timing script, with warm plans only: kernel 19 with $l = 1$, $\kappa = 1$ at order 6 on `Uniform(h = 3 / (n - 0.5), n, start = h / 2)` with output shift 0.5 as in Section 8.3, and kernel 12 at order 0 on `Uniform(h = 3 / n, n)` with output shift 0.5, for n = 2000 and 10^4. Run it when no pytest runs and the load is below 3, under `$P4`, and ledger the rows and the load.
Expected: the core plan of kernel 19 takes at least 3 times less than at M7c2 (244 ms at n = 2000); the order-0 plans are faster in the core; the results agree within 1e-12.

- [ ] **Step 2: Update the design**

Section 6.4: the value of kernel 19 is computed in C where the series or the closed form holds, else in Python. Section 7: drop "order 0" from the rows of `core.reason` that remain, and move "a complex offset of the Toeplitz form" to the complex points of M7d. Section 8.3: the sentence "M7c5 takes into C the values of the built-ins that dominate a plan." ends with "(M7c5c, Section 8.10)". A new Section 8.10 with the table of Step 1. Section 9: M7c5c is order 0 and the C value of kernel 19; M7d adds the complex offset of the Toeplitz form.

- [ ] **Step 3: Update the changelog and the guide**

A changelog entry under "### Plans and backends", symptom first: plans of order 0 took the Python planner and now plan in the core; plans of `screened_multipole` take about N times less, with the times of Step 1. End with "No action is needed." In `docs/backends-and-accuracy.md`, the list of what the core plans adds "plans of order 0".

- [ ] **Step 4: Build the docs and run the package test**

Run: `.venv/bin/mkdocs build --strict -d $WS/site > $WS/mkdocs.txt 2>&1; tail -n 3 $WS/mkdocs.txt; PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_package.py -q 2>&1 | tail -n 2`
Expected: the build ends without warnings, and the package test passes.

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/specs/2026-11-01-compiled-core-design.md docs/reference/changelog.md docs/backends-and-accuracy.md
git commit -m "docs: record the times of order 0 and the C value of kernel 19"
```
