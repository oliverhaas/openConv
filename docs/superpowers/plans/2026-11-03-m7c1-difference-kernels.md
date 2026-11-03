# M7c1: Difference Kernels in the Compiled Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The first plan of M7c (design Section 9): plans of difference kernels of one term on Uniform grids (kernels 1, 5, 6, 7 and 8, and user kernels declared `difference=True`) planned by the core, with T from their Toeplitz form in C: the dense matrix from a table of lags, the FMM with shared operators, and, for the FMM of every other core plan, far pairs at rates of their own.

**Architecture:** The sites of these plans already run in the core (a probe at `cfa07c6` agrees with the Python planner within 2.8e-15 on kernels 1, 5, 6, 7 and 8); only `Sites.toeplitz` reads the Python sites' `left`. Task 1 gives core sites the Toeplitz form. Task 2 builds the core's dense matrix from it. Task 3 ports the shared path of `backends/fmm.py` (`Shared`, the admission per `b - a`, `Diagonal` groups and the `Diagonals` near field) to `_core/fmm.pyx`, with one call of the form's core per level and C loops for the tests of each operator. Task 4 ports `Slots.own` and the recording of pairs at rates of their own, so that the core FMM no longer leaves those plans. Task 5 lifts the gate and updates the documents.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy (`cython_blas`), setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (the design), Sections 3 (goal 4), 5, 6.4, 6.6, 6.8, 8 and 9 (M7c); the core spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 10, 11 and 17. The behavior reference is `src/openconv/backends/fmm.py` (`Shared`, `FMM.admit`, `FMM.batch`, `_group`, `Slots.own`, `_tilt`, `diagonals`) and `src/openconv/backends/dense.py` (`terms`). Line numbers below are those of `cfa07c6`.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. Facts probed on `cfa07c6`:
- `core.reason` (`core.py:30-63`) sends every kernel with `difference=True` to Python with "a difference kernel". With that row removed, `CoreSites(...).rule()` raises `AttributeError: 'CoreSites' object has no attribute 'left'` in `Sites.toeplitz` (`trapezoid.py:1423`, via `node_weights` and `kept_pair`). With a shim for `left`, core plans of kernels 1, 5, 6, 7 and 8 at order 6 agree with Python plans within 2.8e-15 of the largest output, at n = 300 and 2000.
- Warm plans with that shim, Python against core: n = 300, 34 to 78 ms against 1.4 to 13 ms; n = 2000, kernels 5, 6 and 8, 288 to 430 ms against 6.5 to 9.0 ms; kernel 1 leaves the core with "a far pair at rates of its own" and kernel 7 (Riesz) takes 808 ms in the core against 529 ms in Python, since the core FMM has no shared operators and evaluates the kernel on every pair of boxes.
- The Python shared FMM at n = 2000 (order 6, default eps): Gaussian, p = 15, depth 7, setup 4.4 ms, apply 0.57 ms; Riesz, p = 15, setup 8.5 ms, apply 0.81 ms, with 1 to 6 operators per level and 619 near pairs of leaves.
- Every difference built-in in the core has real offsets (the curves `t = s + u` of its points and supports); `Toeplitz.offsets` holds them as complex numbers with zero imaginary parts.
- The Python FMM takes no rates of their own on a shared form (`fmm.py:456`: `not self.shared`), so Task 4 serves the core plans without a Toeplitz form: those of the slice of M7b, and difference kernels whose form `toeplitz` refuses.

Tests and scripts run throttled and in a memory cap, because the machine is shared and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-03-m7c1-difference-kernels
```

`P2` is for probes and single test files, `P6` for the default suite with `-n 4` (about 23 minutes). `uv run` rebuilds the extensions where a `.pyx` or `.pxd` file changed; never run it while a pytest runs in the background. Rebuild with `timeout 900 uv run python -c "import openconv._core.fmm, openconv._core.dense"` and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`.

**Terms.**
- Core plan, Python plan, Fallback, agree: as in the M7b2 plan (`docs/superpowers/plans/2026-11-01-m7b2-core-sites.md`, Terms).
- Form: the `Toeplitz(core, left, right, offsets, power)` of a plan (`backends/__init__.py`), from `Sites.toeplitz`. Its terms are `left[i] core(u) right[j]` with `u = (j - i - first - theta) h`.
- Diagonal: the far pairs of one level and rate at one `d = b - a`, which share one operator (`fmm.Diagonal`).
- Own pair: a far pair at rates of its own (`fmm.Own`).
- Criterion 4: the bound of `Reference.check` in `tests/test_fmm.py`.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state.
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot build T, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself. The core never warns. A `ValueError` that a method `CoreSites` inherits from `Sites` raises (as `not_finite`) is the Python planner's own message and stays.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks. Python runs per plan, per level of the tree and per batch of pairs: there it builds arrays with NumPy and calls the form's core once per level and batch.
- Floats: extensions build with `-ffp-contract=off` and `-fno-math-errno`. Kernel values of a form come from its `core` callable on NumPy arrays, computed as the Python FMM and dense backends compute their arguments, so that the core's values are bitwise those of the Python backends.
- No FFT anywhere; it is never a fast path.
- Upper limits (user rule 2026-09-30): every count and size has a `MAX_` constant or is bounded by one; the C FMM keeps `MAX_BLAS` for the sizes of each BLAS call.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: a hook checks each `git commit` against the lines the branch adds in `*.py` and `*.md` files: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7c1-difference-kernels` from an up-to-date master (`git pull` first), commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **A form whose core is not finite at a kept pair** (Tasks 1 and 3). Riesz at `u = 0` with an output on a node (theta 0): the pair is left out by its site, so the form holds, and the near blocks hold an infinite entry that must be zero with its pair subtracted, never a nan in T f. `test_the_core_fmm_meets_criterion_4[7-0.7-...]` at start 0 covers it, and `test_the_core_finds_the_kept_pair_of_the_python_planner` pins the pair search.
2. **One-sided supports at the diagonal** (Tasks 2 and 3). Kernels 5, 6 and 8 are zero for `r >= y`; a lag at `u = 0` must be zero in the dense matrix and the near blocks, and far pairs with `b < a` (or `b > a`) drop or take the one rate. The dense test compares bitwise with `Dense`, the FMM test compares the pairs with the Python FMM.
3. **Grids of one or two levels** (Task 3). At n = order + 2 every pair is near and the far groups are empty; `test_the_core_fmm_takes_the_pairs_of_the_python_fmm` runs n = 8.
4. **Own pairs at the coarsest levels** (Task 4). A pair at rates of its own on level 1 or 2 has boxes of hundreds of points; the tilts span `exp(lam (first + k) h)` over the whole box. `test_the_core_fmm_takes_far_pairs_at_rates_of_their_own` runs `OWN()` on `OWN_GRID` (4000 points) against criterion 4.
5. **Copies and threads of a shared core FMM** (Task 3). Deep copies, pickles and parallel `execute` of a core plan of a difference kernel give the serial result. `test_a_core_plan_copies_and_executes_in_threads_alike` gains a Riesz case.

## Spec changes for review

1. **The Toeplitz form takes the node weights** (Task 1). `Sites.toeplitz(weights)` takes the weights of `left_out`, which `points` has, instead of computing `node_weights` again; core sites find the first kept pair at a lag from the core's left-out pairs.
2. **No C formulas for the built-ins' callable coefficients** (Tasks 2 and 3, against design 6.4, "Built-in kernels carry C implementations"). The form's core is called on whole arrays, once per level of the FMM, once for the near field and once for the lags of the dense matrix: m + n - 1 values for a dense matrix, a few thousand per level for the FMM. The Gaussian and the causal exponential keep their NumPy formulas; the probe's times leave no budget that C formulas would fix.
3. **Shared operators in the core** (Task 3, design 6.6). The C FMM of a plan with a form admits one operator per level, rate and `b - a`, tests it by the offsets of the form (`Shared.clear`) and the condition `(|b - a| + 1) / 2`, and applies each diagonal with one matrix product per run of consecutive boxes and column. A complex offset gives `Fallback("a complex offset of the Toeplitz form")`; complex points come with M7d.
4. **Rates of their own in the core** (Task 4, design 7 and M7b3 spec change 5). The C FMM keeps the pairs at rates of their own, as `FMM.batch` finds them, and applies them as `Slots.own`. `Fallback("a far pair at rates of its own")` goes.
5. **The gate** (Task 5, design 7). Difference kernels of one term without a value, logs, principal values or jumps plan in the core; `summary()` names the next reason for the others (the Hilbert kernel: "a principal value").
6. **M7b closes and M7c splits** (Task 5, design 8.1, 9 and 10; core spec 17). The author accepted the M7b4 results on 2026-11-03: M7b closes without M7b5, and every kernel goes to the core in M7c and M7d. M7c takes five plans: M7c1, difference kernels; M7c2, kernels of several terms and kernels with a value (4, 14 at m >= 2, 17 to 20 where they lie on Uniform grids); M7c3, logs, kinks the plan keeps, principal values and jumps (9, 10, 11 and the rest of 17); M7c4, data and result forms with their extra families and limit rows; M7c5, parity, order 0, output shifts that do not snap and what the core still leaves to Python on Uniform grids.
7. **Descriptive changes:** design Sections 7 and 8.2 (the difference kernels in the core and their times), core spec 10, 11 and 17, `docs/backends-and-accuracy.md`, `docs/reference/api.md` and the changelog.

---

### Task 1: The Toeplitz form of core plans

**Files:**
- Add to git: `docs/superpowers/plans/2026-11-03-m7c1-difference-kernels.md`
- Modify: `src/openconv/trapezoid.py:1401-1441` (`toeplitz`), `:1555-1574` (`points`); `src/openconv/plan.py:325`; `src/openconv/core.py:66-90` (`CoreSites`)
- Test: `tests/test_core.py`

**Interfaces:**
- Produces: `Sites.toeplitz(self, weights: np.ndarray) -> Toeplitz | str`, with `weights` the node weights of `left_out()`; `Sites.points` passes its `weights`. `plan.py:325` calls `sites.toeplitz(sites.node_weights()[0])` (Python sites only: the fft backend is a reason of its own).
- Produces: `CoreSites.kept_pair(self, lags: np.ndarray, weights: np.ndarray) -> tuple[int, int] | None`, the pair `Sites.kept_pair` gives: the first `(i, j)` by output, then node, with `i - j` in the ascending `lags`, `0 <= j < n`, `weights[j] != 0` and `(i, j)` not among `self.analysis.left()`. NumPy over all outputs at once (keys `i * n + j`, `np.isin` against the left-out keys, `np.lexsort`), no loop per output.
- Produces in `tests/test_core.py`: `DIFFERENCE = {"1": lambda: K.gaussian(0.5), "5": lambda: K.causal_exponential(0.5), "6": K.running_integral, "7-0.2": lambda: K.riesz(0.2), "7-0.7": lambda: K.riesz(0.7), "8-0.5": lambda: K.riemann_liouville(0.5), "8-1.5": lambda: K.riemann_liouville(1.5)}` and `PLANS = {**KERNELS, **DIFFERENCE}`; `FAST`, `SLOW`, `python_sites` and `test_the_core_plans_agree_with_the_python_plans` run over `PLANS`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, add `DIFFERENCE` and `PLANS` after `KERNELS`, build `FAST` and `SLOW` over `PLANS`, and look kernels up in `PLANS` in `python_sites` and in the agreement test. Extend `agree`:

```python
def agree(core_rule, python):
    ...  # the four existing checks
    got, want = core_rule.points.toeplitz, python.points.toeplitz
    assert (got is None) == (want is None)
    if want is not None:
        np.testing.assert_allclose(got.left, want.left, rtol=1e-12, atol=0)
        np.testing.assert_allclose(got.right, want.right, rtol=1e-12, atol=0)
        assert (got.offsets, got.power) == (want.offsets, want.power)
```

Add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", DIFFERENCE)
@pytest.mark.parametrize(("start", "theta"), [(0, 0.0), (0.5, 0.0), (0, 0.5)])
def test_the_core_finds_the_kept_pair_of_the_python_planner(name, start, theta):
    args, options = (DIFFERENCE[name](), U(h=1 / 64, n=60, start=start / 64)), {"order": 6, "theta": theta}
    python = Sites(*args, **options)
    found = core.CoreSites(*args, **options)
    weights = python.left_out()[0]
    lags = np.arange(-59, len(python.y))
    for some in (lags, lags[::7], lags[lags <= 0], lags[lags >= 0]):
        assert found.kept_pair(some, weights) == python.kept_pair(some, weights)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "kept_pair or agree_with_the_python_plans" -x`
Expected: FAIL with `AttributeError: 'CoreSites' object has no attribute 'left'` on a `DIFFERENCE` case.

- [ ] **Step 3: Implement `toeplitz(weights)` and `CoreSites.kept_pair`**

As the Interfaces block says. `toeplitz` keeps its order of checks and its messages.

- [ ] **Step 4: Run them to verify they pass**

Run: the command of Step 2 without `-x`, then `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_plan.py tests/test_trapezoid.py`
Expected: PASS. If a `DIFFERENCE` case of `FAST` leaves the core with a `Fallback`, record it in `EXPECTED_FALLBACKS` with a ruling in the ledger, unless the Python planner plans it (then it is a defect to fix).

- [ ] **Step 5: Time the new fast cases**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "DIFFERENCE or 1-k or 5-k or 6-k or 7- or 8-" --durations=5`
Expected: the new cases take at most 60 s on 4 workers. If they take longer, the `FAST` orders of `DIFFERENCE` shrink to (1, 6, 19), with a ruling.

- [ ] **Step 6: Commit**

```bash
git add docs/superpowers/plans/2026-11-03-m7c1-difference-kernels.md src/openconv/trapezoid.py src/openconv/plan.py src/openconv/core.py tests/test_core.py
git commit -m "feat(core): give the plans of difference kernels in the core their Toeplitz form"
```

### Task 2: The core's dense matrix from the form

**Files:**
- Modify: `src/openconv/_core/dense.pyx` (`matrix`), `src/openconv/_core/dense.pyi`
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `points.toeplitz` and `points.layout` of Task 1.
- Produces: `dense.matrix(kern, points)` builds, where `points.toeplitz` and `points.layout` are set, `where(keep, (left[i] c[j - i + m - 1]) right[j], 0)` from one call `c = core((np.arange(-(m - 1), n) - first - theta) h)` over the lags, with `keep` as now (`right[j] != 0`, not left out, inside the support by the comparisons of `s` and `t` that `kern_outer` makes); a kept term that is not finite gives `Fallback("a term that is not finite")`. Without a form it is unchanged.

- [ ] **Step 1: Write the failing test**

Extend `DENSE = {**PLANS, "two-sided": ...}` and add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", DIFFERENCE)
@pytest.mark.parametrize("start", [0, 0.5])
def test_the_core_dense_matrix_of_a_toeplitz_form_is_the_python_one(name, start):
    sites, rule = core_points(name, 60, start)
    assert rule.points.toeplitz is not None
    got = core.CoreDense(describe(sites), rule.points).matrix
    np.testing.assert_array_equal(got, Dense(rule.points).matrix)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q tests/test_core.py -k "toeplitz_form_is_the_python_one"`
Expected: FAIL with mismatched elements on the Gaussian and Riesz cases (kernel values at `t - s` rounded differ from the form's values at `u`).

- [ ] **Step 3: Implement the form path of `matrix`**

Fill each row from the lag table in C, then reuse `keep` with `scale = left` and `w = right`.

- [ ] **Step 4: Run the dense tests to verify they pass**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "dense"`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/dense.pyx src/openconv/_core/dense.pyi tests/test_core.py
git commit -m "perf(core): build the dense matrix of a Toeplitz form from one table of lags"
```

### Task 3: Shared operators in the core FMM

**Files:**
- Modify: `src/openconv/_core/fmm.pyx` (`setup`, `traverse`, `admit`, new `shared_batch`, `diagonals`, `run`), `src/openconv/_core/fmm.pyi`, `src/openconv/core.py:115-146` (`CoreFMM`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `points.toeplitz` of Task 1.
- Produces: `fmm.setup(kern, points, eps)` returns the key `"shared": bool`. Where `points.toeplitz` is set:
  - rates are `python.rates(python.Shared(form, tree), tree)`, `left` and `right` are `form.left` and `form.right`, and an offset with a nonzero imaginary part raises `Fallback("a complex offset of the Toeplitz form")`;
  - `far[level][rate]` is `{"d": int64 (k,), "starts": int64 (k,), "a": int64 (pairs,), "ops": float (k, p, p) by columns}`: diagonal `q` adds `ops[q]` times the moments of box `a + d[q]` to box `a`, for `a` in `a[starts[q]:starts[q + 1]]`, ascending; diagonals in the order of `_group(shared=True)`;
  - `near` is `{"d", "starts", "a", "values": float (k, size, size) by columns, "indptr", "indices", "data"}` from `python.diagonals(points, tree, near)`: its blocks per `d` and its CSR of minus the left-out terms (int64 indices); a bad pair from it raises `Fallback("a term that is not finite")`.
- Produces: `fmm.shared_batch(core, double w, *, int level, double size, double eps, x, coefficients, shifts, offsets, d, rate, usable) -> (codes: int8 (k,), ops: (f, p, p) by columns)`: `FMM.batch` on the `Shared` kernel for one pair per key. `clear` runs in C in the order of `Shared.clear`; the kernel at the nodes is `core(d[:, None, None] * w + (x - x[:, None]))`, one call per batch; the zero, finite, flat (`EDGES`), noise and `resolved` tests are the C ones of `batch`, with the condition `(|d| + 1) / 2`.
- Produces: `CoreFMM.shared` is `setup`'s value; `run` applies the shared groups and near field by a new `cdef void diagonal(...) noexcept nogil`: `dst[a] += block times src[a + d]` with one `dgemm` per run of consecutive target boxes and column, a level holding `boxes` boxes of `rows` rows per column, then adds the minus CSR onto the targets by `csr_add`.
- Produces in `tests/test_core.py`: `core_far_pairs(group)` reads both layouts (`"boxes"` or `"d"`), and the FMM tests run over `PLANS`.

- [ ] **Step 1: Write the failing tests**

Parametrize `test_the_core_fmm_takes_the_pairs_of_the_python_fmm` and `test_the_core_fmm_meets_criterion_4` over `PLANS`, and add:

```python
def core_far_pairs(group):
    if "d" in group:
        a = group["a"]
        d = np.repeat(group["d"], np.diff(np.r_[group["starts"], len(a)]))
        return list(zip(a.tolist(), (a + d).tolist(), strict=True))
    ...  # the existing reader


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", DIFFERENCE)
def test_the_core_fmm_shares_the_operators_of_the_python_fmm(name):
    sites, rule = core_points(name, 300, 0.5)
    python = fmm.FMM(rule.points, FMM_EPS)
    backend = core.CoreFMM(describe(sites), rule.points, FMM_EPS)
    assert backend.shared and python.shared
    got = [len(group["d"]) for level in backend.far for group in level]
    assert got == [len(groups) for level in python.groups for groups in level]
```

and a Riesz case `("fmm", "7-0.7")` in `test_a_core_plan_copies_and_executes_in_threads_alike` (parametrize it by `(backend, name)` with the existing `("dense", "12")` and `("fmm", "12")`).

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "fmm"`
Expected: FAIL: `shares_the_operators` on `assert backend.shared`, and the Gaussian cases with `Fallback: a far pair at rates of its own`.

- [ ] **Step 3: Implement the shared admission**

In `admit`, where the form is set: the pairs not held take one representative per key `d * 2 + rate` (`np.unique` with `return_index` and `return_inverse`, as `FMM.admit`), `shared_batch` codes them in `CHUNK` keys at a time, and the codes and operator indices spread back by `inverse`. The far pairs sort by `(rate, a, b)`, and each rate's pairs group by operator, stable, into the dict of the Interfaces block. `traverse` and the support filter stay as they are.

- [ ] **Step 4: Implement the shared near field and the apply**

`diagonals` converts `python.diagonals`' result to the dict of the Interfaces block. `run` takes `diagonal` for the near field and each far group where `backend.shared`, and `csr_add(m, indptr, indices, data, &G[0], N, ch, &O[first], N)` for the minus CSR right after the near field.

- [ ] **Step 5: Run the FMM tests to verify they pass**

Run: the command of Step 2.
Expected: PASS, except the cases of `test_a_far_pair_at_rates_of_its_own_leaves_the_core` (unchanged until Task 4).

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/fmm.pyx src/openconv/_core/fmm.pyi src/openconv/core.py tests/test_core.py
git commit -m "feat(core): share the FMM operators of a Toeplitz form in C"
```

### Task 4: Far pairs at rates of their own in the core FMM

**Files:**
- Modify: `src/openconv/_core/fmm.pyx` (`own`, `batch`, `admit`, `traverse`, `setup`, `run`), `src/openconv/_core/fmm.pyi`, `src/openconv/core.py` (`CoreFMM.own`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: the non-shared path of `setup` (unchanged by Task 3).
- Produces: `own(...)` returns its rates through two `double *` arguments. `batch` gives code `OWN = 3` (the code of `backends.fmm`) to a pair that `own` resolves and returns `(code, ops, (index, lam_a, lam_b, tilted))`, `tilted` row by row as `FMM.batch` gives it. `setup` returns `"own"`: one `python.Own(a, b, lam_a, lam_b, ops)` per level, sorted by `(a, b)` as `FMM.admit` sorts it, and `"bases"`: per level with own pairs, `(up, down)` of shape `(size_l, p)` with `size_l = size << (depth - level)`, `up = basis((k + t0) 2 / size_l)`, `down = basis((k + s0) 2 / size_l)`, `t0 = (1 - theta) / 2 - size_l / 2`, `s0 = t0 + theta`. `CoreFMM.own` is that list, so `summary()` counts the pairs as it does for the Python FMM.
- Produces: `run` adds, after the far fields and before the scaling by `left`, the own pairs of each level: per pair and column, `mu = up^T (tilt(-lam_b, t0) * G[box b])`, `loc = ops mu`, `O[box a] += tilt(lam_a, s0) * (down loc)`, with `tilt` a C port of `fmm._tilt` (the same coarse and fine exponentials, multiplied in the same order) and work buffers of `size_l * ch + 2 p ch` doubles per level.

- [ ] **Step 1: Write the failing test**

Replace `test_a_far_pair_at_rates_of_its_own_leaves_the_core` with:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_fmm_takes_far_pairs_at_rates_of_their_own():
    sites = core.CoreSites(OWN(), OWN_GRID, order=6)
    points = sites.rule().points
    python = fmm.FMM(points, EPS)
    backend = core.CoreFMM(describe(sites), points, EPS)
    want = [sorted(zip(o.a.tolist(), o.b.tolist(), strict=True)) for o in python.own]
    assert [sorted(zip(o.a.tolist(), o.b.tolist(), strict=True)) for o in backend.own] == want
    assert sum(map(len, want)) > 0
    f = data(OWN_GRID.n)
    Reference(points, f).check(backend.apply(f), EPS)
```

- [ ] **Step 2: Run it to verify it fails**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q tests/test_core.py -k "rates_of_their_own"`
Expected: FAIL with `Fallback: a far pair at rates of its own`.

- [ ] **Step 3: Implement the recording and the apply**

As the Interfaces block says.

- [ ] **Step 4: Run the FMM tests to verify they pass**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_fmm.py tests/test_diagnostics.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/fmm.pyx src/openconv/_core/fmm.pyi src/openconv/core.py tests/test_core.py
git commit -m "feat(core): take far pairs at rates of their own in the core FMM"
```

### Task 5: Difference kernels plan in the core

**Files:**
- Modify: `src/openconv/core.py:30-63` (`reason`), `tests/test_core.py`, `tests/test_plan_digests.py:26-29` and `:83`
- Modify: `docs/backends-and-accuracy.md:163-165`, `docs/reference/api.md:130-132`, `docs/reference/changelog.md` (Plans and backends), `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 7, 8.1, 8.2 new, 9, 10), `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 10 intro, Section 11 after the table, Section 17 milestone paragraph)

**Interfaces:**
- Consumes: Tasks 1 to 4.
- Produces: `reason` without the row `(lambda: kernel.difference, "a difference kernel")`.

- [ ] **Step 1: Write the failing tests**

In `test_summary_says_why_the_python_planner_took_a_plan`, the Hilbert case expects `"planner: Python (a principal value)"`. Add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", DIFFERENCE)
@pytest.mark.parametrize("n", [60, 500])
def test_a_difference_kernel_plans_in_the_core(name, n):
    grid = U(h=1 / 64, n=n, start=0.5 / 64)
    conv = oc.Conv(DIFFERENCE[name](), grid, order=6)
    assert planner(conv) == "planner: core"
    f = data(n)
    Reference(Sites(DIFFERENCE[name](), grid, order=6).rule().points, f).check(conv._backend.apply(f), EPS)  # noqa: SLF001
```

In `tests/test_plan_digests.py`, `CORE` gains `"riemann-liouville": lambda: core.CoreSites(K.riemann_liouville(0.5), U(h=0.05, n=40), order=6)`, and its parametrization marks the names in `SLOW` slow, as `CASES` does.

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "summary_says_why or plans_in_the_core"`
Expected: FAIL: `planner: Python (a difference kernel)`.

- [ ] **Step 3: Drop the gate's row**

- [ ] **Step 4: Run the tests to verify they pass, and the digests**

Run: the command of Step 2, then `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -m "" tests/test_plan_digests.py`
Expected: PASS.

- [ ] **Step 5: Time difference kernels against the Python planner**

On a quiet machine (load average below 2, no suite running), time warm plans and the execute of one column of kernels 1 (sigma 0.5), 5 (tau 0.5), 6, 7 (alpha 0.5) and 8 (nu 0.5) at order 6, n = 2000 and 10^4, `Uniform(h = 3 / (n - 0.5), n)`, core and Python (`stored.PURE = True` in the same process), interleaved, best of 3 in each of 3 rounds, with a scratch script in `$WS`.
Expected: every core plan takes less time than the Python plan of the same kernel and size; record the table.

- [ ] **Step 6: Update the documents**

- `docs/backends-and-accuracy.md:163-165` and `docs/reference/api.md:130-132`: the core's slice reads "kernels of one term without logs, principal values or jumps on Uniform grids, difference kernels among them".
- Changelog, Plans and backends: one line: plans of difference kernels of one term (the Gaussian, the causal exponential, the running integral, Riesz and Riemann-Liouville kernels) plan in the compiled core, with the times of Step 5 at n = 2000.
- Design Section 7: the paragraph after the list says the difference kernels of one term are in the core since M7c1, with the gate rows that remain. Section 8.1: "**M7b stays open.**" becomes "The author accepted these results on 2026-11-03, and M7b closes." and the M7b5 paragraph starts "M7b5 was not taken. The profile stays as the record:". New Section 8.2, "Difference kernels at M7c1": the table of Step 5 and the protocol. Section 9: the M7b line ends "M7b closed with M7b4 (Section 8.1)"; the M7c line lists M7c1 to M7c5 as spec change 6 says. Section 10: under "The author decided", add "M7b closes with the results of M7b4, and every kernel goes to the core (2026-11-03)."
- Core spec Section 17: replace "in five plans" by "in four plans", drop "M7b5, the rest of goal 1 of the design (its Section 8.1);", list the M7c plans after "M7c, the rest of the real line on Uniform grids", replace the sentence "M7b stays open: ... so M7b5 takes the rest of goal 1." by "The author accepted these results on 2026-11-03, and M7b closes." and add "M7c1 is done (date, commit), with spec changes 1 to 6 of its plan." Section 11, after the table's paragraph on `CORE_DENSE_LIMIT`: the core's FMM shares operators on a Toeplitz form and takes far pairs at rates of their own.

- [ ] **Step 7: Run the default suite**

Run: `PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -q -n 4 > $WS/suite.txt 2>&1; tail -3 $WS/suite.txt`, then `timeout 900 uv run ty check src tests` and `timeout 900 uv run mkdocs build --strict -q`
Expected: all pass.

- [ ] **Step 8: Commit**

```bash
git add src/openconv/core.py tests/test_core.py tests/test_plan_digests.py docs/
git commit -m "feat(core): plan difference kernels in the core, close M7b and split M7c"
```
