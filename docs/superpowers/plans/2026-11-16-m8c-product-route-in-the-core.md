# M8c: The Product Route in the Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Plans of `Sampled(grid=W)` kernels build $T$ and $C$ in C and run on the core's dense and FMM backends, so that the plan at $n = 2000$ is at least 10 times faster than the Python plan and `execute` stays within 2 times of a declared kernel's plan on the same backend.

**Architecture:** A new `_core/interp` module holds the five built-in grid maps and the local interpolant in C, built from a Python `Interpolant` (its fits stay QR factors from NumPy). A new `_core/product` module holds $\kappa$ in C (built from a Python `Kappa`), `ProductKern`, a subclass of `Kern` whose `values` is $\kappa(y - r) + \text{sign}\,\kappa(y + r)$ so that `CoreDense` and `CoreFMM` take $T$ unchanged, and `Windows`, the rows of $C$ in C with the algorithm of `product._Assembly`. `product.plan` takes the core unless `OPENCONV_PURE=1` or a grid is `Mapped`; then the Python route of M8a/M8b runs unchanged and `summary` names why.

**Tech Stack:** Python 3.14, Cython 3, NumPy, SciPy, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md` (approved, 4af0f38), Sections 6.1 to 6.7, milestone M8c in Section 8. Behavior reference: `product.py` and `interpolant.py` at `cb0e107`. Profile of the Python plan at $n = 2000$ (Sinh data grid, `ga` with `FAMILY`, parity even, eps $10^{-12}$): dense 4.0 s ("kernel and C" 1.83 s, "T" 2.17 s), fmm 2.76 s ("kernel and C" 2.39 s, "T" 0.36 s); `Interpolant.values` inside `Kappa.__call__` 3.4 s, `_Assembly` about 2 s; `Kappa` 4.8 ms, `worst` 6.1 ms, `windows()` 2 ms (`$SP/m8c/prof.py`, `$SP/m8c/parts.py`).

**Paths.** The repository is `/home/ohaas/phd/openConv`; the branch `m8c-product-core` is a worktree at `$SP/wt-m8c` with its own `.venv` (`uv sync` builds the core). Define in each shell:

```bash
SP=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad
P8='systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
source $SP/flint.env
cd $SP/wt-m8c
T="OPENCONV_TEST_CACHE=$SP/m8c/cache PYTHONPATH=$SP/wt-m8c/src $P8 .venv/bin/python -m pytest -p no:cacheprovider -q"
```

Rebuild after each `.pyx`, `.pxd` or `.pyi` change (`timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.product"`), never during a pytest run.

## Global Constraints

- The Python route stays the reference and the fallback: `product.Kappa`, `Folded`, `_Assembly`, `Interpolant` and `windows` keep their behavior; with `OPENCONV_PURE=1` every product plan equals the plan of `cb0e107` bit for bit.
- Agreement of the core with Python: $\kappa$, $T$ and the rows of the data interpolant within $10^{-13}$ relative to the largest magnitude in their row or set of points; where $\kappa$ takes $\log|v|$, within $10^{-12}$ relative; rows of $C$ within $10^{-12}$ times the largest $|C_{ij}|$ of their row; `execute` of a core plan within $10^{-12}$ times the largest $|g|$ of the Python plan.
- Map kinds in C: Uniform ($t = r$), Log ($r_0 e^t$), Sinh ($r_0 \sinh t$), Atomic ($r_0 (e^t - 1)$), DoubleExp ($r_0 \exp(t - e^{-t})$), each with $\varphi$, $\varphi'$, the real inverse and the quotient of `grids.py`. A `Mapped` grid, as data grid or as $W$, raises `Fallback("a Mapped grid")` and the Python route plans.
- The DoubleExp inverse in C: $s = \log(r/r_0)$, then Newton on $F(t) = t - e^{-t} - s$ from $t_0 = s$ ($s \ge 0$) or $t_0 = -\log(1 - s)$ ($s < 0$); $F$ is increasing and concave and $F(t_0) < 0$, so the iterates rise to the root; stop when a step is below $4 \epsilon_{\text{mach}} \max(1, |t|)$ or after 60 steps.
- `backend="auto"` on the core takes dense up to `CORE_DENSE_LIMIT = 400` sources and the FMM above, as for every core plan (spec 6.6, core spec 11). `"fft"` raises as in M8a.
- `summary()` names the planner: `planner: product route in the core`, or `planner: product route in Python (<why>)` with why `OPENCONV_PURE=1`, `a Mapped grid` or `a term that is not finite`.
- No new public names and no new `MAX_` values: the C arrays are sized by `MAX_DEGREE = 15`, `MAX_FIT = 64`, `MAX_WINDOWS = 4`, `MAX_PIECE_NODES = 129` and 16 families or factors (`MAX_FIT` bounds the families of a fit at 15).
- Every `cdef` function that calls Python declares `except -1` (or returns an object); nogil helpers are `noexcept nogil`. New modules get `.pyi` stubs next to the others in `src/openconv/_core/`.
- Tests: no comments in test files, docstrings of 3 lines or fewer, one suite at a time, `ty check src tests` before the merge.

## Review Focus

1. **$x$ on a node of $W$, $x = 0$ under parity, and $x$ equal to $W$'s last node** (the edge of the decay rule, where Python takes `a > high` strictly): $\kappa$ in C equals `Kappa` there. Rows `on a node`, `at zero`, `at the last node` of `test_core_kernel_agrees_with_kappa` (Task 1).
2. **A $W$ that holds $r = 0$ inside, without parity, with two families** (the zone and the left fit) and a $W$ that starts past 0 (the gap fit, with and without parity): $\kappa$ in C equals `Kappa`. Rows `zone and left fits`, `gap fit`, `gap fit under parity` (Task 1).
3. **Window points on the gap piece under parity and quadrature points that round past the data grid's ends**: the rows of `Windows` equal those of `_Assembly`. Rows `gap under parity` and `ends` of `test_core_windows_agree_with_python` (Task 3).
4. **A kernel factor singular at $x = 0$ with `output_shift=0`**: $T$ in the core leaves out the same diagonal pairs as Python, and a plan whose $T$ holds a kept term that is not finite plans in Python and raises the Python route's error. `test_core_plan_leaves_out_the_singular_diagonal` and `test_a_term_that_is_not_finite_takes_the_python_route` (Task 2).
5. **`copy.deepcopy` and `pickle` of a core product plan**, dense and FMM: the copy executes to the same result. `test_core_product_plan_survives_deepcopy_and_pickle` (Task 2).

---

### Task 1: The interpolant and $\kappa$ in C, and the kernel of $T$

**Files:**
- Create: `src/openconv/_core/interp.pxd`, `src/openconv/_core/interp.pyx`, `src/openconv/_core/interp.pyi`
- Create: `src/openconv/_core/product.pyx`, `src/openconv/_core/product.pyi`
- Test: `tests/test_product.py`

**Interfaces:**
- Produces, in `interp.pxd` (cimported by `product.pyx`):
  - `cdef enum: LINEAR, EXPONENTIAL, HYPERBOLIC, SHIFTED, DOUBLE`; `ctypedef struct map_t: int kind; double r0`.
  - `cdef double map_phi(const map_t *m, double t) noexcept nogil`, likewise `map_dphi`, `map_inverse(m, r)` (the real inverse, as `np.real(map.inverse(r))`) and `map_quotient(m, t, tau)` (as `Map.quotient` at real points).
  - `ctypedef struct power_t: double alpha; bint odd; int logs`; `cdef double power_of(const power_t *f, double d) noexcept nogil`, as `Power.of` (0 where `logs` and `alpha > 0` at $d = 0$).
  - `ctypedef struct fit_t`: `first`, `m` (consecutive nodes), `lo`, `hi` (scale), `degree`, `family_degree`, `parity` (0 without), `k` and `cols[MAX_FIT]` (the kept basis columns), `const double *upper` ($k \times k$), `const double *qt` ($k \times m$), row-major.
  - `ctypedef struct interp_t`: `map_t map`, `n`, `p`, `t0`, `h`, `low`, `r_first`, `r_last`, `u0` (NaN without a zone), `weights[16]`, `nfamilies`, `families[16]`, flags `zone`, `left`, `gap`, `fit_t zone_fit, left_fit, gap_fit`.
  - `cdef int classify(const interp_t *I, double r, double *t) noexcept nogil`: the point class of `interpolant.py` (`STENCIL`, `ZONE_FIT`, `GAP_FIT`, `PAST`, `ZONE_LEFT`, same numbers), writing $t$ = `map_inverse(r)` where the class needs it; points below `low` return `-1`.
  - `cdef Py_ssize_t stencil(const interp_t *I, double t, double *w) noexcept nogil`: the first node and the $p + 1$ barycentric weights of `Interpolant._stencil`.
  - `cdef void fit_row(const interp_t *I, const fit_t *F, double x, double r, double *scratch, double *row) noexcept nogil`: the basis of `Interpolant._basis` at one point, the forward solve with $R^T$, times `qt`: the $m$ weights of `Fit.at`.
  - `cdef class Interp`: `cdef interp_t c` and `cdef object keep` (the arrays its pointers read); `Interp(interpolant)` raises `Fallback("a Mapped grid")` for any map other than the five.
- Produces, in `product.pyx`: `cdef class ProductKern(Kern)` and `def kern(kappa: openconv.product.Kappa, sign: int | None, grid: Grid) -> ProductKern`: phi of the data grid (None on Uniform), curves `[(1.0, 0.0)]`, `general = (partial(product._image, grid.map),)` under parity else `()`, and `values` = $\kappa(y - r) + \text{sign}\,\kappa(y + r)$ on the block in $r$.

- [ ] **Step 1: Write the failing tests** in `tests/test_product.py`

`test_core_kernel_agrees_with_kappa(case)`, parametrized over rows, each a Sampled kernel on its own grid and points $x$; the test builds `kappa = Kappa(kernel, 9, 1e-12)`, `k = core_product.kern(kappa, None, data_grid)` and asserts that `k.in_r(x[None, :], np.zeros((1, 1)))[0, :, 0]` agrees with `kappa(x)` as Global Constraints say, NaN where `kappa(x)` is NaN. Rows (W, samples, parity, form):
- `uniform`: `Uniform(h=1/32, n=400, start=0.0)`, $e^{-x^2}$, even; $x$ on 997 points of $[-12, 12]$.
- `log tail`: `LOG_W`, $e^{-x^2}$, even: logs on the tail.
- `sinh family`: `SINH`, `ga(SINH.r)`, even, `FAMILY`.
- `atomic odd`: `Atomic(r0=0.5, h=1/32, n=300)`, $x e^{-x}$, odd.
- `doubleexp`: `DoubleExp(r0=1.0, h=1/32, n=400, t0=-3.0)`, $e^{-x}$, even.
- `zone and left fits`: `Uniform(h=1/32, n=641, start=-10.0)`, $e^{-x^2}(1 + |x|^{1/2} + |x|^{3/2})$, no parity, form with families $|x|^{1/2}$ and $|x|^{3/2}$; $x$ within 0.6 of 0 included.
- `gap fit`: `Log(r0=1e-3, h=1/32, n=500)` with $e^{-x}$ and no parity at $x \ge 0$; `gap fit under parity`: the same grid, even.
- `kernel factor`: `SINH`, $e^{-x^2}$, even, form `Form(power(-0.5))`.
- `decayed and not`: `Uniform(h=1/32, n=200, start=0.0)` with $e^{-x}$ (not decayed past 6.2: NaN) and $e^{-x^2}$ (decayed: 0), even, $x$ to 10.
- `on a node`, `at zero`, `at the last node`: the `sinh family` kernel at $x$ = `SINH.r[[0, 1, 17, -1]]`, $\pm 0.0$, and `SINH.r[-1]`.

`test_core_kernel_folds_by_parity`: with sign 1 and -1, `k.in_r(y[None, :], r[None, :])` equals `Folded(kappa, sign)(y[:, None], r[None, :])` for the `sinh family` kernel on `G`'s points.

`test_core_kernel_takes_no_mapped_grid`: a kernel on `oc.grids.Mapped(...)` (the probe DE map of M8a's tests) raises `Fallback` with "a Mapped grid".

- [ ] **Step 2: Run them to verify they fail**

Run: `eval $T tests/test_product.py -k "core_kernel"`
Expected: FAIL at the import of `openconv._core.product`.

- [ ] **Step 3: Implement** `interp.pxd`, `interp.pyx` and the $\kappa$ part of `product.pyx`

`Interp.__init__` copies grid scalars, weights, families (`interpolant.families`) and each fit (`nodes[0]`, `nodes.size`, `scale`, `degree`, `family_degree`, `parity or 0`, `np.flatnonzero(cols)`, `upper`, `qt` as C-contiguous float arrays held in `keep`). The fit basis in C: Chebyshev $T_0 \ldots$ in $z$ by the recurrence, the even or odd ones under parity (columns `0::2` or `1::2` of degree $2q + 1$), then each family at $r$ times $T_0 \ldots T_{\text{family\_degree}}$; the columns in `cols` only.

$\kappa$ in C (`kappa_t` in `product.pyx`): the `Interp` of `kappa.interpolant`, the samples, $\log|v|$, one flag per interval of $W$ that is true where `kappa._logs` is true and the stencil of that interval holds samples of one sign and no 0 (the test of `Interpolant.values`), the fits' `qt @ v[nodes]`, the factors of `kappa.kernel.form`, the own sign, `kappa.decayed`, `low` and `r_last`. One point: $a = |x|$ under the kernel's parity; $a$ in [`low`, `r_last`] takes the class's value times the factors; past the ends 0 where decayed, else NaN; times the own sign at $x < 0$. A logged stencil is `sign(v[start]) * exp(sum(w * log|v|))`.

- [ ] **Step 4: Run them to verify they pass**

Run: `eval $T tests/test_product.py -k "core_kernel"`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/interp.pxd src/openconv/_core/interp.pyx src/openconv/_core/interp.pyi src/openconv/_core/product.pyx src/openconv/_core/product.pyi tests/test_product.py
git commit -m "feat: the interpolant and the sampled kernel of the product route in C"
```

### Task 2: $T$ in the core

**Files:**
- Modify: `src/openconv/product.py` (`Product`, `plan`)
- Modify: `src/openconv/plan.py:128-155` (`_plan_product`)
- Modify: `src/openconv/core.py` (`choose`, `backend`)
- Test: `tests/test_product.py`

**Interfaces:**
- Consumes: `core_product.kern` (Task 1).
- Produces: `core.choose(name: str, kern: Kern, points: Points, eps: float) -> CoreDense | CoreFMM` (the rule of `core.backend`, which now calls it with `describe(sites)`); `product.plan(..., why: str | None)` where `why` is the reason the core leaves the plan (`core.reason(options)`) or None; `Product` gains `kern: Kern | None` (None on the Python route) and `planner: str`.

- [ ] **Step 1: Write the failing tests** in `tests/test_product.py`

- `test_core_plan_matches_the_python_plan(backend, case)` for backend `dense`, `fmm` and the cases `sinh family` (data `FAMILY`, parity even), `log tail` (data grid `LOG`, even, `output_shift=0.5`), `atomic odd` (odd) and `zone without parity` (`Uniform(h=1/32, n=321, start=-5.0)` data grid, the `zone and left fits` kernel): `execute` of the default plan agrees with the plan under `monkeypatch.setattr(stored, "PURE", True)`, and `planner(conv)` is `"planner: product route in the core"` and `"planner: product route in Python (OPENCONV_PURE=1)"`. Skipped under `stored.PURE`.
- `test_product_route_plans_in_python_on_a_mapped_grid`: a Mapped data grid gives `"planner: product route in Python (a Mapped grid)"` and the result of M8a's test of that grid.
- `test_core_plan_leaves_out_the_singular_diagonal(backend)`: the `kernel factor` kernel at `output_shift=0` on `G`: core and Python `execute` agree.
- `test_a_term_that_is_not_finite_takes_the_python_route`: monkeypatch `core_product.kern` to return a kern whose values hold a NaN at one kept pair (a kernel on a `W` whose samples have not decayed, planned with `_reach` monkeypatched to pass): `oc.Conv` raises the error the Python route raises for that plan.
- `test_core_product_plan_survives_deepcopy_and_pickle(backend)`: dense and FMM; the copies execute bit for bit as the plan.
- `test_auto_takes_the_core_fmm_past_400_nodes`: `backend="auto"` on `G` (319 nodes) gives `CoreDense`, on a Sinh grid of 500 nodes `CoreFMM`.

- [ ] **Step 2: Run them to verify they fail**

Run: `eval $T tests/test_product.py -k "core_plan or mapped_grid or not_finite or pickle or auto_takes"`
Expected: FAIL (planner line "product route in Python", Python backends).

- [ ] **Step 3: Implement**

`product.plan` builds `kern(kappa, sign, grid)` unless `why` is set, and sets `why = str(err)` at a `Fallback`; `planner` is `"product route in the core"` or `f"product route in Python ({why})"`. `_plan_product` passes `core.reason(options)`, builds `core.choose(...)` where `found.kern` is set and, at a `Fallback` from it, the Python backend with planner `"product route in Python (<the Fallback's text>)"`, which raises the Python route's error where $T$ holds a kept term that is not finite. `Report(..., found.planner, found.lines)`.

- [ ] **Step 4: Run the product, chain and diagnostics tests**

Run: `eval $T tests/test_product.py tests/test_chains.py tests/test_interpolate.py tests/test_sampled.py tests/test_diagnostics.py tests/test_core.py`
Expected: all PASS (tests that read the planner line of a product plan take the new text).

- [ ] **Step 5: Commit**

```bash
git add src/openconv/product.py src/openconv/plan.py src/openconv/core.py tests/
git commit -m "feat: T of the product route on the core's dense and FMM backends"
```

### Task 3: The windows in C

**Files:**
- Modify: `src/openconv/_core/product.pyx`, `src/openconv/_core/product.pyi`
- Modify: `src/openconv/product.py` (`plan`)
- Test: `tests/test_product.py`

**Interfaces:**
- Consumes: `Interp`, `classify`, `stencil`, `fit_row`, `map_*`, `power_of` (Task 1); `ProductKern` (Task 1); `Product.kern` (Task 2).
- Produces: `cdef class Windows` with `Windows(kern: ProductKern, data: Interpolant, form: Form | None, rule: tuple[np.ndarray, np.ndarray, np.ndarray], em: np.ndarray, s: int, tau: np.ndarray, y: np.ndarray, r: np.ndarray, jac: np.ndarray, grid: Grid)` (the arguments of `_Assembly`, with the C kernel in place of `Folded`) and `rows(outputs: np.ndarray, spans: list[list[tuple[int, int]]]) -> sparse.csr_array`, equal to `_Assembly.rows`.

- [ ] **Step 1: Write the failing test** in `tests/test_product.py`

`test_core_windows_agree_with_python(case)`: for each case, the arguments that `product.plan` passes to `_Assembly` (the test calls a helper `assembly_arguments(kernel, grid, theta, parity, data)` in the test module that repeats the lines of `plan`), `Windows(...).rows(o, spans)` agrees with `_Assembly(...).rows(o, spans)` for all outputs, as Global Constraints say. Rows:
- `plain`: `sinh family` on `G`, even.
- `odd`: `atomic odd` on an Atomic data grid, odd.
- `zero without parity`: `zone and left fits` on `Uniform(h=1/32, n=321, start=-5.0)`, data form with family $|r|^{1/2}$ (zone and left fits of the data).
- `gap under parity`: `log tail` on `LOG`, even (the gap piece).
- `data factor`: data form `Form(power(-0.5))` on `G`, even (`at_zero = 2d`, $S$ = 0 where not finite).
- `kernel factor`: the `kernel factor` kernel on `G`, `output_shift=0` (`at_y = 2d`, left-out pairs).
- `shifted`: `sinh family` on `G`, `output_shift=0.5` (windows of $2d + 2$ nodes at $r = y$).
- `ends`: `doubleexp` on a DoubleExp data grid (quadrature points that round past the grid ends are clipped).

- [ ] **Step 2: Run it to verify it fails**

Run: `eval $T tests/test_product.py -k "core_windows"`
Expected: FAIL (`Windows` not in `openconv._core.product`).

- [ ] **Step 3: Implement** `Windows` and use it in `plan`

One pass over the outputs in C, with a dense accumulator of length $n$ and a list of touched nodes per output, emitting CSR (indices sorted). Per window: the trapezoid and Euler-Maclaurin terms of `_Assembly._smooth`, $-$ coefficient times `jac[node]` times $K(y_i, r_{\text{node}})$ (0 at the left-out pair), then the tanh-sinh pieces of `_Assembly._exact`: cuts at $t_a$, $\tau_i$, the zero of the map (no parity, grid holding 0) and $t_b$; per node $t_q$, $r_q$ = clip($\varphi(t_q)$, $r_0$, $r_{n-1}$), $y - r$ = `map_quotient`$(t_q, \tau_i) \times$ offset, weight $L\,w_q\,\varphi'(t_q)\,K\,S(r_q)$ ($S$ = 0 where not finite) times the data rows at $(r_q, t_q)$; under parity on a grid that starts past 0, the gap piece of the first window. `plan` takes `Windows` where `found.kern` is set and `_Assembly` otherwise; the `scale` of the result form applies as before.

- [ ] **Step 4: Run the product tests and the chain tests**

Run: `eval $T tests/test_product.py tests/test_chains.py tests/test_interpolate.py`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/product.pyx src/openconv/_core/product.pyi src/openconv/product.py tests/test_product.py
git commit -m "feat: the windows of the product route in C"
```

### Task 4: The gates, the docs and the changelog

**Files:**
- Modify: `src/openconv/product.py` (`Kappa.worst` computed once per `Kappa`)
- Modify: `docs/reference/api.md` (the `Sampled(grid=)` paragraph near line 325), `docs/backends-and-accuracy.md` (where it lists which plans run in the core), `docs/reference/changelog.md` (the line "Plans in Python for now" under Forms and chains, and a line under Plans and backends)
- Create: `$SP/m8c/timing.py` (not in the repository)

- [ ] **Step 1: Measure the gates** on a quiet machine (`uptime` load below 2), interleaved, best of 5, toggling `stored.PURE` in one process: the M8a configuration (`$SP/m8a/timing.py`: Sinh data grid to $r = 36$, $W$ to 73, `ga` with `FAMILY`, parity even, eps $10^{-12}$) at $n = 2000$ (dense, fmm, auto) and $10^4$ (fmm, auto); `execute` of the built-in `exponential(1.0)` against `Sampled(np.exp(-UW.r), grid=UW, difference=True, parity="even")` on Uniform, same backend, at both $n$.
Expected: the core's plan at most 1/10 of the Python plan on each backend at $n = 2000$ (dense $\le 0.40$ s, fmm $\le 0.28$ s); the execute ratio at most 2. `plan` calls `worst()` and `check()`, which calls it again: keep the result on the `Kappa`. A gate that misses: profile with cProfile, fix what dominates within this task, re-measure, and ledger a ruling for what still misses.

- [ ] **Step 2: Docs and changelog**

`api.md`: the plan of a `Sampled(grid=)` kernel runs in the compiled core on every built-in grid and in Python on `Mapped` grids or with `OPENCONV_PURE=1`. Changelog: replace "Plans in Python for now." with the measured plan and execute times; a line under Plans and backends on the core taking the product route. Run `uv run mkdocs build --strict`.
Expected: builds with no warning.

- [ ] **Step 3: Run the default suite**

Run: `eval $T -x`
Expected: all PASS.

- [ ] **Step 4: Commit**

```bash
git add src/openconv/product.py docs/
git commit -m "docs: the product route in the core, with its times"
```
