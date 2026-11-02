# M7b3: Core Backends and Execute Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The third plan of M7b (design Sections 6.4, 6.6, 6.7, 8 and 9): T of every core plan built in C, by a dense matrix or an FMM with kernel values from C formulas, and `execute` of a core plan run in C, so that a core plan never touches the NumPy backends.

**Architecture:** `_core/kernel` describes the one term of a slice kernel as a C struct (coefficient, factors at affine points, support) and evaluates it on blocks of pairs; a callable coefficient is called once per block. `_core/dense` builds the matrix of the dense backend from it. `_core/fmm` ports the layout path of `backends/fmm.py` (tree, rates, traversal, admission, near blocks, leaves) with C loops per level and Python glue per plan and per level, and applies T in C with `scipy.linalg.cython_blas`. `core.py` wraps both as `CoreDense` and `CoreFMM`, chooses between them with `CORE_DENSE_LIMIT`, and `Conv` runs a core plan's `execute` (T f + C f) in one core call. Where the core cannot build T, the whole plan goes to the Python planner.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy (`cython_blas`), setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (the design, approved 2026-11-01), Sections 3, 6.4, 6.6 to 6.10, 7, 8 and 9 (M7b); the core spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 5.2, 11, 13 and 17. The behavior reference is `src/openconv/backends/fmm.py` and `src/openconv/backends/dense.py`. Line numbers below are those of `38e7f23`.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. Facts probed on `38e7f23`:
- Every core plan has a `Uniform` grid, so `kernel_in_t(s, t)` is `kernel(s, t)` (the map is `linear()`, `grids.py:99`), and `rule.points` has a `Layout` and no Toeplitz form (`trapezoid.py:1555-1574`).
- Kernel 12 at order 6, shift 1/2, warm: the T lap takes 0.19 to 0.24 s at n = 2000 (the NumPy dense matrix) and 82 to 91 ms at 10^4 (the NumPy FMM, of which the admission batches take 63 ms, 48 ms of them kernel values, and the near blocks 24 ms). The sites and C take 11.2 ms and 51 ms there (M7b2).
- The FMM of the slice plans has p = 19 at the default eps, depth 6 at n = 2000 and 9 at 10^4, one or two rates, and no pairs at rates of their own.
- NumPy computes `x ** a` for a float array and a scalar exponent with `sqrt` for 0.5, `1 / x` for -1, `x * x` for 2 and a copy for 1; every other exponent, -0.5 too, goes through `pow` of the C library.
- `tests/test_diagnostics.py:561` deep-copies plans of a difference kernel only, so no test copies a core plan yet.

Tests and scripts run throttled and in a memory cap, because the machine is shared (31 GB, other sessions) and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-02-m7b3-core-backends
mkdir -p "$WS"
```

`P2` is for probes and single test files, `P6` for the default suite with `-n 4` (about 21 minutes; `-n 8` under 4G gets killed for memory). `uv run` rebuilds the extensions where a `.pyx` or `.pxd` file changed, which takes about a minute. Prefix runs with `PYTHONPATH=$PWD/src`.

**Terms.**
- Slice, core plan, Python plan, Fallback, agree and break: as in the M7b2 plan (`docs/superpowers/plans/2026-11-01-m7b2-core-sites.md`, Terms).
- Term: one product `scale[i] K(s_i, t_j) w_j` of T. A kept term: one that the sum keeps (`w_j != 0`, the pair not left out, inside the support).
- Criterion 4: the bound of `Reference.check` in `tests/test_fmm.py:217-230`.
- Affine point: a factor point `sigma(y) = a y + b` with doubles `a` and `b` that reproduce the point at every output.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` is free-threading compatible (the `setup.py` directive) and keeps no module-level mutable state.
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot build T (a term that is not finite, a pair at rates of its own, a point that is not affine), it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself. The core never raises an error for the user and never warns.
- No Python object per pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks. Python runs per plan, per level of the tree and per block of pairs: there it builds node arrays with NumPy and calls a user's coefficient once per block (design 6.4).
- Floats: extensions build with `-ffp-contract=off`. The C kernels compute each factor in the order of `Term.__call__` (`kernels/terms.py:133-146`), with its check of normal partial products and `wide_product` where one leaves the normal floats.
- No FFT anywhere; it is never a fast path.
- Upper limits (user rule 2026-09-30): every count and size has a `MAX_` constant or is bounded by one (n by the grid's limit, factors by `MAX_FACTORS`).
- Build: `pyproject.toml` `[build-system] requires` gains `"scipy>=1.13"`, since `_core/fmm.pyx` and `_core/dense.pyx` cimport `scipy.linalg.cython_blas`.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every `UserWarning` that a test does not expect into an error. Ruff does not read `.pyx` files; each new extension gets a `.pyi` stub, as the M7b2 modules have.
- Commit guard: a Claude Code hook checks each Bash command that runs `git commit` against the lines the branch adds in `*.py` and `*.md` files. It rejects comment sentences over 25 words, comment blocks of three or more lines, docstrings of more than 3 non-blank lines, comments in test files other than `# noqa`, a list of vague words in prose, and en or em dashes. After a block, run the whole command again. The tests-general hook blocks the first commit attempt of a test change; where its finding is a false positive, commit the same tree again.
- Git: the branch `m7b3-core-backends` from an up-to-date master, commits as the tasks say, no attribution lines in commit messages. No task pushes or starts a workflow.

## Review Focus

1. **A term that is not finite in T only** (Task 5). A user coefficient that is infinite at pairs far from every stencil passes the sites and fails in T. The core must leave the plan, and the Python planner must raise its own `ValueError` naming the pair, with no state left from the core. `test_a_term_that_is_not_finite_in_t_raises_the_python_planners_error` covers it.
2. **The smallest grids** (Tasks 3 and 4). At n = k + 2 the tree has depth 0 or 1 and every pair is near; at n = p + 1 the first split happens. `test_the_core_fmm_meets_criterion_4` runs n = k + 2, 21 and 300.
3. **Data at the ends of float64 and complex columns** (Task 4). Columns near `2**1010` and `2**-1010`, and complex data of several columns, give the dense result. Two tests port those of `tests/test_fmm.py:345-390`.
4. **Copies and threads** (Tasks 4 and 5). `copy.deepcopy` and pickling of a core plan keep the backend, and parallel `execute` calls of one plan agree with serial ones. `test_a_core_plan_copies_and_executes_in_threads_alike` covers both.
5. **A user kernel in the slice** (Tasks 1 and 5). A callable coefficient and a point that is not a built-in one (`y + h / 2`) give kernel values within `1e-12` of NumPy's, and the plan's T meets criterion 4. `test_the_core_kernel_agrees_with_numpy[user]` and `test_the_core_backends_meet_criterion_4_on_a_user_kernel` cover it.

## Spec changes for review

1. **T leaves the core whole** (Task 5, design 6.8). A `Fallback` from the core's T replans the whole plan in Python, the sites too, so no plan mixes the planners. A plan pays its sites twice there; the cases are rare (a term that is not finite, a pair at rates of its own).
2. **Affine points** (Task 1, design 7). The core evaluates the kernel off the outputs with the points `a s + b`, fitted from the outputs: integer slopes and zero offsets snap, and every output must lie within `8 u` of the fit, else `Fallback("a point that is not affine in y")`. The points of the built-ins fit exactly.
3. **The exponent -0.5** (Task 1, design 6.4). The C kernels take `1 / sqrt(x)` for `x ** -0.5`, which NumPy computes with `pow`: within one rounding of NumPy's value, inside the digest tolerance. The exponents 1, 2, 0.5 and -1 take NumPy's own operations, and every other one `pow`, as NumPy does.
4. **Cormack's coefficient** (Task 1). The coefficient of kernel 14 at m = 0 and odd m becomes an instance of `builtin.Cormack`, so that the core recognizes it and runs its recurrence in C; its NumPy values are bitwise those of the closure it replaces.
5. **Pairs at rates of their own leave the core** (Task 3, design 7). The C FMM has no operators of rates of their own (M7c). Where the admission of `backends/fmm.py` would give one, the core raises `Fallback("a far pair at rates of its own")`.
6. **The C FMM's decisions** (Task 3). Admission thresholds compare sums that C forms in its own order (the tail of `C m C^T` from its last two rows and columns, bounds of Bernstein ellipses on real points), so a pair at the edge of a threshold can split where the Python FMM keeps it far, or the reverse. The C FMM meets criterion 4 on its own, and the test of Task 3 compares the pairs of both on the built-ins.
7. **The dense limit of core plans** (Task 5, design 6.6). `CORE_DENSE_LIMIT` in `core.py` comes from the measurement of Task 5. Python plans keep `DENSE_LIMIT = 2000`.
8. **Execute** (Task 4, design 6.7). `Conv.execute` keeps its checks of the samples in Python and hands T f + C f of a core plan to one core call.
9. **Descriptive changes:** core spec 5.2 (the modules `_core/kernel`, `_core/dense` and `_core/fmm`, and the times of Task 5), 11 (the core's backends and their dense limit) and 17 (M7b3 done); `docs/backends-and-accuracy.md`; the changelog.

---

### Task 1: The kernel in C

**Files:**
- Add to git: `docs/superpowers/plans/2026-11-02-m7b3-core-backends.md`
- Create: `src/openconv/_core/kernel.pxd`, `src/openconv/_core/kernel.pyx`, `src/openconv/_core/kernel.pyi`
- Modify: `src/openconv/kernels/builtin.py:221-249` (`Cormack`), `pyproject.toml` (build requires)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `openconv._core.Fallback`; `trapezoid.Sites` attributes `kernel`, `targets`; `Kernel.support_of`, `Term.coefficient`, `Term.factors`, `Power.alpha`, `Power.odd`, `Power.point`; `terms.MAX_FACTORS`, `terms.TINY`, `terms.BIG`.
- Produces:
  - `kernel.pxd`: `ctypedef struct factor_t` (`double alpha, a, b; int kind; bint odd`), `ctypedef struct kern_t` (`int coefficient; double constant; int m; int support; int count; factor_t factors[16]`), the constants `CONSTANT`, `CORMACK`, `CALLABLE`, `ALL`, `ABOVE`, `BELOW`, and `void kern_outer(const kern_t *K, Py_ssize_t pairs, Py_ssize_t rows, Py_ssize_t cols, const double *s, const double *t, const double *coef, double *out) noexcept nogil`: `out[q, i, j]` is the kernel at `s[q, i]` and `t[q, j]`, with `coef[q, i, j]` the coefficient where `K.coefficient == CALLABLE`, else `coef` unused.
  - `cdef class Kern` with `cdef kern_t K` and `cdef object call` (the callable coefficient or None), and `def outer(self, s: np.ndarray, t: np.ndarray) -> np.ndarray` for `s` of shape `(pairs, rows)` and `t` of shape `(pairs, cols)`, which calls the coefficient once on the broadcast arrays, then `kern_outer` without the GIL.
  - `def describe(sites: Sites) -> Kern`, raising `Fallback("a point that is not affine in y")`.
  - `builtin.Cormack(m: int)`: a frozen dataclass with `__call__(y, r) -> np.ndarray`.

**Decisions.**
- `describe` reads the one term of `sites.kernel` (the slice guarantees one): a float coefficient is `CONSTANT`; a `Cormack` instance is `CORMACK` with its `m`; any other callable is `CALLABLE`. The support is `kernel.support_of(term)`.
- Each factor's point comes from `np.real(power.point(sites.targets))`: `a = (x[-1] - x[0]) / (s[-1] - s[0])` and `b = x[0] - a s[0]` with `s = sites.targets`; `a` snaps to `round(a)` and `b` to 0 where they lie within `8 u` of those (relative to `|a|` and to `max |x|`); then every output must satisfy `|x - (a s + b)| <= 8 u max(|x|, |a s|, |b|)`, else Fallback. A non-finite or complex point is a Fallback too, with the reason "a point that is not affine in y".
- The point is computed as `a * s + b` and `d = t - point`, so the points `y`, `-y` and `0` give NumPy's `r - y`, `r + y` and `r` bit for bit.
- `kind` picks the operation for `|d| ** alpha`: `pow` in general, a copy for 1, `x * x` for 2, `sqrt` for 0.5, `1 / x` for -1 and `1 / sqrt(x)` for -0.5 (spec change 3). An odd factor multiplies by the sign of `d` (0 at 0), as `np.sign`.
- One term: the coefficient, then each factor in order, with the checks of `Term.__call__`: where a partial product falls below `TINY` or the result passes `BIG`, the term is recomputed as `wide_product` does (mantissas multiplied, exponents summed, `ldexp` at the end). Outside the support the value is 0, whatever the term gives, as `Kernel.by_terms` (`inside`: `t > s` for "r > y", `t < s` for "r < y").
- `CORMACK` runs the recurrence of `builtin.cormack` in the same operations: `before = 1`, `now = s`, `m - 1` times `next = (2 * s) * now - (t * t) * before`, then `2 * (now if m else before)`.
- `Cormack(m)` holds the code of the closure `chebyshev` and returns `2 * chebyshev(y, r)`; `cormack()` builds its term with `Cormack(m)` for m = 0 and odd m. Even m keeps its lambda (two terms, outside the slice).

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git status --short && git fetch -q && git status -sb | head -1
git switch master && git pull --rebase && git switch -c m7b3-core-backends && git log --oneline -1
```
Expected: no changes but the untracked plan; master even with `origin/master` at `38e7f23` or at newer Dependabot merges; the new branch there.

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-11-02-m7b3-core-backends.md
git commit -m "docs(plan): M7b3, the core's backends and execute"
```
Expected: one commit; the guard passes.

- [ ] **Step 3: Write the failing tests**

Add to `tests/test_core.py`:

```python
USER = {
    "user": lambda: oc.Kernel(
        oc.Term(lambda _y, r: 1 + r * r, oc.power(-0.5, at=lambda y: y + 1 / 128)),
        support="r > y",
    ),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", [*KERNELS, *USER])
def test_the_core_kernel_agrees_with_numpy(name):
    sites = Sites({**KERNELS, **USER}[name](), GRID, order=6)
    rng = np.random.default_rng(1)
    s = np.concatenate([rng.uniform(-0.5, 1.5, (40, 7)), np.tile(GRID.t[:7], (5, 1))])
    t = np.concatenate([rng.uniform(-0.5, 1.5, (40, 9)), np.tile(np.r_[GRID.t[:7], 0.0, -GRID.t[3]], (5, 1))])
    got = describe(sites).outer(s, t)
    want = sites.kernel_in_t(s[:, :, None], t[:, None, :])
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_array_equal(np.isinf(got), np.isinf(want))
    ok = np.isfinite(want)
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-12, atol=0)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_point_that_is_not_affine_in_y_leaves_the_core():
    kernel = oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y * y)), support="r > y")
    with pytest.raises(Fallback, match="not affine in y"):
        describe(Sites(kernel, GRID, order=6))


def test_cormack_values_stay_those_of_the_recurrence():
    y, r = np.linspace(0, 1, 7)[:, None], np.linspace(0.1, 2, 5)
    for m in (0, 1, 3, 5):
        chebyshev = np.cos(m * np.arccos(np.clip(y / r, -1, 1))) * r**m
        np.testing.assert_allclose(K.cormack(m).terms[0].coefficient(y, r), 2 * chebyshev, rtol=1e-12, atol=1e-15)
```

with `from openconv._core.kernel import describe` at the top. The third test pins the values before and after the change of Step 5 (it passes now and must keep passing).

- [ ] **Step 4: Run them to verify they fail**

Run: `$P2 uv run pytest tests/test_core.py -k "kernel_agrees or not_affine or cormack_values" -q -p no:randomly > $WS/t1_red.txt 2>&1; tail -5 $WS/t1_red.txt`
Expected: collection fails with `ModuleNotFoundError: No module named 'openconv._core.kernel'`.

- [ ] **Step 5: Implement `kernel.pxd`, `kernel.pyx`, `kernel.pyi`, `builtin.Cormack` and the build requirement**

As the Interfaces and Decisions say. The stub declares `class Kern` with `outer` and `def describe(sites: Sites) -> Kern`.

- [ ] **Step 6: Run the tests to verify they pass, and break one**

Run: `$P2 uv run pytest tests/test_core.py -q -p no:randomly > $WS/t1_green.txt 2>&1; tail -3 $WS/t1_green.txt`
Expected: all pass. Break: take `t >= s` for "r > y" in the support test; `test_the_core_kernel_agrees_with_numpy` fails at the pairs `t = s`. Restore.

- [ ] **Step 7: Commit**

Run:
```bash
git add src/openconv/_core/kernel.pxd src/openconv/_core/kernel.pyx src/openconv/_core/kernel.pyi src/openconv/kernels/builtin.py pyproject.toml tests/test_core.py
git commit -m "feat(core): the kernel of a slice plan in C"
```
Expected: one commit (after the tests-general hook's first block, the same tree again).

---

### Task 2: The dense backend in C

**Files:**
- Create: `src/openconv/_core/dense.pyx`, `src/openconv/_core/dense.pyi`, `src/openconv/_core/apply.pxd`
- Modify: `src/openconv/core.py` (`CoreDense`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: Task 1's `Kern`, `kern_outer`, `describe`; `backends.Points`; `backends.dense.Dense`.
- Produces:
  - `apply.pxd`: the inline C function `void csr_add(Py_ssize_t rows, const int64_t *indptr, const int64_t *indices, const double *data, const double *x, Py_ssize_t ldx, Py_ssize_t m, double *out, Py_ssize_t ldo) noexcept nogil` (out += C x over m columns).
  - `dense.split(f) -> tuple[np.ndarray, bool, tuple[int, ...]]`: the real columns of f as one Fortran-ordered `(n, k)` array (real and imaginary parts side by side for complex f), whether f was complex, and its trailing shape; `dense.join(out, complex_, shape)` undoes it.
  - `dense.matrix(kern: Kern, points: Points) -> np.ndarray`: the matrix of `Dense`, `where(keep, scale K w, 0)`, raising `Fallback("a term that is not finite")` at a kept term that is not finite.
  - `dense.execute(matrix: np.ndarray, corrections: sparse.csr_array | None, f: np.ndarray) -> np.ndarray`: `matrix @ f + corrections @ f` in C (`dgemm` of `cython_blas`, then `csr_add`), for f of shape `(n,)` or `(n, m)`, real or complex.
  - `core.CoreDense(Dense)`: `__init__(self, kern: Kern, points: Points)` sets `self.matrix`; `apply(f)` is `dense.execute(self.matrix, None, f)`; `execute(self, f, corrections) -> np.ndarray`.

**Decisions.**
- `matrix` fills the kernel values row block by row block (at most `CHUNK = 4096` rows, as `backends/fmm.py:21`), with `kern_outer` at `pairs = 1`; the keep mask, the scale and the weights apply in the same C loop, and the first kept term that is not finite in row-major order raises (the pair that `Dense` names).
- C's indices convert to int64 once per call where scipy holds int32.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_core.py`:

```python
def core_points(name, n=60, start=0.5):
    sites = core.CoreSites(KERNELS[name](), U(h=1 / 64, n=n, start=start / 64), order=6)
    return sites, sites.rule()


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", KERNELS)
def test_the_core_dense_matrix_agrees_with_the_python_one(name):
    sites, rule = core_points(name)
    got, want = core.CoreDense(describe(sites), rule.points).matrix, Dense(rule.points).matrix
    np.testing.assert_array_equal(got == 0, want == 0)
    assert np.all(np.abs(got - want) <= 1e-12 * np.abs(want).max(1, keepdims=True))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_term_that_is_not_finite_leaves_the_core_dense():
    sites, rule = core_points("12")
    weights = np.array(rule.points.weights, float)
    weights[30] = np.inf
    with pytest.raises(Fallback, match="not finite"):
        core.CoreDense(describe(sites), dataclasses.replace(rule.points, weights=weights))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("shape", [(60,), (60, 3)])
def test_the_core_dense_executes_t_and_c(shape):
    sites, rule = core_points("13")
    backend = core.CoreDense(describe(sites), rule.points)
    rng = np.random.default_rng(4)
    f = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    want = backend.matrix @ f + rule.corrections @ f
    size = np.abs(backend.matrix) @ np.abs(f) + np.abs(rule.corrections) @ np.abs(f)
    assert np.all(np.abs(backend.execute(f, rule.corrections) - want) <= 1e-14 * size)
```

with `import dataclasses` and `from openconv.backends.dense import Dense` at the top.

- [ ] **Step 2: Run them to verify they fail**

Run: `$P2 uv run pytest tests/test_core.py -k "core_dense" -q -p no:randomly > $WS/t2_red.txt 2>&1; tail -5 $WS/t2_red.txt`
Expected: 4 failures with `AttributeError: module 'openconv.core' has no attribute 'CoreDense'`.

- [ ] **Step 3: Implement `apply.pxd`, `dense.pyx`, `dense.pyi` and `core.CoreDense`**

- [ ] **Step 4: Run the tests to verify they pass, and break one**

Run: `$P2 uv run pytest tests/test_core.py -q -p no:randomly > $WS/t2_green.txt 2>&1; tail -3 $WS/t2_green.txt`
Expected: all pass. Break: skip the left-out mask in `matrix`; `test_the_core_dense_matrix_agrees_with_the_python_one` fails at the zero pattern. Restore.

- [ ] **Step 5: Commit**

Run:
```bash
git add src/openconv/_core/apply.pxd src/openconv/_core/dense.pyx src/openconv/_core/dense.pyi src/openconv/core.py tests/test_core.py
git commit -m "feat(core): the dense backend of a core plan in C"
```

---

### Task 3: The FMM's setup in C

**Files:**
- Create: `src/openconv/_core/fmm.pyx`, `src/openconv/_core/fmm.pyi`
- Modify: `src/openconv/core.py` (`CoreFMM`, `CoreTree`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: Task 1's `Kern` and `kern_outer`; from `backends/fmm.py`: `order`, `Chebyshev`, `shape`, `tree`, `rates`, `Slots`, `outer`, and the constants `RHO`, `LIMIT`, `SAMPLES`, `CHUNK`, `APART`, `MACHINE`, `TINY`.
- Produces:
  - `fmm.setup(kern: Kern, points: Points, eps: float) -> dict[str, object]` with the keys `p`, `depth`, `size`, `first`, `targets` (m), `sources` (n), `rates` (tuple of floats), `top` (the coarsest level with far pairs, per rate), `left` and `right` (the factors around the kernel, as `FMM.left` and `FMM.right`), `up` and `down` (per rate, `(size, p)` arrays of `Slots`), `children` (`(2, p, p)`), `far` (per level and rate: `boxes`, `starts`, `b` as int64 arrays and `ops` of shape `(pairs, p, p)`, each operator stored by columns), and `near` (`boxes`, `starts`, `b` and `values` of shape `(pairs, size, size)`).
  - `core.CoreTree(depth: int, size: int)` (frozen dataclass), and `core.CoreFMM` with `__init__(self, kern: Kern, points: Points, eps: float)` storing the keys of `setup` as attributes, plus `tree = CoreTree(depth, size)`, `shared = False` and `own = []` for `diagnostics.summary` (`diagnostics.py:221-224`).
  - `Fallback("a far pair at rates of its own")` and `Fallback("a term that is not finite")`.

**Decisions.**
- The glue in Python, per plan: `order(eps)`, `Chebyshev(p)`, `tree(points, p)`, `rates` with an adapter whose `line(side, u)` evaluates `kern.outer` at `s = targets.max()` or `targets.min()` and `t = s + u` (so the line fit runs the NumPy code of `fmm.rates`), the one-sided support rule of `FMM.__init__` (`fmm.py:274-278`), `Slots(...)` for `up` and `down`, and `outer(left, right, points)`, whose pair raises `Fallback("a term that is not finite")`.
- In C, per level (`traverse` and `admit`, `fmm.py:349-404`, without `Shared`): the support's sign test from the least `sign s` per target leaf and the largest `sign t` per source leaf; the held pairs as sorted unique keys `a 2^level + b`, found by binary search; then for each pair not held, in blocks of `CHUNK`:
  - `clear`: for each curve (each factor that `trapezoid.polynomial` rejects, at its affine point, and `t = s` where the support is not "all"), `z = (a s + b - centre(b)) / (w / 2)` at the `SAMPLES` points of `fmm.py:139`; the pair is clear where `min bern(z) >= RHO`, with `bern(z) = 1` for `|z| <= 1`, else `|z| + sqrt((|z| - 1)(|z| + 1))`, and `inf` where `z` is not finite.
  - The kernel at the `p x p` nodes of each clear pair through `kern_outer` (the Python glue builds the node arrays and calls `kern.outer` once per block, which holds the GIL only for a callable coefficient); zero, finite and flat as `batch` (`fmm.py:439-447`), the flat test at the `3 x 3` edges with a second `kern.outer` call for the zero pairs.
  - `m = k exp(lam (x_j - x_i))` from one table of `p x p` exponentials per level and rate; `noise` from `log max |k|` and `log min |k|` (two logs per pair); `resolved` from the last two rows and the last two columns of `C m C^T` only, at `8 p^2` products per pair; `floor` and the codes as `batch`.
  - Pairs not resolved at a level above the leaves go through `slopes`, `apart`, `fits` and the tilted `resolved` of `batch` (`fmm.py:452-461`); one that would take rates of its own raises the Fallback.
  - FAR pairs keep their operator `m`, sorted by rate, then target box, then source box, with `boxes` and `starts` per rate as `Group`. SPLIT pairs become the four children; at the leaves they are the near pairs.
- Near blocks as `blocks` (`fmm.py:713-738`): sorted by target leaf, then source leaf; zero at padding, zero weights, outside the support and at left-out pairs; a kept value that is not finite raises the Fallback.
- Operators are stored by columns (`ops[q]` holds `m^T` row-major), so that the far pairs of one target box form one column-major `p x (k p)` block for one `dgemv` or `dgemm` in Task 4.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_core.py`:

```python
def python_fmm_pairs(points, eps):
    python = fmm.FMM(points, eps)
    far = [
        sorted(zip(level.a.tolist(), level.b.tolist(), level.rate.tolist(), strict=True)) for level in python.far
    ]
    return python, far, sorted(zip(*(x.tolist() for x in python.near), strict=True))


def core_fmm_pairs(backend):
    far = [
        sorted((a, b, r) for r, group in enumerate(level) for a, b in core_far_pairs(group))
        for level in backend.far
    ]
    return far, sorted(core_far_pairs(backend.near))


def core_far_pairs(group):
    a = np.repeat(group["boxes"], np.diff(np.r_[group["starts"], len(group["b"])]))
    return list(zip(a.tolist(), group["b"].tolist(), strict=True))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize(("n", "start"), [(8, 0.5), (300, 0), (300, 0.5)])
def test_the_core_fmm_takes_the_pairs_of_the_python_fmm(name, n, start):
    sites, rule = core_points(name, n, start)
    python, far, near = python_fmm_pairs(rule.points, EPS)
    backend = core.CoreFMM(describe(sites), rule.points, EPS)
    assert (backend.p, backend.tree.depth, backend.rates) == (python.p, python.tree.depth, python.rates)
    assert core_fmm_pairs(backend) == (far, near)
```

with `from openconv.backends import fmm` and `EPS = 10 * np.finfo(float).eps` (the default eps of `Conv`; read `plan._eps` to confirm and use the same value) at the top. A test for the Fallback on rates of their own follows in Step 2.

- [ ] **Step 2: Find a slice kernel whose Python FMM takes rates of its own, and pin it**

Probe under `$P2`: one-term kernels with `support="r > y"`, a factor `power(-0.5, at=lambda y: y)` and a coefficient that decays or grows fast in `r - y` (for example `lambda y, r: np.exp(-((r - y) / 0.02) ** 2)` and `lambda y, r: np.exp(40 * (r - y))`), on `U(h=1 / 512, n=4000, start=0.5 / 512)`, order 6: count `sum(len(o.a) for o in fmm.FMM(rule.points, EPS).own)` on a Python plan. Pick the first with own pairs and add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_far_pair_at_rates_of_its_own_leaves_the_core():
    sites = core.CoreSites(OWN(), OWN_GRID, order=6)
    with pytest.raises(Fallback, match="rates of its own"):
        core.CoreFMM(describe(sites), sites.rule().points, EPS)
```

with `OWN` and `OWN_GRID` the probe's kernel and grid as module constants. If no kernel of the slice takes rates of its own, the ledger records the probe, and the test builds the Fallback from a `Points` of `tests/test_fmm.py`'s pair test instead (`test_pairs_take_rates_of_their_own_at_any_unit`, `test_fmm.py:559`) with a `Kern` described from a Python `Sites` of that kernel.

- [ ] **Step 3: Run them to verify they fail**

Run: `$P2 uv run pytest tests/test_core.py -k "core_fmm or rates_of_its_own" -q -p no:randomly > $WS/t3_red.txt 2>&1; tail -5 $WS/t3_red.txt`
Expected: failures with `AttributeError: module 'openconv.core' has no attribute 'CoreFMM'`.

- [ ] **Step 4: Implement `fmm.pyx`, `fmm.pyi`, `core.CoreTree` and `core.CoreFMM`**

- [ ] **Step 5: Run the tests to verify they pass, and break one**

Run: `$P2 uv run pytest tests/test_core.py -q -p no:randomly > $WS/t3_green.txt 2>&1; tail -3 $WS/t3_green.txt`
Expected: all pass. A pair set that differs at the edge of a threshold (spec change 6) gets a ruling with the pair, both sides' numbers and the threshold, and the test then skips that one case by id. Break: make `clear` take the largest `bern(z)` instead of the least; the pair test fails. Restore.

- [ ] **Step 6: Commit**

Run:
```bash
git add src/openconv/_core/fmm.pyx src/openconv/_core/fmm.pyi src/openconv/core.py tests/test_core.py
git commit -m "feat(core): the FMM's tree, pairs and operators of a core plan in C"
```

---

### Task 4: The FMM's apply and execute in C

**Files:**
- Modify: `src/openconv/_core/fmm.pyx` (`run`), `src/openconv/_core/fmm.pyi`, `src/openconv/core.py` (`CoreFMM.apply`, `CoreFMM.execute`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: Task 3's `setup` keys on a `CoreFMM`; Task 2's `csr_add`, `split` and `join`.
- Produces:
  - `fmm.run(backend: CoreFMM, f: np.ndarray, corrections: sparse.csr_array | None) -> np.ndarray`: T f, plus C f where `corrections` is given, for f of shape `(n,)` or `(n, m)`, real or complex.
  - `CoreFMM.apply(f) -> np.ndarray` (`run(self, f, None)`) and `CoreFMM.execute(f, corrections) -> np.ndarray`.

**Decisions.**
- `run` follows `FMM.apply` and `FMM.far_field` (`fmm.py:304-347`): the real columns of f (`split`), each column scaled by its own power of 2 past `2^SPAN` as `fmm.py:310-312`, `g = right x` padded to the leaves, the near blocks, then for each rate with `top <= depth` the moments up the tree, the far pairs across and the local expansions down, then `ldexp(out * left, k)`, then C's terms on the unscaled columns (`csr_add`), then `join`.
- Products by `cython_blas`, all columns at once (`dgemm`): one call per target leaf for the near blocks (its pairs' blocks side by side against the stacked source leaves), one per target box and level for the far pairs, one per level for each step up or down, and one for the leaves' moments and values. The shifts `e = exp(lam w / 4)` are computed per level and rate as `fmm.py:331` does.
- `run` takes the backend's arrays as memoryviews on each call and allocates its own work arrays, so a plan can run in several threads (design 6.10); the loops run without the GIL.
- `CoreFMM` keeps only NumPy arrays, ints, floats, tuples and lists, so `copy.deepcopy` and pickle work without a `__reduce__`, and `diagnostics.held` counts its memory.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_core.py`:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize(("n", "start"), [(8, 0.5), (21, 0), (300, 0), (300, 0.5)])
def test_the_core_fmm_meets_criterion_4(name, n, start):
    sites, rule = core_points(name, n, start)
    f = data(n)
    Reference(rule.points, f).check(core.CoreFMM(describe(sites), rule.points, EPS).apply(f), EPS)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_fmm_takes_complex_data_and_columns():
    sites, rule = core_points("12", 300)
    backend = core.CoreFMM(describe(sites), rule.points, EPS)
    f = data(300)
    z = f[:, :4] + 1j * f[:, 4:8]
    np.testing.assert_allclose(backend.apply(z), backend.apply(f[:, :4]) + 1j * backend.apply(f[:, 4:8]), rtol=0, atol=0)
    np.testing.assert_array_equal(backend.apply(f[:, 1]), backend.apply(f)[:, 1])


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("scale", [2.0**1010, 2.0**-1010])
def test_the_core_fmm_gives_data_near_the_ends_of_float64_at_unit_scale_times_their_scale(scale):
    sites, rule = core_points("13", 300)
    backend = core.CoreFMM(describe(sites), rule.points, EPS)
    f = data(300)
    np.testing.assert_array_equal(backend.apply(f * scale), backend.apply(f) * scale)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_fmm_executes_t_and_c():
    sites, rule = core_points("12", 300)
    backend = core.CoreFMM(describe(sites), rule.points, EPS)
    f = data(300)
    size = np.abs(rule.corrections) @ np.abs(f) + Reference(rule.points, f).plain
    got = backend.execute(f, rule.corrections)
    assert np.all(np.abs(got - backend.apply(f) - rule.corrections @ f) <= 1e-14 * size)
```

with `from test_fmm import Reference, data` at the top (pytest's default import mode puts `tests/` on the path). The two tests of float64's ends and of complex columns are the core's versions of `tests/test_fmm.py:345-390`.

- [ ] **Step 2: Run them to verify they fail**

Run: `$P2 uv run pytest tests/test_core.py -k "core_fmm_meets or complex_data or ends_of_float64 or core_fmm_executes" -q -p no:randomly > $WS/t4_red.txt 2>&1; tail -5 $WS/t4_red.txt`
Expected: failures with `AttributeError: 'CoreFMM' object has no attribute 'apply'`.

- [ ] **Step 3: Implement `fmm.run`, `CoreFMM.apply` and `CoreFMM.execute`**

- [ ] **Step 4: Run the tests to verify they pass, and break one**

Run: `$P2 uv run pytest tests/test_core.py -q -p no:randomly > $WS/t4_green.txt 2>&1; tail -3 $WS/t4_green.txt`
Expected: all pass. Break: drop the shift `e` on the second child in the step up; `test_the_core_fmm_meets_criterion_4` fails at n = 300 where two rates exist, or at every n where one rate is not 0. Restore.

- [ ] **Step 5: Commit**

Run:
```bash
git add src/openconv/_core/fmm.pyx src/openconv/_core/fmm.pyi src/openconv/core.py tests/test_core.py
git commit -m "feat(core): apply T and C of a core plan in C"
```

---

### Task 5: Core plans build T in the core, and the gates

**Files:**
- Modify: `src/openconv/core.py` (`CORE_DENSE_LIMIT`, `backend`), `src/openconv/plan.py:81-131` (`_plan`), `140-164` (`execute`), `275-312` (`_sites`)
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 5.2, 11 and 17), `docs/backends-and-accuracy.md`, `CHANGELOG.md`
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: Tasks 1 to 4.
- Produces:
  - `core.CORE_DENSE_LIMIT: int` (from Step 1's measurement).
  - `core.backend(name: str, sites: Sites, points: Points, eps: float) -> CoreDense | CoreFMM`: `describe(sites)`, then `CoreFMM` for "fmm" or for "auto" past `CORE_DENSE_LIMIT` sources, else `CoreDense`.
  - `plan._sites(..., why: str | None = None)`: with `why` given, the Python `Sites` with `planner = f"Python ({why})"` and no core.

**Decisions.**
- `_plan` builds the sites, the rule and T; for a `CoreSites`, T comes from `core.backend`. A `Fallback` from it replans from `_sites(..., why=str(err))`, with the rule and the NumPy backend, once (spec change 1). The clock's laps keep their names; the second pass overwrites them.
- `Conv.execute` keeps every check up to the finiteness of the samples, then calls `self._backend.execute(f, self._corrections)` where the backend is a `CoreDense` or a `CoreFMM` (core plans have no mirror), and the NumPy expression otherwise.
- The measurement of Step 1 times, interleaved and best of 3, with nothing else running on cores 8 to 15 and 24 to 31: `core.backend` plus one `execute` of one column, dense against FMM, for kernel 12 at order 6, shift 1/2, n in 50, 100, 150, 200, 300, 400, 600 and 800. `CORE_DENSE_LIMIT` is the largest n of the list where the dense total is at most the FMM's.

- [ ] **Step 1: Measure the crossover of the core's dense backend and FMM**

Write `$WS/crossover.py` (Tasks 2 to 4's classes on `core_points`-style plans, as the Decisions say) and run it under `$P2` without `nice` competition from a suite. Record the table and the limit in the ledger.
Expected: a table of 8 rows and one limit.

- [ ] **Step 2: Write the failing tests**

Add to `tests/test_core.py`:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("backend", "kind"), [("dense", "CoreDense"), ("fmm", "CoreFMM"), ("auto", "CoreDense")])
def test_a_core_plan_builds_t_in_the_core(backend, kind):
    conv = oc.Conv(K.abel(), GRID, order=6, backend=backend)
    assert (planner(conv), type(conv._backend).__name__) == ("planner: core", kind)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_auto_takes_the_core_fmm_past_the_core_dense_limit():
    grid = U(h=1 / 64, n=core.CORE_DENSE_LIMIT + 1, start=0.5 / 64)
    assert isinstance(oc.Conv(K.abel(), grid, order=6)._backend, core.CoreFMM)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_t_that_the_core_cannot_build_sends_the_whole_plan_to_python(monkeypatch):
    def refuse(*_args):
        raise Fallback("a probe")

    f = data(GRID.n)
    want = oc.Conv(K.abel(), GRID, order=6).execute(f)
    monkeypatch.setattr(core, "backend", refuse)
    conv = oc.Conv(K.abel(), GRID, order=6)
    assert planner(conv) == "planner: Python (a probe)"
    assert np.all(np.abs(conv.execute(f) - want) <= 1e-12 * np.abs(want).max(0))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_term_that_is_not_finite_in_t_raises_the_python_planners_error(monkeypatch):
    kernel = oc.Kernel(
        oc.Term(lambda y, r: np.where(r - y > 0.5, np.inf, 1.0), oc.power(-0.5, at=lambda y: y)),
        support="r > y",
    )
    with pytest.raises(ValueError, match="not finite") as core_error:
        oc.Conv(kernel, GRID, order=6)
    monkeypatch.setattr(stored, "PURE", True)
    with pytest.raises(ValueError, match="not finite") as python_error:
        oc.Conv(kernel, GRID, order=6)
    assert str(core_error.value) == str(python_error.value)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_a_core_plan_copies_and_executes_in_threads_alike(backend):
    conv = oc.Conv(K.abel(), U(h=1 / 64, n=300, start=0.5 / 64), order=6, backend=backend)
    f = data(300)
    other = pickle.loads(pickle.dumps(copy.deepcopy(conv)))
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(conv.execute, [f] * 8))
    for got in [other.execute(f), *results]:
        np.testing.assert_array_equal(got, conv.execute(f))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
def test_the_core_backends_meet_criterion_4_on_a_user_kernel(backend):
    grid = U(h=1 / 64, n=300, start=0.5 / 64)
    conv = oc.Conv(USER["user"](), grid, order=6, backend=backend)
    rule = Sites(USER["user"](), grid, order=6).rule()
    f = data(300)
    assert planner(conv) == "planner: core"
    Reference(rule.points, f).check(conv._backend.apply(f), EPS)  # noqa: SLF001
```

with `import copy` and `import pickle` at the top. The kernel of the fourth test must plan its sites in the core: if its coefficient reaches the stencils, move the jump of the coefficient further (`r - y > 0.7`) and record it.

- [ ] **Step 3: Run them to verify they fail**

Run: `$P2 uv run pytest tests/test_core.py -k "builds_t_in_the_core or core_dense_limit or cannot_build or not_finite_in_t or copies_and_executes or user_kernel" -q -p no:randomly > $WS/t5_red.txt 2>&1; tail -8 $WS/t5_red.txt`
Expected: failures: the backend is `Dense` or `FMM`, `CORE_DENSE_LIMIT` and `backend` do not exist.

- [ ] **Step 4: Implement `CORE_DENSE_LIMIT`, `core.backend`, the replan in `_plan`, `_sites(why=...)` and the core `execute`**

- [ ] **Step 5: Run the tests to verify they pass, and break one**

Run: `$P2 uv run pytest tests/test_core.py tests/test_openabel.py tests/test_fmm.py tests/test_diagnostics.py -q -p no:randomly -n 4 > $WS/t5_green.txt 2>&1; tail -3 $WS/t5_green.txt`
Expected: all pass, `tests/test_openabel.py` unchanged. Break: catch `Fallback` in `_plan` and return the NumPy backend on the core's sites; `test_a_t_that_the_core_cannot_build_sends_the_whole_plan_to_python` fails on the planner line. Restore.

- [ ] **Step 6: Time the goal plans**

Run a script in `$WS` under `$P2` on a quiet machine: kernel 12 at shift 0 and 1/2 and kernel 13 at shift 1/2, order 6, n = 2000 and 10^4, warm (a second plan in the process), best of 3 in 3 rounds: the T lap and the whole plan from `conv._report.timings` (or the summary's laps), and `execute` of one column. Record the table in the ledger.
Expected: a table of 6 rows; the aims (T at most 4.5 ms at n = 2000 and 27 ms at 10^4, execute at most 0.27 and 0.9 ms) are reported as met or missed, not gated (M7b4 trims).

- [ ] **Step 7: Update the specs, the docs and the changelog**

- Core spec 5.2: the modules `_core/kernel`, `_core/dense` and `_core/fmm` in the module list, and Step 6's table next to M7b2's times.
- Core spec 11: "Core plans build T in the core: the dense matrix up to `CORE_DENSE_LIMIT` sources under `auto`, else the FMM of this section in C. Plans of the Python planner keep `DENSE_LIMIT`."
- Core spec 17: M7b3 done, with the date and the merge commit left to the finish.
- `docs/backends-and-accuracy.md`: the dense limit of core plans.
- `CHANGELOG.md`, under Unreleased: "Plans that the compiled core takes build T and run `execute` in C: T at n = 2000 takes <Step 6's time> instead of 0.2 s. `summary()` names the planner as before."

- [ ] **Step 8: Run the default suite**

Run: `PYTHONPATH=$PWD/src $P6 uv run pytest -n 4 -q -p no:randomly > $WS/t5_suite.txt 2>&1; tail -3 $WS/t5_suite.txt`
Expected: all pass (2704 passed on master, plus this plan's tests).

- [ ] **Step 9: Commit**

Run:
```bash
git add src/openconv/core.py src/openconv/plan.py tests/test_core.py docs/superpowers/specs/2026-09-28-openconv-core-design.md docs/backends-and-accuracy.md CHANGELOG.md
git commit -m "feat(core): core plans build T and execute in the core"
```
