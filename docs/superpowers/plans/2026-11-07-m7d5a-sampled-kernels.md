# M7d5a: Sampled Kernels and Their Families in the Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Plans of a `Sampled` kernel run in the core, with the warning of the FMM's interpolation on the core's FMM, and so do the plans whose kernel keeps its extra families as absorbers at $r = y$ (`Bound.families`), such as `Sampled(kappa, form=Form(extra=[power(2, at=0, logs=1)]))` with `data=Form(power(0.5, at=0))`. This is the first plan of M7d5 of design Section 9; M7d5b takes split kernels.

**Architecture:** `core.reason` sends every `Sampled` and `Bound` kernel to Python with "a sampled kernel", although the core already plans them: with that row off, a probe found the core's $C$ and results equal to Python's for every case of `test_sampled.py` but two rows, which `analyse` sends back with "the kernel's families" and "a split kernel". Task 1 removes the row and gives the core's FMM the warning of `diagnostics.sampled`. Task 2 plans the kernel's own families: they mix like the data's extra families, but the node they leave unread at an output is blocked at that output only (`Sites.blocked`), not void for every output (`Sites.void`). The core keeps a short list of those nodes per output and reads it wherever it reads the void nodes in planning.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, GMP and MPFR, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 6.8, 7, 8 and 9; spec 6.4 of openConv (Sampled kernels), 9.4 (extra families). Behavior reference: `src/openconv/core.py` (`reason`), `src/openconv/plan.py` (`Conv.__init__`, the `diagnostics.sampled` call), `src/openconv/trapezoid.py` (`Sites.__init__`: `own`, `mixing`, `void`, `blocked`; `Sites.output`, `Sites.unread`, `Sites.families`, `Sites.correct`, `Sites.stencil`, `Sites.absorber_sites`), `src/openconv/kernels/sampled.py` (`Sampled.bind`, `Bound`, `_bound`, `_split`).

**Paths.** The repository is `/home/ohaas/phd/openConv`. Facts probed on `4e61aab` (M7d3d) with `p1.py` in the session scratchpad's `m7d5` folder, with `core.reason`'s Sampled row off, 2026-11-07:
- `gaussian`, `causal_exponential`, `hilbert` and `abel` of `test_sampled.CASES`, every output shift, dense and FMM, the half-line samples of parity, and data parity plan in the core; $C$ within $3 \times 10^{-19}$ of the largest entry, results within $8.5 \times 10^{-16}$ of the largest output.
- `coarse` and `rounded` with `backend="fmm"` plan in the core and agree, but miss the warning "the FMM interpolates the Sampled kernel between its samples": `plan.py` calls `diagnostics.sampled` only where `self._backend` is a `fmm.FMM`, and a core plan's is a `core.CoreFMM`, which has `tree.size` too.
- The four rows of `test_a_family_the_split_cannot_hold_keeps_its_absorbers`, and the "rho" rows of `test_sampled_reads_no_sample_where_its_family_is_infinite`, fall back with "the kernel's families"; the split rows and the "x" rows of the infinite family fall back with "a split kernel" (M7d5b). Their cold plans took 3 to 43 s at $n \le 61$.
- The two limit-row tests raise the same error in both planners, word for word.
- `Sites.own` is `kernel.families` of a `Bound`, Powers at `own` ($r = y$). `Sites.mixing` holds them after the data's extra families. At output $i$, `Sites.output` adds the nodes that the data's families leave unread to `void` and sets `blocked = void | unread(own)`. `blocked` keeps plain nodes out (`Sites.correct`), stencils off (`singular(...) | self.blocked`) and widens a stencil on a blocked node (`Sites.stencil`); `void` alone reaches `Rule.void`, which `execute` zeroes. The core reads `P.r.voids` in `bad_node`, in `output`'s plain-node test and in `stencil`.
- `limits.rows` and `meetings` read `sites.own` in Python; core plans call them as Python plans do.

Tests and scripts run throttled and in a memory cap. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev; export CPATH=$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$GM/usr/lib/x86_64-linux-gnu
```

`P2` is for probes and single test files, `P4` for `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. Rebuild with `timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble, openconv.weights._problem"`, never while a pytest runs in the tree, and run tests with `OPENCONV_TEST_CACHE=<folder> PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider ...`.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan. Kernel family: a member of `Bound.families`, an extra family of the kernel's form at $r = y$. Blocked node: a node that a kernel family leaves unread at one output.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10).
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks.
- Plans the core took on M7d4's head stay bit for bit: a plan without kernel families takes every path it took there.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7d5a-sampled-kernels` from `master` after M7d4. Commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **A kernel family on a node** (Task 2): output shift 0, where the family at $y$ lies on node $i$. Expected: node $i$ is blocked at output $i$ only; T reads it at every other output, and `execute` keeps its sample. Test: the theta-0 rows of `test_the_core_finds_the_sites_of_a_kernel_with_families` compare `void()` and `plain()` with Python's.
2. **An infinite kernel family on the core's FMM** (Task 2): $|x|^{-1/2}$ at $\rho = 1$ with a placeholder sample of $10^{300}$. Expected: no sample read there, the result of the placeholder 0. Test: `test_sampled_reads_no_sample_where_its_family_is_infinite` now runs in the core, and the "rho" rows of `test_a_sampled_kernel_with_families_plans_in_the_core` assert the planner.
3. **Kernel families next to data families** (Task 2): the data's family voids nodes for every output, the kernel's blocks one per output. Expected: Python's sites, void nodes and records. Test: the "x log+fam" rows of the sites test.
4. **Limit rows next to a kernel family** (Task 2): the two limit-row tests of `test_sampled.py`. Expected: Python's error, word for word. Test: those tests, which now run in the core, and a row of `test_a_sampled_kernel_with_families_plans_in_the_core_or_raises`.
5. **The FMM warning on the core's FMM** (Task 1): its tree may take another leaf size than the Python FMM. Expected: the warning of `diagnostics.sampled` with the core's leaf size. Test: `test_sampled_warns_where_the_fmm_cannot_interpolate`, which now runs in the core.

**Spec changes for review:** Sections 7, a new 8.21 and 9, as Task 3, Step 2 lists them.

---

### Task 1: Sampled kernels in the core

**Files:**
- Modify: `src/openconv/core.py` (`reason` and its imports), `src/openconv/plan.py` (the `diagnostics.sampled` call)
- Test: `tests/test_core.py`; `tests/test_sampled.py` runs unchanged

**Interfaces:**
- Consumes: `planner`, `same_matrix` of `tests/test_core.py`; `gaussian`, `causal_exponential`, `hilbert`, `abel`, `TOP` of `tests/test_sampled.py`.
- Produces: `core.reason` returns no row for `Sampled` or `Bound`; the core's FMM warns as the Python FMM does.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, replace the row of `test_summary_says_why_the_python_planner_took_a_plan` with `(lambda: K.gaussian(0.5), GRID, {"backend": "fft"}, "planner: Python (backend fft)")`. Add, after `test_a_fitted_kernel_plans_in_the_core`:

```python
SAMPLED_GRID = oc.grids.Uniform(h=0.05, n=61)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize(
    ("make", "grid", "theta"),
    [(ts.gaussian, SAMPLED_GRID, 0.0), (ts.causal_exponential, SAMPLED_GRID, 0.5), (ts.hilbert, SAMPLED_GRID, 0.5),
     (ts.abel, SAMPLED_LOG, 0.0)],
    ids=["gaussian", "causal", "hilbert", "abel"],
)
def test_a_sampled_kernel_plans_in_the_core(monkeypatch, make, grid, theta, backend):
    options = {"order": 6, "output_shift": theta, "backend": backend}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(make(grid, theta), grid, **options)
    conv = oc.Conv(make(grid, theta), grid, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-grid.r) * np.cos(grid.r)
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())
```

with `SAMPLED_LOG = oc.grids.Log(r0=..., h=1/16, n=65)` on the range of `test_sampled.LOG` (`r0 = TOP * exp(-4)`), `import test_sampled as ts` next to the import of `test_fmm`, and the `filterwarnings` marks that the rows need.

- [ ] **Step 2: Run them to make sure they fail**

Run: `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_core.py -k "sampled_kernel_plans_in_the_core or says_why"`
Expected: 8 FAIL with `planner: Python (a sampled kernel)`; the reason row passes.

- [ ] **Step 3: Remove the Sampled row of `core.reason`**

Delete the row and the import that only it used.

- [ ] **Step 4: Run the FMM warning test to make sure it fails**

Run: `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_sampled.py -k warns_where_the_fmm`
Expected: FAIL on the "coarse" and "float32" rows (no warning); "dense" and "resolved" pass.

- [ ] **Step 5: Warn on the core's FMM**

In `Conv.__init__`, take the `diagnostics.sampled` call where `self._backend` is a `fmm.FMM` or a `core.CoreFMM`, with `2 * (self._backend.tree.size or 1)` as before.

- [ ] **Step 6: Run the tests to make sure they pass**

Run: `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_sampled.py tests/test_core.py -k "sampled or says_why"`
Expected: PASS; the rows of `test_sampled.py` that fall back with "the kernel's families" or "a split kernel" pass in Python as before.

- [ ] **Step 7: Commit**

```bash
git add src/openconv/core.py src/openconv/plan.py tests/test_core.py
git commit -m "feat: plan Sampled kernels in the core"
```

### Task 2: The kernel's families in the core

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`plan_t`, `analyse`, `output`, `bad_node`, `stencil`, the plain-node test of `output`), `src/openconv/_core/sites.pxd` if `plan_t` lives there
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `Sampled.bind(grid, theta, first=0, *, order, eps, folded=False, split=True) -> Bound`, `Sites(kernel, grid, *, order, theta, data=...)`, `same_sites`, `same_taus`, `same_matrix`, `planner`, `thin` of `tests/test_core.py`; `ts.lattice`, `ts.with_family`, `ts.Sampled` of `tests/test_sampled.py`.
- Produces: `plan_t.mix_own: uint8_t *` (1 for a kernel family), `plan_t.own_nodes: int64_t *` and `plan_t.nown: int`, the nodes the kernel families leave unread at the current output, and `blocked(P, j) -> bint`, `P.r.voids[j]` or `j` among them. The "the kernel's families" row of `analyse` is gone.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, next to the folded tests:

```python
OWN_CASES = {  # a Sampled kernel whose form has extra families, its grid, and the plan's data
    "ones": (lambda g, t: ts.Sampled(np.ones(2 * g.n - 1), form=oc.Form(extra=[oc.power(0.5, at=0)])),
             oc.grids.Uniform(h=0.1, n=11), None),
    "x log": (lambda g, t: ts.Sampled(ts.with_family(ts.lattice(g, t), 2), form=oc.Form(extra=[oc.power(2, at=0, logs=1)])),
              oc.grids.Uniform(h=0.05, n=21), oc.Form(oc.power(0.5, at=0))),
    "x log+fam": (..., oc.grids.Uniform(h=0.05, n=21), oc.Form(extra=[oc.power(0.5, at=0.33)])),
    "x inf": (the kernel of test_sampled_reads_no_sample_where_its_family_is_infinite on its "x" grid, point 0),
    "rho inf": (the same on its "rho" grid, point 1, homogeneous=0),
}


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("name", "order", "theta"), thin(itertools.product(OWN_CASES, (4, 6), (0.0, 0.5))))
def test_the_core_finds_the_sites_of_a_kernel_with_families(name, order, theta):
    make, grid, data = OWN_CASES[name]
    kernel = make(grid, theta).bind(grid, theta, order=order, eps=PLAN_EPS, split=False)
    sites = Sites(kernel, grid, order=order, theta=theta, data=data)
    same_sites(sites)
    same_taus(sites)
```

`thin` takes `pytest.param` rows, so wrap the product as the other sites tests do. `PLAN_EPS` is `openconv.trapezoid.EPS`. Where Python raises for a row, the test skips it, as `folded_sites` does. Then a plan-level test, `test_a_sampled_kernel_with_families_plans_in_the_core_or_raises`, on the four rows of `test_a_family_the_split_cannot_hold_keeps_its_absorbers` ("data point" and "seven nodes" in the default run, the others slow), the "rho inf" kernel with `backend` "dense" and "fmm" and the placeholder $10^{300}$, and the kernel of `test_sampled_family_among_the_nodes_of_a_limit_row_raises`: each plans in both planners as `test_a_folded_plan_plans_in_the_core` does, asserts `planner: core`, `same_matrix` and the results within $10^{-13}$ of the largest output, or, where the Python plan raises, `pytest.raises` with Python's message on the default path.

- [ ] **Step 2: Run them to make sure they fail**

Run: `OPENCONV_TEST_CACHE=$SP/m7d5a/cache $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "kernel_with_families"`
Expected: FAIL with `Fallback: the kernel's families` in the sites test and `planner: Python (the kernel's families)` in the plan test; the limit row passes.

- [ ] **Step 3: Plan the kernel's families**

In `analyse`, set `P.mix_own[m]` for the members of `sites.own` and drop the "the kernel's families" row. In `output`, empty `P.own_nodes` at each output; in the loop over the mixing families, add the node of a kernel family that `Sites.unread` would take to `P.own_nodes` and the node of a data family to `P.r.voids`, as now. Read `blocked(P, j)` where planning reads `P.r.voids` now: `bad_node`, the plain-node test of `output` and `stencil`'s widening on a blocked node. `P.r.voids` alone stays what `void()` returns.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: the command of Step 2, then `$P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_sampled.py tests/test_meetings.py tests/test_limits.py`
Expected: PASS. The "the kernel's families" rows of `test_sampled.py` now plan in the core.

- [ ] **Step 5: Probe**

Rerun `p1.py` of the `m7d5` folder with `core.reason` unpatched. Expected: every row but the "a split kernel" ones names `planner: core`, with $C$ within $10^{-16}$ and results within $10^{-13}$ of the largest output, and the two limit rows raise Python's errors.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/sites.pyx src/openconv/_core/sites.pxd tests/test_core.py
git commit -m "feat: plan the families of a Sampled kernel in the core"
```

### Task 3: Timing and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 7, 8, 9), `docs/backends-and-accuracy.md`, `docs/reference/changelog.md`

- [ ] **Step 1: Time warm plans**

Fill a fresh cache folder with one cold plan of each case, then time on a quiet machine, interleaved, best of 3 in each of 3 rounds, warm plans by the core and by the forced Python planner: `Sampled(np.exp(-2 * x**2))` on `Uniform(h=6/n, n)` at order 10, shift 0, at $n = 2000$ and $10^4$; and `Sampled(with_family(x, 2), form=Form(extra=[power(2, at=0, logs=1)]))` with `data=Form(power(0.5, at=0))` on `Uniform(h=3/n, n)` at order 6, shift 0.5, at $n = 500$ and 2000, where each output's absorber holds the range ends at distances of its own (as Section 8.19). Record the times of the cold fills.

- [ ] **Step 2: Write the docs**

Spec Section 7: add "Since M7d5a (Section 8.21) the core also plans `Sampled` kernels, and kernels whose extra families keep their absorbers at $r = y$", and make the closing list of `core.reason` rows name only the split kernel among them. A new Section 8.21: the table of Step 1, the probes of Paths and Step 5 of Task 2, and what the kernel's families change in the core (blocked nodes per output, apart from void nodes). Section 9: M7d5 in two plans, M7d5a (Section 8.21) and M7d5b, split kernels. `docs/backends-and-accuracy.md`: the list of what the core plans names Sampled kernels. Changelog, symptom first: plans of `Sampled` kernels took the Python planner, and `summary()` named "a sampled kernel" or "the kernel's families"; they now run in the core, with the times.

- [ ] **Step 3: Check and run the suite**

Run: `timeout 900 nice --adjustment=19 .venv/bin/ty check --python .venv src tests`, `uv run ruff check . && uv run ruff format --check .`, `uv run mkdocs build --strict -d $SP/m7d5a/site`, and the default suite: `OPENCONV_TEST_CACHE=$SP/m7d5a/cache PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4`
Expected: no diagnostics, no ruff finding, a strict build, and the suite passes.

- [ ] **Step 4: Commit**

```bash
git add docs
git commit -m "docs: record Sampled kernels in the core"
```
