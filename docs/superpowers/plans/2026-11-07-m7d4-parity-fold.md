# M7d4: The Parity Fold in the Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Plans with parity on Log, Atomic and `Mapped` grids, whose kernel `parity.resolve` folds onto the grid, run in the core, such as `hilbert()` with `parity="odd"` on `Atomic(r0=1, h, n, t0=h/2)`. This is M7d4 of design Section 9.

**Architecture:** The fold changes no part of the core but the range: a folded plan sums from `start`, 0 or $-1/2$ steps (`parity.start`), not from node 0, and its kernel is `parity.folded`, whose image terms the core already plans as terms with points at $-\sigma$ and a `FoldedValue`. The core takes `sites.ends[0]` as `P.start`, starts the range of each term there (`Sites.span`), leaves node 0 out only where the start is a node (`Sites.output`), and orders guards at the range ends by `start` and $n - 1$ (`Sites.kept`). Plans that the Python planner rejects under the fold fall back as before, and Python raises its own errors, with their notes on parity.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, GMP and MPFR, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 7, 8 and 9; spec 7 of openConv (parity). Behavior reference: `src/openconv/parity.py` (`resolve`, `start`, `folded`), `src/openconv/trapezoid.py` (`Sites.__init__`, `Sites.output`, `Sites.span`, `Sites.kept`).

**Paths.** The repository is `/home/ohaas/phd/openConv`. Facts probed on `0fd631e` (M7d3b) with the scripts `p1.py` to `p6.py` in the session scratchpad's `m7d4` folder, in a worktree whose `analyse` row for the fold was off, 2026-11-07:
- `analyse` in `sites.pyx` sends every plan with `sites.ends[0] != 0` or `sites.images is not None` to Python with "a folded kernel". `parity.resolve` folds the kernel on every grid but Uniform and Sinh: `Parity(grid, start=x0, sign=p)`, with `x0 = 0` on Log grids and where node 0 lies at $r = 0$, and $-1/2$ where it lies half a step past it.
- With that row off and nothing else changed, Log and Atomic grids with start 0 agree with Python (`hilbert`, `lorentzian(0.1)`, `causal_exponential(1.0)`, `gaussian(0.5)`, orders 2 and 6, both signs, matrices within $10^{-17}$ of the largest entry, results within $6 \times 10^{-16}$). On grids with start $-1/2$ (`Atomic(..., t0=h/2)`, `Mapped(np.sinh, ..., t0=h/2)`) `causal` and `gaussian` plan a wrong $C$ (up to 0.89 of the largest entry, results off by up to 0.09), and `hilbert` and `lorentzian` fall back with "a record the store lacks": `term_range` starts every range at node 0, and `output` always leaves node 0 out of T.
- With `P.start` from `sites.ends[0]`, `term_range` starting there and node 0 left out only where `P.start` is whole, every row of p1 agrees on the four grids. p2 runs every built-in kernel on the `atomic_half` and `log` grids of `test_parity.py` at order 6, theta 0 and 0.5, both signs: 88 plans run in the core and agree; the Python planner rejects the other 48 (`exponential`, `finite_hilbert`, `kramers_kronig`, `multipole(0)` and `multipole(3)`, `screened_multipole(2, 1.5)`, `stieltjes`, `thin_disc`), with errors that name parity where the kernel at $r < 0$ is NaN.
- p3: `backend="fmm"` plans (n = 641 to 1153) agree within $1.5 \times 10^{-15}$ of the largest result; data forms `power(1, at=0)` and `power(0.5, at=0)` agree. `lorentzian(0.3)` with `Form(extra=[power(0.5, at=0.02)])` on a Log grid falls back with "a complex point" on `0fd631e`, which M7d3d plans; order 0 and 10, output shifts 0.123456789 and 0.5, limit rows of `result=Form(power(-1, at=0))` on `Atomic(r0=1, h=1/16, n=33)`, the result form `power(1, at=0)`, `abel()`, and user kernels with a principal value or a log factor at $y$ agree (p5, p6). Probes p3, p5 and p6 compared the forced Python plan's error with the core path's wherever Python raised; they matched word for word.
- p4: user kernels on $r < y$ and $r > y$ with no point at $y$, on `Atomic(r0=1, h=1/16, n=33, t0=1/32)`, with no form, `power(1, at=0)`, `Form(extra=[power(-0.5, at=1.3)])` and `Form(extra=[power(0.5, at=0.2)])`, build bit for bit the same $C$ in both planners. With the family at 0.2, `execute` differs by up to $2.4 \times 10^{-12}$ of the largest result, as the "pair+fam" plans of M7d3d do: the family's weights cancel T's sum.
- `sorts_before` in `sites.pyx` takes a guard for a range end where it lies on node 0 or $n - 1$; `Sites.kept` takes it where it lies on `start` or $n - 1$. They differ for a guard at $-1/2$ next to a guard at the output of a term on one side of $y$. No probe of p4 found a plan where the order changes $C$.
- Timing cases (Task 2): `hilbert()` with `parity="odd"` and `output_shift=0.5`, and `gaussian(0.5)` with `parity="even"`, at order 6 on `Atomic(r0=1, h=2/n, n, t0=1/n)`.

Tests and scripts run throttled and in a memory cap. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
GM=$HOME/.local/opt/gmp-mpfr-dev; export CPATH=$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$GM/usr/lib/x86_64-linux-gnu
```

`P2` is for probes and single test files, `P4` for `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. `CPATH` and `LIBRARY_PATH` let builds, `uv sync`, the commit hooks and `git push` find the GMP and MPFR headers. Rebuild with `timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble, openconv.weights._problem"`, never while a pytest runs in the tree, and run tests with `OPENCONV_TEST_CACHE=<folder> PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider ...`.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan. Fold: the plan that `parity.resolve` gives on grids other than Uniform and Sinh, with the kernel `parity.folded(kernel, sign)`, `images = len(kernel.terms)` and `start = parity.start(grid)`. Half grid: a grid whose node 0 lies half a step past $r = 0$, where `start` is $-1/2$.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10).
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks.
- Plans the core took on M7d3d's head stay bit for bit: a plan without the fold takes every path it took there (`P.start` is 0 for it).
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7d4-parity-fold` from `master` after M7d3d. Commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **Half grids** (Task 1): `atomic_half` and `mapped_half`, where the range starts at $-1/2$ and node 0 is no range end. Expected: T keeps node 0, every term's range starts at $-1/2$, and the sites are Python's. Test: their rows of `test_the_core_finds_the_sites_of_a_folded_kernel`.
2. **Plans that Python rejects under the fold** (Task 1): `thin_disc()` on a half grid (NaN at $r < 0$), `exponential(1.5)` on a Log grid (growth), `multipole(0)` odd. Expected: the error of the Python planner, word for word, with its note on parity. Test: `test_a_folded_plan_the_python_planner_rejects_raises_its_error`.
3. **The FMM of a folded plan** (Task 1): `backend="fmm"`, where the core's FMM now takes plans with image terms. Expected: the far and near pairs, rates and results of the Python FMM. Test: the `fmm` rows of `test_a_folded_plan_plans_in_the_core` and `test_the_core_fmm_takes_the_pairs_of_the_python_fmm_under_the_fold`.
4. **Data forms under the fold** (Task 1): an odd factor at $r = 0$, whose samples change parity, and extra families, which `parity` mirrors to $-a$. Expected: Python's sites and records. Test: the "gauss+r", "below+fam" and "above+fam" rows of the sites test.
5. **Guards at the half start** (Task 1): a term on $r < y$ with no point at $y$ next to a mirrored family, where the guards at $-1/2$ and at the output order the sites. Expected: the order of `Sites.kept`. Test: the "below+fam" rows; where they pass before Step 3's change to `sorts_before`, the ledger rules on it.

**Spec changes for review:** Sections 7, a new 8.20 and 9, as Task 2, Step 2 lists them.

---

### Task 1: The fold in the core

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`plan_t`, `output`, `term_range`, `sorts_before`, `analyse`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `parity.folded(kernel, sign) -> Kernel`, `parity.start(grid) -> Fraction`, `Sites(kernel, grid, *, order, theta, start, images, data=...)`, `core.CoreSites(kernel, grid, *, order, theta, start, images, ...)`, the helpers `same_sites`, `same_taus`, `same_matrix`, `planner`, `thin`, `python_fmm_pairs`, `core_fmm_pairs`, `FMM_EPS` of `tests/test_core.py`.
- Produces: `plan_t.start: q_t`, the range start in steps; the fold row of `analyse` is gone, so `core.reason` no longer returns "a folded kernel".

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, delete `test_a_folded_kernel_leaves_the_core` and the "a folded kernel" row of `test_summary_says_why_the_python_planner_took_a_plan`. Add, next to the mapped-grid tests:

```python
FOLD_GRIDS = {
    "atomic": oc.grids.Atomic(r0=1.0, h=1 / 16, n=33),
    "atomic_half": oc.grids.Atomic(r0=1.0, h=1 / 16, n=33, t0=1 / 32),
    "mapped_half": oc.grids.Mapped(np.sinh, np.cosh, np.arcsinh, h=1 / 16, n=41, t0=1 / 32),
    "log": oc.grids.Log(r0=1e-3, h=1 / 8, n=73),
}
FOLD_CASES = {  # the kernel, its output shift and its options
    "hilbert": (K.hilbert, 0.5, {}),
    "lorentzian": (lambda: K.lorentzian(0.1), 0.0, {}),
    "causal": (lambda: K.causal_exponential(1.0), 0.0, {}),
    "gaussian": (lambda: K.gaussian(0.5), 0.0, {}),
    "riemann_liouville": (lambda: K.riemann_liouville(0.5), 0.5, {}),
    "gauss+r": (lambda: K.gaussian(0.5), 0.0, {"data": oc.Form(oc.power(1, at=0))}),
    "below+fam": (BELOW, 0.0, {"data": oc.Form(extra=[oc.power(0.5, at=0.2)])}),
    "above+fam": (ABOVE, 0.5, {"data": oc.Form(extra=[oc.power(-0.5, at=1.3)])}),
}
```

with `BELOW()` returning `oc.Kernel(oc.Term(lambda y, r: np.exp(r - y)), support="r < y")` and `ABOVE()` returning `oc.Kernel(oc.Term(lambda y, r: np.exp(y - r)), support="r > y")`, and a helper

```python
def folded_sites(grid, name, sign, order):
    make, theta, options = FOLD_CASES[name]
    kernel = make()
    try:
        return Sites(parity.folded(kernel, sign), FOLD_GRIDS[grid], order=order, theta=theta, start=parity.start(FOLD_GRIDS[grid]), images=len(kernel.terms), **options)
    except ValueError:
        return None
```

Tests (each `skipif(stored.PURE)` and `filterwarnings("ignore:the accuracy tests of")`):

- `test_the_core_finds_the_sites_of_a_folded_kernel(grid, name, sign, order)` over `thin(...)` of every grid, case, sign in (1, -1) and order in (2, 6), as `pytest.param` rows: skip where `folded_sites` is None, else `same_sites(sites)` and `same_taus(sites)`.
- `test_a_folded_plan_plans_in_the_core(monkeypatch, backend, grid, name, sign)` over `backend` in ("dense", "fmm") and the rows ("atomic_half", "hilbert", "odd"), ("atomic_half", "causal", "even"), ("mapped_half", "lorentzian", "even"), ("log", "gaussian", "odd"), ("atomic", "above+fam", "odd"): the Python plan under `m.setattr(core, "reason", lambda *_, **__: "forced")`, then `assert planner(conv) == "planner: core"`, `same_matrix(conv._corrections, python._corrections)`, and `execute` of `exp(-r**2)` (times `r` where odd) within `1e-13` of the largest result.
- `test_a_folded_plan_the_python_planner_rejects_raises_its_error(grid, kernel, sign)` over ("atomic_half", `K.thin_disc`, "even"), ("log", `lambda: K.exponential(1.5)`, "odd"), ("atomic_half", `lambda: K.multipole(0)`, "odd"): the forced Python plan raises `ValueError`; `oc.Conv` with the core raises a `ValueError` with the same message. Expected before and after Step 3: PASS (it pins the fallback of Python's errors).
- `test_the_core_fmm_takes_the_pairs_of_the_python_fmm_under_the_fold(grid, name)` over ("atomic_half", "hilbert") and ("log", "lorentzian") at order 6 and sign 1: `rule = folded_sites(...).rule()`, then as `test_the_core_fmm_takes_the_pairs_of_the_python_fmm_on_mapped_grids` (`CoreFMM(describe(sites), rule.points, FMM_EPS)`, `p`, depth, rates and pairs). Expected before Step 3: PASS where `describe` already takes the folded kernel; it pins the FMM.

- [ ] **Step 2: Run them to see the sites and plan tests fail**

Run: `OPENCONV_TEST_CACHE=<folder> PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "folded or fold"`
Expected: the sites rows fail with `Fallback: a folded kernel`, the plan rows with `planner: Python (a folded kernel)`; the error and FMM rows pass.

- [ ] **Step 3: Take the fold into the core**

In `sites.pyx`:
- `plan_t` gains `q_t start` after `shift`: the range start in steps, from `ratio(sites.ends[0], &P.start)` in `analyse`.
- `term_range` takes `lo = P.start` in place of node 0.
- `output` leaves node 0 out of T only where `P.start` is whole (`P.start.d == 1`), as `Sites.output` takes the whole ends.
- `sorts_before` takes a guard for a range end where it lies on `P.start` or on $n - 1$ (`Sites.kept`: `p.x in ends`).
- `analyse` drops the row `(bool(sites.ends[0]) or sites.images is not None, "a folded kernel")`.

- [ ] **Step 4: Run the tests to see them pass**

Rebuild, then run Step 2's command, then `tests/test_parity.py`, `tests/test_meetings.py` and `tests/test_diagnostics.py` under `P4 -n 4`.
Expected: all pass. A "below+fam" row that passed in Step 2 gets a ledger ruling on `sorts_before`.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core/sites.pyx tests/test_core.py docs/superpowers/plans/2026-11-07-m7d4-parity-fold.md
git commit -m "feat: plan the parity fold in the core"
```

### Task 2: Times and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (7, a new 8.20, 9), `docs/backends-and-accuracy.md`, `docs/reference/changelog.md`
- Create: a timing script in the session scratchpad (not in the repository)

- [ ] **Step 1: Time**

Fill a fresh cache folder with one plan of each timing case of Paths at each size in the background, from the branch (a fill past 1 hour at $n = 2000$ or 2 hours at $10^4$ leaves that size out, and 8.20 says so). Then, on a quiet machine, interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19: warm plans at $n = 2000$ and $10^4$, core against forced Python, with `execute` of one column and the largest difference of the results.
Expected: the core plans 8 to 15 times faster or better (M7d1 on mapped grids); results within $10^{-13}$ of the largest.

- [ ] **Step 2: Docs**

- 7: since M7d4 (Section 8.20) the core also plans the parity fold on Log, Atomic and `Mapped` grids; the sentence that the fold falls back until M7d4 goes.
- 8.20: the table of Step 1, the probes of Paths, and what the fold changes in the core (the range start, node 0 on half grids, guards at the start).
- 9: M7d4 names Section 8.20.
- `docs/backends-and-accuracy.md`: "parity on Uniform grids" becomes parity on every grid.
- The changelog: a new line, symptom first: plans with parity on Log, Atomic and `Mapped` grids took the Python planner and `summary()` named "a folded kernel"; they now run in the core, with the times of Step 1.

- [ ] **Step 3: Check and commit**

Run: `timeout 900 .venv/bin/ty check --python .venv src tests`, `ruff check`, `ruff format --check`, `mkdocs build --strict`, then the default suite under `P6 -n 4`.
Expected: clean, and the suite passes.

```bash
git add docs
git commit -m "docs: record the parity fold in the core"
```
