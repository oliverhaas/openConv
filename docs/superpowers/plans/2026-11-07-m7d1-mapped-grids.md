# M7d1: Mapped Grids in the Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Plans on Log, Sinh, Atomic and `Mapped` grids with real kernel points, and plans whose points are not affine in $y$, run in the core (the first plan of M7d, design Section 9).

**Architecture:** The core's sites take the three branches where the Python planner treats a mapped grid apart, and their rows carry the logged taus. The assembly reads the map from one ratio table per plan, built by `Map.ratio` in chunks before the `nogil` loop. Points that are not affine in $y$ become table factors filled by one `power.point` call per block; curves that are not affine in $s$ go through the NumPy test of the Python FMM once per chunk of pairs; T maps $s$ and $t$ through phi once per block.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 6.1, 6.4, 7 and 9. Behavior reference: `src/openconv/trapezoid.py` (`Sites.correct`, `Sites.layout`, `Sites.end_held`, `Sites.smooth`, `Sites.logs`, `Group`, `curve`), `src/openconv/grids.py` (`Map.ratio`), `src/openconv/backends/fmm.py` (`General.clear`).

**Paths.** The repository is `/home/ohaas/phd/openConv`. Facts probed on master `72f6896` with the gate bypassed (`sites.affine = True` before `analyse`), 2026-11-06:
- Python treats a mapped grid apart in three site branches only. `correct` guards a linear factor only on Uniform. `layout` cuts a linear kernel part only on Uniform. `end_held` also holds, off Uniform, the kinks within `KINK_REACH` (1.0 in $t$). The bypassed core differs from Python exactly there:
  - the guards change kernels 4, `three` and `lin` on every grid;
  - the kinks change 18-1, 18-2 and 19-1 on Sinh, Atomic and `Mapped` grids;
  - the cut changes the key of 12, 14-0, 15-0.3 and 15-1.5 on a Sinh grid through $r = 0$ (`sinh0` below);
  - the data names of those kernels follow them.
- Python rows (`Group.add`) keep, after the first four numbers, the taus of the held points with an exponent, then the taus of the logged points, then the loose points; the core rows lack the logged taus. For real points `lift` is False, so a logged tau is the tau of the held place at `site.held[0].x + f.at`.
- `Sites.smooth` multiplies `dphi(t)`, the scale, `|map.ratio(t, tau)| ** alpha` per held column, then the loose factors. `Sites.logs` takes `log(h |map.ratio(t, tau)|)` per node and logged column. On Uniform the ratio is 1, which the core assumes today.
- `Map.ratio` works per element: the quotient where the grid has one, else the difference quotient, or a 20-node Gauss-Legendre mean of phi' where the difference cancels. A user `Mapped` grid has no quotient.
- NumPy's complex multiply and `abs` differ from plain C in the last bit, so curves that are not affine must go through the NumPy code of `General.clear`. The C `clear` is bit for bit Python's for real affine curves and the diagonal.
- Order-0 points on Log grids: kernel 20 has the real Toeplitz offset `8.3e-17+0j`, which the core's lags and shared FMM take. Kernels 12 (`(0, iπ, 0)`) and 16 (`(iπ,)`) have complex offsets, which `fmm.setup` sends back (M7d2). Log 19-1 has nan curve samples; Atomic 12 has complex ones at larger $s$.
- Fallbacks at order 6, both output shifts: "a far point" on Log for 12, 14-0, 14-2 to 14-4, 15-0.3, 15-1.5, 17, 18-0 to 18-2, 19-1, mixed and their data names; "a complex point" on Log for 13, 14-1, 16, the three `below` names, 13+inner and mode-2, and on Atomic for the kernels 12 to 17, the `below` names and their data names. "A point off the lattice" (gone after M7c5a) and "a range end that carries" (M7c5b, kink) also showed. Python rejects 14-2 to 19-1, 16 and 17 on `sinh0`.
- The sites alone take about 25 ms per case. Python `rule()` at order 6 with an empty cache takes 0.1 s or less for the cases of `FAST_MAPPED` (Task 2) and 34 s to over 70 s where a new problem is solved. `power(-0.5, at=lambda y: y * y)` at order 6 on `GRID` takes 26 to 53 s; order 0 takes 0.02 s.
- `Plan.__init__` replans in Python on a `Fallback` from the build of T, so a Fallback in `describe`, `dense.matrix` or `fmm.setup` keeps design 6.8.

Tests and scripts run throttled and in a memory cap, because the machine is shared and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-07-m7d1-mapped-grids
```

`P2` is for probes and single test files, `P4` for `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. `uv run` rebuilds the extensions where a `.pyx` or `.pxd` file changed; never run it while a pytest runs in the background. Rebuild with `timeout 900 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble"` and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan. Mapped grid: `sites.affine` is False. Table factor: a factor whose point is not affine in $y$. General curve: a curve $\tau(s)$ that is not affine in $s$. Ratio table: `Map.ratio` at each entry of C and each held or logged column.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10). `RATIOS` is a constant that only tests patch.
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks. A map, a point callable and a curve are called on whole arrays: once per chunk of entries, block or chunk of pairs, never per entry.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- Upper limits: general curves count with the C curves against `MAX_CURVES`; table factors count against `MAX_TERM_FACTORS`.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: a hook checks each `git commit` against the lines the branch adds in `*.py` and `*.md` files: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7d1-mapped-grids` from an up-to-date master (after M7c5d), commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **Linear kinks and $r^1$ at $r = 0$ on a mapped grid** (Task 1). Expected: the groups, keys and records of the Python planner for 4, lin, 18-1 and 6+r, and for 12 on `sinh0`. Test: `test_the_core_finds_the_sites_on_mapped_grids`.
2. **Logs with an ell per node** (Task 2): 9, 20 and `logged`, including groups without rows, whose weights are shared but whose ell is not. Expected: the corrections of the Python plan within $10^{-12}$ of each row's largest. Test: `test_the_core_plans_agree_with_the_python_plans_on_mapped_grids`.
3. **Curve samples that are complex or not finite** (Tasks 3 and 4): Atomic curves, Log 19-1, `np.sqrt` below 0. Expected: the far and near pairs of the Python FMM. Test: the FMM pair tests of Tasks 3 and 4.
4. **A `Mapped` grid without a quotient, its table cut inside a site** (Task 2). Expected: the Python plan. Test: `test_the_ratios_of_a_mapped_grid_come_in_chunks`.
5. **Parity and order 0 on a mapped grid** (Task 4). Expected: the corrections and results of the Python plan. Test: the Sinh rows of `test_a_plan_with_parity_plans_in_the_core`, and `test_a_plan_on_a_mapped_grid_plans_in_the_core` at order 0.

**Spec changes for review:** Sections 6.1, 6.4, 7, a new 8.12 and 9, as Task 5, Step 2 lists them.

---

### Task 1: Sites on mapped grids

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`plan_t`, `correct`, `layout`, `end_held`, `new_group`, the row write, `Analysis`, `analyse`), `src/openconv/_core/sites.pxd` (the comment of `group_t.width`), `src/openconv/_core/sites.pyi`, `src/openconv/_core/assemble.pyx` (`assemble_group`, `assemble`)
- Test: `tests/test_core.py`

**Interfaces:**
- Produces: `plan_t.affine`; rows of `width = 4 + held + nlogged + nloose`: number, output, base, gap, the held taus with an exponent, the logged taus, the loose points; `Analysis.taus(g: int) -> np.ndarray` of shape `(count, held + nlogged)`; `analyse` takes mapped grids, and `assemble` raises `Fallback("a mapped grid")` on them until Task 2.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, after `EXPECTED_FALLBACKS`:

```python
MAPPED_GRIDS = {
    "log": oc.grids.Log(r0=1e-3, h=1 / 16, n=60),
    "sinh": oc.grids.Sinh(r0=0.05, h=1 / 16, n=60, t0=1 / 32),
    "sinh0": oc.grids.Sinh(r0=1.0, h=1 / 16, n=61, t0=-30 / 16),
    "atomic": oc.grids.Atomic(r0=0.01, h=1 / 16, n=60, t0=1 / 32),
    "mapped": oc.grids.Mapped(np.sinh, np.cosh, np.arcsinh, h=1 / 16, n=60, t0=1 / 32),
}
LIN = {"lin": lambda: oc.Kernel(oc.Term(1.0, oc.power(1, at=lambda y: y)))}
MAPPED_NAMES = (*PLANS, *MULTI, *LATER, *SINGULAR, *LOGS, *LIN, *DATA, *MULTI_DATA, *RESULT, *FAMILIES)
MAPPED_NAMES += tuple(MULTI_FAMILIES)
FAR = ("12", "14-0", "14-2", "14-3", "14-4", "15-0.3", "15-1.5", "17", "18-0", "18-1", "18-2", "19-1", "mixed")
FAR_DATA = ("12+r", "12+sqrt", "6+r", "1+two", "12+meet", "12+jump", "4+r", "14-2+r", "14-2+sqrt", "14-2+inner")
FAR_DATA += ("18-1+r", "18-1+sqrt", "18-1+inner", "19-1+r", "19-1+sqrt", "19-1+inner", "value+r", "three+r")
FAR_DATA += ("mixed+r", "mixed+sqrt", "mixed+inner", "pinned+r", "12/r", "8-0.3/r", "6+r+fam", "12+fam")
BELOW = ("log-below", "two-below", "own-log-below")
COMPLEX = ("12", "13", "14-0", "14-1", "14-2", "14-3", "14-4", "15-0.3", "15-1.5", "16", "17", *BELOW)
COMPLEX_DATA = ("12+r", "12+sqrt", "13+inner", "12+meet", "12+jump", "14-2+r", "14-2+sqrt", "14-2+inner")
COMPLEX_DATA += ("mode-2", "12/r", "12+fam")
MAPPED_FALLBACKS = {
    **{("log", name): "a far point" for name in (*FAR, *FAR_DATA)},
    **{("log", name): "a complex point" for name in ("13", "14-1", "16", *BELOW, "13+inner", "mode-2")},
    **{("atomic", name): "a complex point" for name in (*COMPLEX, *COMPLEX_DATA)},
}
BY_DESIGN = ("a number past int64", "mixed weights past the guard")


def mapped_case(name):
    return (LIN[name](), {}) if name in LIN else case(name)


def mapped_sites(grid, name, order, theta):
    kernel, options = mapped_case(name)
    try:
        return Sites(kernel, MAPPED_GRIDS[grid], order=order, theta=theta, **options)
    except ValueError:
        return None


def same_taus(sites):
    found = analyse(sites)
    for g, group in enumerate(sites.groups.values()):
        taus = np.frombuffer(group.values).reshape(-1, group.width)[:, 4::2]
        np.testing.assert_array_equal(found.taus(g), taus[:, : len(group.held) + len(group.logged)])


MAPPED_SITES = [
    pytest.param(*params, marks=[pytest.mark.slow] * (params[2] == 2))
    for params in itertools.product(MAPPED_GRIDS, MAPPED_NAMES, (2, 6), (0.0, 0.5))
]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("grid", "name", "order", "theta"), MAPPED_SITES)
def test_the_core_finds_the_sites_on_mapped_grids(grid, name, order, theta):
    sites = mapped_sites(grid, name, order, theta)
    if sites is None:
        pytest.skip("the Python planner rejects this plan")
    try:
        analyse(sites)
    except Fallback as err:
        assert str(err) in BY_DESIGN or MAPPED_FALLBACKS.get((grid, name)) == str(err)  # noqa: PT017
        return
    same_sites(sites)
    same_taus(sites)
```

Add "a range end that carries" to `BY_DESIGN` only if the merged `EXPECTED_FALLBACKS` still holds that text.

- [ ] **Step 2: Run them to make sure they fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -k "sites_on_mapped" --durations=15 > $WS/task1-red.txt 2>&1; tail -n 30 $WS/task1-red.txt`
Expected: FAIL; every case that Python plans raises `Fallback("a mapped grid")`.

- [ ] **Step 3: Take the three branches and the logged taus**

In `sites.pyx`:
- import `KINK_REACH` from `openconv.trapezoid` and add `cdef double C_KINK_REACH = KINK_REACH`;
- `plan_t` gains `bint affine`, set from `sites.affine` where `P.h` is set;
- `correct` guards where `not (P.affine and linear(P.pl[P.outer[m]]))`;
- `layout` cuts only where `P.affine and linear(kernel_part(q)) and not (...)`;
- the loop over `beyond` in `end_held` also holds `q` where `not P.affine and bends(q) and fabs(q_to_double(q_sub(q.x, place.x))) * P.h < C_KINK_REACH`, as `Sites.end_held` adds its `kinks`;
- `new_group` sets `g.nsets` and `g.nlogged` first, then `g.width = 4 + held + g.nlogged + s.nloose`;
- the row write calls `logged(P, s, lg, &count)` after the held taus. For each logged factor it writes the `tau` of the site's held place, of any exponent, whose `x` equals `q_add(P.helds[s.held].x, lg[c].at)`; where none does, `fail(b"a logged point that is not held")`. The loose points follow;
- `Analysis.taus(g)` returns a copy of columns `4` to `4 + held + nlogged`;
- `analyse` drops the row `(not sites.affine, "a mapped grid")`.

In `sites.pxd`, the comment of `width` names the logged taus between the held and the loose points. In `assemble.pyx`, `assemble_group` reads the loose point at `row[4 + g.held + g.nlogged + l]`, and `assemble` raises `Fallback("a mapped grid")` first where `not sites.affine`. Add `taus` to the stub. Rebuild.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -k "sites_on_mapped" > $WS/task1-green.txt 2>&1; tail -n 30 $WS/task1-green.txt`
Expected: PASS. A new "a far point" or "a complex point" on Log or Atomic goes into `MAPPED_FALLBACKS` with a line in the ledger. Any other reason, or any mismatch, means stop and ledger it; most likely in the names that M7c5a and M7c5b let through.

- [ ] **Step 5: Run the slow cases and `tests/test_core.py`**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -m slow -k "sites_on_mapped" > $WS/task1-slow.txt 2>&1; tail -n 5 $WS/task1-slow.txt; PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q > $WS/task1-suite.txt 2>&1; tail -n 5 $WS/task1-suite.txt`
Expected: all pass; plans on Uniform grids keep their records and corrections.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/sites.pyx src/openconv/_core/sites.pxd src/openconv/_core/sites.pyi src/openconv/_core/assemble.pyx tests/test_core.py
git commit -m "feat(core): find the sites of plans on mapped grids"
```

### Task 2: C on mapped grids from a ratio table

**Files:**
- Modify: `src/openconv/_core/assemble.pyx` (`work_t`, `with_logs`, `batch`, `assemble_group`, `assemble`), `src/openconv/_core/assemble.pyi`
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: the rows and `width` of Task 1.
- Produces: `RATIOS = 1 << 18` in `openconv._core.assemble`, read by `assemble` at each call; `work_t.ratios` (`const double *`, NULL on Uniform grids) and `work_t.at` (`size_t`); `with_logs(W, g, sets, turned, const double *ell, double *w)`, where a NULL `ell` means `W.ell`.

- [ ] **Step 1: Write the failing tests**

With `from openconv._core import assemble as assembly` among the imports, after the test of Task 1:

```python
FAST_MAPPED = (
    ("sinh", "12", 0.5), ("sinh", "9", 0.5), ("sinh", "value", 0.0), ("sinh", "12/r", 0.5),
    ("sinh0", "1", 0.0), ("sinh0", "10", 0.5), ("sinh0", "6/r", 0.5),
    ("log", "1", 0.0), ("log", "9", 0.5), ("log", "20", 0.5), ("log", "6/r", 0.0),
    ("atomic", "6", 0.0), ("atomic", "20", 0.5),
    ("mapped", "12", 0.5), ("mapped", "9", 0.5), ("mapped", "20", 0.5),
)
MAPPED_PLANS = [
    pytest.param(*params, marks=[pytest.mark.slow] * (params not in FAST_MAPPED))
    for params in itertools.product(MAPPED_GRIDS, MAPPED_NAMES, (0.0, 0.5))
]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(("grid", "name", "theta"), MAPPED_PLANS)
def test_the_core_plans_agree_with_the_python_plans_on_mapped_grids(grid, name, theta):
    kernel, forms = mapped_case(name)
    args, options = (kernel, MAPPED_GRIDS[grid]), {"order": 6, "theta": theta, **forms}
    python = python_rule(*args, **options)
    if isinstance(python, ValueError):
        with pytest.raises((Fallback, ValueError)) as caught:
            core.CoreSites(*args, **options).rule()
        assert isinstance(caught.value, Fallback) or str(caught.value) == str(python)
        return
    try:
        found = core.CoreSites(*args, **options)
    except Fallback as err:
        assert str(err) in BY_DESIGN or MAPPED_FALLBACKS.get((grid, name)) == str(err)  # noqa: PT017
        return
    agree(found.rule(), python)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_ratios_of_a_mapped_grid_come_in_chunks(monkeypatch):
    args, options = (mapped_case("9")[0], MAPPED_GRIDS["mapped"]), {"order": 6, "theta": 0.5}
    python = Sites(*args, **options).rule()
    monkeypatch.setattr(assembly, "RATIOS", 7)
    agree(core.CoreSites(*args, **options).rule(), python)
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -k "on_mapped_grids or in_chunks" --durations=15 > $WS/task2-red.txt 2>&1; tail -n 30 $WS/task2-red.txt`
Expected: FAIL on `Fallback("a mapped grid")`. A fast case over 10 s moves to the slow cases, with a line in the ledger.

- [ ] **Step 3: Build the ratio table and use it**

In `assemble`, drop the Fallback of Task 1. On a mapped grid, the loop that fills `rows` and `cols` also fills two flat arrays, `tnode` and `tau`: for each entry and each of its `held + nlogged` columns, held first, `grid.t[col]` and `row[4 + c]`. Then `ratios[lo:hi] = grid.map.ratio(tnode[lo:hi], tau[lo:hi])` for `lo` in steps of `RATIOS`, under `np.errstate(all="ignore")`. `most` grows by `k * nlogged` per group for the ells.

In `assemble_group`, where `W.ratios` is not NULL:
- per site, `ell[m * nlogged + c] = log(W.h * fabs(ratio))` for each node `m` and logged column `c`, at `W.scratch + 3 * nsets * k`, before `batch` or `with_logs`;
- a group without rows calls `with_logs` per site where `nlogged > 0`;
- per node, after the scale and before the loose factors, held column `c` multiplies `pow(fabs(ratio), g.held_alpha[c])` into the mass by `frexp`, in the order of `Sites.smooth`;
- `W.at` moves by `held + nlogged` per entry.

`with_logs` takes the power of node `m` from `ell[m * nlogged + c]`, or from `W.ell` where `ell` is NULL. `batch` passes `ell` through. Rebuild.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -k "on_mapped_grids or in_chunks" > $WS/task2-green.txt 2>&1; tail -n 8 $WS/task2-green.txt`
Expected: PASS.

- [ ] **Step 5: Run the slow cases per grid and `tests/test_core.py`**

Run: `for g in log sinh sinh0 atomic mapped; do PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -m slow -k "agree_with_the_python_plans_on_mapped_grids and [$g-" > $WS/task2-slow-$g.txt 2>&1; tail -n 3 $WS/task2-slow-$g.txt; done; PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q > $WS/task2-suite.txt 2>&1; tail -n 5 $WS/task2-suite.txt`
Expected: all pass. A new fallback follows the rule of Task 1, Step 4.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/assemble.pyx src/openconv/_core/assemble.pyi tests/test_core.py
git commit -m "feat(core): assemble C on mapped grids from a ratio table"
```

### Task 3: Points that are not affine in y

**Files:**
- Modify: `src/openconv/_core/kernel.pxd`, `src/openconv/_core/kernel.pyx` (`kern_outer`, `Kern.term`, `affine`, `describe`), `src/openconv/_core/kernel.pyi`, `src/openconv/backends/fmm.py` (`General.clear`), `src/openconv/_core/fmm.pyx` (`admit`, `batch`), `src/openconv/_core/fmm.pyi`
- Test: `tests/test_core.py`

**Interfaces:**
- Produces:
  - `factor_t.table` (the factor's row in the block's point table, -1 for an affine point) and `kern_t.ntable`;
  - `kern_outer(K, pairs, rows, cols, s, t, coef, const double *points, out)`, which reads a table factor's point at `points[(table * pairs + q) * rows + i]`;
  - `Kern.tables`: per term, the powers of its table factors;
  - `cdef readonly tuple Kern.general`: `partial(curve, grid.map, power)` for the table powers that are not polynomial, without repeats, as `Sites.curves` builds them;
  - `affine(power, y) -> tuple[float, float] | None`: None where no doubles fit, `Fallback("a complex point")` where a point at `y` has an imaginary part;
  - `openconv.backends.fmm.clear(tree, curves, level, a, b) -> np.ndarray`: the body of `General.clear`, which calls it;
  - `fmm.batch(..., general: np.ndarray)`: one uint8 per pair;
  - in the tests, `meets_criterion_4(sites, rule, f)`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, replace `test_a_point_that_is_not_affine_in_y_leaves_the_core` with the code below. Add `*NOT_AFFINE` to the names of `test_the_core_kernel_agrees_with_numpy` and `**NOT_AFFINE` to its kernels. Move the lines of `test_the_core_fmm_meets_criterion_4_on_a_kernel_of_several_terms` after `f = data(n)` into `meets_criterion_4(sites, rule, f)`, which that test calls.

```python
NOT_AFFINE = {
    "square": lambda: oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y * y))),
    "root": lambda: oc.Kernel(oc.Term(1.0, oc.power(0.5, at=np.sqrt)), support="r > y"),
}
CURVED_GRID = U(h=1 / 512, n=300, start=0.5 / 512)


def curved_points(name):
    sites = Sites(NOT_AFFINE[name](), CURVED_GRID, order=0)
    return sites, sites.rule()


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_complex_point_leaves_the_core():
    kernel = oc.Kernel(oc.Term(1.0, oc.power(0.5, at=np.emath.sqrt)), support="r > y")
    with pytest.raises(Fallback, match="a complex point"):
        describe(Sites(kernel, GRID, order=6))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", NOT_AFFINE)
def test_the_core_dense_matrix_of_points_not_affine_in_y_is_the_python_one(name):
    sites, rule = curved_points(name)
    got, want = core.CoreDense(describe(sites), rule.points).matrix, Dense(rule.points).matrix
    np.testing.assert_array_equal(got == 0, want == 0)
    assert np.all(np.abs(got - want) <= 1e-12 * np.abs(want).max(1, keepdims=True))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", NOT_AFFINE)
def test_the_core_fmm_takes_the_pairs_of_points_not_affine_in_y(name):
    sites, rule = curved_points(name)
    python, far, near = python_fmm_pairs(rule.points, FMM_EPS)
    backend = core.CoreFMM(describe(sites), rule.points, FMM_EPS)
    assert (backend.p, backend.tree.depth) == (python.p, python.tree.depth)
    np.testing.assert_allclose(backend.rates, python.rates, rtol=1e-12, atol=1e-12 / python.tree.width)
    assert core_fmm_pairs(backend) == (far, near)
    meets_criterion_4(sites, rule, data(CURVED_GRID.n))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize(
    ("name", "order"),
    [("square", 0), ("root", 0), pytest.param("square", 6, marks=pytest.mark.slow)],
)
def test_a_point_that_is_not_affine_in_y_plans_in_the_core(monkeypatch, backend, name, order):
    grid = CURVED_GRID if order == 0 else GRID
    options = {"order": order, "backend": backend}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(NOT_AFFINE[name](), grid, **options)
    conv = oc.Conv(NOT_AFFINE[name](), grid, **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(grid.r**2))[:, None] * np.array([1, 1j])
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -k "affine or complex_point or agrees_with_numpy or several_terms" > $WS/task3-red.txt 2>&1; tail -n 16 $WS/task3-red.txt`
Expected: FAIL. `describe` raises "a point that is not affine in y", and the plan reads `planner: Python (a point that is not affine in y)`.

- [ ] **Step 3: Table factors and general curves**

In `kernel.pyx`:
- `affine` raises `Fallback("a complex point")` first, then returns None where the points are not finite or the fit misses by more than `ROUNDING`;
- `describe` gives a factor whose `affine` is None the next `table` index of its term and appends its power to that term's `Kern.tables` entry. A table power that is not polynomial joins `general` once, by `dict.fromkeys`; affine powers keep their `(a, b)` in `C`. `len(C) + len(general) > MAX_CURVES` raises the existing Fallback;
- `kern_outer` reads `point[f]` from `points` where `table >= 0`;
- `Kern.term` takes the Python path where the coefficient is `CALLABLE` or `ntable > 0`: it fills a `(ntable, pairs * rows)` array with one `power.point(y)` per table factor under `np.errstate(all="ignore")`, raises `Fallback("a complex point")` on a nonzero imaginary part, and passes nan and inf on. `kern_outer` then runs in `nogil`.

In `backends/fmm.py`, move the body of `General.clear` into `clear(tree, curves, level, a, b)`; `General.clear` returns `clear(self.tree, self.curves, level, a, b)`. In `fmm.pyx`, `admit` computes `python.clear(tree, kern.general, level, a[j], b[j]).view(np.uint8)` per chunk and passes it to `batch`, whose `nogil` test becomes `general[q] and clear(&kern.C, ca, cb, w)`. Update both stubs. Rebuild.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -k "affine or complex_point or agrees_with_numpy or several_terms" > $WS/task3-green.txt 2>&1; tail -n 8 $WS/task3-green.txt`
Expected: PASS.

- [ ] **Step 5: Run the slow case, `tests/test_core.py` and `tests/test_fmm.py`**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -m slow -k "not_affine" > $WS/task3-slow.txt 2>&1; tail -n 5 $WS/task3-slow.txt; PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py tests/test_fmm.py -n 4 -q > $WS/task3-suite.txt 2>&1; tail -n 5 $WS/task3-suite.txt`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/kernel.pxd src/openconv/_core/kernel.pyx src/openconv/_core/kernel.pyi src/openconv/backends/fmm.py src/openconv/_core/fmm.pyx src/openconv/_core/fmm.pyi tests/test_core.py
git commit -m "feat(core): take points that are not affine in y in the core"
```

### Task 4: T on mapped grids

**Files:**
- Modify: `src/openconv/_core/kernel.pyx` (`Kern`, `describe`), `src/openconv/_core/kernel.pxd`, `src/openconv/_core/kernel.pyi`, `src/openconv/_core/dense.pyx` (`matrix`), `src/openconv/_core/fmm.pyx` (`blocks`), `src/openconv/core.py` (`reason`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: table factors, `Kern.general`, `fmm.clear` and `meets_criterion_4` of Task 3.
- Produces: `Kern.phi` (None on a Uniform grid, else `grid.map.phi`); `Kern.mapped(x) -> np.ndarray`, phi of `x` as contiguous floats, or `x` where `phi` is None; `Kern.in_r(y, r) -> np.ndarray`, the former body of `outer`; `Kern.outer(s, t)` returns `in_r(mapped(s), mapped(t))`; `core.reason` without the row "a mapped grid".

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, the Log row of `test_summary_says_why_the_python_planner_took_a_plan` expects `"planner: Python (a far point)"`. Parametrize `test_a_plan_with_parity_plans_in_the_core` over `mapped` in `(False, True)`, with `grid = oc.grids.Sinh(r0=0.05, h=1 / 16, n=60, t0=start / 16) if mapped else U(h=1 / 64, n=60, start=start / 64)`. Then:

```python
LONG_GRIDS = {
    "log": oc.grids.Log(r0=1e-3, h=1 / 40, n=300),
    "sinh": oc.grids.Sinh(r0=0.05, h=1 / 40, n=300, t0=1 / 80),
    "atomic": oc.grids.Atomic(r0=0.01, h=1 / 40, n=300, t0=1 / 80),
    "mapped": oc.grids.Mapped(np.sinh, np.cosh, np.arcsinh, h=1 / 40, n=300, t0=1 / 80),
}
T_NAMES = [
    (grid, name)
    for grid in LONG_GRIDS
    for name in ("1", "6", "9", "12", "16", "18-1", "19-1", "20")
    if (grid, name) not in {("log", "12"), ("log", "16")}
]
MAPPED_CONVS = [
    ("sinh", "12", 6, 0.5),
    ("mapped", "9", 6, 0.5),
    ("log", "20", 6, 0.5),
    ("atomic", "6", 6, 0.0),
    ("sinh", "12", 0, 0.5),
]


def mapped_points(grid, name):
    try:
        sites = Sites(mapped_case(name)[0], grid, order=0, theta=THETA.get(name, 0.0))
        return sites, sites.rule()
    except ValueError:
        pytest.skip("the Python planner rejects this plan")


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("grid", MAPPED_GRIDS)
@pytest.mark.parametrize("name", [*KERNELS, *NOT_AFFINE])
def test_the_core_kernel_agrees_with_numpy_on_mapped_grids(grid, name):
    t = MAPPED_GRIDS[grid].t
    try:
        sites = Sites({**KERNELS, **NOT_AFFINE}[name](), MAPPED_GRIDS[grid], order=0)
    except ValueError:
        pytest.skip("the Python planner rejects this plan")
    rng = np.random.default_rng(1)
    s, u = rng.uniform(t[0], t[-1], (40, 7)), rng.uniform(t[0], t[-1], (40, 9))
    got = describe(sites).outer(s, u)
    with np.errstate(all="ignore"):
        want = sites.kernel_in_t(s[:, :, None], u[:, None, :])
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_array_equal(np.isinf(got), np.isinf(want))
    ok = np.isfinite(want)
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-12, atol=0)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("grid", "name"), T_NAMES)
def test_the_core_dense_matrix_agrees_with_the_python_one_on_mapped_grids(grid, name):
    sites, rule = mapped_points(LONG_GRIDS[grid], name)
    got, want = core.CoreDense(describe(sites), rule.points).matrix, Dense(rule.points).matrix
    np.testing.assert_array_equal(got == 0, want == 0)
    assert np.all(np.abs(got - want) <= 1e-12 * np.abs(want).max(1, keepdims=True))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("grid", "name"), T_NAMES)
def test_the_core_fmm_takes_the_pairs_of_the_python_fmm_on_mapped_grids(grid, name):
    sites, rule = mapped_points(LONG_GRIDS[grid], name)
    python, far, near = python_fmm_pairs(rule.points, FMM_EPS)
    backend = core.CoreFMM(describe(sites), rule.points, FMM_EPS)
    assert (backend.p, backend.tree.depth) == (python.p, python.tree.depth)
    np.testing.assert_allclose(backend.rates, python.rates, rtol=1e-12, atol=1e-12 / python.tree.width)
    assert core_fmm_pairs(backend) == (far, near)
    meets_criterion_4(sites, rule, data(LONG_GRIDS[grid].n))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_drops_the_probes_that_a_map_takes_past_the_doubles():
    sites = Sites(K.gaussian(0.5), oc.grids.Log(r0=1e-3, h=1, n=200), order=0)
    s = np.array([[0.5]])
    want = sites.kernel_in_t(s[:, :, None], s[:, None, :])
    np.testing.assert_allclose(describe(sites).outer(s, s), want, rtol=1e-12, atol=0)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize(("grid", "name", "order", "theta"), MAPPED_CONVS)
def test_a_plan_on_a_mapped_grid_plans_in_the_core(monkeypatch, backend, grid, name, order, theta):
    options = {"order": order, "output_shift": theta, "backend": backend}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(mapped_case(name)[0], MAPPED_GRIDS[grid], **options)
    conv = oc.Conv(mapped_case(name)[0], MAPPED_GRIDS[grid], **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(MAPPED_GRIDS[grid].r ** 2))[:, None] * np.array([1, 1j, 2])
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -k "mapped or summary_says or parity_plans or probes" > $WS/task4-red.txt 2>&1; tail -n 16 $WS/task4-red.txt`
Expected: FAIL. `outer` evaluates the kernel at $t$ as if it were $r$, and the plans read `planner: Python (a mapped grid)`.

- [ ] **Step 3: Map s and t once per block**

In `kernel.pyx`, `describe` sets `Kern.phi`. On a mapped grid its `y` is phi of the targets, which must be finite or it raises "a grid near the largest float", plus phi of the probes where finite. Every power that is not polynomial joins `general`, affine in $y$ or not, and `C` keeps only the diagonal `(1.0, 0.0)` where a support ends. `outer` maps and calls `in_r`. In `dense.pyx`, `matrix` hands `kern.values` the mapped `S` and `T`; the Toeplitz path keeps $t$. In `fmm.pyx`, `blocks` maps the targets and sources once and calls `kern.in_r`; `batch` and `Line` keep `kern.outer`. In `core.py`, `reason` drops the row "a mapped grid" and the import of `Uniform`. Update the stub. Rebuild.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -k "mapped or summary_says or parity_plans or probes" > $WS/task4-green.txt 2>&1; tail -n 8 $WS/task4-green.txt`
Expected: PASS. A Sinh row of the parity test that reads `planner: Python` with "a folded kernel", "a far point" or "a complex point" belongs to M7d2 to M7d4: drop that row and ledger it.

- [ ] **Step 5: Run the default suite**

Run: `PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -n 4 -q > $WS/task4-suite.txt 2>&1; tail -n 5 $WS/task4-suite.txt`
Expected: all pass. Tests of mapped grids in `tests/test_grids.py`, `tests/test_fmm.py` and `tests/test_parity.py` now plan in the core; a failure there is a finding for the ledger, not a tolerance to widen.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/kernel.pxd src/openconv/_core/kernel.pyx src/openconv/_core/kernel.pyi src/openconv/_core/dense.pyx src/openconv/_core/fmm.pyx src/openconv/core.py tests/test_core.py
git commit -m "feat(core): plan T on mapped grids in the core"
```

### Task 5: Times and documents

**Files:**
- Create: `$WS/timing.py` (scratch, not committed)
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 6.1, 6.4, 7, a new 8.12, 9), `docs/reference/changelog.md`, `docs/backends-and-accuracy.md`

- [ ] **Step 1: Time the plans**

`$WS/timing.py` follows the M7c5d timing script, warm, at order 6 and $n$ = 2000 and $10^4$: `K.gaussian(0.5)` and `K.riesz(0.7)` on `Log(r0=1e-4, h=12 / n, n=n)`, `K.abel()` and `K.thin_disc()` on `Sinh(r0=0.01, h=8 / n, n=n)`. It also times the ratio table, the general clears in `admit` and the point tables in `Kern.term`. Run it under `$P4` when no pytest runs and the load is below 3, and ledger the rows and the load.
Expected: the core plans are faster than the Python plans and agree within $10^{-12}$ of the largest. Where the NumPy parts take over half of a core plan, ledger it as a candidate for M7d.

- [ ] **Step 2: Update the design**

- 6.1: the core calls a mapped grid's map on whole arrays: `Map.ratio` once per `RATIOS` entries of C, phi once per block of T.
- 6.4: a point callable that is not affine in $y$ is called once per block; curves that are not affine in $s$ go through `fmm.clear` once per chunk of pairs, so the core FMM takes the pairs of the Python FMM bit for bit.
- 7: the slice takes Log, Sinh, Atomic and `Mapped` grids with real points and no far point, and points that are not affine in $y$ on every grid.
- New 8.12 "Mapped grids (M7d1)" with the table of Step 1.
- 9: M7d in five plans. M7d1: mapped grids with real points, and points that are not affine in $y$. M7d2: complex points and complex offsets of the Toeplitz form. M7d3: far points. M7d4: the parity fold. M7d5: `Fitted`, `Sampled` and `Bound` kernels.

- [ ] **Step 3: Update the changelog and the guide**

Under "### Plans and backends", symptom first: plans on Log, Sinh, Atomic and `Mapped` grids, and plans with points that are not affine in $y$, took the Python planner, and `summary()` named "a mapped grid" or "a point that is not affine in y". They now plan in the core where every point is real and no far point is held, with the times of Step 1. End with "No action is needed." In `docs/backends-and-accuracy.md`, the sentence on `planner: core` adds "mapped grids with real points, and points that are not affine in $y$", and the opening paragraph names Uniform grids no more.

- [ ] **Step 4: Build the docs and run the package test and the CI checks**

Run: `.venv/bin/mkdocs build --strict -d $WS/site > $WS/mkdocs.txt 2>&1; tail -n 3 $WS/mkdocs.txt; PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_package.py -q 2>&1 | tail -n 2; .venv/bin/ruff check --no-fix src tests && .venv/bin/ruff format --check src tests && .venv/bin/ty check src tests`
Expected: no build warnings, the package test passes, ruff and ty find nothing.

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/specs/2026-11-01-compiled-core-design.md docs/reference/changelog.md docs/backends-and-accuracy.md
git commit -m "docs: record the times of mapped grids in the core"
```
