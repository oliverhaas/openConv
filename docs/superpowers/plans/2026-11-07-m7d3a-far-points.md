# M7d3a: Far Points With No Position in the Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Plans whose far points are real run in the core: points at infinite $t$, such as $r = 0$ on a Log grid, and real points that a map sends off the axis, such as $r = -y$ on Log and Atomic grids. This is the first of three plans of M7d3 (design Section 9).

**Architecture:** `u` takes a far point at every site, after the places' loose powers, and `Site.data` takes a far data factor after the others, as `Sites.layout` and `Sites.absorber_sites` do. `analyse` passes the far mask of `sites.located` and falls back with "a far point" only where a far point is complex (the distant points of M7d3b). `positions` marks the far points of the output and adds the snapped position of a finite one to the known positions, as `Sites.positions` does. `grouped` leaves far factors out of the places and lists them per term. The group identity gains a key per loose power, because Python keys a far power with a callable point by the `Power` itself.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 7, 8 and 9. Behavior reference: `src/openconv/trapezoid.py` (`Sites.locate`, `Sites.positions`, `Sites.output`, `Sites.term`, `Sites.remote`, `Sites.layout`, `Sites.absorber_sites`, `Sites.families`, `Sites.unread`, `grouped`, `Group.__init__`, `split`, `Sites.smooth`), `src/openconv/kernels/terms.py` (`Power.__call__`, `Power.of`).

**Paths.** The repository is `/home/ohaas/phd/openConv`. Facts probed on `937226b` with the scripts `kinds.py` and `facts.py` in the session scratchpad's `m7d3` folder, 2026-11-07:
- `analyse` raises `Fallback("a far point")` where any `far` of `sites.located` is set. In every `MAPPED_FALLBACKS` row at order 6 and theta 0.5 the far points are of three kinds: at infinite $t$ (kernel or data factors at $r = 0$ on "log"), real points sent off the axis (kernel factors at $-y$ on "log" and "atomic", the logs at $-1.25$ and $-1.5$ of `BELOW`), and complex points beyond reach. The last are the only far points of "lorentzian", "lorentzian-tight", "gauss+end-host", "kink+pair", "pair-log" and "cut-host" on "log" and "atomic", and of "lorentzian", "kink+pair", "pair-log" and "cut-host" on "sinh"; they stay "a far point" until M7d3b. "12+pair" holds only real far points.
- No extra family (`sites.mixing`) is far in these rows.
- On "atomic" the point at $-y$ is far at some outputs only; at the others the map sends it to real $t$ and it is an outside place. `split` keys a loose power with a callable point by the `Power` itself, and the power of a place by `(alpha, odd, logs, complex)`, so those sites fall into different groups. The core's identity writes `(alpha, odd, logs, pair)` only.
- On "log" the point at $-y$ has the real part in $t$ of $y$, and snaps to the output's position.
- Python: `Sites.positions` gives None for a far point and for one whose position in steps is not finite, and appends the snapped position of a far point with finite $\tau$ to `known`. `grouped` puts the None points in `far`; `remote` takes the distant ones (complex $\sigma$) out. `layout` and `absorber_sites` end `data` with `[p for p, kernel in far if not kernel]` and the loose powers with `*(p for p, _ in far)`. `families`, `unread`, the left nodes, the anchors of pairs and the kinks skip None points.
- `Group.loose` takes `(p, None)` for a callable point, which `Sites.smooth` evaluates as `power(y, r)`, that is `Power.of(r - power.point(y))`; other powers take their point from the site's values. The core's assembly evaluates `Power.of` at the loose sigma of each row, so a far power with its real sigma there gives the same numbers.
- Timing cases (Task 2): `abel()` on `Log(r0=1e-4, h=12/n, n)` and on `Atomic(r0=0.01, h=10/n, n, t0=h/2)`, order 6.

Tests and scripts run throttled and in a memory cap. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-07-m7d3a-far-points
```

`P2` is for probes and single test files, `P4` for `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. Rebuild with `timeout 900 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble"`, never while a pytest runs in the tree, and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`. Tests share one cache per run; `OPENCONV_TEST_CACHE=<folder>` keeps it warm across runs of one task.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan; pair, lift and lifted as in the M7d2a plan. A far point: a point that `Sites.locate` marks far at an output. Distant: a far point with a complex sigma, which range ends can hold (M7d3b).

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10).
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks.
- Plans the core took on `937226b` stay bit for bit: a plan with no far point takes every path it took there.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7d3a-far-points` from `master` at `937226b`. Commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **A point that is far at some outputs only** (Task 1): "atomic" "12", where $-y$ is an outside place at small $y$ and sent off the axis beyond. Expected: the groups of the Python planner. Test: the "atomic" rows of `test_the_core_finds_the_sites_of_far_points`.
2. **Far data factors in joined sites** (Task 1): "log" "value+r" and "4+r", a whole kernel with data $r$ at $r = 0$. Expected: `Site.data` ends with the far data factor, and the joined site takes it as loose. Test: their rows, and `("log", "value+r", 0.5)` in `FAST_MAPPED`.
3. **Absorbers with a far point** (Task 1): "log" "6+r+fam" and "12+fam". Expected: the absorbers' loose powers are the far points, their data the far data factors. Test: their rows.
4. **A far point next to a limit row** (Task 1): "log" "mode-2". Expected: the limit outputs keep their rows. Test: its row.
5. **A complex far point** (Task 1): "lorentzian" on "log", "pair-log" on "sinh". Expected: "a far point" still. Test: `MAPPED_FALLBACKS` and the summary row of `lorentzian(0.3)`.

**Spec changes for review:** Sections 7, a new 8.16 and 9, as Task 2, Step 2 lists them.

---

### Task 1: Far points with no position

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`loose_t`, `plan_t`, `positions`, `grouped`, `output`, `loose`, `build`, `absorber`, `keep`, `analyse` and the frees), `src/openconv/_core/sites.pyi` if a signature changes
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `P.tau_im`, `P.sigma_im` and the lifted windows of M7d2b2.
- Produces: `loose_t.key` (`loc + 1` for a far power whose point is callable, else 0), written into the group identity after `pair`; `plan_t.far` (`const uint8_t *`, per point and output as `sites.located`), `plan_t.called` (per point: its `at` is callable), `plan_t.pfar` (per point at the output in planning), `plan_t.farl` and `plan_t.nfarl` (the declared factors of the term in planning that are far there, in declared order).

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`:
- The first row of `test_summary_says_why_the_python_planner_took_a_plan` becomes `(lambda: K.lorentzian(0.3), oc.grids.Log(r0=1e-3, h=0.05, n=40), {}, "planner: Python (a far point)")`.
- `MAPPED_FALLBACKS` keeps only the complex far points; `FAR`, `FAR_DATA`, `BELOW`, `COMPLEX` and `COMPLEX_DATA` go:

```python
MAPPED_FALLBACKS = {
    **{
        (grid, name): "a far point"
        for grid in ("log", "atomic")
        for name in ("lorentzian", "lorentzian-tight", "gauss+end-host", "kink+pair", "pair-log", "cut-host")
    },
    **{("sinh", name): "a far point" for name in ("lorentzian", "kink+pair", "pair-log", "cut-host")},
}
```

- After `test_the_core_finds_the_sites_on_mapped_grids`:

```python
FAR_SITES = [
    *(("log", name) for name in ("12", "two-below", "value+r", "4+r", "6+r+fam", "12+fam", "mode-2")),
    *(("atomic", name) for name in ("12", "12+r", "14-2+inner")),
]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("grid", "name"), FAR_SITES)
def test_the_core_finds_the_sites_of_far_points(grid, name):
    sites = mapped_sites(grid, name, 6, 0.5)
    assert any(np.any(far) for *_, far, _ in sites.located.values())
    same_sites(sites)
    same_taus(sites)
```

- `FAST_MAPPED` gains `("log", "value+r", 0.5)`.
- `test_a_plan_with_a_complex_point_on_a_mapped_grid_plans_in_the_core` becomes `test_a_plan_with_a_complex_or_far_point_on_a_mapped_grid_plans_in_the_core`, with the rows `("sinh0", "lorentzian")`, `("log", "gauss+pair-log")`, `("log", "12")` and `("atomic", "12+r")`, and reads `mapped_case(name)`.

- [ ] **Step 2: Run them to see them fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "far_point or mapped_grid or says_why" > $WS/task1-red.txt 2>&1; tail -5 $WS/task1-red.txt`
Expected: the rows of `test_the_core_finds_the_sites_of_far_points`, the two new rows of the plans-in-core test and the mapped rows with real far points fail on `Fallback: a far point`; the summary rows pass.

- [ ] **Step 3: Far points in `sites.pyx`**

- `analyse` raises `Fallback("a far point")` only where some point is far and has a complex sigma at that output (`far & (np.imag(sigma) != 0)`), and passes the far masks as one C-contiguous `uint8` array of shape `(len(located), nout)` and `called` from `callable(power.at)`.
- `positions`: a far point sets `pfar[loc]`; if its value in steps or its lift is not finite, it ends there; else it snaps and joins `known` as now. A point that is not far keeps the failures it has now.
- `grouped` skips a declared factor whose point is far and appends `d` to `farl`.
- `output`: the left nodes of the points and the anchors of pairs skip far points; the families loop skips a far family, and `P.nfam` counts the others.
- A helper `far_loose(P, d, i)` returns `loose_t(alpha of decl_alpha[d], decl_odd[d], P.sigma[loc * P.nout + i], decl_logs[d], 0.0, False, loc + 1 if P.called[loc] else 0)`; `loose` sets `key` 0.
- `build`: after the places' loose powers, one `far_loose` per entry of `farl`; in the `P.whole and P.has_data` branch, after the other data parts, one per entry of `farl` whose factor is not the kernel's.
- `absorber`: its loose powers are the far points of `farl`, then its data parts as now and the far data factors.
- `keep` writes `key` of each loose power into the identity after `pair`.

- [ ] **Step 4: Run the tests to see them pass**

Rebuild, then: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "far_point or mapped_grid or says_why" > $WS/task1-green.txt 2>&1; tail -3 $WS/task1-green.txt`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core tests/test_core.py docs/superpowers/plans/2026-11-07-m7d3a-far-points.md
git commit -m "feat: take far points with no position in the core"
```

Completion run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py`.

---

### Task 2: Times and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (7, a new 8.16, 9), `docs/reference/changelog.md`, `docs/reference/api.md` (the `summary()` example and its paragraph)
- Create: a timing script in the session scratchpad (not in the repository)

- [ ] **Step 1: Time**

On a quiet machine, interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, a fresh cache folder, warm plans: the two cases of Paths at $n = 2000$ and $10^4$, core against forced Python, with `execute` of one column and the largest difference of the results.
Expected: the core plans within the ratios of M7d1 (7 to 40 times faster); results within $10^{-13}$ of the largest.

- [ ] **Step 2: Docs**

- 7: since M7d3a (Section 8.16) the core also plans far points with a real sigma: points at infinite $t$ and real points that a map sends off the axis; complex far points fall back until M7d3b.
- 8.16: the table of Step 1.
- 9: M7d3 in three plans: M7d3a, far points with no position (Section 8.16); M7d3b, distant points, which range ends hold within end reach; M7d3c, kernel pairs on mapped grids whose sums pass int64.
- The changelog line, symptom first: plans on Log and Atomic grids with a point at $r = 0$ or at $-y$, such as `abel()` on a Log grid, took the Python planner and `summary()` named "a far point"; they now run in the core, with the times of Step 1. The M7d1 line keeps its text.
- `api.md`: the `summary()` example, run again on `master`'s docs code, now names `planner: core`; its paragraph drops "here a far point".

- [ ] **Step 3: Check and commit**

Run: `timeout 900 .venv/bin/ty check --python .venv src tests`, `ruff check`, `ruff format --check`, `mkdocs build --strict`, then the default suite under `P6 -n 4`.
Expected: clean, and the suite passes.

```bash
git add docs
git commit -m "docs: record far points with no position in the core"
```
