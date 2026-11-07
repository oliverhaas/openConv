# M7d3b: Distant Points in the Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Plans whose far points are complex run in the core: pairs that a map sends beyond reach, such as `lorentzian(a)` on Log, Sinh and Atomic grids, and every complex point at order 0. This is the second of three plans of M7d3 (design Section 9); after it, every far point plans in the core.

**Architecture:** A distant point is a far point with a complex sigma and a finite position (`Sites.positions`). `positions` records its snapped position and lift; `grouped` takes it out of the far points that `u` takes and groups it by position and lift into distant places, as `Sites.remote` does. In `layout`, a one-sided site holds the distant places within end reach of it or steep at it (`Sites.near`); a range end adds them to `end_held`, another site to its beyond places, and a site after earlier ones also holds the distant places that they hold. A distant place that no site holds is loose, so `u` takes its powers. The absorbers hold the distant places that a usual site holds and leave the others loose (`Sites.absorber_sites`). The data parts of distant places count among `every`, so `Site.data` takes those that nothing holds.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, GMP and MPFR, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 7, 8 and 9. Behavior reference: `src/openconv/trapezoid.py` (`Sites.locate`, `Sites.positions`, `Sites.term`, `Sites.remote`, `Sites.correct`, `Sites.layout`, `Sites.near`, `Sites.end_held`, `Sites.absorbers`, `Sites.absorber_sites`, `grouped`), `src/openconv/weights/problem.py` (`Problem.kind`).

**Paths.** The repository is `/home/ohaas/phd/openConv`. Facts probed on `98e2b7a` (M7d3c) with the scripts `probe.py`, `fam.py` and `fold.py` in the session scratchpad's `m7d3b` folder, 2026-11-07:
- `analyse` raises `Fallback("a far point")` where a far point has a complex sigma at some output. Those are the only far points of the 16 rows of `MAPPED_FALLBACKS` ("lorentzian", "lorentzian-tight", "gauss+end-host", "kink+pair", "pair-log", "cut-host" on "log" and "atomic"; "lorentzian", "kink+pair", "pair-log", "cut-host" on "sinh"), and of every complex point at order 0 (`test_a_pair_within_the_range_at_order_0_leaves_the_core`).
- In those rows at orders 2 and 6, theta 0 and 0.5: 16 to 60 distant places per row, none with a trivial factor; `near` holds 32 to 120 of them, never by steepness alone; no absorber meets one. "kink+pair" and "cut-host" on "log" give 59 later problems, whose sites hold the distant places of their earlier ones. Python's kinds: mostly boundary (a range end holding only pairs) and outside.
- A new case, "pair+fam": `K.lorentzian(0.3)` with `data=oc.Form(extra=[oc.power(0.5, at=0.02)])`, gives absorbers with distant places at 60, 60 and 56 outputs on "log", "atomic" and "sinh" (order 6, theta 0.5); `dropped` moves none.
- `Sites.positions` puts a far point with a lift and a complex sigma into `distant`; a real point that the map sends off the axis stays in `u`. `Sites.remote` groups the distant declared factors of a term by their point `(at, lift)`, in the order of the far list. `Sites.near`: `on[0] * (q.x - place.x) <= hi - lo and hypot(q.x - place.x, q.lift) < end_reach`, or `steep(q, place)`, for sites with one side only.
- The core already has `end_reach`, `steep`, lifted places (`place_t.lift`), the boundary kind of pairs alone, and lifted outside points in held lists and keys (M7d2a, M7d2b).
- The summary row of a fallback that `analyse` raises: `oc.Conv(K.gaussian(0.5), oc.grids.Atomic(r0=0.01, h=0.05, n=40, t0=0.025), parity="even")` gives "planner: Python (a folded kernel)", with no warning.
- Timing cases (Task 2): `lorentzian(0.3)` on `Log(r0=1e-4, h=12/n, n)`, on `Sinh(r0=1, h=8/n, n, t0=4/n)` and on `Atomic(r0=0.01, h=10/n, n, t0=5/n)`, order 6.

Tests and scripts run throttled and in a memory cap. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad/wt-m7d3b/.superpowers/sdd/2026-11-07-m7d3b-distant-points
GM=$HOME/.local/opt/gmp-mpfr-dev; export CPATH=$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$GM/usr/lib/x86_64-linux-gnu
```

`P2` is for probes and single test files, `P4` for `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. `CPATH` and `LIBRARY_PATH` let builds, `uv sync` and the commit hooks find the GMP and MPFR headers until the system has `libgmp-dev` and `libmpfr-dev`. Rebuild with `timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble, openconv.weights._problem"`, never while a pytest runs in the tree, and run tests with `OPENCONV_TEST_CACHE=<folder> PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider ...`.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan; pair, lift and lifted as in the M7d2a plan; far point as in the M7d3a plan. Distant: a far point with a complex sigma and a finite position at the output, and its place, which range ends can hold.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10).
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks; the GMP arena allocates no memory once its regions have grown (6.3).
- Plans the core took on M7d3c's head stay bit for bit: a plan with no distant point takes every path it took there.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7d3b-distant-points` from `master` after M7d3c (c1b3192). Commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **A distant place that a later site holds through its earlier one** (Task 1): "kink+pair" and "cut-host" on "log", where the kink's site comes first. Expected: the later problem holds the distant places of its earlier site, in the order of `Sites.correct`. Test: their rows of `test_the_core_finds_the_sites_on_mapped_grids`.
2. **Absorbers next to a distant place** (Task 1): "pair+fam". Expected: the absorbers hold the distant places that a usual site holds, the others are loose. Test: its rows of `test_the_core_finds_the_sites_of_distant_points`.
3. **A distant data factor** (Task 1): "gauss+end-host", whose data pair a map sends beyond reach. Expected: `Site.data` takes its data part at the sites that do not hold it. Test: its rows.
4. **A complex point at order 0** (Task 1): "lorentzian" and "pair-log" on Uniform grids. Expected: the left nodes and plain nodes of the Python planner, and no sites. Test: `test_a_pair_within_the_range_at_order_0_plans_in_the_core`.
5. **A distant point that both ends hold, or one that the map sends beyond reach at some outputs only** (Task 1): "lorentzian-tight" on "atomic" (16 distant places at 60 outputs) and "sinh" (50 at 60). Expected: the outputs where the pair is within reach plan as in M7d2b2, the others hold it as distant. Test: their rows.

**Spec changes for review:** Sections 7, a new 8.18 and 9, as Task 2, Step 2 lists them.

---

### Task 1: Distant points

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`plan_t`, `analyse`, `positions`, `grouped`, `layout`, `end_held`, `absorber`, the frees), `src/openconv/_core/sites.pyi` if a signature changes
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `P.pfar`, `P.farl` and `far_loose` of M7d3a; `end_reach`, `steep`, `place_t.lift` and the lifted held places of M7d2a and M7d2b.
- Produces: `plan_t.pdist` (per located point at the output in planning: distant), `plan_t.dist` and `plan_t.ndist` (the distant places of the term in planning, as indices into `P.pl` after the lifted groups, in the order of `Sites.remote`), `plan_t.near` (scratch for `Sites.near`). `farl` keeps only the far points that `u` takes.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`:
- The first row of `test_summary_says_why_the_python_planner_took_a_plan` becomes `(lambda: K.gaussian(0.5), oc.grids.Atomic(r0=0.01, h=0.05, n=40, t0=0.025), {"parity": "even"}, "planner: Python (a folded kernel)")`.
- `MAPPED_FALLBACKS` and its uses go: `test_the_core_finds_the_sites_on_mapped_grids` and the other mapped tests accept only `BY_DESIGN` fallbacks.
- `MAPPED_PAIRS` gains `"pair+fam": (lambda: K.lorentzian(0.3), {"data": oc.Form(extra=[oc.power(0.5, at=0.02)])})`, so the mapped tests take it and the Uniform matrices stay as they are.
- After `test_the_core_finds_the_sites_of_far_points`:

```python
DISTANT_SITES = [
    *((grid, name) for grid in ("log", "atomic") for name in ("lorentzian", "gauss+end-host", "kink+pair", "pair+fam")),
    *(("sinh", name) for name in ("lorentzian-tight", "pair-log", "cut-host", "pair+fam")),
    ("atomic", "lorentzian-tight"),
]


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(("grid", "name"), DISTANT_SITES)
def test_the_core_finds_the_sites_of_distant_points(grid, name):
    sites = mapped_sites(grid, name, 6, 0.5)
    assert any(np.any(far & (np.imag(sigma) != 0)) for sigma, _, far, _ in sites.located.values())
    same_sites(sites)
    same_taus(sites)
```

- `test_a_pair_within_the_range_at_order_0_leaves_the_core` becomes `test_a_pair_within_the_range_at_order_0_plans_in_the_core`: `same_sites(python_sites(name, 0, 0.5, 0.0, 24))`.
- `test_a_plan_with_a_complex_or_far_point_on_a_mapped_grid_plans_in_the_core` gains the rows `("log", "lorentzian")` and `("sinh", "pair+fam")`.

- [ ] **Step 2: Run them to see them fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "distant or mapped_grid or says_why or order_0" > $WS/task1-red.txt 2>&1; tail -5 $WS/task1-red.txt`
Expected: the rows with distant points fail on `Fallback: a far point`; the summary rows pass.

- [ ] **Step 3: Distant points in `sites.pyx`**

- `analyse` no longer raises "a far point".
- `positions`: a far point with a nonzero lift and a nonzero imaginary sigma at the output, whose position and lift are finite, sets `pdist[loc]` and keeps its snapped position and lift in `pos` and `plift`; it joins `known` as other far points do.
- `grouped`: a far declared factor whose point is distant goes into the distant places instead of `farl`, grouped by `(pos, plift)` in declared order, with the place fields that `Sites.place(i, x, group, lift=lift)` gives (as the lifted groups get them).
- `layout`: for a site with one side, `near` lists the distant places `q` with `first_side(on) * (q.x - place.x) <= hi - lo` and `hypot(q.x - place.x, q.lift) < end_reach(k, eps)`, or `steep(P, q, place)`. A range end other than a guard appends `near` to `end_held`'s list before the step "a later problem holds what its earlier sites hold", so that step covers them. Any other site holds `beyond`, then `near`, then the distant places held by its earlier sites that it does not hold yet. `loose` is the outer places not held, then `later`, then the distant places not held, then `leftl`.
- `Site.data`: the data parts of the distant places count with those of the other places (`every` of `Sites.correct`).
- `absorber`: after the outer places, its held list takes the distant places that one of its usual sites holds; the other distant places are loose, before the far points of `farl`.

- [ ] **Step 4: Run the tests to see them pass**

Rebuild, then: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "distant or mapped_grid or says_why or order_0" > $WS/task1-green.txt 2>&1; tail -3 $WS/task1-green.txt`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core tests/test_core.py docs/superpowers/plans/2026-11-07-m7d3b-distant-points.md
git commit -m "feat: take distant points in the core"
```

Completion run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py`.

---

### Task 2: Times and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (7, a new 8.18, 9), `docs/reference/changelog.md`
- Create: a timing script in the session scratchpad (not in the repository)

- [ ] **Step 1: Time**

Fill a fresh cache folder with one plan of each case at each size in the background (cold plans at $n = 10^4$ may take an hour; a fill past 2 hours leaves that size out, and 8.18 says so). Then, on a quiet machine, interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19: warm plans of the three cases of Paths at $n = 2000$ and $10^4$, core against forced Python, with `execute` of one column and the largest difference of the results.
Expected: the core plans within the ratios of M7d2b2 (7 to 13 times faster); results within $10^{-13}$ of the largest.

- [ ] **Step 2: Docs**

- 7: since M7d3b (Section 8.18) the core also plans distant points, complex far points that range ends hold within end reach, and every complex point at order 0; the sentence on complex far points that fall back until M7d3b goes.
- 8.18: the table of Step 1, the counts of Paths and the order of the held lists.
- 9: M7d3b names Section 8.18.
- The changelog: a new line, symptom first: plans on Log, Sinh and Atomic grids with a complex point beyond reach, such as `lorentzian(0.3)`, and plans with a complex point at order 0 took the Python planner and `summary()` named "a far point"; they now run in the core, with the times of Step 1. The M7d2a line drops its sentence on complex points at order 0, and the M7d2b2 line its sentence on kernel pairs.

- [ ] **Step 3: Check and commit**

Run: `timeout 900 .venv/bin/ty check --python .venv src tests`, `ruff check`, `ruff format --check`, `mkdocs build --strict`, then the default suite under `P6 -n 4`.
Expected: clean, and the suite passes.

```bash
git add docs
git commit -m "docs: record distant points in the core"
```
