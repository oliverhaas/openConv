# M7c3a: Principal Values, Jumps and Later Problems in the Compiled Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The third plan of M7c (design Section 9), first half: plans of principal values and jumps on Uniform grids (the built-ins 10, 11 and 17, and user kernels with odd powers) and plans whose sites need later problems (kinks the plan keeps, the sites after a principal value or a jump) planned by the core.

**Architecture:** Task 1 teaches `_core/sites.pyx` the fourth kind of `Problem`, "later": a site after earlier sites whose problem is no range end. `build` sets the kind as `Problem.kind` does, each earlier site keeps its stencil, and `write_canon` writes the earlier sites as `Earlier.canon` does, so the keys match the Python planner's records. Task 2 lifts the gate (`core.reason`) for principal values and jumps, which the core already handles, and pins them on every backend. Task 3 times the new plans and updates the documents. Logs (kernels 9 and 20) are M7c3b.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (the design), Sections 6.3, 6.8, 7, 8 and 9 (M7c); the core spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 9.1, 10 and 17. The behavior reference is `src/openconv/weights/problem.py` (`Problem.kind`, `Problem.canon`, `Earlier.canon`) and `src/openconv/trapezoid.py` (`Sites.layout`, `:690-735`, and `Sites.carry`, `:618-656`). Line numbers below are those of `d59a210`.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. Facts probed on `d59a210`:
- `core.reason` (`core.py:58-59`) sends kernels with an odd power of exponent -1 or less ("a principal value") or 0 ("a jump") to Python. `analyse` has no such row: called directly, the core plans kernels 10 and 11 and user kernels of a principal value or a jump, and its dense and FMM results agree with the Python plans within `5.1e-16` (scratch probe, 16 cases).
- `build` (`_core/sites.pyx:1005-1014`) knows the kinds universal, outside and boundary, and raises `Fallback("a problem the core does not build")` for a site with earlier sites that is no boundary, which `Problem.kind` (`problem.py:475-487`) calls "later". Kernel 17 (every grid), the user kernels of a principal value and a jump, of a kink at y (`power(2, at=y)`) and of a jump with a pole, and kernel 18-2 at start 0 meet it. With 1 to 2 earlier sites per later problem; every later problem of kernel 17 has an earlier site that holds outside points.
- `carry` (`:1196-1245`) raises the same text where a range end carries earlier sites into its weights (`Sites.carry`), which the core leaves to M7c5: kernel 18-2 at start 0 (`EXPECTED_FALLBACKS`).
- `Earlier.canon` (`problem.py:267-275`) is `(factor.canon(), sides, stencil, k)`, then `("outside", factors)` where the earlier site's problem holds outside points; the stencil is the earlier site's offsets, and k their count. `earl_t` (`:97-102`) holds the place, factor, sides and merged outside points, not the stencil; `done_t.site` indexes the earlier site in `P.found`, whose `offsets` index `P.offs`.
- Python's `Problem.__init__` checks the nodes of a later problem (`check_nodes`) and that the site holds the outside points of its earlier sites. The core has neither check: a plan that fails one has no record in the store, so its store miss sends it to the Python planner, which raises. A probe of about 8000 plans met neither check.
- Cold Python plans of later problems take long: kernel 17 at order 1 and n = 60, 134 s; at order 6 with start 0 and output shift 0.5, about 100 problems ship and the rest are solved, 47 s at n = 80 and 45 s at n = 201. Cold plans of order 1 and n = 3 take about 5 s, of order 2 and n = 4 up to 44 s.

Tests and scripts run throttled and in a memory cap, because the machine is shared and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-04-m7c3a-principal-values-jumps-and-later-problems
```

`P2` is for probes and single test files, `P4` for the slow runs, `P6` for the default suite with `-n 4` (about 25 minutes). `uv run` rebuilds the extensions where a `.pyx` or `.pxd` file changed; never run it while a pytest runs in the background. Rebuild with `timeout 900 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble"` and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`.

**Terms.**
- Core plan, Python plan, Fallback, agree: as in the M7b2 plan (`docs/superpowers/plans/2026-11-01-m7b2-core-sites.md`, Terms).
- Later problem: a `Problem` of kind "later", a site with earlier sites that is no range end of the kind boundary.
- Carried range end: a range end whose problem takes earlier sites as carried (`Sites.carry`), left to M7c5.
- Criterion 4: the bound of `Reference.check` in `tests/test_fmm.py`.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state.
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself. The core never warns.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks.
- Keys: the canon the core writes for a problem is byte for byte `encode(problem.canon())` of the Python planner's problem, so both planners read one record.
- No FFT anywhere; it is never a fast path.
- Upper limits (user rule 2026-09-30): every count and size has a `MAX_` constant or is bounded by one. The earlier sites of a site are places of its output, which `MAX_CORE_POINTS` bounds; this plan adds no count.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: a hook checks each `git commit` against the lines the branch adds in `*.py` and `*.md` files: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7c3a-principal-values-jumps-and-later-problems` from an up-to-date master (`git pull` first), commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **A principal value on a node** (Task 2). Outputs on the nodes (output shift 0) or on a range end must raise the Python planner's `ValueError` with its hint through `oc.Conv`, not plan in the core or crash. `tests/test_plan.py:404` (kernel 10 on its `GRID`) pins the text; the agreement test pins the `CoreSites` path at theta 0 over `FAST_SINGULAR`.
2. **A cold store for a later problem** (Task 1). The first plan goes to Python with "a record the store lacks", the second to the core with the same C. `test_a_store_miss_of_a_later_problem_hands_the_next_plan_to_the_core` pins it.
3. **An earlier site that holds outside points** (Task 1). Kernel 17's earlier sites hold the point at -y; a canon without its `("outside", ...)` entry misses the store on every plan, so every plan would go to Python without an error. `test_the_core_writes_the_outside_points_of_an_earlier_site` pins it.
4. **Two earlier sites** (Task 1). A jump with a pole has later problems of two earlier sites, whose canon keeps the order of `Problem.earlier`. `test_the_core_writes_later_problems_of_two_earlier_sites` pins it.
5. **A carried range end** (Task 1). Where the Python planner carries earlier sites (`("carried",)` in the canon), the core must still fall back, not write a later problem without that entry. The sites test pins 18-2 and the later cases of `EXPECTED_FALLBACKS`.

## Spec changes for review

1. **The gate** (Task 2, design 7). Principal values and jumps plan in the core; `core.reason` loses the rows "a principal value" and "a jump".
2. **Later problems in the core** (Task 1, design 6.3). `build` gives a site with earlier sites that is no boundary the kind "later", as `Problem.kind` does, and `write_canon` writes its earlier sites as `Earlier.canon` does, with their stencils and outside points. Kinks the plan keeps (core spec 9.1) and the sites after a principal value or a jump plan in the core with them.
3. **The checks of a later problem stay Python's** (Task 1, design 6.8). The core has no copy of `check_nodes` or of the check that a site holds the outside points of its earlier sites: a plan that fails one has no record in the store, so its store miss sends it to the Python planner, which raises.
4. **A carried range end** (Task 1). `carry` raises `Fallback("a range end that carries")` instead of "a problem the core does not build", which no longer occurs; carried range ends stay Python's until M7c5.
5. **Logs move to M7c3b** (Task 3, design 9). M7c3 splits into M7c3a (principal values, jumps and later problems: 10, 11 and 17) and M7c3b (logs: 9 and 20).
6. **Descriptive changes:** design Sections 7, 8.4 (new: the times of Task 3) and 9, core spec 10 and 17, `docs/backends-and-accuracy.md`, `docs/reference/api.md` and the changelog.

---

### Task 1: Later problems in the core

**Files:**
- Add to git: `docs/superpowers/plans/2026-11-04-m7c3a-principal-values-jumps-and-later-problems.md`
- Modify: `src/openconv/_core/sites.pyx` (`KINDS` `:55-56`, the kinds `:70-72`, `earl_t` `:97-102`, `build` `:959` and `:1005-1014`, `carry` `:1244`, `write_canon` `:1482-1503`), `src/openconv/_core/sites.pxd:21` (the comment of `kind`)
- Test: `tests/test_core.py`

**Interfaces:**
- Produces in `sites.pyx`: `LATER = 3` after `BOUNDARY`; `KINDS` of 4 entries with `b"later"`; `earl_t` gains `size_t offsets` (into `P.offs`: the k offsets of the earlier site, `P.found[P.done[P.earl[e]].site].offsets` when `build` makes it).
- Produces: `build` sets `s.kind` as `Problem.kind` does: boundary as now; where the site is no boundary or has no earlier sites, `LATER` if it has earlier sites, else `OUTSIDE` if it holds outside points, else `UNIVERSAL`.
- Produces: `write_canon` for `LATER` writes the 6-tuple of today with the earlier tuple in place of `()`: per earlier site in order `(factor, sides, (its k offsets), k)`, as a 5-tuple with `("outside", (its outside factors))` last where it holds outside points (`write_factor`, `write_sides`, `buf_int`, `write_str`).
- Produces: `carry` raises `Fallback("a range end that carries")`.
- Produces in `tests/test_core.py`:
  - `LATER = {"17": K.kramers_kronig, "pv+jump": ..., "kink": ..., "jump+pole": ..., "kink+jump": ...}`:
    - "pv+jump": `oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: y, odd=True), oc.power(0, at=1 / 32, odd=True)))`;
    - "kink": `oc.Kernel(oc.Term(lambda _y, r: np.cos(r), oc.power(2, at=lambda y: y)))`;
    - "jump+pole": `oc.Kernel(oc.Term(1.0, oc.power(0, at=lambda y: y, odd=True), oc.power(0, at=1 / 32, odd=True), oc.power(-0.5, at=5 / 64)))`;
    - "kink+jump": `oc.Kernel(oc.Term(lambda _y, r: np.cos(r), oc.power(2, at=lambda y: y), oc.power(0, at=1 / 32, odd=True)))`.
  - `FAST_LATER`: the `LATER` names at orders (1, 2, 6, 10, 19), with the starts, thetas and n of `FAST`, for the sites test.
  - `LATER_PLANS`: `("17", 6, 0, 0.5, 80)` and `(name, 1, 0, 0.5, 3)` for every `LATER` name, for the agreement test.
  - `SLOW_LATER`: the `LATER` names at orders (1, 2, 6, 10, 19) with n = k + 2, starts 0 and 0.5, thetas 0 and 0.5, and `("17", 6, 0, 0.5, n)` for n in (201, 300), marked slow.
  - `python_sites` and the agreement test look names up in `{**PLANS, **MULTI, **LATER}`.

- [ ] **Step 1: Write the failing tests**

The sites test runs over `FAST + FAST_MULTI + FAST_LATER`, the agreement test over `FAST + FAST_MULTI + LATER_PLANS + SLOW + SLOW_MULTI + SLOW_LATER`. The `EXPECTED_FALLBACKS` of 18-2 take the text "a range end that carries". Add, after `test_the_core_joins_the_sites_of_kernel_4_at_the_range_ends`:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_writes_the_outside_points_of_an_earlier_site():
    sites = python_sites("17", 6, 0, 0.5, 60)
    assert any(e.outside for g in sites.groups.values() for e in g.problem.earlier)
    same_sites(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_the_core_writes_later_problems_of_two_earlier_sites():
    sites = python_sites("jump+pole", 6, 0.5, 0.5, 60)
    assert any(len(g.problem.earlier) == 2 for g in sites.groups.values() if g.problem.kind == "later")
    same_sites(sites)


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
def test_a_store_miss_of_a_later_problem_hands_the_next_plan_to_the_core(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(stored, "shipped", lambda: None)
    grid = U(h=1 / 64, n=3)
    assert any(g.problem.kind == "later" for g in Sites(LATER["kink"](), grid, order=1, theta=0.5).groups.values())
    first = oc.Conv(LATER["kink"](), grid, order=1, output_shift=0.5)
    second = oc.Conv(LATER["kink"](), grid, order=1, output_shift=0.5)
    assert (planner(first), planner(second)) == ("planner: Python (a record the store lacks)", "planner: core")
    same_matrix(second._corrections, first._corrections)  # noqa: SLF001
```

The kink kernel has no odd power, so `oc.Conv` reaches the core before Task 2 lifts the gate. If a case named here holds no group of the kind the test asserts, take the first case of `FAST_LATER` of that kernel that does, with a ruling.

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "finds_the_sites or earlier_site or two_earlier or later_problem or agree_with_the_python_plans" > $WS/task1-red.txt 2>&1; tail -15 $WS/task1-red.txt`
Expected: FAIL with `Fallback: a problem the core does not build` on the `LATER` cases and the two new site tests, `planner: Python (a problem the core does not build)` for the second plan of the store-miss test, and the 18-2 cases on their old text.

- [ ] **Step 3: Implement the kind "later", the stencils of earlier sites and their canon**

As the Interfaces block says, and the `sites.pxd` comment reads `0 universal, 1 outside, 2 boundary, 3 later`. `new_group`, `keep` and `layout` need no change: a later problem takes "table in n" or "per site" as `weight_class` does, and has no far rows.

- [ ] **Step 4: Rebuild and run the tests to verify they pass**

Run: the rebuild command, the command of Step 2, then `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_plan_digests.py > $WS/task1-green.txt 2>&1; tail -5 $WS/task1-green.txt`
Expected: PASS. A case of `FAST_LATER` that raises "a range end that carries" goes into `EXPECTED_FALLBACKS` by its id, with one ruling for the set (M7c5); any other `Fallback` that the Python planner does not raise is a defect of this task.

- [ ] **Step 5: Run the slow cases of the later problems**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -q -n 4 -m slow tests/test_core.py -k "agree_with_the_python_plans and ([17-k or [pv+jump or [kink or [jump+pole)" > $WS/slow-later.txt 2>&1; tail -3 $WS/slow-later.txt`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add docs/superpowers/plans/2026-11-04-m7c3a-principal-values-jumps-and-later-problems.md src/openconv/_core/sites.pyx src/openconv/_core/sites.pxd tests/test_core.py
git commit -m "feat(core): build later problems in the core, with the stencils and outside points of their earlier sites"
```

### Task 2: Principal values and jumps plan in the core

**Files:**
- Modify: `src/openconv/core.py:58-59` (`reason`), `tests/test_core.py`

**Interfaces:**
- Consumes: `LATER`, `FAST_LATER` and `LATER_PLANS` from Task 1.
- Produces: `reason` without the rows "a principal value" and "a jump".
- Produces in `tests/test_core.py`:
  - `SINGULAR = {"10": K.hilbert, "11": K.finite_hilbert, "pv": principal, "pv-coef": ..., "pv-2y": ..., "jump": jump, "jump-0": ..., "jump-pow": ..., "pv+smooth": ...}`:
    - "pv-coef": `oc.Kernel(oc.Term(lambda y, r: np.cos(r + y), oc.power(-1, at=lambda y: y, odd=True)))`;
    - "pv-2y": `oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: 2 * y, odd=True)))`;
    - "jump-0": `oc.Kernel(oc.Term(1.0, oc.power(0, at=0.25, odd=True)))`;
    - "jump-pow": `oc.Kernel(oc.Term(1.0, oc.power(0.5, at=lambda y: y, odd=True)))`;
    - "pv+smooth": `oc.Kernel(oc.Term(1.0, oc.power(-1, at=lambda y: y, odd=True)), oc.Term(lambda _y, r: np.cos(r)))`.
  - `FAST_SINGULAR`: the `SINGULAR` names at orders (1, 6, 19) with the starts, thetas and n of `FAST`; `SLOW_SINGULAR`: the `SINGULAR` names at orders (1, 2, 6, 10, 19) with n in (k + 2, k + 9, 300) and (6, 3000), starts 0 and 0.5, thetas 0 and 0.5, marked slow.
  - `THETA = dict.fromkeys((*SINGULAR, *LATER), 0.5)`: the output shift of the backend tests, which take no output on a principal value's node.
  - `python_points(name, n=60, start=0.5)` looks names up in `{**MULTI, **SINGULAR, **LATER}` and plans at `theta=THETA.get(name, 0.0)`.

- [ ] **Step 1: Write the failing tests**

In `test_summary_says_why_the_python_planner_took_a_plan`, drop the rows of `K.hilbert`, `principal` and `jump`. The sites test runs over `FAST + FAST_MULTI + FAST_LATER + FAST_SINGULAR`, the agreement test also over `FAST_SINGULAR` and `SLOW_SINGULAR`, with names from `{**PLANS, **MULTI, **LATER, **SINGULAR}`. `test_the_core_kernel_of_several_terms_agrees_with_numpy` runs over `{**MULTI, **SINGULAR, **LATER}` at `theta=THETA.get(name, 0.0)`; the dense test, the two FMM tests and the criterion 4 test of several terms run over `{**MULTI, **SINGULAR}`. Add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.filterwarnings("ignore:the accuracy tests of")
@pytest.mark.parametrize(
    ("name", "start", "n"),
    [*((name, 0.5, n) for name in SINGULAR for n in (60, 500)), ("17", 0, 80)],
)
def test_a_principal_value_or_a_jump_plans_in_the_core(name, start, n):
    kernel = {**SINGULAR, **LATER}[name]
    grid = U(h=1 / 64, n=n, start=start / 64)
    rule = Sites(kernel(), grid, order=6, theta=0.5).rule()
    conv = oc.Conv(kernel(), grid, order=6, output_shift=0.5)
    assert planner(conv) == "planner: core"
    f = data(n)
    Reference(rule.points, f).check(conv._backend.apply(f), EPS)  # noqa: SLF001
```

- [ ] **Step 2: Run them to verify they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py -k "principal_value_or_a_jump" > $WS/task2-red.txt 2>&1; tail -8 $WS/task2-red.txt`
Expected: FAIL: `planner: Python (a principal value)` and `planner: Python (a jump)`.

- [ ] **Step 3: Drop the gate's rows**

- [ ] **Step 4: Run the tests to verify they pass**

Run: the command of Step 2, then `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -q -n 4 tests/test_core.py tests/test_plan.py tests/test_conv.py tests/test_diagnostics.py tests/test_builtins.py tests/test_builtins_radial.py > $WS/task2-green.txt 2>&1; tail -5 $WS/task2-green.txt`
Expected: PASS. A test elsewhere that expects "a principal value" or "a jump" as the planner's reason takes the next reason of its plan.

- [ ] **Step 5: Run the slow cases of the singular kernels**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -q -n 4 -m slow tests/test_core.py -k "agree_with_the_python_plans and ([10-k or [11-k or [pv or [jump)" > $WS/slow-singular.txt 2>&1; tail -3 $WS/slow-singular.txt`
Expected: PASS. A case that leaves the core with a `Fallback` that the Python planner does not raise goes into `EXPECTED_FALLBACKS` with a ruling only where its cause is a carried range end; else it is a defect to fix.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/core.py tests/test_core.py
git commit -m "feat(core): plan principal values and jumps in the core"
```

### Task 3: Times and documents

**Files:**
- Modify: `docs/backends-and-accuracy.md:165-167`, `docs/reference/api.md:132-134`, `docs/reference/changelog.md` (Plans and backends), `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 7, 8.4 new, 9), `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Section 10, line 703; Section 17, the milestone paragraph)

**Interfaces:**
- Consumes: Tasks 1 and 2.

- [ ] **Step 1: Time the new core plans against the Python planner**

On a quiet machine (load average below 2, no suite running), time warm plans and the `execute` of one column at order 6, output shift 0.5, n = 2000 and 10^4: kernel 10 on `Uniform(h = 3 / (n - 0.5), n, start = h / 2)`, kernel 11 on `Uniform(h = 2 / (n - 1), n, start = -1)` and kernel 17 on `Uniform(h = 3 / n, n)`, core and Python (forced through `core.reason`, as the script of M7c2 does), interleaved, best of 3 in each of 3 rounds, with a scratch script in `$WS`.
Expected: every core plan takes less time than the Python plan of the same kernel and size; record the table.

- [ ] **Step 2: Update the documents**

- `docs/backends-and-accuracy.md:165-167` and `docs/reference/api.md:132-134`: the core's slice reads "kernels without logs on Uniform grids, difference kernels, kernels of several terms, kernels with a value, principal values and jumps among them".
- Changelog, Plans and backends: one line: plans of principal values and jumps (the Hilbert transforms, the Kramers-Kronig kernel and user kernels with odd powers) and plans whose sites need later problems (kinks the plan keeps) plan in the compiled core, with the times of Step 1 at n = 2000.
- Design Section 7: the paragraph after the list says that principal values, jumps and later problems are in the core since M7c3a, and drops "a principal value, a jump" from the rows that remain. New Section 8.4, "Principal values and jumps at M7c3a": the table of Step 1 and its protocol, in the format of Section 8.3. Section 9: the M7c item has six plans, with "M7c3a, principal values, jumps and later problems (10, 11 and 17; Section 8.4); M7c3b, logs (9 and 20)" in place of the M7c3 item.
- Core spec line 703: "since M7c1 and M7c2, for difference kernels, kernels of several terms and kernels with a value" becomes "since M7c1, M7c2 and M7c3a, for difference kernels, kernels of several terms, kernels with a value, principal values and jumps". Section 17: the M7c list as design Section 9 now has it, and "M7c3a is done (date, commit), with spec changes 1 to 6 of its plan."

- [ ] **Step 3: Run the default suite**

Run: `PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -q -n 4 > $WS/suite.txt 2>&1; tail -3 $WS/suite.txt`, then `timeout 900 uv run ty check src tests` and `NO_MKDOCS_2_WARNING=1 timeout 900 uv run mkdocs build --strict -q -d $WS/site`
Expected: all pass.

- [ ] **Step 4: Commit**

```bash
git add docs/
git commit -m "docs: record that principal values, jumps and later problems plan in the core"
```
