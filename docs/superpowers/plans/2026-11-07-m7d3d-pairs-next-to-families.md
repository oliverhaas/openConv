# M7d3d: Pairs Next to Extra Families and Far Points with No Position Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Plans with a complex point within the range of a term next to the extra families of a data form, such as `lorentzian(0.3)` with `data=Form(extra=[power(0.5, at=0.02)])` on any grid, and plans with a complex far point that has no finite position, such as `power(-1, at=1j)` on a grid mapped by `np.tan`, run in the core. This is the last of the four plans of M7d3 (design Section 9).

**Architecture:** An absorber takes the problems of the usual sites of its output as earlier sites (`Earlier.of` in `Sites.absorber_sites`). Where a usual site hosts pairs, its problem holds them as lifted factors, so the absorber's earlier site carries them too, moved to the absorber, its product holds them, and its held list takes them after the place of that usual site (`Place.flat`). They are not data that the absorber leaves in $u$. `check_nodes` compares factors by point, position and lift, as `quotient` does. A far point with no finite position goes to $u$ at its complex sigma, as `Site.loose` takes it.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, GMP and MPFR, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 7, 8 and 9. Behavior reference: `src/openconv/trapezoid.py` (`Sites.absorber_sites`, `Place.flat`, `Sites.locate`, `Sites.positions`, `Group.__init__`, `Sites.smooth`), `src/openconv/weights/problem.py` (`Earlier.of`, `Problem.product`, `Problem.whole`, `Problem.rest`, `Problem.check_nodes`, `Problem.logged`, `quotient`).

**Paths.** The repository is `/home/ohaas/phd/openConv`. Facts probed on `0fd631e` (M7d3b) with the scripts `p1.py`, `p2.py` and `p3.py` in the session scratchpad's `m7d3d` folder, 2026-11-07:
- `term()` in `sites.pyx` raises `Fallback("a complex point")` wherever a term has extra families and a lifted group (`P.nfam and P.ngroups > P.nreal`). That holds on every grid, Uniform included: `lorentzian(0.3)` with the family at 0.02 or 1.5, and `gaussian(0.5)` with data `power(-2, at=0.3 + 0.02j)` and a family, fall back on Uniform, Sinh, `Mapped` grids, and the latter also on Log and Atomic grids, where the kernel pairs are distant.
- On `Uniform(h=1/64, n=24, start=0.5/64)`, the Python planner plans "pair+fam" with 73 to 76 groups, 23 or 24 of them absorbers whose earlier sites carry lifted pairs (orders 2 and 6, theta 0 and 0.5); "gauss+pair+fam" (data `power(-2, at=0.3 + 0.02j)`, family `power(0.5, at=10/64)`) and "gauss+pair-log+fam" (data `power(-1, at=0.2 + 0.03j, logs=1)`, family `power(0.5, at=10.5/64)`) give 4 groups, one of them such an absorber.
- On the "sinh" grid of the tests, "pair+fam" at order 6, theta 0.5 has 60 absorbers, two with an earlier site that carries pairs; each absorber's product is the merged pairs, its held list the place, the usual places each followed by its pairs, then the outside places.
- At theta 0 on Uniform grids, the pairs of `lorentzian(0.3)` lie at the output, on a node: `factor_at` in `check_nodes` matches by position only and would take the pair for a real factor at a node.
- `Earlier.of` moves `problem.lifted` to the absorber unmerged; `Problem.product` merges the earlier factors, their lifted factors and the outside points; `Problem.logged` lists the lifted factors of the earlier sites last, which `logged()` in the core already does; `write_earlier` already writes `Earlier.lifted`.
- A far declared factor reaches $u$ as `(Power, lifted)` with `lifted = np.iscomplexobj(at)` for a point that is not callable (`Group.__init__`), whose point is the declared `at`; the core's `far_loose` takes the real sigma and no imaginary part. `power(-1, at=1j)` on `Mapped(np.tan, ..., h=1/16, n=24, t0=1/32)` plans in Python with `gaussian(0.5)` and `lorentzian(0.3)`.
- Timing cases (Task 3): `lorentzian(0.3)` with `data=Form(extra=[power(0.5, at=0.02)])` at order 6 on `Uniform(h=8/n, n, start=4/n)` and on `Sinh(r0=1, h=8/n, n, t0=4/n)`.

Tests and scripts run throttled and in a memory cap. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/tmp/claude-1000/-home-ohaas-phd/06f1b32c-4b0f-420b-981b-1ce2dd39ab0d/scratchpad/wt-m7d3d/.superpowers/sdd/2026-11-07-m7d3d-pairs-next-to-families
GM=$HOME/.local/opt/gmp-mpfr-dev; export CPATH=$GM/usr/include:$GM/usr/include/x86_64-linux-gnu LIBRARY_PATH=$GM/usr/lib/x86_64-linux-gnu
```

`P2` is for probes and single test files, `P4` for `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. `CPATH` and `LIBRARY_PATH` let builds, `uv sync`, the commit hooks and `git push` find the GMP and MPFR headers. Rebuild with `timeout 900 nice --adjustment=19 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble, openconv.weights._problem"`, never while a pytest runs in the tree, and run tests with `OPENCONV_TEST_CACHE=<folder> PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider ...`.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan; pair, lift and lifted as in the M7d2a plan; far point as in the M7d3a plan; distant as in the M7d3b plan. Usual site: a site of a term that is not an absorber. Hosted pair: a lifted group whose `host` is a place of the term.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10).
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks; the GMP arena allocates no memory once its regions have grown (6.3).
- Plans the core took on M7d3b's head stay bit for bit: a plan with neither an absorber next to a hosted pair nor a complex far point with no position takes every path it took there.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7d3d-pairs-next-to-families` from `master` after M7d3b (0fd631e). Commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **A data pair hosted by a usual site** (Task 1): "gauss+pair+fam", whose pair has a data part. Expected: the absorber holds the pair after its host's place, and `Site.data` leaves it out. Test: its rows of `test_the_core_finds_the_sites_of_pairs_next_to_extra_families`.
2. **A pair on a node** (Task 1): "pair+fam" at theta 0 on Uniform grids, where the pairs lie on the node of the output. Expected: `check_nodes` takes no pair for a real factor at a node and plans as Python does. Test: its theta 0 rows.
3. **A logged pair** (Task 1): "gauss+pair-log+fam". Expected: the absorber's logged factors end with the lifted factors of its earlier sites, its record keys and log taus as Python's. Test: its rows, with `same_taus`.
4. **Pairs within reach at some outputs and distant at others** (Task 1): "pair+fam" on the "sinh", "sinh0" and "mapped" grids. Expected: absorbers hold the hosted pairs of their usual sites and the distant places that a usual site holds, as in M7d3b. Test: the rows of the mapped tests, which no longer accept "a complex point".
5. **A kernel far point with no position, and a data one** (Task 2): `power(-1, at=1j)` as data and as a kernel factor on the tan-mapped grid. Expected: $u$ takes $|r - i|^{-1}$ at every site, and joined sites and absorbers take the data one as data. Test: `test_a_complex_far_point_with_no_position_plans_in_the_core`.

**Spec changes for review:** Sections 7, a new 8.19 and 9, as Task 3, Step 2 lists them.

---

### Task 1: Absorbers carry the pairs of the usual sites

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`term`, `factor_at`, `check_nodes`, `absorber`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `site_t.lifted` and `site_t.nlifted` (M7d2b1), `earl_t.lifted` and `earl_t.nlifted`, `place_t.host`, `write_earlier`, `logged`.
- Produces: nothing new for Task 2; `factor_at(P, start, count, at)` returns the factor at the real point `at` and skips lifted factors.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`:
- `MAPPED_FALLBACKS` and its uses go; the mapped tests accept only `BY_DESIGN` fallbacks.
- After `MAPPED_PAIRS`, a dict that `case()` reads with the other forms:

```python
PAIR_FAMILIES = {
    "gauss+pair+fam": (
        lambda: K.gaussian(0.5),
        {"data": oc.Form(oc.power(-2, at=0.3 + 0.02j), extra=[oc.power(0.5, at=10 / 64)])},
    ),
    "gauss+pair-log+fam": (
        lambda: K.gaussian(0.5),
        {"data": oc.Form(oc.power(-1, at=0.2 + 0.03j, logs=1), extra=[oc.power(0.5, at=10.5 / 64)])},
    ),
}
```

- After `test_the_core_finds_the_sites_of_pairs_within_the_range`:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["pair+fam", *PAIR_FAMILIES])
@pytest.mark.parametrize(("order", "theta"), [(2, 0.0), (6, 0.0), (6, 0.5)])
def test_the_core_finds_the_sites_of_pairs_next_to_extra_families(name, order, theta):
    sites = python_sites(name, order, 0.5, theta, 24)
    assert any(g.families and any(e.lifted for e in g.problem.earlier) for g in sites.groups.values())
    same_sites(sites)
    same_taus(sites)
```

- `test_a_plan_with_a_pair_within_the_range_plans_in_the_core` gains the names "pair+fam" and "gauss+pair+fam"; `test_a_plan_with_a_complex_or_far_point_on_a_mapped_grid_plans_in_the_core` gains `("sinh", "pair+fam")`.

- [ ] **Step 2: Run them to see them fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "next_to_extra or within_the_range_plans or mapped_grid" > $WS/task1-red.txt 2>&1; tail -5 $WS/task1-red.txt`
Expected: the new rows and the mapped "pair+fam" rows fail on `Fallback: a complex point`.

- [ ] **Step 3: Pairs in absorbers in `sites.pyx`**

- `term`: the "a complex point" fail for a term with families and lifted groups goes.
- `factor_at` and `check_nodes`: a node is a real point, so `factor_at` matches `at` among the factors with lift 0 only. `check_nodes` takes the whole of an earlier site as its own factor, its lifted factors and its product, moved to the absorber, and checks each of its factors against the absorber's factor at the same point and lift (`quotient`).
- `absorber`: the earlier site of each usual site carries the site's lifted factors, moved by the site's position from the absorber, unmerged and in order, as `Earlier.of` does; an earlier absorber carries none. The absorber's product merges each earlier factor followed by its lifted factors, then the outside points (`Problem.product`). Its held list takes, after the place of each usual site, the pairs that place hosts, as that site's held list has them. The data loop skips a lifted group whose host is the place of a usual site. Room for the held list grows by the lifted groups.

- [ ] **Step 4: Run the tests to see them pass**

Rebuild, then: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "next_to_extra or within_the_range_plans or mapped_grid" > $WS/task1-green.txt 2>&1; tail -3 $WS/task1-green.txt`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core tests/test_core.py docs/superpowers/plans/2026-11-07-m7d3d-pairs-next-to-families.md
git commit -m "feat: take pairs next to extra families in the core"
```

Completion run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py`.

---

### Task 2: Complex far points with no position

**Files:**
- Modify: `src/openconv/_core/sites.pyx` (`positions`, `far_loose`)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `P.sigma_im`, `loose_t.sigma_im` and `loose_t.pair`, which the group identity and the rows of `run` already write.
- Produces: `far_loose` gives a far point whose point is not callable its imaginary sigma and `pair` where that is not 0.

- [ ] **Step 1: Write the failing test**

`test_a_complex_far_point_with_no_position_leaves_the_core` becomes:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    "kernel",
    [lambda: K.gaussian(0.5), lambda: oc.Kernel(oc.Term(lambda _y, r: np.exp(-(r**2)), oc.power(-1, at=1j)))],
)
@pytest.mark.parametrize("data", [{"data": oc.Form(oc.power(-1, at=1j))}, {}])
def test_a_complex_far_point_with_no_position_plans_in_the_core(monkeypatch, kernel, data):
    grid = oc.grids.Mapped(np.tan, lambda t: 1 / np.cos(t) ** 2, np.arctan, h=1 / 16, n=24, t0=1 / 32)
    sites = Sites(kernel(), grid, order=6, theta=0.5, **data)
    same_sites(sites)
    same_taus(sites)
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel(), grid, order=6, **data)
    conv = oc.Conv(kernel(), grid, order=6, **data)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(grid.r**2))[:, None] * np.array([1, 1j, 2])
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())
```

The row of `gaussian(0.5)` with no data has no far point; it pins that the parametrization reaches the core and stays.

- [ ] **Step 2: Run it to see it fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_core.py -k "no_position" > $WS/task2-red.txt 2>&1; tail -5 $WS/task2-red.txt`
Expected: the three rows with a far point fail on `Fallback: a far point`.

- [ ] **Step 3: Complex sigma in `far_loose`**

- `positions`: a far point with no finite position, or a far point with a complex sigma and lift 0, no longer fails "a far point"; it stays out of `known` and the places, as a real far point does.
- `far_loose`: for a far point whose point is not callable (`key == 0`), `sigma_im` is the imaginary part of its sigma at the output and `pair` is whether that is not 0.

- [ ] **Step 4: Run it to see it pass**

Rebuild, then the command of Step 2 into `$WS/task2-green.txt`.
Expected: all four rows pass.

- [ ] **Step 5: Commit**

```bash
git add src/openconv/_core tests/test_core.py
git commit -m "feat: take complex far points with no position in the core"
```

Completion run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py`.

---

### Task 3: Times and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (7, 8.18, a new 8.19, 9), `docs/reference/changelog.md`
- Create: a timing script in the session scratchpad (not in the repository)

- [ ] **Step 1: Time**

Fill a fresh cache folder with one plan of each timing case of Paths at each size in the background (a fill past 2 hours leaves that size out, and 8.19 says so). Then, on a quiet machine, interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19: warm plans at $n = 2000$ and $10^4$, core against forced Python, with `execute` of one column and the largest difference of the results.
Expected: the core plans within the ratios of M7d3b (17 to 30 times faster) or better; results within $10^{-13}$ of the largest.

- [ ] **Step 2: Docs**

- 7: since M7d3d (Section 8.19) the core also plans complex points within the range of a term next to extra families, and complex far points with no finite position; the sentences on both falling back until M7d3d go, and "a complex point" plans with the parity fold until M7d4.
- 8.18: its paragraph on the M7d3d gap points to 8.19.
- 8.19: the table of Step 1, the counts of Paths, how an absorber carries the pairs of its usual sites and how $u$ takes a far point with no position.
- 9: M7d3d names Section 8.19.
- The changelog: a new line, symptom first: plans with a complex point within the range next to extra families of the data, such as `lorentzian(0.3)` with `Form(extra=[...])`, and plans with a complex point that the map sends to infinity took the Python planner and `summary()` named "a complex point" or "a far point"; they now run in the core, with the times of Step 1. The M7d3b line drops its sentence on pair+fam on Sinh.

- [ ] **Step 3: Check and commit**

Run: `timeout 900 .venv/bin/ty check --python .venv src tests`, `ruff check`, `ruff format --check`, `mkdocs build --strict`, then the default suite under `P6 -n 4`.
Expected: clean, and the suite passes.

```bash
git add docs
git commit -m "docs: record pairs next to families in the core"
```
