# M7d2b2: Complex Points on Mapped Grids in the Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complex points within reach of a mapped grid run in the core: pairs beyond and within the range of a term on Log, Sinh, Atomic and `Mapped` grids, with the held and logged factors of `Map.ratio` at their complex points (the second half of M7d2b, design Section 9).

**Architecture:** The core already finds the sites, records and keys of these plans as the Python planner does; only the ratios differ, because a group's values keep the real part of each point in t. A held place keeps the imaginary part of its point too, a group marks its lifted columns, and each site's values end with their imaginary parts. `assemble` calls `Map.ratio` on the real columns with real points and on the lifted columns with complex points, and takes the size of the latter in NumPy, as `Sites.smooth` and `Sites.logs` do.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 6.1, 7, 8 and 9. Behavior reference: `src/openconv/trapezoid.py` (`Sites.locate`, `Sites.window`, `Group.add`, `Group.split`, `Sites.smooth`, `Sites.logs`), `src/openconv/grids.py` (`Map.ratio`).

**Paths.** The repository is `/home/ohaas/phd/openConv`. Facts probed on `f82fb95` (M7d2b1 Task 2) with a scratch copy, 2026-11-07:
- `analyse` raises `Fallback("a complex point")` where the grid is not Uniform and any sigma or tau of `sites.located` has an imaginary part, after the row for far points. Without that row, `same_sites` passes for every name of `INNER_PAIRS` and "12+pair" on the five grids of `MAPPED_GRIDS` at orders 2 and 6 and theta 0 and 0.5, except where Python marks a point far: on "log" and "atomic" "lorentzian", "lorentzian-tight", "gauss+end-host", "kink+pair", "pair-log" and "12+pair", and on "sinh" "lorentzian", "kink+pair" and "pair-log", each "a far point" at every order and theta. "sinh" "lorentzian-tight" and "12+pair" plan.
- Without that row the corrections differ from Python's by up to 3 % ("mapped", "lorentzian"), with the same indices: `keep` writes `held_t.tau`, the real part, for each held factor with an exponent and each logged factor, and `assemble` passes those to `grid.map.ratio`. `Sites.smooth` and `Sites.logs` pass `tau` where the column is lifted and `tau.real` otherwise, and take `np.abs`. With the imaginary parts in the ratios, every case above agrees, and `Conv` results agree within $6.1 \times 10^{-16}$ of the largest.
- `Group.add` stores each point as its real and imaginary parts; a point that is not lifted has imaginary part 0. The group key of the core already holds the lift flag of each held and logged column, so every site of a group has the same lifted columns.
- `held_t` gets its `tau` from `P.tau[q.loc * P.nout + i]`, or `P.t0 + x h` for a place with no point (`loc < 0`); `P.tau_im` holds the signed imaginary parts of `sites.located`.
- `Map.ratio(t, tau)` with a complex `tau` whose imaginary part is 0 need not give the bits of a real `tau`: the real columns keep their own call.
- Timing cases (Task 2) whose points stay within reach as $n$ grows: `gaussian(0.5)` with data `power(-2, at=0.3 (1 + 2ih))` on `Log(r0=1e-4, h=12/n, n)`, and `lorentzian(2h)` on `Sinh(r0=1, h=8/n, n, t0=4/n)`.

Tests and scripts run throttled and in a memory cap. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-07-m7d2b2-complex-points-on-mapped-grids
```

`P2` is for probes and single test files, `P4` for `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. Rebuild with `timeout 900 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble"`, never while a pytest runs in the tree, and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`. The weights cache in `~/.cache/openconv` is full; tests and probes set `OPENCONV_CACHE_DIR` to a folder of their own.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan; pair, lift and lifted as in the M7d2a plan; within the range and host as in the M7d2b1 plan. Within reach: a lifted point that `Sites.locate` does not mark far. A lifted column: a held factor with an exponent, or a logged factor, whose point is lifted.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10).
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks.
- Plans the core took on the M7d2b1 head stay bit for bit: a group with no lifted column takes every path it took there.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7d2b2-complex-points-on-mapped-grids` from `m7d2b1-pairs-within-the-range` at its head; it merges after M7d2b1. Commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **A logged lifted column** (Task 1): "gauss+pair-log" on every mapped grid. Expected: `log(h |ratio|)` at the complex point, as `Sites.logs` takes it. Test: its rows of the sites and plans tests and of the chunk test.
2. **A real and a lifted held factor in one group** (Task 1): "kink+pair" on "sinh0" and "mapped". Expected: the kink's column takes the real call of `Map.ratio`, the pair's the complex one. Test: its rows of the plans test.
3. **A point below the axis** (Task 1): "gauss+pair-conj", data `power(-2, at=0.3 - 0.02j)`, whose tau has a negative imaginary part. Expected: the core keeps the sign, so `Map.ratio` sees the point Python passes. Test: its rows of the sites test, whose taus compare exactly.
4. **Lifted and real columns across a chunk of RATIOS** (Task 1): the chunk test at `RATIOS = 7` for "gauss+pair-log". Expected: each chunk splits its own columns; the plan agrees.
5. **A point beyond reach** (Task 1): "lorentzian" on "log", "atomic" and "sinh". Expected: "a far point", until M7d3. Test: the `MAPPED_FALLBACKS` rows.

**Spec changes for review:** Sections 6.1, 7, a new 8.15 and 9, as Task 2, Step 2 lists them.

---

### Task 1: Complex points on mapped grids

**Files:**
- Modify: `src/openconv/_core/sites.pxd` (`group_t`), `src/openconv/_core/sites.pyx` (`held_t`, `held_of` and the two other `held_t` literals, `logged_taus`, `keep`, `new_group`, `free_result`, `Analysis.taus`, `Analysis.imag`, `analyse`), `src/openconv/_core/assemble.pyx` (the table of ratios), `src/openconv/_core/sites.pyi` if a signature or return type changes
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: `place_t.lift`, `fac_t.lift`, `P.tau_im` of M7d2a; the hosts and lifted problems of M7d2b1.
- Produces: `held_t.tau_im` (the signed imaginary part of the place's point in t, 0 for a place with no point); `group_t.tau_lift` (one flag per column of the held factors with an exponent, then of the logged factors, 1 where the column is lifted) and `group_t.tlift` (their sum); the values of each site end with the imaginary parts of its lifted columns, in column order, after the imaginary parts of the loose pairs; `logged_taus(P, s, out, im)` also writes the imaginary parts into `im` where it is not NULL; `Analysis.taus(g)` returns complex128, with the imaginary part of each lifted column.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, after `INNER_PAIRS`, and add `MAPPED_PAIRS` to the dicts that `case()` reads:

```python
MAPPED_PAIRS = {"gauss+pair-conj": (lambda: K.gaussian(0.5), {"data": oc.Form(oc.power(-2, at=0.3 - 0.02j))})}
```

- After the definition of `MAPPED_NAMES`: `MAPPED_NAMES += (*INNER_PAIRS, "12+pair", *MAPPED_PAIRS)`.
- `MAPPED_FALLBACKS` gains "a far point" for ("log", name) and ("atomic", name) with name in "lorentzian", "lorentzian-tight", "gauss+end-host", "kink+pair", "pair-log" and "12+pair", and for ("sinh", name) with name in "lorentzian", "kink+pair" and "pair-log".
- `same_taus` compares complex points:

```python
def same_taus(sites):
    found = analyse(sites)
    for g, group in enumerate(sites.groups.values()):
        taus = np.frombuffer(group.values).reshape(-1, group.width)[:, 4:].view(complex)
        np.testing.assert_array_equal(found.taus(g), taus[:, : len(group.held) + len(group.logged)])
```

- `FAST_MAPPED` gains `("sinh0", "lorentzian", 0.5)`, `("mapped", "gauss+pair-log", 0.0)`, `("log", "gauss+pair", 0.5)`, `("atomic", "two-pairs", 0.0)` and `("sinh", "gauss+pair-conj", 0.5)`; the other new rows of `MAPPED_PLANS` are slow.
- `test_the_ratios_of_a_mapped_grid_come_in_chunks` takes `@pytest.mark.parametrize(("grid", "name"), [("mapped", "9"), ("sinh0", "gauss+pair-log")])` and reads `mapped_case(name)` and `MAPPED_GRIDS[grid]`.
- After it:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("backend", ["dense", "fmm"])
@pytest.mark.parametrize(("grid", "name"), [("sinh0", "lorentzian"), ("log", "gauss+pair-log")])
def test_a_plan_with_a_complex_point_on_a_mapped_grid_plans_in_the_core(monkeypatch, grid, name, backend):
    kernel, forms = case(name)
    options: dict[str, Any] = {"order": 6, "backend": backend, **forms}
    with monkeypatch.context() as m:
        m.setattr(core, "reason", lambda *_, **__: "forced")
        python = oc.Conv(kernel, MAPPED_GRIDS[grid], **options)
    conv = oc.Conv(kernel, MAPPED_GRIDS[grid], **options)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, python._corrections)  # noqa: SLF001
    f = np.exp(-(MAPPED_GRIDS[grid].r ** 2))[:, None] * np.array([1, 1j, 2])
    want = python.execute(f)
    np.testing.assert_allclose(conv.execute(f), want, rtol=0, atol=1e-13 * np.abs(want).max())
```

- [ ] **Step 2: Run them to see them fail**

Run: `OPENCONV_CACHE_DIR=$(mktemp -d) PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "mapped_grid" > $WS/task1-red.txt 2>&1; tail -5 $WS/task1-red.txt`
Expected: the new rows fail with "a complex point" where `MAPPED_FALLBACKS` names none; the rows of the existing names pass.

- [ ] **Step 3: Keep the imaginary parts in `sites.pyx`**

- `held_t` gains `double tau_im` after `lift`; `held_of` and the literal of the outer places take `P.tau_im[q.loc * P.nout + i] if q.loc >= 0 else 0.0`, the place of a data range end `0.0`.
- `logged_taus(plan_t *P, site_t *s, double *out, double *im) except -1 nogil` writes `im[c]` from the same held place as `out[c]`, where `im` is not NULL.
- `new_group` sets `tau_lift` and `tlift` from the lifts of the held places with an exponent and of `logged`, and adds `tlift` to `width`. `free_result` frees `tau_lift`.
- `keep` writes the imaginary parts of the lifted columns after those of the loose pairs; the logged ones go through a `double[LOGGED]` buffer.
- `Analysis.taus(g)` returns the real columns as complex, with the imaginary parts of the lifted ones; `Analysis.imag(g)` reads the loose pairs before the lifted columns.
- `analyse` drops the row that raises "a complex point" for a grid that is not Uniform; the row for far points stays first.

- [ ] **Step 4: Take the ratios at complex points in `assemble.pyx`**

Next to `tnode` and `tau`, fill the imaginary part of each lifted column and a mask of lifted entries. Per chunk of `RATIOS` entries: `grid.map.ratio` on the entries that are not lifted with their real points, and `np.abs(grid.map.ratio(...))` on the lifted entries with complex points built from their two parts by `.real` and `.imag`, without arithmetic. The C loops keep `fabs` of the table; a size is its own `fabs`.

- [ ] **Step 5: Run the tests to see them pass**

Rebuild, then: `OPENCONV_CACHE_DIR=$(mktemp -d) PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py -k "mapped_grid" > $WS/task1-green.txt 2>&1; tail -3 $WS/task1-green.txt`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core tests/test_core.py docs/superpowers/plans/2026-11-07-m7d2b2-complex-points-on-mapped-grids.md
git commit -m "feat: take complex points on mapped grids in the core"
```

Completion run: `OPENCONV_CACHE_DIR=$(mktemp -d) PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_core.py`.

---

### Task 2: Times and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (6.1, 7, a new 8.15, 9), `docs/reference/changelog.md`, `docs/backends-and-accuracy.md`, `docs/reference/api.md` where they list what the core plans
- Create: a timing script in the session scratchpad (not in the repository)

- [ ] **Step 1: Time**

On a quiet machine, interleaved, best of 3 in each of 3 rounds, cores 8 to 15 and 24 to 31 at nice 19, a fresh cache folder, warm plans: `gaussian(0.5)` with data `power(-2, at=0.3 (1 + 2ih))` on `Log(r0=1e-4, h=12/n, n)` and `lorentzian(2h)` on `Sinh(r0=1, h=8/n, n, t0=4/n)` at order 6, $n = 2000$ and $10^4$, core against forced Python, with `execute` of one column and the largest difference of the results.
Expected: the core plans within the ratios of M7d1 (7 to 40 times faster); results within $10^{-13}$ of the largest.

- [ ] **Step 2: Docs**

- 6.1: the core calls `Map.ratio` with complex points for lifted columns.
- 7: the core plans complex points within reach on every grid since M7d2b2 (Section 8.15); points that a map sends beyond reach stay far points, M7d3.
- 8.15: the table of Step 1.
- 9: M7d2b2 done.
- The changelog line, symptom first: plans on Log, Sinh, Atomic and `Mapped` grids with a complex point, such as data `power(-2, at=0.3 + 0.02j)`, took the Python planner and `summary()` named "a complex point"; they now run in the core. The M7d1 line keeps its text but for "a complex point". The guide and the API page where they list the slice.

- [ ] **Step 3: Check and commit**

Run: `timeout 900 .venv/bin/ty check --python .venv src tests`, `ruff check`, `ruff format --check`, `mkdocs build --strict`, `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_package.py`, then the default suite under `P6 -n 4` with a fresh `OPENCONV_CACHE_DIR`, and the slow rows `-m slow -k "mapped_grids and (pair or lorentzian)"` under `P4 -n 4`.
Expected: clean, and every run passes.

```bash
git add docs
git commit -m "docs: record complex points on mapped grids in the core"
```
