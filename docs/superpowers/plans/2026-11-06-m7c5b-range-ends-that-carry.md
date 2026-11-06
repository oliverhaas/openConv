# M7c5b: Range Ends That Carry in the Compiled Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The second plan of M7c5 (design Section 9): a range end that takes earlier sites into its weights (`Sites.carry`, spec 9.1) plans in the core, so kink kernels at $y$ and the other plans that the core now leaves with "a range end that carries" become core plans.

**Architecture:** The core already finds the range ends that carry (`carry` in `_core/sites.pyx`) and stops there with "a range end that carries". Task 1 makes `carry` do what `Sites.carry` does: it marks the earlier sites that the range end takes as carried, writes `("carried",)` into their canon, makes the range end a later problem with its log sets checked again, and drops the carried sites from the sites of the term. Task 2 times the new plans and updates the documents.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (the design), Sections 6.8, 7, 8 and 9 (M7c); the core spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Section 9.1. The behavior reference is `src/openconv/trapezoid.py` (`Sites.carry`, `:618-652`) and `src/openconv/weights/problem.py` (`Earlier.canon`, `:267-275`; `Problem.kind`, `:476-487`).

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. Facts probed on an experimental build of the M7c5a tree (`48d84d3` and its Task 2) whose `carry` does what this plan says:
- `Sites.carry` runs per term, only where the plan has no extra families (`trapezoid.py:613`); the core calls `carry(P, found)` at the end of each output in the same place (`sites.pyx`, the end of `analyse_output`, after the `absorbers` branch).
- With `carry` as in Task 1 and the rows "a range end that carries" removed from `EXPECTED_FALLBACKS`, the fast cases of `tests/test_core.py -k "18-2 or kink or 18-1+r or 19-1+r or 4+sqrt or three+sqrt"` pass: 285 passed in 199 s (the sites and the agreement of the plans). With `-m slow`, the same selection gives 224 passed in 2536 s (the slowest, "three+sqrt" at order 6 and n = 300, 955 s).
- The fuzz cases that fell back with "a range end that carries" (seed 1, cases 16, 17 and 20 of the M7c5a probe: the running integral with data kinks `power(1.7, at=0.26059)` and `power(2, at=1.13755)`, and the log kernel with data `power(2, at=0.337068)`) plan in the core and agree with the Python plans within 3e-16 of the largest output.
- `same_nodes` compares `base + offsets` in order; `Sites.carry` compares node sets. Both agree, since the offsets of a site are sorted (`Sites.around`, `sites.pyx` "as sorted offsets in P.nodes").
- `Problem` runs `check_nodes` for a later problem; the core does not run it for the sites of `layout`, which pick nodes off every singular point (`bad_node`), and carry changes neither the stencils nor the factors that `check_nodes` reads. A plan where Python raises there would show in the agreement tests, which expect the Python error or a `Fallback`.
- `P.done` holds indices into `P.found`, but `layout` resets `P.ndone` and `carry` runs last for each output, so dropping sites from `P.found` leaves no index in use.

Tests and scripts run throttled and in a memory cap, because the machine is shared and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-06-m7c5b-range-ends-that-carry
```

`P2` is for probes and single test files, `P4` for the slow runs and `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. `uv run` rebuilds the extensions where a `.pyx` or `.pxd` file changed; never run it while a pytest runs in the background. Rebuild with `timeout 900 uv run python -c "import openconv._core.sites"` and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan. Carry: a range end other than a guard takes earlier sites into its weights, as one rule on its nodes (`Sites.carry`). Mine: an earlier site that a range end carries.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10).
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself. The core never warns.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: a hook checks each `git commit` against the lines the branch adds in `*.py` and `*.md` files: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7c5b-range-ends-that-carry` from an up-to-date master (after M7c5a), commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **Two range ends that could take the same earlier site** (Task 1): on a short grid (n = k + 2) both ends of the range can reach one kink site. `Sites.carry` lets the first range end take it and skips it for the second (`m in gone`), so the second stays as it was. Expected: the sites of the Python planner. Tests: the n = k + 2 cases of the kink rows that leave `EXPECTED_FALLBACKS`.
2. **An earlier site with its own problem, or with a trivial factor** (Task 1): never carried. Expected: the sites of the Python planner. Tests: the "18-1+r" and "19-1+r" cases, whose range ends hold stored earlier sites.
3. **An earlier site that is not carried and holds outside points the range end lacks** (Task 1): the range end does not carry at all and keeps its kind. Expected: the sites of the Python planner. Tests: the "kink+data" cases.
4. **A carried plan whose records the store lacks** (Task 1): the core falls back with "a record the store lacks", the Python planner solves and stores them, and the next plan is a core plan with the same corrections. Test: `test_a_range_end_that_carries_plans_in_the_core` (the test cache is fresh in each session).
5. **Plans in one process after a plan that carried** (Task 1): `carry` frees its buffers on every path and leaves `P.nfound` at the count it kept. Expected: the next plans agree too. Tests: the agreement tests run many plans per worker.

**Spec change for review:** range ends that carry plan in the core (Task 1, design 7 and 9).

---

### Task 1: Range ends that carry plan in the core

**Files:**
- Modify: `src/openconv/_core/sites.pyx`: `earl_t` (`:120-132`), its two constructors in `analyse_output` and `absorber` (the two `P.earls[P.nearls] = earl_t(` lines), `carry` (the `cdef int carry` function) and `write_earlier`
- Test: `tests/test_core.py`

**Interfaces:**
- Produces: `earl_t.carried` (`bint`, `Earlier.carried`), written by `write_earlier` as `("carried",)` after `("extra", ...)` and before `("problem", ...)`. `carry(plan_t *P, size_t first) except -1 nogil` keeps its signature and now returns with `P.nfound` at the count it kept.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`, delete the five blocks of `EXPECTED_FALLBACKS` whose reason is "a range end that carries" (the rows of "18-2", "kink" and "kink+jump", "kink+data", "18-1+r" and "19-1+r", "4+sqrt" and "three+sqrt"), and keep the row "mixed weights past the guard". Add after `test_a_range_end_cuts_the_kernel_part_of_a_kink_with_data`:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_a_range_end_that_carries_plans_in_the_core(theta):
    kernel, grid = case("kink")[0], U(h=1 / 64, n=60)
    conv = oc.Conv(kernel, grid, order=6, output_shift=theta)
    rule = Sites(kernel, grid, order=6, theta=theta).rule()
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, rule.corrections)  # noqa: SLF001
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -k "18-2 or kink or 18-1+r or 19-1+r or 4+sqrt or three+sqrt or carries" > $WS/task1-red.txt 2>&1; tail -n 15 $WS/task1-red.txt`
Expected: FAIL. The cases that left `EXPECTED_FALLBACKS` raise `Fallback("a range end that carries")` in the sites test and fail the assertion on `EXPECTED_FALLBACKS.get(...)` in the agreement test; `test_a_range_end_that_carries_plans_in_the_core` fails on `planner: Python (a range end that carries)`.

- [ ] **Step 3: Carry in `carry`**

Add `bint carried  # Earlier.carried: its weights are part of the site's, on the site's nodes` to `earl_t` after `int extra`, and `False` as the last argument of both constructors. In `write_earlier`, count `a.carried` in the tuple length and write `buf_tuple(b, 1); write_str(b, b"carried")` after the `extra` entry and before the `problem` entry.

Rewrite `carry` to do what `Sites.carry` does, in one pass over the sites of the term `P.found[first:]`, with a `calloc`ed `gone` mark per site and a `reserve`d array `mine` of the found index per earlier site (-1 where it is not mine), both freed in a `finally`:
- Skip a site whose place is not a range end (`rank != END`), is a guard, or has no earlier sites.
- An earlier site is mine where its factor is not trivial, it has no problem of its own (`key < 0`), the site at its place exists in `P.found[first:]` and is not gone, and either `same_nodes` holds or neither the range end's place nor the earlier site's place is taken by another site of the term (`taken_elsewhere`) and `cancels(factor, s.noffsets) == 1`. (Python's `len(nodes)` is `noffsets`, not `P.k`.)
- Skip where no earlier site is mine or the largest exponent of the mine ones is at most `C_CARRY`, and where an earlier site that is not mine fails `holds_all`.
- Otherwise set `carried` on the mine earlier sites, mark their sites gone, set `s.kind = LATER` and run `logged` again (the `check_sets` of the later problem).
- At the end, move the sites that are not gone to the front of `P.found[first:]`, in order, and set `P.nfound` to the count kept.

Update the docstring to "Sites.carry for the sites of the term from found[first]: a range end other than a guard takes earlier sites." Rebuild.

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -k "18-2 or kink or 18-1+r or 19-1+r or 4+sqrt or three+sqrt or carries" --durations=5 > $WS/task1-green.txt 2>&1; tail -n 12 $WS/task1-green.txt`
Expected: PASS.

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -q -m slow -k "18-2 or kink or 18-1+r or 19-1+r or 4+sqrt or three+sqrt" > $WS/task1-slow.txt 2>&1; tail -n 5 $WS/task1-slow.txt`
Expected: PASS.

- [ ] **Step 5: Run `tests/test_core.py` and the weights tests**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py tests/weights -n 4 -q > $WS/task1-suite.txt 2>&1; tail -n 5 $WS/task1-suite.txt`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/_core/sites.pyx tests/test_core.py
git commit -m "feat(core): plan range ends that carry earlier sites in the core"
```

### Task 2: Times and documents

**Files:**
- Create: `$WS/timing.py` (scratch, not committed)
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 7, 8.4, a new 8.9, 9), `docs/reference/changelog.md`, `docs/backends-and-accuracy.md`

- [ ] **Step 1: Time the plans**

`$WS/timing.py` follows the M7c4b timing script: first plans (cold, Python then core) and warm plans of order 6 on `Uniform(h = 3 / n, n)` for n = 2000 and 10^4, core against Python, interleaved, best of 3 in each of 3 rounds, and the `execute` of one column. Cases: the "kink" kernel of `tests/test_core.py` (`cos(r) |r - y|^2`) at output shifts 0 and 0.5, and `K.multipole(2)` at shift 0. Print a table row per case and the largest difference of the results relative to the largest result. Run it when no pytest runs and the load is below 3, under `$P4`, and ledger the rows and the load.
Expected: every core plan is faster than the Python plan; the results agree within 1e-12.

- [ ] **Step 2: Update the design**

Section 7: drop "a range end that carries" from the fallbacks that remain. Section 8.4: the sentence "Kink kernels at $y$, such as `power(2, at=y)`, carry their kink sites at the range ends, so most of their plans stay Python's until M7c5." ends with "until M7c5b (Section 8.9)." A new Section 8.9 "Range ends that carry (M7c5b)" with the table of Step 1 and one sentence each on the plans now in the core and the first plans. Section 9: M7c5b is done.

- [ ] **Step 3: Update the changelog and the guide**

A changelog entry under "### Plans and backends", symptom first: plans whose range ends carry earlier sites (kink kernels at $y$ such as `power(2, at=y)`, `multipole(2)`, and data or result kinks near a range end) took the Python planner, with `summary()` naming "a range end that carries"; they now plan in the core, with the times of Step 1. End with "No action is needed." In `docs/backends-and-accuracy.md`, the list of what the core plans adds "kinks that a range end carries".

- [ ] **Step 4: Build the docs and run the package test**

Run: `.venv/bin/mkdocs build --strict -d $WS/site > $WS/mkdocs.txt 2>&1; tail -n 3 $WS/mkdocs.txt; PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_package.py -q 2>&1 | tail -n 2`
Expected: the build ends without warnings, and the package test passes.

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/specs/2026-11-01-compiled-core-design.md docs/reference/changelog.md docs/backends-and-accuracy.md
git commit -m "docs: record the times of range ends that carry"
```
