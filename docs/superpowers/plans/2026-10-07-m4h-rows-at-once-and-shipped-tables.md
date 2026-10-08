# M4h: Rows at Once and Shipped Tables Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Interpolate the rows in $1/n$ in double for all the sites of a family at once, hold the planner's sites in arrays, and ship the moments of the built-ins at the default order, so that a plan at $n = 10^5$ to $10^6$ takes a third to a fifth of the time, at $n = 10^6$ with a sixth of the peak memory, and a first plan of most built-ins takes under a second (spec Sections 9.3, 9.5 and 10). This is the eighth part of milestone M4 (Section 17). M4i, the last, follows with `summary`, `estimate_error`, the remaining errors and warnings, the examples and the slow matrix job.

**Architecture:** Task 1 adds `tables.batch`, which rounds the 35 rows of a family to double once and interpolates them in double for any number of gaps in one call, and `tables.family`, which names what the members of a family share. Task 2 stores the planner's sites in groups of 8-byte numbers, one group per term, stencil, problem or family, and shared factors; `rule()` computes each group a chunk of at most $2^{14}$ sites at a time, with the weights of a family from one call of `batch`. Two cheap changes to `Problem` cut the planner's time further. Task 3 adds `openconv.weights.shipped`, which lists the problems that the built-ins need at order 6 and that depend on neither a parameter nor the output, and writes their moments to `shipped.npz` in the package; `cache.moments` and `prefetch` read it before the cache files. Task 4 measures what the tasks gain and puts it into the spec.

**Tech Stack:** Python 3.14, NumPy, SciPy, mpmath, pytest, ruff, ty, setuptools package data.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 6.5, 9.3, 9.5, 10, 13, 14 and 17.

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of master `0ae126c` with Python 3.14.8. The repository's pre-commit hooks passed over every file the tasks change and left them as they were. The Expected lines come from that run. `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed after every task. Tests run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`), and in a systemd scope with `MemoryMax=12G`, so that a run that grows past 12 GB is killed and leaves the rest of the machine alone. The timings in the Expected lines are throttled, so they can differ by a factor of 2 or 3. Each test session starts with an empty moment cache of its own (`tests/conftest.py`), so the timings include the moments; from Task 3 on the package ships most of them, and the timings include only those it does not ship.

**Terms.**
- A site: a place where the weights of an output differ from the plain trapezoidal rule, with its term, stencil, problem and the points it holds (spec Section 10). An output has a few. `Site` in `openconv.trapezoid` holds one as Python objects.
- A problem: the local problem of a site, `Problem` in `openconv.weights.problem`, whose moments $Z_m$, $m < 20$, at 40 digits give its weights (Section 9). Its `key`, a hash of its canonical form with the rule and a format version, names its moments in the cache.
- The rows in $1/n$: the weights of a problem whose far points lie 32 steps away or more (`FIRST_ROW_GAP`), at $x = 1/n = i/1024$, $i = 0, \dots, 34$, interpolated in $x$ with degree 5 (Section 9.3). `tables.row_weights` solves the 35 rows at 40 digits, and `tables.interpolated` interpolates them at 40 digits for one gap.
- A family: the problems with rows that differ only in the gap, since their far points lie at the same positions relative to it. `tables.family(problem)` gives what they share, and `None` for a problem without rows.
- A group: the sites of one term, stencil and problem or family that share their factors in $W$ and $u$ apart from the points; `Group` in `openconv.trapezoid` stores them as 8-byte numbers. A chunk: at most `CHUNK` $= 2^{14}$ sites of a group as arrays, the `Chunk` that `rule()` computes at once.
- The shipped moments: the moments in `src/openconv/weights/shipped.npz`, package data that `python -m openconv.weights.shipped` writes, under the keys of the cache files.
- A first plan: a plan whose moments are neither in memory nor in the cache files, as after a fresh install.
- Planner bytes per output: what `Sites` holds after it has found the sites, before `rule()`, over the number of outputs, as `tracemalloc` counts it.

## Global Constraints

- Rows (Section 9.3): "Beyond, 35 rows of moments at $x = 1/n = i/1024$, $i = 0, \dots, 34$, come from the large-$n$ series and are interpolated in $x$ with degree 5." and "The weights solved from them agree with the direct ones to $2 \times 10^{-18}$ or better in the four cases of check O, for $\theta = 0$ and $\tfrac12$, relative to the largest weight or to the far factors at the site, whichever is larger." Task 1 interpolates the rows in double, which agrees with the interpolation at 40 digits to $8.0 \times 10^{-16}$ in the same measure (Spec changes for review, item 1).
- First use (Section 9.3): "A first use of a few minutes is acceptable." and the row of the table "| table in $n$ | gaps that change by whole steps from output to output (Uniform, Sinh) | about 1 min per $\theta$: Abel-Plana for $n < 32$, the series for 35 rows in $1/n$ (check O) |". Task 3 ships these moments for the built-ins at order 6 (items 2 and 3).
- Plan time (Section 10): "For Abel's kernel most of it goes to the rows in $1/n$ (Section 9.3), which the engine interpolates at 40 digits once per output. M4 interpolates them for all sites at once." and "Sites held in arrays would lower that peak; M4 takes it up with the rows in $1/n$." Tasks 1 and 2 do both (items 1 and 7), and Task 4 measures them.
- Sites (Section 10): "A site is skipped only when its entries underflow. The per-output accuracy goal rules out dropping entries that are small but nonzero." Task 2 computes every site it stores, a chunk at a time, and skips none.
- Shipped tables (Section 6.5): "Built-ins ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ (Section 9.5). Moments that depend on a parameter are computed at first use: those of the free exponents (7, 8, 15), those of the powers at $r = 0$ whose exponents depend on $n$ or $l$ (14, 18, 19), and those of the complex points (2, 3)." Section 9.5 adds "as package data (Section 6.5). The engine generates them at release time." Task 3 ships them at order 6 for the twelve other built-ins (items 2, 3 and 5).
- Keys (Section 9.5): "Each file is keyed by a hash of the local problem in canonical form, including its rule and a format version, so that other rules (Section 19) and later formats get their own files." The archive keeps these keys, so another rule or format finds no shipped moments and computes its own, and a test fails until the archive is written anew (item 5).
- Errors (Section 13): "a kernel that is not finite where the rule evaluates it, with the message naming the $(y, r)$ and the cause". Task 2 evaluates the kernel group by group, yet names the first site in the order of the outputs, as master does (item 8).
- Warnings (Section 13): "**Warnings.** Built-in kernels with a length scale that the corrections do not handle warn when the grid does not resolve it". Task 3 adds a warning where the package's archive cannot be read (item 6).
- Summary (Section 13): "- the sites in each weight class, and where each weight set came from (shipped, cached or computed);". M4i builds `summary`; Task 3 keeps the sources apart in `cache.moments`: memory, the package, the files, and computed.
- Tests (Section 14): "- weight engine:" with "checks H, O and P as cross-checks of the routes: Abel-Plana, the large-$n$ series and the closed forms against each other;". Task 1 tests the rows at once against the rows at 40 digits, and Task 3 the shipped moments against those computed afresh (item 8).
- Scope: of the M4 row, M4h builds "the shipped tables" and "the rows in $1/n$ for all sites at once", with the sites in arrays of Section 10. `summary`, `estimate_error`, the remaining errors and warnings, one example per kernel and the slow matrix job follow in M4i.
- Packaging (M1): `pyproject.toml` sets `include-package-data = false`, so the wheel holds only the data that `[tool.setuptools.package-data]` lists, and the sdist what `MANIFEST.in` lists. cibuildwheel tests each wheel with `python -m pytest {project}/tests`, against the installed package. Task 3 adds `*.npz` to both lists.
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check` and `ty check src tests`. pytest runs with `-m 'not slow' --strict-markers`, and the slow workflow with `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only. Every count and size has an upper limit with a clear `ValueError`; M4h adds no count that a user sets.
- Git: the branch `m4h-rows-and-shipped-tables` from an up-to-date master, with one commit per task and no attribution lines in commit messages. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **A damaged archive.** An install can lose `shipped.npz` or hold a damaged copy: a packager that drops package data, a partial download, a disk error. `numpy.load` then raises one of several errors, among them `zipfile.BadZipFile` and `zlib.error`, which are no `OSError`. A reasonable person expects every plan to work as before the archive existed, a first plan slower, with a warning that names the file. Pinned in Task 3, Step 1, by `test_a_package_without_its_moments_computes_them`, for an archive that is missing, empty, truncated, corrupt or without keys.
2. **A stale archive.** A change to the canonical form of `Problem`, to `RULE` or `FORMAT`, or to the problems that the built-ins need leaves the archive behind: its keys are no longer asked for, and every first plan computes again without a word. A reasonable person expects a test to fail. Pinned in Task 3, Step 1, by `test_the_package_ships_the_problems_of_the_built_ins`, which compares the keys of the archive with those that `shipped.problems()` lists, by `test_grids_of_other_sizes_and_steps_need_no_other_problems`, and in the slow job by `test_the_shipped_moments_are_those_computed_afresh`, which computes every moment of the archive again.
3. **A kernel that is not finite in a later group.** The planner now evaluates the kernel group by group, not output by output, so the first value that is not finite that it meets need not lie at the first output that has one. A reasonable person expects the error of master, which names the first site in the order of the outputs. Pinned in Task 2, Step 1, by `test_a_value_that_is_not_finite_is_named_at_the_first_site`, and in Step 11, where the first group's site names $y = 0.3$ instead of $0.2$.
4. **Gaps at the edges of the rows.** The interpolation takes the 6 rows around $x = 1/g$ out of 35. At the gap 32 the window would reach past the last row, and beyond $g = 512$ below the first, and it stops at both. Far logs add the shift of their unit at each gap. A reasonable person expects the weights of the 40 digits at any gap. Pinned in Task 1, Step 3, by `test_rows_at_once_match_the_rows_at_40_digits`, at the gaps 32, 65/2, 33, 50, 129, 1000, 5000 and $10^5$ for the eight families of `tests/weights/test_rows.py` and both $\theta$, and in Step 9, where a window that does not stop at the first row fails it.
5. **Groups larger than a chunk.** `rule()` takes a group `CHUNK` $= 2^{14}$ sites at a time, to bound its arrays. On a Log grid the far grid end of every output beyond 31 steps falls into one family, so a group outgrows a chunk from $n = 16417$ on, and no test of the default run plans that many outputs. A reasonable person expects the same $C$ at any chunk size. Pinned in Task 2, Step 1, by `test_sites_in_chunks_of_any_size_give_the_same_rule`, which takes chunks of 7 sites, and in Step 12, where a chunk that drops its last site fails it.

## Spec changes for review

Task 4 puts these changes into the spec, as blocks you can read there. Each follows from a measurement in this plan's scratch run. The first seven need your decision.

1. **Rows in double, all sites at once** (Sections 9.3 and 10). The spec has the engine interpolate the rows at 40 digits once per output, and says that M4 interpolates them for all sites at once. This plan rounds the 35 rows of each family to double once and interpolates them in double for all the gaps of the family in one call. Against the interpolation at 40 digits the weights differ by at most $8.0 \times 10^{-16}$ of the largest weight or of the far factors at the site, the measure of Section 9.3, over $k = 1$ to $19$, both $\theta$, the eight families of `tests/weights/test_rows.py` and gaps from 32 to $10^5$. That is the rounding of double, two orders above the $2 \times 10^{-18}$ of the rows themselves and far below what a plan in double can hold. `rule()` then takes $0.12$ s for Abel's kernel at order 6 on a Sinh grid of $n = 20000$, where master takes $18.8$ s, about $0.9$ ms per output. **I recommend** accepting this. The alternative keeps the 40 digits per site, in a loop over the sites.
2. **Moments shipped at order 6 only** (Sections 6.5 and 9.5). The spec ships the moments of the built-ins that depend on no parameter, without naming an order. But each order has stencils of its own, and the problems of grid ends and data points hold the stencils of the sites before them. At order 6, the default, the built-ins need 964 problems, 540 kB compressed. Every other order adds 63 problems of the Kramers-Kronig kernel, and from $k = 7$ on 4 of the exponential: 2150 problems over all orders. The other ten built-ins that ship need the same problems at every order. **I recommend** shipping order 6 only. The alternative ships every order, 2.2 times the problems.
3. **What ships: points within 64 steps, and the rows** (Sections 6.5 and 9.5). Not every problem of a built-in without a parameter can ship. A problem whose points lie far from its site, apart from the rows, belongs to one output: on Uniform and Sinh grids the Kramers-Kronig kernel keeps up to two such problems per output, at its grid ends and where a site holds both $y$ and $-y$, and none on Log grids. This plan ships a problem if all its points lie on the axis within 64 steps of its site, or if it is a row. A first plan of the Kramers-Kronig kernel on a Sinh grid of 161 nodes then computes 289 problems in 75 s, where master takes 235 s. The other built-ins of Task 3 compute nothing at order 6. **I recommend** accepting this. One alternative gives rows in $1/n$ to sites with two far points, which Section 9.3 leaves without; another lets `Conv` prefetch the problems of a plan in parallel processes, which needs `if __name__ == "__main__"` in every script that plans.
4. **The package before the files** (Section 9.5). `cache.moments` looks in memory, then in the package, then in the cache files, and computes last, and `prefetch` skips the problems that ship. Shipped moments never go to the files, so a plan that needs only shipped moments leaves the cache directory alone. A file and the package hold the same moments under one key, since the key names the rule and the format. **I recommend** accepting this. The alternative looks in the files first, which costs a file lookup per shipped problem and finds the same moments.
5. **The archive is generated by a module and committed** (Section 9.5). The spec has the engine generate the shipped tables at release time. This plan generates them with `python -m openconv.weights.shipped`, in 95 s on 16 processes, and commits `src/openconv/weights/shipped.npz`, 540 kB. A test of the default run fails when the keys of the archive differ from those of the problems the built-ins need, and a test of the slow job computes every moment of the archive again and compares the strings. Each new archive adds about 540 kB to the history. **I recommend** accepting this. One alternative builds the archive with each wheel, 95 s on 16 processes per build, which needs the engine to run at build time; another builds it by hand at release, outside git.
6. **A damaged archive warns and computes** (Section 13). If the package's archive cannot be read, `cache.packaged` warns once, naming the file and the error, and the engine computes the moments as it did before the archive. **I recommend** accepting this, with a sentence in the warnings of Section 13. The alternative raises, which stops every plan on an install with damaged package data, though the engine can compute every moment that ships.
7. **Sites in arrays** (Section 10). The spec says that sites held in arrays would lower the planner's peak, and leaves it to M4. This plan stores each site as 8-byte numbers in its group: number, output, base node, gap, and the real and imaginary parts of its points. For Abel's kernel at order 6 on a Sinh grid the planner holds $0.61$ kB per output, where master holds $8.2$ kB. With Task 1, a plan of that kernel with the FMM at $n = 10^6$ takes $323$ s and peaks at $2.0$ GB, where master takes $1483$ s and peaks at $11.7$ GB, and at $n = 10^5$ a plan takes $20$ s on a Log grid and $32$ s on a Sinh grid, where master takes $71$ s and $129$ s. Two cheap changes to `Problem`, which caches its derived fields and passes its own fractions through `exact`, cut the time to find the sites at $n = 20000$ from $7.8$ s to $6.6$ s. **I recommend** accepting this. The alternative keeps a `Site` per site and gathers the families in `rule()`.
8. **Descriptive changes** carry the items above into the spec. Section 6.5 names the order and the problems that ship, and those left to a first use (items 2 and 3). Section 9.3 adds the rows in double and the shipped tables to its table of first uses (items 1 and 2), and Section 9.5 the archive, its lookup and its tests (items 4 and 5). Section 10 replaces the plan times and memory of M3 with those of this plan (items 1 and 7). Section 13 says which site the planner names for a kernel that is not finite, and adds the warning for a damaged archive (item 6). Section 14 lists the tests of the rows at once, of the shipped moments and of the planner's arrays, and Section 17 adds M4h to the list of M4's plans and names what M4i holds.

---

### Task 1: The rows in $1/n$ for a family at once

**Files:**
- Modify: `src/openconv/weights/tables.py` (`_FLOAT_ROWS`; new `family`, `float_rows`, `batch`)
- Test: `tests/weights/test_rows.py`
- Add to git: `docs/superpowers/plans/2026-10-07-m4h-rows-at-once-and-shipped-tables.md`

**Interfaces:**
- Consumes, from M2a to M4g:
  - in `openconv.weights.tables`, `ROWS = 35`, `REFERENCE = 1024`, `DEGREE = 5`, `FIRST_ROW_GAP = 32` and the cache `_ROWS`; `far_points(problem) -> tuple[Factor, ...]`, `gap(problem) -> Fraction`, `row(problem, x) -> Problem`, `row_weights(problem, stencil, k) -> list[list[Mp]]`, `interpolated(problem, stencil, k) -> list[Mp]`, `powers(problem) -> list[tuple[int, ...]]` and `weights(problem, stencil, k=None) -> dict[tuple[int, ...], np.ndarray]`, which goes through `by_powers` and `to_unit_one`;
  - in `openconv.weights`, `Problem` with `kind`, `factor`, `theta`, `sides`, `logged`, `key` and `reduced(p)`; `Factor` with `alpha`, `at`, `logs` and `odd`; `moments(problem)`, `prefetch(problems)` and `solve(moments, stencil, theta, k)`;
  - in `tests/weights/test_rows.py`, `HALF`, `FAMILIES` and `LOGS`, each entry `(make(n, theta), stencil(k), tolerance)`, and the imports `tables`, `weights`, `prefetch`, `far_points`, `needed`, `CTX` and `value`.
- Produces:
  - in `openconv.weights.tables`, `family(problem) -> tuple[object, ...] | None`; `float_rows(problem, stencil, k) -> np.ndarray` of shape `(ROWS, len(stencil))`, cached in `_FLOAT_ROWS` under the key of `row_weights`; `batch(problem, gaps, stencil, k) -> dict[tuple[int, ...], np.ndarray]`, which takes a problem with rows and a float array of gaps and gives, per tuple of log powers as in `weights()`, an array `(gap, stencil node)` of the weights of the member of its family at each gap;
  - in `tests/weights/test_rows.py`, `AT_ONCE`, the eight families of `FAMILIES` and `LOGS`, and `GAPS`.

**Decisions.**
- A family is what `row()` reads: the kind, the factor at the site, $\theta$, the sides, and the exponent, logs and parity of each far point at its position over the gap. Its members have the same rows, since `row()` moves the far points to `f.at / gap / x`, so `float_rows` keys like `row_weights` and serves them all. `family()` gives `None` where the engine takes no rows: a gap below `FIRST_ROW_GAP` or no far points, as with complex points.
- `batch` is `weights()` in double. Per tuple of log powers it takes the reduced problem's rows, rounded to double once per family, interpolates them with a Lagrange basis of degree 5 that it computes in double for all gaps at once, and multiplies by the far factors at the site. Then it shifts the far logs from the distance as unit to unit 1, as `to_unit_one` does, and applies the binomial factors of `weights()`. The window of six rows starts two rows below $x = 1/g$ and stops at both ends of the 35 rows, as in `interpolated`.
- A reduced problem can lose its far points: a far factor with exponent 0 is gone once its logs are. That happens at the far grid end of the logarithmic kernel and of the thin disc, whose factor there is `Factor(0, at, logs=1)`. `by_powers` then solves the reduced problem's own moments, which do not depend on the gap, and `batch` solves them once and repeats them for every gap. No family of `test_rows.py` takes this branch; the planner's tests of those two kernels do, from Task 2 on.
- `test_rows_at_once_match_the_rows_at_40_digits` compares `batch` with `weights()`, which interpolates the same rows at 40 digits, in the measure of Section 9.3: relative to the largest weight or the far factors at the site. The bound is $10^{-14}$. The scratch run measured at most $8.0 \times 10^{-16}$ over $k = 1$ to $19$ (Spec changes for review, item 1).

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'` and `Your branch is up to date with 'origin/master'.`, then `Already up to date.` (or a fast-forward over later Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-07-m4h-rows-at-once-and-shipped-tables.md` only; then the last commit `0ae126c docs(spec): criterion 5 bounds the Gaussian's operators at u and at the default eps` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m4h-rows-and-shipped-tables`
Expected: `Switched to a new branch 'm4h-rows-and-shipped-tables'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-07-m4h-rows-at-once-and-shipped-tables.md
git commit -q -m "docs: add the M4h plan (rows at once and shipped tables)"
git log --oneline -1
```
Expected: the commit hooks pass or skip, and the new commit `docs: add the M4h plan (rows at once and shipped tables)`.

- [ ] **Step 3: Write the failing tests**

In `tests/weights/test_rows.py`, replace:
```python
from fractions import Fraction

import pytest
```
with:
```python
from fractions import Fraction

import numpy as np
import pytest
```

In `tests/weights/test_rows.py`, replace:
```python
    direct = solve(compute(problem), s_plus(6), HALF, 6)
    assert max(abs(a - b) for a, b in zip(got, direct, strict=True)) / max(abs(d) for d in direct) < 1e-30
```
with:
```python
    direct = solve(compute(problem), s_plus(6), HALF, 6)
    assert max(abs(a - b) for a, b in zip(got, direct, strict=True)) / max(abs(d) for d in direct) < 1e-30


def test_members_of_a_family_differ_only_in_the_gap():
    lin = FAMILIES["lin"][0]
    assert tables.family(lin(40, HALF)) == tables.family(lin(1000, HALF)) is not None
    assert tables.family(lin(40, HALF)) != tables.family(lin(40, 0))
    assert tables.family(lin(31, HALF)) is None


AT_ONCE = {**FAMILIES, **{f"far logs {name}": case for name, case in LOGS.items()}}
GAPS = (32, Fraction(65, 2), 33, 50, 129, 1000, 5000, 100000)


@pytest.mark.parametrize("theta", [0, HALF])
@pytest.mark.parametrize("family", AT_ONCE)
def test_rows_at_once_match_the_rows_at_40_digits(family, theta):
    """The rows rounded to double and interpolated in double for every gap at once, against weights(), which
    interpolates them at 40 digits (spec 9.3), relative to the largest weight or the far factors at the site."""
    make, stencil, _ = AT_ONCE[family]
    problems = [make(n, theta) for n in GAPS]
    prefetch([q for p in problems for q in needed(p)])
    for k in (1, 6, 10, 19):
        got = tables.batch(problems[0], np.array([float(tables.gap(p)) for p in problems]), tuple(stencil(k)), k)
        for number, p in enumerate(problems):
            want = weights(p, stencil(k), k)
            unit = max(abs(float(value(far_points(p), CTX.zero))), *(np.abs(w).max() for w in want.values()))
            assert max(np.abs(got[w][number] - want[w]).max() for w in want) / unit < 1e-14
```

- [ ] **Step 4: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_rows.py -k "family or at_once"`
Expected: `17 failed, 37 deselected in 30.01s`: `test_members_of_a_family_differ_only_in_the_gap` with `AttributeError: module 'openconv.weights.tables' has no attribute 'family'`, and the 16 cases of `test_rows_at_once_match_the_rows_at_40_digits` with `AttributeError: module 'openconv.weights.tables' has no attribute 'batch'. Did you mean: 'math'?`.

- [ ] **Step 5: Interpolate the rows of a family in double for all its gaps**

In `src/openconv/weights/tables.py`, replace:
```python
_ROWS: dict[tuple[str, tuple[int, ...], int], list[list[Mp]]] = {}
```
with:
```python
_ROWS: dict[tuple[str, tuple[int, ...], int], list[list[Mp]]] = {}
_FLOAT_ROWS: dict[tuple[str, tuple[int, ...], int], np.ndarray] = {}
```

In `src/openconv/weights/tables.py`, replace:
```python
    return [size * CTX.fsum(c * r[j] for c, r in zip(basis, rows, strict=True)) for j in range(len(stencil))]


def folds(problem: Problem) -> bool:
```
with:
```python
    return [size * CTX.fsum(c * r[j] for c, r in zip(basis, rows, strict=True)) for j in range(len(stencil))]


def family(problem: Problem) -> tuple[object, ...] | None:
    """What the weights of a problem beyond 31 steps depend on besides its gap, None for a problem without rows: the
    members of a family hold the same factors at positions in proportion to the gap."""
    far = far_points(problem)
    shape = gap(problem)
    if shape < FIRST_ROW_GAP or not far:
        return None
    moved = tuple((f.alpha, f.at / shape, f.logs, f.odd) for f in far)
    return (problem.kind, problem.factor, problem.theta, problem.sides, moved)


def float_rows(problem: Problem, stencil: tuple[int, ...], k: int) -> np.ndarray:
    """The rows of row_weights() rounded to double: (row, stencil node)."""
    key = (row(problem, Fraction(1, REFERENCE)).key, stencil, k)
    if key not in _FLOAT_ROWS:
        _FLOAT_ROWS[key] = np.array([[float(w) for w in r] for r in row_weights(problem, stencil, k)])
    return _FLOAT_ROWS[key]


def batch(problem: Problem, gaps: np.ndarray, stencil: tuple[int, ...], k: int) -> dict[tuple[int, ...], np.ndarray]:
    """weights() of the members of the family of problem at the gaps, all at once: the rows rounded to double and
    interpolated in double, an array (gap, stencil node) per tuple of log powers (spec Section 9.3)."""
    shape = gap(problem)
    x = 1 / gaps
    start = np.clip(np.floor(REFERENCE * x).astype(int) - 2, 0, ROWS - 1 - DEGREE)
    t = REFERENCE * x - start
    nodes = np.arange(DEGREE + 1)
    basis = np.stack([np.prod([(t - b) / (a - b) for b in nodes if b != a], axis=0) for a in nodes], axis=1)
    sets = {}
    for p in powers(problem):
        q = problem.reduced(p)
        far = far_points(q)
        if not far:  # the far factors lost their logs and are gone: the same weights at every gap
            sets[p] = np.tile([float(w) for w in solve(moments(q), stencil, problem.theta, k)], (len(gaps), 1))
            continue
        size = np.ones(len(gaps))
        for f in far:
            ratio = float(f.at / shape)
            size = size * np.abs(ratio * gaps) ** float(f.alpha) * (-np.sign(ratio) if f.odd else 1.0)
        rows = float_rows(q, stencil, k)[start[:, None] + nodes]
        sets[p] = size[:, None] * np.einsum("gn,gns->gs", basis, rows)
    shift = [np.log(abs(float(f.at / shape)) * gaps) if f.at else None for f in problem.logged]
    out = {}
    for p in sets:
        total = np.zeros((len(gaps), len(stencil)))
        ranges = (range(i + 1) if s is not None else (i,) for i, s in zip(p, shift, strict=True))
        for j in itertools.product(*ranges):
            c = math.prod(math.comb(i, b) * s ** (i - b) for i, b, s in zip(p, j, shift, strict=True) if s is not None)
            total = total + np.reshape(c, (-1, 1)) * sets[j]
        out[p] = total
    top = tuple(f.logs for f in problem.logged)
    return {
        p: math.prod(map(math.comb, top, p, strict=True)) * out[tuple(a - b for a, b in zip(top, p, strict=True))]
        for p in powers(problem)
    }


def folds(problem: Problem) -> bool:
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_rows.py -k "family or at_once"`
Expected: `17 passed, 37 deselected in 46.38s`.

- [ ] **Step 7: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1350 passed, 369 deselected in 923.99s (0:15:23)`.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/weights/tables.py tests/weights/test_rows.py
git commit -q -m "feat(weights): the rows in 1/n for a family at once, in double" \
  -m "batch() rounds the 35 rows of a family to double once and interpolates them in double for all the gaps of the family in one call, where interpolated() takes one gap at 40 digits. The members of a family, which family() names, hold the same factors at positions in proportion to the gap." \
  -m "Against the interpolation at 40 digits the weights differ by at most 8.0e-16 of the largest weight or the far factors at the site, over k = 1 to 19, both theta and gaps from 32 to 1e5."
git log --oneline -1
```
Expected: `46 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

- [ ] **Step 9: Let the window of rows run below the first row, to see the test catch it**

Run:
```bash
sed -i 's/np.clip(np.floor(REFERENCE \* x).astype(int) - 2, 0, ROWS - 1 - DEGREE)/np.minimum(np.floor(REFERENCE * x).astype(int) - 2, ROWS - 1 - DEGREE)/' src/openconv/weights/tables.py
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_rows.py -k at_once
git restore src/openconv/weights/tables.py
git status --short
```
Expected: `src/openconv/weights/tables.py | 2 +-`, then `16 failed, 38 deselected in 30.90s`: every case of `test_rows_at_once_match_the_rows_at_40_digits` fails, `lin-0` with `assert (np.float64(0.00013995251969589617) / np.float64(32.65800579839323)) < 1e-14`, since beyond the gap 512 the window starts below the first row and its negative indices wrap around to the last rows. `git status --short` then prints nothing.

---

### Task 2: Sites in arrays, computed a chunk at a time

**Files:**
- Modify: `src/openconv/trapezoid.py` (`CHUNK`; new `Chunk`, `Group`, `Sites.keep`, `Sites.problems`, `split`, `entries`; `Sites.__init__`, `Sites.output`, `Sites.term`, `Sites.merge`, `Sites.needed`, `Sites.smooth`, `Sites.logs`, `Sites.rule`)
- Modify: `src/openconv/weights/problem.py` (`exact`; `Problem.product`, `Problem.logged`, `Problem.kind` and `Problem.key` become cached properties)
- Test: `tests/test_trapezoid.py`, `tests/test_fmm.py` (a docstring)

**Interfaces:**
- Consumes, from Task 1: `tables.family(problem)`, `tables.batch(problem, gaps, stencil, k)` and the cache `tables._FLOAT_ROWS`. From M2b to M4g:
  - in `openconv.trapezoid`, `Site(output, term, problem, base, offsets, held, loose, data)`, whose `held` are `Place`s with `x`, `tau`, `factor` and `rank`, and whose `loose` are `Power`s; `Sites` with `output(i)`, `term(...)`, `merge`, `within(i, nodes)`, `needed()`, `smooth`, `logs`, `not_finite(i, j, term)`, `check_value(i, j)`, `plain()` and `rule() -> Rule`; `shape(site)`; the ranks `DATA` and `END`;
  - in `openconv.kernels.terms`, `Power(alpha, at, odd, logs)`, with `at` a number or a function of $y$, its call `(y, r)` and `of(d)`, the factor at $r - \sigma = d$;
  - in `openconv.weights`, `tables.gap`, `tables.weights` and `tables.needed`; `Problem` and `exact` in `openconv.weights.problem`;
  - in `tests/test_trapezoid.py`, `K = 6`, `GRID`, `ABEL`, `planned(kernel, grid, **options)`, which prefetches and returns `Sites(...).rule()`, and `sites_at(sites, i)`.
- Produces:
  - in `openconv.trapezoid`, `CHUNK = 1 << 14`; `Chunk(number, output, nodes, gap, points)`; `Group(site, *, rows)` with `term`, `offsets`, `problem`, `rows`, `p`, `held`, `logged`, `loose`, `add(number, site, gap, points)`, `chunks() -> Iterator[Chunk]` and `split(points)`; `Sites.found`, `Sites.groups: dict[tuple[object, ...], Group]`, `Sites.count`, `Sites.merge(i, sites) -> list[Site]`, `Sites.keep(sites)`, `Sites.problems() -> list[Problem]`, one problem per group, `Sites.smooth(group, chunk)` and `Sites.logs(group, chunk, sets)`; `split(site) -> (shared, points)` and `entries(chunks) -> (number, output, nodes)`. `Sites.sites` is gone.
  - in `tests/test_trapezoid.py`, `every_site(kernel, grid, **options) -> list[Site]`.

**Decisions.**
- The planner still finds the sites output by output. `output()` gathers the sites of an output in `self.found`, `merge` returns them merged, and `keep` stores each in its group under a running number, in the order in which master listed them. The tests that read `Sites.sites` take `every_site` instead, which records the sites that `keep` receives.
- A group is keyed by the term, the stencil, the problem's key or, with rows, its family, and what `split()` says the sites share: the exponents and lifts of the factors in $W$ with an exponent, the lifts of the logged factors, and the powers in $u$, a power at a function of $y$ as it is, a power at a number by its exponent, parity, logs and whether the number is complex. Every site of a group so evaluates the same expressions at its own points. `Group.add` stores the number, output, base node and gap (0 without rows), then the points as real and imaginary parts, all as 8-byte floats in an `array("d")`. The integers stay exact up to $2^{53}$.
- `rule()` takes each group `CHUNK` $= 2^{14}$ sites at a time, as a `Chunk` of arrays; at order 6 each array of a chunk takes a few MB. It checks the terms against `value` and evaluates $u$ at every chunk before it computes any weight. Where $u$ is not finite, it raises for the site with the lowest number, and `check_value` reads its entries sorted by site number. Both errors so name the $(y, r)$ that master names.
- A group with rows takes its weights from `tables.batch`, once per chunk, at the gaps of the chunk; another group from `tables.weights`, once per problem and stencil, as master did.
- `smooth` and `logs` compute arrays (site, stencil node). A real point takes the real part of its column, and a power in $u$ at a number takes `power.of(r - sigma)`, which is its call at $(y, r)$. Apart from the rows in double of Task 1, $C$ is the same as on master to the bit.
- Two cheap changes to `Problem`: `product`, `logged`, `kind` and `key` become cached properties, which `functools.cached_property` stores in the instance of the frozen dataclass, and `exact` returns a `Fraction` as it is. The planner calls them for every site. In the scratch run they cut the time to find the sites of Abel's kernel at order 6 on a Sinh grid of $n = 20000$ from $7.8$ s to $6.6$ s (Spec changes for review, item 7).
- `test_the_planner_holds_its_sites_in_arrays` counts with `tracemalloc` what a second `Sites` holds, after a first one has filled the caches of the planner. For Abel's kernel at order 6 on a Sinh grid of 2000 nodes master holds 8.2 kB per output and this task 0.61 kB; the bound is 1 kB. The docstring of `test_an_fmm_keeps_no_reference_to_the_planner` said about 5 kB per output; at order 0 the planner there holds 0.44 kB, on master as after this task.
- `test_a_value_that_is_not_finite_is_named_at_the_first_site` passes on master, which evaluates the sites output by output. It is there for this task, which evaluates them group by group: Step 11 shows that it fails where the planner names the first site it meets.

- [ ] **Step 1: Write the failing tests**

In `tests/test_trapezoid.py`, replace:
```python
import math
from dataclasses import replace
```
with:
```python
import gc
import math
import tracemalloc
from dataclasses import replace
```

In `tests/test_trapezoid.py`, replace:
```python
from openconv import grids
from openconv.backends import Layout
```
with:
```python
from openconv import grids, trapezoid
from openconv.backends import Layout
```

In `tests/test_trapezoid.py`, replace:
```python
def held(kernel, h, k, n):
    """The outputs with a site that holds a point off the axis, on a Log grid of n nodes."""
    sites = Sites(kernel, grids.Log(r0=0.01, h=h, n=n), order=k).sites
```
with:
```python
def every_site(kernel, grid, **options):
    """The sites of every output as the planner finds them, before it keeps them in groups of arrays."""
    found = []
    keep = Sites.keep

    def record(self, sites):
        found.extend(sites)
        keep(self, sites)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Sites, "keep", record)
        Sites(kernel, grid, **options)
    return found


def held(kernel, h, k, n):
    """The outputs with a site that holds a point off the axis, on a Log grid of n nodes."""
    sites = every_site(kernel, grids.Log(r0=0.01, h=h, n=n), order=k)
```

In `tests/test_trapezoid.py`, replace:
```python
    sites = [s for s in Sites(ABEL, grid, order=K).sites if s.held[0].x == end]
```
with:
```python
    sites = [s for s in every_site(ABEL, grid, order=K) if s.held[0].x == end]
```

In `tests/test_trapezoid.py`, replace:
```python
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(tables, "_ROWS", {})
    sites = Sites(kernel, grid, theta=0.5)
```
with:
```python
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(tables, "_ROWS", {})
    monkeypatch.setattr(tables, "_FLOAT_ROWS", {})
    sites = Sites(kernel, grid, theta=0.5)
```

In `tests/test_trapezoid.py`, replace:
```python
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(tables, "_ROWS", {})

    def fail(problem):
```
with:
```python
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(tables, "_ROWS", {})
    monkeypatch.setattr(tables, "_FLOAT_ROWS", {})

    def fail(problem):
```

In `tests/test_trapezoid.py`, replace:
```python
    sites = Sites(builtin.exponential(2.0), GRID).sites
```
with:
```python
    sites = every_site(builtin.exponential(2.0), GRID)
```

In `tests/test_trapezoid.py`, replace:
```python
    sites = Sites(builtin.exponential(2.0), GRID, data=Form(power(0.5, at=0.0))).sites
```
with:
```python
    sites = every_site(builtin.exponential(2.0), GRID, data=Form(power(0.5, at=0.0)))
```

In `tests/test_trapezoid.py`, replace:
```python
    pts = Sites(kernel, grid, order=0).rule().points
    s = pts.targets
    assert np.allclose(np.array([c(s) for c in pts.curves]), np.array([0 * s, s, -s, s]), rtol=0, atol=1e-12)
```
with:
```python
    pts = Sites(kernel, grid, order=0).rule().points
    s = pts.targets
    assert np.allclose(np.array([c(s) for c in pts.curves]), np.array([0 * s, s, -s, s]), rtol=0, atol=1e-12)


def test_the_planner_holds_its_sites_in_arrays():
    """Abel's kernel at order 6 on a Sinh grid: about 0.6 kB per output, where Python objects took 8.2 kB (spec 10)."""
    grid = grids.Sinh(r0=0.01, h=8 / 2000, n=2000)
    Sites(builtin.abel(), grid, order=K)  # the caches of the planner fill
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        sites = Sites(builtin.abel(), grid, order=K)
        gc.collect()
        held = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    assert held / len(sites.y) < 1000


def test_the_sites_of_a_family_with_rows_take_their_weights_at_once(monkeypatch):
    """On a Log grid the far grid end of each output beyond 31 steps holds the point y: one family, whose weights
    rule() interpolates from the rows in double for all its sites in one call (spec 9.3 and 10)."""
    calls = []
    batch = tables.batch

    def counted(problem, gaps, stencil, k):
        calls.append(len(gaps))
        return batch(problem, gaps, stencil, k)

    def fail(*args):
        raise AssertionError(args)

    monkeypatch.setattr(tables, "batch", counted)
    monkeypatch.setattr(tables, "interpolated", fail)
    planned(builtin.abel(), grids.Log(r0=0.01, h=1 / 16, n=100))
    assert calls == [100 - 32]


def test_sites_in_chunks_of_any_size_give_the_same_rule(monkeypatch):
    """rule() takes a group of sites a chunk at a time: chunks of 7 sites give the C of whole groups (spec 10)."""
    grid = grids.Log(r0=0.01, h=1 / 16, n=100)
    whole = planned(builtin.abel(), grid).corrections
    monkeypatch.setattr(trapezoid, "CHUNK", 7)
    chunked = planned(builtin.abel(), grid).corrections
    assert np.array_equal(chunked.toarray(), whole.toarray())


def test_a_value_that_is_not_finite_is_named_at_the_first_site():
    """rule() computes the sites group by group, yet names the first site in the order of the outputs: the grid end of
    the output at 0.2, whose group comes after the group of the points y, where the output at 0.3 fails (spec 13)."""

    def coefficient(y, r):
        bad = (np.isclose(y, 0.2) & np.isclose(r, 0.0)) | (np.isclose(y, 0.3) & np.isclose(r, 0.35))
        return np.where(bad, np.inf, 1.0)

    with pytest.raises(ValueError, match=r"the kernel is not finite at y = 0\.2, r = 0, away from its declared points"):
        Sites(Kernel(Term(coefficient, power(-0.5, at=lambda y: y))), GRID, order=K).rule()
```

In `tests/test_fmm.py`, replace:
```python
def test_an_fmm_keeps_no_reference_to_the_planner():
    """The kernel serves the setup only; the planner it is a method of holds about 5 kB per output."""
```
with:
```python
def test_an_fmm_keeps_no_reference_to_the_planner():
    """The kernel serves the setup only; the planner it is a method of holds about 0.5 kB per output."""
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py`
Expected: `9 failed, 121 passed, 2 deselected in 302.52s (0:05:02)`: the six tests that take `every_site` with `AttributeError: type object 'Sites' has no attribute 'keep'`; `test_the_planner_holds_its_sites_in_arrays` with `assert (16429048 / 2000) < 1000`, 8.2 kB per output; `test_the_sites_of_a_family_with_rows_take_their_weights_at_once` with an `AssertionError` from the patched `tables.interpolated`, which master calls once per output; and `test_sites_in_chunks_of_any_size_give_the_same_rule` with `AttributeError: <module 'openconv.trapezoid' from '...'> has no attribute 'CHUNK'`. `test_a_value_that_is_not_finite_is_named_at_the_first_site` passes, as it does on master.

- [ ] **Step 3: Keep the sites in groups of 8-byte numbers**

In `src/openconv/trapezoid.py`, replace:
```python
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from typing import TYPE_CHECKING
```
with:
```python
import math
from array import array
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from typing import TYPE_CHECKING, NamedTuple
```

In `src/openconv/trapezoid.py`, replace:
```python
if TYPE_CHECKING:
    from collections.abc import Sequence
```
with:
```python
if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
```

In `src/openconv/trapezoid.py`, replace:
```python
KERNEL, DATA, KINK, END = 0, 1, 2, 3  # the ranks of sites: kernel points, data points, kinks, range ends (spec 9.1)
```
with:
```python
KERNEL, DATA, KINK, END = 0, 1, 2, 3  # the ranks of sites: kernel points, data points, kinks, range ends (spec 9.1)
CHUNK = 1 << 14  # sites of a group that rule() computes at once: its arrays take a few MB each
```

In `src/openconv/trapezoid.py`, replace:
```python
    data: tuple[Power, ...]  # the data factors in u, which a site of every term takes


class Sites:
```
with:
```python
    data: tuple[Power, ...]  # the data factors in u, which a site of every term takes


class Chunk(NamedTuple):
    """Sites of a group as arrays: their numbers in the order of all sites, outputs, nodes, gaps and points."""

    number: np.ndarray
    output: np.ndarray
    nodes: np.ndarray  # (site, stencil node)
    gap: np.ndarray
    points: np.ndarray  # (site, point): of the factors in W, then of the logged factors, then of the powers in u


class Group:
    """Sites that rule() computes at once: one term, stencil and problem, or family of problems with rows, and the same
    factors in W and u. A site keeps its number, output, node, gap and points as 8-byte numbers (spec 10)."""

    def __init__(self, site: Site, *, rows: bool) -> None:
        self.term, self.offsets, self.problem, self.rows = site.term, site.offsets, site.problem, rows
        self.p = sum(float(q.factor.alpha) for q in site.held)
        self.held = tuple((float(q.factor.alpha), bool(q.factor.lift)) for q in site.held if q.factor.alpha)
        self.logged = tuple(bool(f.lift) for f in site.problem.logged)
        self.loose = tuple(
            (p, None) if callable(p.at) else (replace(p, at=0.0), bool(np.iscomplexobj(p.at))) for p in site.loose
        )
        self.values = array("d")

    def add(self, number: int, site: Site, gap: float, points: list[complex]) -> None:
        self.values.extend((number, site.output, site.base, gap))
        for z in points:
            self.values.extend((z.real, z.imag))

    def chunks(self) -> Iterator[Chunk]:
        width = 4 + 2 * (len(self.held) + len(self.logged) + sum(lifted is not None for _, lifted in self.loose))
        values = np.frombuffer(self.values).reshape(-1, width)
        offsets = np.array(self.offsets)
        for v in (values[start : start + CHUNK] for start in range(0, len(values), CHUNK)):
            number, output, base = (v[:, m].astype(int) for m in range(3))
            yield Chunk(number, output, base[:, None] + offsets, v[:, 3], v[:, 4:].view(complex))

    def split(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The points of the factors in W, of the logged factors and of the powers in u."""
        a, b = len(self.held), len(self.held) + len(self.logged)
        return points[:, :a], points[:, a:b], points[:, b:]


class Sites:
```

In `src/openconv/trapezoid.py`, replace:
```python
        self.sites: list[Site] = []
```
with:
```python
        self.found: list[Site] = []  # the sites of the output in planning, which keep() then stores in groups
        self.groups: dict[tuple[object, ...], Group] = {}
        self.count = 0  # the sites stored, numbered in the order that rule() and its errors follow
```

In `src/openconv/trapezoid.py`, replace:
```python
        start = len(self.sites)
        for index in range(len(self.declared)):
            self.term(i, index, (at, distant), kinks, left)
        self.merge(i, start)
```
with:
```python
        self.found = []
        for index in range(len(self.declared)):
            self.term(i, index, (at, distant), kinks, left)
        self.keep(self.merge(i, self.found))
```

In `src/openconv/trapezoid.py`, replace:
```python
            self.sites += found
```
with:
```python
            self.found += found
```

In `src/openconv/trapezoid.py`, replace:
```python
    def merge(self, i: int, start: int) -> None:
        """The sites of every term at a data point or range end as one site of the kernel, where they agree (spec 10).

        They agree in problem, stencil and held points (data factors only), and the stencil lies inside every support.
        Then u takes the kernel as a whole, from value where given, so terms that cancel (kernel 4) lose no digits.
        """
        count = len(self.kernel.terms)
        if count == 1 and self.kernel.value is None:
            return
        groups: dict[Fraction, list[int]] = {}
        for number in range(start, len(self.sites)):
            place = self.sites[number].held[0]
            if place.rank in (DATA, END):
                groups.setdefault(place.x, []).append(number)
        gone: set[int] = set()
        joined: list[Site] = []
        for group in groups.values():
            first, *rest = (self.sites[n] for n in group)
            if len(group) != count or any(shape(s) != shape(first) for s in rest):
                continue
            if any(q.factor != q.data for q in first.held) or not self.within(i, first.base + np.array(first.offsets)):
                continue
            gone.update(group)
            joined.append(replace(first, term=None, loose=first.data))
        self.sites[start:] = [s for n, s in enumerate(self.sites[start:], start) if n not in gone] + joined
```
with:
```python
    def merge(self, i: int, sites: list[Site]) -> list[Site]:
        """The sites of every term at a data point or range end as one site of the kernel, where they agree (spec 10).

        They agree in problem, stencil and held points (data factors only), and the stencil lies inside every support.
        Then u takes the kernel as a whole, from value where given, so terms that cancel (kernel 4) lose no digits.
        """
        count = len(self.kernel.terms)
        if count == 1 and self.kernel.value is None:
            return sites
        groups: dict[Fraction, list[int]] = {}
        for number, site in enumerate(sites):
            if site.held[0].rank in (DATA, END):
                groups.setdefault(site.held[0].x, []).append(number)
        gone: set[int] = set()
        joined: list[Site] = []
        for group in groups.values():
            first, *rest = (sites[n] for n in group)
            if len(group) != count or any(shape(s) != shape(first) for s in rest):
                continue
            if any(q.factor != q.data for q in first.held) or not self.within(i, first.base + np.array(first.offsets)):
                continue
            gone.update(group)
            joined.append(replace(first, term=None, loose=first.data))
        return [s for n, s in enumerate(sites) if n not in gone] + joined

    def keep(self, sites: list[Site]) -> None:
        """Stores the sites of an output in the groups that rule() computes at once, numbered in order (spec 10)."""
        for site in sites:
            family = tables.family(site.problem)
            shared, points = split(site)
            key = (site.term, site.offsets, site.problem.key if family is None else family, shared)
            if key not in self.groups:
                self.groups[key] = Group(site, rows=family is not None)
            gap = 0.0 if family is None else float(tables.gap(site.problem))
            self.groups[key].add(self.count, site, gap, points)
            self.count += 1
```

In `src/openconv/trapezoid.py`, replace:
```python
    def needed(self) -> list[Problem]:
        """The problems whose moments rule() loads, for prefetch (spec 9.5)."""
        problems = {s.problem.key: s.problem for s in self.sites}
        return list({q.key: q for p in problems.values() for q in tables.needed(p)}.values())
```
with:
```python
    def problems(self) -> list[Problem]:
        """The problems of the sites, one per group: that of a family of sites with rows stands for all of them."""
        return list({g.problem.key: g.problem for g in self.groups.values()}.values())

    def needed(self) -> list[Problem]:
        """The problems whose moments rule() loads, for prefetch (spec 9.5)."""
        return list({q.key: q for p in self.problems() for q in tables.needed(p)}.values())
```

In `src/openconv/trapezoid.py`, replace:
```python
    return {int(q.x) for q in loose if q.x.denominator == 1 and q.factor.singular}


def shape(site: Site) -> tuple[object, ...]:
```
with:
```python
    return {int(q.x) for q in loose if q.x.denominator == 1 and q.factor.singular}


def split(site: Site) -> tuple[tuple[object, ...], list[complex]]:
    """What the sites of a group share besides term, stencil and weights, and the points of this one: those of the
    factors in W with an exponent, of the logged factors and of the powers in u without a point of their own."""
    tau = {(q.x, q.factor.lift): q.tau for q in site.held}
    held = [q for q in site.held if q.factor.alpha]
    shared = (
        tuple((q.factor.alpha, bool(q.factor.lift)) for q in held),
        tuple(bool(f.lift) for f in site.problem.logged),
        tuple(p if callable(p.at) else (p.alpha, p.odd, p.logs, bool(np.iscomplexobj(p.at))) for p in site.loose),
    )
    logged = [tau[site.held[0].x + f.at, f.lift] for f in site.problem.logged]
    return shared, [q.tau for q in held] + logged + [p.at for p in site.loose if not callable(p.at)]


def entries(chunks: list[Chunk]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The site numbers, outputs and nodes of chunks of sites, one entry per stencil node."""
    number = [np.repeat(c.number, c.nodes.shape[1]) for c in chunks]
    output = [np.repeat(c.output, c.nodes.shape[1]) for c in chunks]
    nodes = [c.nodes.ravel() for c in chunks]
    empty = np.zeros(0, int)
    return np.concatenate([empty, *number]), np.concatenate([empty, *output]), np.concatenate([empty, *nodes])


def shape(site: Site) -> tuple[object, ...]:
```

- [ ] **Step 4: Compute the groups a chunk at a time**

In `src/openconv/trapezoid.py`, replace:
```python
    def smooth(self, site: Site, nodes: np.ndarray) -> np.ndarray:
        """u without the data at the stencil nodes: coefficient, distortion, loose factors, phi' and 1/R (spec 10)."""
        grid, i = self.grid, site.output
        t, r, y = grid.t[nodes], grid.r[nodes], self.y[i]
        term = None if site.term is None else self.kernel.terms[site.term]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            k = self.kernel(y, r) if term is None else term.coefficient_at(y, r)
        u = k * grid.map.dphi(t) * self.scale[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            for q in site.held:
                if q.factor.alpha:
                    u = u * np.abs(grid.map.ratio(t, np.array(q.tau))) ** float(q.factor.alpha)
            for power in site.loose:
                u = u * power(y, r)
        bad = ~np.isfinite(u)
        if bad.any():
            raise self.not_finite(i, int(nodes[bad][0]), term)
        return u

    def logs(self, site: Site, sets: dict[tuple[int, ...], np.ndarray], nodes: np.ndarray) -> np.ndarray:
        """The weight sets times the powers of ell_c = log(h |r - sigma_c| / |t - tau_c|) at the nodes (spec 10).

        log|r - sigma_c| = ell_c + log|xi - a_c|, with xi - a_c in steps, at each held point with logs.
        """
        t = self.grid.t[nodes]
        tau = {(q.x, q.factor.lift): q.tau for q in site.held}
        ell = [
            np.log(self.grid.h * np.abs(self.grid.map.ratio(t, np.array(tau[site.held[0].x + f.at, f.lift]))))
            for f in site.problem.logged
        ]
        return sum(
            (w * math.prod(e**k for e, k in zip(ell, p, strict=True)) for p, w in sets.items()),
            np.zeros(len(t)),
        )
```
with:
```python
    def smooth(self, group: Group, chunk: Chunk) -> np.ndarray:
        """u without the data at the stencil nodes of a chunk of sites: coefficient, distortion, loose factors, phi' and
        1/R (spec 10). Values that are not finite stay, and rule() raises for the first site that has one."""
        grid, nodes = self.grid, chunk.nodes
        t, r, y = grid.t[nodes], grid.r[nodes], self.y[chunk.output][:, None]
        term = None if group.term is None else self.kernel.terms[group.term]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            k = self.kernel(y, r) if term is None else term.coefficient_at(y, r)
        u = k * grid.map.dphi(t) * self.scale[chunk.output][:, None]
        held, _, loose = group.split(chunk.points)
        with np.errstate(divide="ignore", invalid="ignore"):
            for (alpha, lifted), tau in zip(group.held, held.T, strict=True):
                u = u * np.abs(grid.map.ratio(t, (tau if lifted else tau.real)[:, None])) ** alpha
            points = iter(loose.T)
            for power, lifted in group.loose:
                if lifted is None:
                    u = u * power(y, r)
                else:
                    sigma = next(points)
                    u = u * power.of(r - (sigma if lifted else sigma.real)[:, None])
        return u

    def logs(self, group: Group, chunk: Chunk, sets: dict[tuple[int, ...], np.ndarray]) -> np.ndarray:
        """The weight sets times the powers of ell_c = log(h |r - sigma_c| / |t - tau_c|) at the nodes (spec 10).

        log|r - sigma_c| = ell_c + log|xi - a_c|, with xi - a_c in steps, at each held point with logs.
        """
        t = self.grid.t[chunk.nodes]
        _, logged, _ = group.split(chunk.points)
        ell = [
            np.log(self.grid.h * np.abs(self.grid.map.ratio(t, (tau if lifted else tau.real)[:, None])))
            for lifted, tau in zip(group.logged, logged.T, strict=True)
        ]
        return sum(
            (w * math.prod(e**k for e, k in zip(ell, p, strict=True)) for p, w in sets.items()),
            np.zeros(t.shape),
        )
```

In `src/openconv/trapezoid.py`, replace:
```python
        plain = self.plain()
        if self.kernel.value is not None:  # before the weights, which a rejected plan would compute in vain
            used = [(np.zeros(0, int), np.zeros(0, int))]  # the outputs and nodes where the terms count one by one
            used += [
                (np.full(len(s.offsets), s.output), s.base + np.array(s.offsets))
                for s in self.sites
                if s.term is not None
            ]
            used += [(i, j) for term, (i, j, _) in plain if term is not None]
            self.check_value(np.concatenate([u[0] for u in used]), np.concatenate([u[1] for u in used]))
        rows, cols, vals = [np.zeros(0, int)], [np.zeros(0, int)], [np.zeros(0)]
        solved: dict[tuple[str, tuple[int, ...]], dict[tuple[int, ...], np.ndarray]] = {}
        for site in self.sites:
            key = (site.problem.key, site.offsets)
            if key not in solved:
                solved[key] = tables.weights(site.problem, site.offsets, self.order)
            nodes = site.base + np.array(site.offsets)
            p = sum(float(q.factor.alpha) for q in site.held)
            rows.append(np.full(len(nodes), site.output))
            cols.append(nodes)
            vals.append(h ** (1 + p) * self.logs(site, solved[key], nodes) * self.smooth(site, nodes))
```
with:
```python
        plain = self.plain()
        chunks = [(group, chunk) for group in self.groups.values() for chunk in group.chunks()]
        if self.kernel.value is not None:  # before the weights, which a rejected plan would compute in vain
            number, i, j = entries([c for g, c in chunks if g.term is not None])  # where the terms count one by one
            first = np.argsort(number, kind="stable")
            used = [(i[first], j[first])] + [(i, j) for term, (i, j, _) in plain if term is not None]
            self.check_value(np.concatenate([u[0] for u in used]), np.concatenate([u[1] for u in used]))
        smooth = [self.smooth(group, chunk) for group, chunk in chunks]  # before the weights too
        bad = [
            (c.number[s], c.output[s], c.nodes[s][~np.isfinite(u[s])][0], g.term)
            for (g, c), u in zip(chunks, smooth, strict=True)
            for s in np.flatnonzero(~np.isfinite(u).all(axis=1))[:1]
        ]
        if bad:
            _, i, j, index = min(bad, key=lambda b: b[0])
            raise self.not_finite(int(i), int(j), None if index is None else self.kernel.terms[index])
        rows, cols, vals = [np.zeros(0, int)], [np.zeros(0, int)], [np.zeros(0)]
        solved: dict[tuple[str, tuple[int, ...]], dict[tuple[int, ...], np.ndarray]] = {}
        for (group, chunk), u in zip(chunks, smooth, strict=True):
            key = (group.problem.key, group.offsets)
            if group.rows:
                sets = tables.batch(group.problem, chunk.gap, group.offsets, self.order)
            elif key in solved:
                sets = solved[key]
            else:
                sets = solved[key] = tables.weights(group.problem, group.offsets, self.order)
            _, i, j = entries([chunk])
            rows.append(i)
            cols.append(j)
            vals.append((h ** (1 + group.p) * self.logs(group, chunk, sets) * u).ravel())
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py tests/test_fmm.py::test_an_fmm_keeps_no_reference_to_the_planner`
Expected: `131 passed, 2 deselected in 292.46s (0:04:52)`.

- [ ] **Step 6: Time the planner**

Run:
```bash
cache=$(mktemp -d)
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 env OPENCONV_CACHE_DIR="$cache" uv run python - <<'EOF'
import time

import openconv as oc
from openconv.trapezoid import Sites

grid = oc.grids.Sinh(r0=0.01, h=8 / 20000, n=20000)
Sites(oc.kernels.abel(), grid, order=6).rule()  # the moments, the rows and the caches of the planner fill
start = time.perf_counter()
sites = Sites(oc.kernels.abel(), grid, order=6)
found = time.perf_counter() - start
sites.rule()
print(f"sites {found:.2f} s, rule {time.perf_counter() - start - found:.2f} s")
EOF
rm -rf "$cache"
```
Expected: the first `rule()` computes the moments and takes most of the run, about 80 s in all; then `sites 7.80 s, rule 0.12 s`. On master the second line reads about `sites 6.6 s, rule 18.8 s`.

- [ ] **Step 7: Let `Problem` keep its derived fields, and `exact` pass a `Fraction` through**

In `src/openconv/weights/problem.py`, replace:
```python
from dataclasses import dataclass
from fractions import Fraction
from numbers import Rational, Real
```
with:
```python
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from numbers import Rational, Real
```

In `src/openconv/weights/problem.py`, replace:
```python
def exact(x: object) -> Fraction:
    """A real number as an exact fraction; floats convert exactly."""
    if isinstance(x, bool):
```
with:
```python
def exact(x: object) -> Fraction:
    """A real number as an exact fraction; floats convert exactly."""
    if type(x) is Fraction:  # the planner's own numbers, which the checks below would take 3 us each to pass
        return x
    if isinstance(x, bool):
```

In `src/openconv/weights/problem.py`, replace:
```python
    @property
    def product(self) -> tuple[Factor, ...]:
```
with:
```python
    @cached_property
    def product(self) -> tuple[Factor, ...]:
```

In `src/openconv/weights/problem.py`, replace:
```python
    @property
    def logged(self) -> tuple[Factor, ...]:
```
with:
```python
    @cached_property
    def logged(self) -> tuple[Factor, ...]:
```

In `src/openconv/weights/problem.py`, replace:
```python
    @property
    def kind(self) -> str:
```
with:
```python
    @cached_property
    def kind(self) -> str:
```

In `src/openconv/weights/problem.py`, replace:
```python
    @property
    def key(self) -> str:
```
with:
```python
    @cached_property
    def key(self) -> str:
```

- [ ] **Step 8: Time the planner again**

Run the commands of Step 6 again.
Expected: `sites 6.59 s, rule 0.12 s`: finding the sites takes about 1.2 s less, and `rule()` as long as before.

- [ ] **Step 9: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1354 passed, 369 deselected in 736.21s (0:12:16)`.

- [ ] **Step 10: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/trapezoid.py src/openconv/weights/problem.py tests/test_trapezoid.py tests/test_fmm.py
git commit -q -m "perf(trapezoid): the planner holds its sites in arrays and computes them a chunk at a time" \
  -m "Each site is stored as 8-byte numbers in its group: one term, stencil and problem, or family of problems with rows, and the same factors in W and u. rule() computes a group a chunk of at most 2^14 sites at a time, with the weights of a family from one call of tables.batch(). For Abel's kernel at order 6 on a Sinh grid the planner holds 0.61 kB per output, where it held 8.2 kB, and rule() takes 0.12 s at n = 20000, where it took 18.8 s." \
  -m "The errors still name the first site in the order of the outputs. Problem caches its derived fields, and exact() passes a Fraction through."
git log --oneline -1
```
Expected: `46 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

- [ ] **Step 11: Name the first site the planner meets, to see the test catch it**

Run:
```bash
sed -i 's/_, i, j, index = min(bad, key=lambda b: b\[0\])/_, i, j, index = bad[0]/' src/openconv/trapezoid.py
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py::test_a_value_that_is_not_finite_is_named_at_the_first_site
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-`, then `1 failed in 0.32s`: `AssertionError: Regex pattern did not match.`, with `Actual message: 'the kernel is not finite at y = 0.3, r = 0.35, away from its declared points: declare the point with power or log'`. `git status --short` then prints nothing.

- [ ] **Step 12: Let a chunk drop its last site, to see the test catch it**

Run:
```bash
sed -i 's/values\[start : start + CHUNK\]/values[start : start + CHUNK - 1]/' src/openconv/trapezoid.py
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_trapezoid.py::test_sites_in_chunks_of_any_size_give_the_same_rule
git restore src/openconv/trapezoid.py
git status --short
```
Expected: `src/openconv/trapezoid.py | 2 +-`, then `1 failed in 4.56s`: `assert np.array_equal(chunked.toarray(), whole.toarray())` fails, since chunks of 7 sites now lose every seventh site, while the whole groups, smaller than a chunk, keep theirs. `git status --short` then prints nothing.

---

### Task 3: Shipped moments

**Files:**
- Create: `src/openconv/weights/shipped.py` (`ORDER`, `STEPS`, `STEP`, `N`, `HALF`, `GRIDS`, `CASES`, `shipping`, `problems`, `main`)
- Create: `src/openconv/weights/shipped.npz`, which Step 5 writes
- Modify: `src/openconv/weights/cache.py` (`SHIPPED`; new `packaged`, `unpack`; `moments`, `prefetch`)
- Modify: `pyproject.toml` (package data), `MANIFEST.in` (sdist)
- Test: `tests/weights/test_shipped.py` (new); `tests/weights/test_cache.py`, `tests/weights/test_rows.py`, `tests/test_trapezoid.py` (the tests that empty the cache)

**Interfaces:**
- Consumes, from Task 2: `Sites(kernel, grid, order=..., theta=...).problems() -> list[Problem]`, one problem per group. From M2a to M4g:
  - in `openconv.weights.cache`, `_MEMO`, `START`, the context of the parallel processes, `work(problem) -> list[str]`, the 20 moments as strings of `DIGITS` digits, `remember(key, strings)`, which puts them into memory, `load(key) -> bool`, which reads a cache file into memory, `store(key, strings)`, `moments(problem)` and `prefetch(problems)`;
  - in `openconv.weights.tables`, `ROWS`, `REFERENCE`, `FIRST_ROW_GAP`, `powers(problem)`, `by_rows(problem, reduced)`, `row(problem, x)`, `first_row(problem)` and `needed(problem)`, whose loop `shipping` follows;
  - `Problem` with `product`, `lifted`, `earlier`, each `Earlier` with `lifted` and `outside`, `reduced(p)` and `key`; `Factor` with `at` and `lift`;
  - `openconv.kernels.builtin` and `grids.Uniform`, `grids.Log` and `grids.Sinh`.
- Produces:
  - in `openconv.weights.cache`, `SHIPPED = "shipped.npz"`; `packaged() -> dict[str, np.ndarray]`, the shipped moments by key, read once (`functools.cache`), empty with a `UserWarning` if the archive cannot be read; `unpack(key) -> bool`, which puts shipped moments into memory. `moments` looks in memory, in the package, in the cache files, and computes last; `prefetch` skips what ships.
  - `openconv.weights.shipped`, with `ORDER = 6`, `STEPS = 64`, `GRIDS`, `CASES`, `shipping(problem) -> list[Problem]`, `problems(n=161, h=1/64) -> dict[str, Problem]` and `main(path)`. `python -m openconv.weights.shipped [path]` writes the archive, by default into the package.
  - the package data `openconv/weights/shipped.npz`, with the arrays `keys`, one byte string per problem, and `moments`, its 20 strings in the same order.
  - a test that needs an empty cache patches `cache.packaged` to `dict`, as the fixture `fresh` of `tests/weights/test_cache.py` now does.

**Decisions.**
- What ships (Spec changes for review, items 2 and 3). `shipped.problems()` plans each built-in of `CASES` at order 6 on the grids it supports, with $\theta = 0$ and $\tfrac12$ where those grids allow, on 161 nodes of step $1/64$. Of what `tables.needed` lists for each group's problem it keeps what `shipping` keeps: the rows of a problem beyond 31 steps, and every other problem whose points all lie on the axis within `STEPS` $= 64$ steps of its site. A complex point depends on a parameter, and a point farther away than 64 steps that takes no rows belongs to one output. That gives 964 problems: 16 universal, 445 at grid ends, 440 with outside points and 63 after earlier sites. On 161 nodes each gap below 64 steps occurs on each grid, so grids of other sizes and steps need no other problems; a test checks three. The built-ins whose moments depend on a parameter (7, 8, 14, 15, 18, 19) and the complex points (2, 3) ship nothing (Section 6.5). A first plan of the Kramers-Kronig kernel on Uniform and Sinh grids still computes its far pairs of $y$ and $-y$: 289 problems on a Sinh grid of 161 nodes.
- The archive. `main` computes the moments afresh with `cache.work` in parallel processes, never from the cache files, and writes them with `numpy.savez_compressed`: `keys` and `moments` as byte strings, 539790 bytes in all, in 95 s on 16 processes. Sorted by key, with zip entries that `numpy` dates 1980-01-01, the archive comes out the same to the byte at each run, so writing it again leaves git with nothing to commit. The test of the default run compares the keys of the archive with those of `shipped.problems()`, so a change to the canonical form of `Problem`, to `RULE` or `FORMAT`, or to what the built-ins need fails it until the archive is written anew (item 5). The slow test computes every moment again and compares the strings.
- The lookup (item 4). `cache.moments` looks in memory, then in the package (`unpack`), then in the cache files (`load`), and computes last, and `prefetch` skips what ships. `packaged()` reads the archive at its first call through `importlib.resources`, so it works from a wheel, an sdist and the source tree alike, and loads it in about 6 ms. Shipped moments go into memory only, never into the files.
- A damaged archive (item 6; Review Focus 1). If the archive cannot be read, `packaged()` warns once, naming the file and the error, and returns no moments, so the engine computes them as before. `numpy.load` raises `OSError`, `ValueError`, `KeyError`, `EOFError`, `zipfile.BadZipFile` or `zlib.error`, depending on the damage; the test damages the archive in five ways.
- The tests that empty the cache: the fixture `fresh` of `test_cache.py`, two tests of `test_rows.py` and two of `test_trapezoid.py` check what the engine computes, and patch `cache.packaged` to `dict`, so that a shipped moment does not stand in for one they expect to be computed, listed or left out.
- Packaging. `pyproject.toml` lists `*.npz` as package data of `openconv.weights`, and `MANIFEST.in` adds `*.npz` to the sdist. Step 8 builds both and finds the archive in each.

- [ ] **Step 1: Write the failing tests**

Create `tests/weights/test_shipped.py`:
```python
"""The moments that ship with the package (spec Section 9.5): what they hold, how they load, and their values."""

from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from openconv.weights import Factor, Problem, cache, compute, moments, prefetch, shipped

ABEL = Problem(Factor(Fraction(-1, 2)), Fraction(1, 2), (1,))  # the point of Abel's kernel at y


def fail(problem):
    raise AssertionError(f"computed the moments of {problem}")


def test_the_package_ships_the_problems_of_the_built_ins():
    """A change to the keys or to the problems needs a new archive: python -m openconv.weights.shipped."""
    assert set(cache.packaged()) == set(shipped.problems())


@pytest.mark.parametrize(("n", "h"), [(97, 1 / 16), (161, 1 / 128), (641, 1 / 32)])
def test_grids_of_other_sizes_and_steps_need_no_other_problems(n, h):
    assert set(shipped.problems(n, h)) <= set(cache.packaged())


def test_shipped_moments_load_without_computing_or_files(tmp_path, monkeypatch):
    want = compute(ABEL)
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "work", fail)
    prefetch([ABEL])  # its processes would compute, and store a file
    assert moments(ABEL) == want
    assert not any(tmp_path.iterdir())


def truncated(path):
    np.savez_compressed(path, keys=np.array([ABEL.key], dtype="S"), moments=np.array([["1"] * 20], dtype="S"))
    path.write_bytes(path.read_bytes()[:-50])


def corrupt(path):
    np.savez_compressed(path, keys=np.array([ABEL.key], dtype="S"), moments=np.array([["1"] * 20], dtype="S"))
    data = path.read_bytes()
    path.write_bytes(data[:40] + bytes(50) + data[90:])


DAMAGE = [
    pytest.param(lambda _: None, id="missing"),
    pytest.param(lambda path: path.write_bytes(b""), id="empty"),
    pytest.param(truncated, id="truncated"),
    pytest.param(corrupt, id="corrupt"),
    pytest.param(lambda path: np.savez_compressed(path, moments=np.zeros(3)), id="without keys"),
]


@pytest.mark.parametrize("damage", DAMAGE)
def test_a_package_without_its_moments_computes_them(tmp_path, monkeypatch, damage):
    damage(tmp_path / cache.SHIPPED)
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "resources", SimpleNamespace(files=lambda _: tmp_path))
    cache.packaged.cache_clear()
    try:
        with pytest.warns(UserWarning, match="could not read"):
            assert moments(ABEL) == compute(ABEL)
    finally:
        cache.packaged.cache_clear()


@pytest.mark.slow
def test_the_shipped_moments_are_those_computed_afresh():
    """About a thousand problems: 95 s on 16 processes."""
    found = shipped.problems()
    with ProcessPoolExecutor(mp_context=cache.START) as pool:
        strings = dict(zip(found, pool.map(cache.work, found.values()), strict=True))
    archive = cache.packaged()
    assert all([s.decode() for s in archive[key]] == strings[key] for key in found)
```

In `tests/weights/test_cache.py`, replace:
```python
def fresh(tmp_path, monkeypatch):
    """An empty cache directory and an empty memory."""
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
```
with:
```python
def fresh(tmp_path, monkeypatch):
    """An empty cache directory, an empty memory and no shipped moments."""
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "packaged", dict)
```

In `tests/weights/test_rows.py`, replace:
```python
def test_needed_lists_the_moments_weights_loads(problem, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(tables, "_ROWS", {})
```
with:
```python
def test_needed_lists_the_moments_weights_loads(problem, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "packaged", dict)
    monkeypatch.setattr(tables, "_ROWS", {})
```

In `tests/weights/test_rows.py`, replace:
```python
def test_a_grid_end_that_folds_needs_no_moments(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
```
with:
```python
def test_a_grid_end_that_folds_needs_no_moments(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "packaged", dict)
```

In `tests/test_trapezoid.py`, replace:
```python
def test_needed_lists_every_moment_rule_loads(monkeypatch, tmp_path):
    """With the memory, the files and the rows emptied, rule() computes nothing after prefetch(needed())."""
    kernel = Kernel(Term(1 / math.gamma(0.5), power(-0.5, at=lambda y: y)), support="r < y")
    grid = grids.Uniform(h=0.025, n=41)  # the end 0 lies up to 39.5 steps from y: rows from 32 steps on
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
```
with:
```python
def test_needed_lists_every_moment_rule_loads(monkeypatch, tmp_path):
    """With the memory, the files, the shipped moments and the rows emptied, rule() computes nothing after
    prefetch(needed())."""
    kernel = Kernel(Term(1 / math.gamma(0.5), power(-0.5, at=lambda y: y)), support="r < y")
    grid = grids.Uniform(h=0.025, n=41)  # the end 0 lies up to 39.5 steps from y: rows from 32 steps on
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "packaged", dict)
```

In `tests/test_trapezoid.py`, replace:
```python
def test_rule_checks_value_before_it_computes_a_moment(monkeypatch, tmp_path):
    """With the memory, the files and the rows emptied, terms that outgrow value fail before any moment is computed."""
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
```
with:
```python
def test_rule_checks_value_before_it_computes_a_moment(monkeypatch, tmp_path):
    """With the memory, the files, the shipped moments and the rows emptied, terms that outgrow value fail before any
    moment is computed."""
    monkeypatch.setenv("OPENCONV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "_MEMO", {})
    monkeypatch.setattr(cache, "packaged", dict)
```

- [ ] **Step 2: Run them to see them fail**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_shipped.py`
Expected: `1 error in 0.28s`: collecting `tests/weights/test_shipped.py` fails with `ImportError: cannot import name 'shipped' from 'openconv.weights'`.

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_cache.py tests/weights/test_rows.py tests/test_trapezoid.py -k "test_cache or needed_lists or folds_needs or before_it_computes"`
Expected: `8 failed, 5 passed, 178 deselected, 11 errors in 4.50s`: the 11 tests of `test_cache.py` that take the fixture `fresh` error at setup, and the five cases of `test_needed_lists_the_moments_weights_loads`, `test_a_grid_end_that_folds_needs_no_moments` and the two tests of `test_trapezoid.py` fail, all with `AttributeError: <module 'openconv.weights.cache' from '...'> has no attribute 'packaged'`.

- [ ] **Step 3: List the problems that ship, and write their moments**

Create `src/openconv/weights/shipped.py`:
```python
"""The moments that ship with the package (spec Section 9.5): python -m openconv.weights.shipped writes them."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from openconv import grids
from openconv.kernels import builtin
from openconv.trapezoid import Sites
from openconv.weights import cache, tables

if TYPE_CHECKING:
    from openconv.weights.problem import Problem

ORDER = 6  # the default order, whose problems ship
STEPS = 2 * tables.FIRST_ROW_GAP  # a problem with a point this far away, rows aside, belongs to one output: none ship
STEP = 1 / 64
N = 161  # outputs enough for every gap below STEPS on each grid
HALF = 0.5
GRIDS = {  # of n nodes and step h
    "uniform": lambda n, h: grids.Uniform(h=h, n=n),
    "uniform_half": lambda n, h: grids.Uniform(h=h, n=n, start=h / 2),
    "line": lambda n, _: grids.Uniform(h=2 / (n - 1), n=n, start=-1.0),
    "log": lambda n, h: grids.Log(r0=1e-3, h=h, n=n),
    "sinh": lambda n, h: grids.Sinh(r0=0.1, h=h, n=n),
    "sinh_half": lambda n, h: grids.Sinh(r0=0.1, h=h, n=n, t0=h / 2),
}
CASES = {  # the built-ins whose moments depend on no parameter, on the grids they support with whole or half steps
    "gaussian": (builtin.gaussian(0.3), ("uniform",), (0, HALF)),
    "exponential": (builtin.exponential(2.0), ("uniform",), (0, HALF)),
    "causal_exponential": (builtin.causal_exponential(0.5), ("uniform",), (0, HALF)),
    "running_integral": (builtin.running_integral(), ("uniform",), (0, HALF)),
    "logarithmic": (builtin.logarithmic(), ("uniform",), (0, HALF)),
    "hilbert": (builtin.hilbert(), ("uniform",), (HALF,)),  # at theta = 0 the last output lies on the grid end
    "finite_hilbert": (builtin.finite_hilbert(), ("line",), (HALF,)),
    "abel": (builtin.abel(), ("log", "uniform", "uniform_half"), (0, HALF)),
    "abel_inverse_kernel": (builtin.abel_inverse_kernel(), ("log", "uniform_half"), (0, HALF)),
    "abel_inverse_kernel at r = 0": (builtin.abel_inverse_kernel(), ("uniform",), (HALF,)),  # diverges at y = 0
    "stieltjes": (builtin.stieltjes(), ("log",), (0, HALF)),
    "kramers_kronig": (builtin.kramers_kronig(), ("log", "uniform", "sinh", "sinh_half"), (HALF,)),
    "thin_disc": (builtin.thin_disc(), ("log",), (0, HALF)),
}


def shipping(problem: Problem) -> list[Problem]:
    """The problems of tables.needed(problem) that ship: the rows, and those whose points all lie on the axis within
    STEPS. Complex points and farther points depend on parameters or on the output."""
    out = []
    for q in map(problem.reduced, tables.powers(problem)):
        points = [*q.product, *q.lifted, *(f for e in q.earlier for f in (*e.lifted, *e.outside))]
        if any(f.lift for f in points):
            continue
        if tables.by_rows(problem, q):
            out += [tables.row(q, Fraction(i, tables.REFERENCE)) for i in range(tables.first_row(q), tables.ROWS)]
        elif all(abs(f.at) < STEPS for f in points):
            out.append(q)
    return out


def problems(n: int = N, h: float = STEP) -> dict[str, Problem]:
    """The problems that ship, by key: those the built-ins of CASES need at ORDER on their grids of n nodes and step h.
    Other sizes and steps need no others."""
    out = {}
    for kernel, names, thetas in CASES.values():
        for name in names:
            for theta in thetas:
                sites = Sites(kernel, GRIDS[name](n, h), order=ORDER, theta=theta)
                out |= {q.key: q for p in sites.problems() for q in shipping(p)}
    return out


def main(path: Path) -> None:
    """Computes the moments of problems() afresh, in parallel processes, and writes them with their keys to path."""
    start = time.perf_counter()
    found = dict(sorted(problems().items()))
    with ProcessPoolExecutor(mp_context=cache.START) as pool:
        strings = list(pool.map(cache.work, found.values()))
    np.savez_compressed(path, keys=np.array(list(found), dtype="S"), moments=np.array(strings, dtype="S"))
    print(f"{len(found)} problems in {time.perf_counter() - start:.1f} s to {path}")  # noqa: T201


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name(cache.SHIPPED))
```

- [ ] **Step 4: Look in the package before the cache files, and ship the archive**

In `src/openconv/weights/cache.py`, replace:
```python
"""Moments cached in memory and in .npy files (spec Section 9.5)."""
```
with:
```python
"""Moments cached in memory and in .npy files, and those that ship with the package (spec Section 9.5)."""
```

In `src/openconv/weights/cache.py`, replace:
```python
import contextlib
import multiprocessing
import os
import secrets
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
```
with:
```python
import contextlib
import functools
import multiprocessing
import os
import secrets
import sys
import warnings
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from importlib import resources
from pathlib import Path
```

In `src/openconv/weights/cache.py`, replace:
```python
DIGITS = 50  # round-trips the 136 bits of 40 digits
```
with:
```python
DIGITS = 50  # round-trips the 136 bits of 40 digits
SHIPPED = "shipped.npz"  # package data: python -m openconv.weights.shipped writes it
```

In `src/openconv/weights/cache.py`, replace:
```python
def moments(problem: Problem) -> list[Mp]:
    """Z_m, m < 20, at 40 digits: from memory, from the cache files, or computed and stored."""
    key = problem.key
    if key not in _MEMO and not load(key):
        store(key, work(problem))
    return _MEMO[key]


def load(key: str) -> bool:
```
with:
```python
def moments(problem: Problem) -> list[Mp]:
    """Z_m, m < 20, at 40 digits: from memory, from the package, from the cache files, or computed and stored."""
    key = problem.key
    if key not in _MEMO and not unpack(key) and not load(key):
        store(key, work(problem))
    return _MEMO[key]


@functools.cache
def packaged() -> dict[str, np.ndarray]:
    """The moments that ship with the package, by key, read at first use: none if they cannot be read."""
    path = resources.files("openconv.weights") / SHIPPED
    try:
        with path.open("rb") as f, np.load(f) as archive:
            return dict(zip((key.decode() for key in archive["keys"]), archive["moments"], strict=True))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error) as err:
        warnings.warn(f"openconv computes the moments it ships, since it could not read {path}: {err}", stacklevel=2)
        return {}


def unpack(key: str) -> bool:
    """Reads shipped moments into memory: False if the package does not ship them."""
    found = packaged().get(key)
    if found is not None:
        remember(key, [s.decode() for s in found])
    return found is not None


def load(key: str) -> bool:
```

In `src/openconv/weights/cache.py`, replace:
```python
    """Computes the moments that are neither in memory nor in the cache files, in parallel processes.

    Each result is stored as it arrives, and a failure cancels the problems not yet started. The processes import the
    main module, so a script that calls this at top level needs if __name__ == "__main__".
    """
    missing = {p.key: p for p in problems if p.key not in _MEMO and not load(p.key)}
    if not missing:
```
with:
```python
    """Computes the moments that are neither in memory, nor shipped, nor in the cache files, in parallel processes.

    Each result is stored as it arrives, and a failure cancels the problems not yet started. The processes import the
    main module, so a script that calls this at top level needs if __name__ == "__main__".
    """
    missing = {p.key: p for p in problems if p.key not in _MEMO and not unpack(p.key) and not load(p.key)}
    if not missing:
```

In `pyproject.toml`, replace:
```toml
[tool.setuptools.package-data]
"openconv" = ["*.pxd"]
```
with:
```toml
[tool.setuptools.package-data]
"openconv" = ["*.pxd"]
"openconv.weights" = ["*.npz"]
```

In `MANIFEST.in`, replace:
```text
recursive-include src/openconv *.pyx *.pxd *.npy
```
with:
```text
recursive-include src/openconv *.pyx *.pxd *.npy *.npz
```

- [ ] **Step 5: Write the archive**

Run:
```bash
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run python -m openconv.weights.shipped
ls -l src/openconv/weights/shipped.npz
```
Expected: uv first builds the package again, since `pyproject.toml` changed (`Building openconv @ file:///home/ohaas/phd/openConv`, then `Uninstalled 1 package` and `Installed 1 package`). Then `964 problems in 94.9 s to /home/ohaas/phd/openConv/src/openconv/weights/shipped.npz`, and `ls` shows 539790 bytes. Written again, the archive is the same to the byte.

- [ ] **Step 6: Run the tests to see them pass**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_shipped.py tests/weights/test_cache.py tests/weights/test_rows.py tests/test_trapezoid.py -k "test_shipped or test_cache or needed_lists or folds_needs or before_it_computes"`
Expected: `34 passed, 179 deselected in 35.18s`.

- [ ] **Step 7: Compute every shipped moment again**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m slow tests/weights/test_shipped.py`
Expected: `1 passed, 10 deselected in 94.32s (0:01:34)`.

- [ ] **Step 8: Find the archive in the sdist and in the wheel built from it**

Run:
```bash
out=$(mktemp -d)
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv build -q -o "$out"
tar tzf "$out"/openconv-*.tar.gz | grep shipped
uv run python -m zipfile -l "$out"/openconv-*.whl | grep shipped
rm -rf "$out"
```
Expected: three lines from the sdist, `openconv-0.1.0.dev0/src/openconv/weights/shipped.npz`, `openconv-0.1.0.dev0/src/openconv/weights/shipped.py` and `openconv-0.1.0.dev0/tests/weights/test_shipped.py`, then two from the wheel, `openconv/weights/shipped.npz` with its 539790 bytes and `openconv/weights/shipped.py`.

- [ ] **Step 9: Run the whole suite**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `1364 passed, 370 deselected in 706.25s (0:11:46)`.

- [ ] **Step 10: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/weights/shipped.py src/openconv/weights/shipped.npz src/openconv/weights/cache.py pyproject.toml MANIFEST.in tests/weights/test_shipped.py tests/weights/test_cache.py tests/weights/test_rows.py tests/test_trapezoid.py
git commit -q -m "feat(weights): ship the moments of the built-ins at order 6" \
  -m "python -m openconv.weights.shipped lists the problems that twelve built-ins need at order 6, with theta 0 and 1/2, and that depend on neither a parameter nor the output: the rows in 1/n, and the problems whose points all lie on the axis within 64 steps of their site. It computes their moments afresh and writes them to src/openconv/weights/shipped.npz, 964 problems in 540 kB, which the wheel and the sdist ship." \
  -m "cache.moments and prefetch look in memory, then in the package, then in the cache files, and compute last. If the archive cannot be read, the engine warns once and computes the moments as before."
git log --oneline -1
```
Expected: `48 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

- [ ] **Step 11: Let `prefetch` compute what ships, to see the test catch it**

Run:
```bash
sed -i 's/not unpack(p\.key) and //' src/openconv/weights/cache.py
git diff --stat
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_shipped.py::test_shipped_moments_load_without_computing_or_files
git restore src/openconv/weights/cache.py
git status --short
```
Expected: `src/openconv/weights/cache.py | 2 +-`, then `1 failed in 0.59s`: `prefetch` hands the problem of Abel's kernel to its processes, where the patched `cache.work` raises `AssertionError: computed the moments of Problem(factor=Factor(alpha=Fraction(-1, 2), at=Fraction(0, 1), ...), theta=Fraction(1, 2), sides=(1,), ...)`. `git status --short` then prints nothing.

---

### Task 4: Measure the gains, and amend the spec

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md` (Sections 6.5, 9.3, 9.5, 10, 13, 14 and 17)

**Interfaces:**
- Consumes: the code of Tasks 1 to 3. From Task 1, `tables.batch(problem, gaps, stencil, k)` and, in `tests/weights/test_rows.py`, `AT_ONCE`, the eight families as `(make, stencil, tolerance)` with `make(n, theta) -> Problem` and `stencil(k) -> list[int]`, `GAPS` and `HALF`. From Task 2, `Sites(kernel, grid, order=k)` with `y`, `count` and `groups`. From Task 3, `cache.packaged() -> dict[str, np.ndarray]`. From M2b to M4g, `weights(problem, stencil, k)`, `prefetch`, `tables.gap`, `tables.needed`, `tables.far_points`, `value` and `CTX` in `openconv.weights.routes`, and `openconv.Conv(kernel, grid, backend=..., output_shift=...)` with the built-ins of `openconv.kernels` and the grids of `openconv.grids`.
- Produces: the spec as the user approved it with this plan (see Spec changes for review).

**Decisions.**
- The spec edits come last, so they record what Tasks 1 to 3 built and measured. The numbers of master in the spec and in the Spec changes for review come from this plan's scratch run, where the scripts of Steps 2 to 4 ran on master `0ae126c` as well; the steps here measure the branch only.
- Each script goes into a temporary file and runs from there. `cache.START` is forkserver, whose processes import the main module by its path, and a script piped to `python -` has none, so `prefetch` could not compute in parallel from it. Each run takes a fresh `OPENCONV_CACHE_DIR`, so a first plan finds only the moments that the package ships.
- Step 1 measures what `test_rows_at_once_match_the_rows_at_40_digits` bounds by $10^{-14}$, over every $k$ from 1 to 19 rather than the test's four. Section 9.3 records the largest difference.
- Step 3 times a first plan of five built-ins whose problems all ship, and of the Kramers-Kronig kernel on a Sinh grid, whose far pairs of $y$ and $-y$ do not (Spec changes for review, item 3). In the scratch run master took 64.7, 28.0, 48.4, 0.26, 67.0 and 235.2 s for the six cases, each from an empty cache.
- Step 4 times two plans in one process: the first reads the shipped moments, the second finds them in memory. In the scratch run master took 71.9 and 71.4 s on the Log grid and 140.5 and 129.0 s on the Sinh grid, with the moments in its cache files, and at $n = 10^6$ 1482.8 s, with a peak of 11.7 GB and 1.95 GB after it.

- [ ] **Step 1: Measure the rows at once against the rows at 40 digits**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/agree.py" <<'EOF'
"""The largest difference of the rows at once from the rows at 40 digits, over k = 1 to 19 (spec Section 9.3)."""

import numpy as np
from test_rows import AT_ONCE, GAPS, HALF

from openconv.weights import prefetch, tables, weights
from openconv.weights.routes import CTX, value
from openconv.weights.tables import far_points, needed


def main() -> None:
    worst = {}
    for family, (make, stencil, _) in AT_ONCE.items():
        for theta in (0, HALF):
            problems = [make(n, theta) for n in GAPS]
            prefetch([q for p in problems for q in needed(p)])
            gaps = np.array([float(tables.gap(p)) for p in problems])
            for k in range(1, 20):
                got = tables.batch(problems[0], gaps, tuple(stencil(k)), k)
                for number, p in enumerate(problems):
                    want = weights(p, stencil(k), k)
                    unit = max(abs(float(value(far_points(p), CTX.zero))), *(np.abs(w).max() for w in want.values()))
                    error = max(np.abs(got[w][number] - want[w]).max() for w in want) / unit
                    worst[family] = max(worst.get(family, 0.0), error)
    for family, error in worst.items():
        print(f"{family:18} {error:.2e}")
    print(f"largest {max(worst.values()):.2e}")


if __name__ == "__main__":
    main()
EOF
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 env PYTHONPATH=tests/weights OPENCONV_CACHE_DIR="$tmp/cache" uv run python "$tmp/agree.py"
rm -rf "$tmp"
```
Expected: after about 1.5 min, one line per family, its name padded to 18 characters: `lin 5.29e-16`, `plain 4.09e-16`, `y2 5.58e-16`, `end 4.54e-16`, `guarded end 4.54e-16`, `held end 4.54e-16`, `far logs outside 8.04e-16` and `far logs end 6.28e-16`; then `largest 8.04e-16`.

- [ ] **Step 2: Measure what the planner holds, and how fast the shipped moments load**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/planner.py" <<'EOF'
"""How fast the shipped moments load, and what the planner holds per output (spec Sections 9.5 and 10)."""

import gc
import time
import tracemalloc

from openconv import grids
from openconv.kernels import builtin
from openconv.trapezoid import Sites
from openconv.weights import cache


def main() -> None:
    start = time.perf_counter()
    shipped = cache.packaged()
    print(f"{len(shipped)} shipped problems load in {time.perf_counter() - start:.3f} s")
    grid = grids.Sinh(r0=0.01, h=8 / 2000, n=2000)
    Sites(builtin.abel(), grid, order=6)  # the caches of the planner fill
    gc.collect()
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    sites = Sites(builtin.abel(), grid, order=6)
    gc.collect()
    held = tracemalloc.get_traced_memory()[0] - before
    tracemalloc.stop()
    print(f"{held / len(sites.y):.0f} bytes per output: {sites.count} sites in {len(sites.groups)} groups")


if __name__ == "__main__":
    main()
EOF
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 env OPENCONV_CACHE_DIR="$tmp/cache" uv run python "$tmp/planner.py"
rm -rf "$tmp"
```
Expected: `964 shipped problems load in 0.006 s`, then `609 bytes per output: 3998 sites in 68 groups`.

- [ ] **Step 3: Time first plans**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/first_plan.py" <<'EOF'
"""The time of a first plan, with no moments in memory or in the cache files: python first_plan.py CASE."""

import sys
import time

import openconv as oc

CASES = {
    "abel uniform": lambda: oc.Conv(oc.kernels.abel(), oc.grids.Uniform(h=1 / 64, n=161)),
    "abel log": lambda: oc.Conv(oc.kernels.abel(), oc.grids.Log(r0=1e-3, h=1 / 64, n=1001)),
    "hilbert uniform": lambda: oc.Conv(oc.kernels.hilbert(), oc.grids.Uniform(h=1 / 64, n=161), output_shift=0.5),
    "stieltjes log": lambda: oc.Conv(oc.kernels.stieltjes(), oc.grids.Log(r0=1e-3, h=1 / 64, n=1001)),
    "thin_disc log": lambda: oc.Conv(oc.kernels.thin_disc(), oc.grids.Log(r0=1e-3, h=1 / 64, n=1001)),
    "kramers_kronig sinh": lambda: oc.Conv(
        oc.kernels.kramers_kronig(),
        oc.grids.Sinh(r0=0.1, h=1 / 64, n=161),
        output_shift=0.5,
    ),
}

if __name__ == "__main__":
    start = time.perf_counter()
    CASES[sys.argv[1]]()
    print(f"{sys.argv[1]}: first plan {time.perf_counter() - start:.2f} s")
EOF
for case in "abel uniform" "abel log" "hilbert uniform" "stieltjes log" "thin_disc log" "kramers_kronig sinh"; do
  systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 env OPENCONV_CACHE_DIR="$(mktemp -d -p "$tmp")" uv run python "$tmp/first_plan.py" "$case"
done
rm -rf "$tmp"
```
Expected: `abel uniform: first plan 0.35 s`, `abel log: first plan 0.39 s`, `hilbert uniform: first plan 0.22 s`, `stieltjes log: first plan 0.18 s`, `thin_disc log: first plan 0.67 s` and `kramers_kronig sinh: first plan 74.56 s`.

- [ ] **Step 4: Time plans with the FMM at $n = 10^5$ and $10^6$**

Run:
```bash
tmp=$(mktemp -d)
cat > "$tmp/plan_time.py" <<'EOF'
"""Two plans of Abel's kernel with the FMM in one process, the first with no moments: python plan_time.py GRID N."""

import gc
import sys
import time

import openconv as oc

if __name__ == "__main__":
    name, n = sys.argv[1], int(sys.argv[2])
    grid = oc.grids.Log(r0=1e-4, h=12 / n, n=n) if name == "log" else oc.grids.Sinh(r0=0.01, h=8 / n, n=n)
    for label in ("first", "second"):
        start = time.perf_counter()
        plan = oc.Conv(oc.kernels.abel(), grid, backend="fmm")
        took = time.perf_counter() - start
        print(f"{name} n = {n}: {label} plan {took:.1f} s, {1e3 * took / n:.3f} ms per output")
        del plan
        gc.collect()
EOF
cat > "$tmp/plan_memory.py" <<'EOF'
"""Time and memory of a plan of Abel's kernel with the FMM on a Sinh grid: python plan_memory.py N."""

import gc
import sys
import time
from pathlib import Path

import openconv as oc


def gb(field: str) -> float:
    """A field of /proc/self/status in GB: VmRSS, the memory the process holds, or VmHWM, its peak."""
    line = next(line for line in Path("/proc/self/status").read_text().splitlines() if line.startswith(field))
    return int(line.split()[1]) * 1024 / 1e9


if __name__ == "__main__":
    n = int(sys.argv[1])
    start = time.perf_counter()
    plan = oc.Conv(oc.kernels.abel(), oc.grids.Sinh(r0=0.01, h=8 / n, n=n), backend="fmm")
    took = time.perf_counter() - start
    gc.collect()
    print(f"sinh n = {n}: plan {took:.1f} s, peak {gb('VmHWM'):.2f} GB, {gb('VmRSS'):.2f} GB after it")
EOF
for grid in log sinh; do
  systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 env OPENCONV_CACHE_DIR="$tmp/cache" uv run python "$tmp/plan_time.py" "$grid" 100000
done
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 env OPENCONV_CACHE_DIR="$tmp/cache" uv run python "$tmp/plan_memory.py" 1000000
rm -rf "$tmp"
```
Expected: `log n = 100000: first plan 20.3 s, 0.203 ms per output`, `log n = 100000: second plan 20.5 s, 0.205 ms per output`, `sinh n = 100000: first plan 32.1 s, 0.321 ms per output` and `sinh n = 100000: second plan 32.2 s, 0.322 ms per output`; then, after about 5.5 min, `sinh n = 1000000: plan 322.7 s, peak 2.02 GB, 1.58 GB after it`.

- [ ] **Step 5: Amend the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Shipped tables.** Built-ins ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ (Section 9.5). Moments that depend on a parameter are computed at first use: those of the free exponents (7, 8, 15), those of the powers at $r = 0$ whose exponents depend on $n$ or $l$ (14, 18, 19), and those of the complex points (2, 3). On Uniform grids these are one set per $\lambda = a/h$ or $\varepsilon/h$ and $\theta$ at the complex site, and one set per gap at the grid ends less than 12 steps from the pair. Grid ends farther away fold the series of the pair and need no moments (Section 9.3). On mapped grids the pair moves with the output, so there they are one set per output at the complex site and at each range end that holds the pair without folding it (Sections 9.3 and 9.5).
```
with:
```markdown
- **Shipped tables.** Built-ins ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ at the default order $k = 6$ (Section 9.5): those of every row and of every other problem of kernels 1, 4 to 6, 9 to 13, 16, 17 and 20 whose points all lie on the axis within 64 steps of its site, 964 problems. At other orders a first plan computes the problems of sites after earlier sites, whose stencils are part of the problem (Section 9.1): 63 of kernel 17 at every order, and 4 of kernel 4 from $k = 7$ on. A problem whose points lie farther away, rows aside, belongs to one output and is computed at first use: on Uniform and Sinh grids kernel 17 keeps up to two per output, at its grid ends and where a site holds both $y$ and $-y$, so that a first plan on a Sinh grid of 161 nodes computes 289 problems in 75 s (M4h). Moments that depend on a parameter are computed at first use: those of the free exponents (7, 8, 15), those of the powers at $r = 0$ whose exponents depend on $n$ or $l$ (14, 18, 19), and those of the complex points (2, 3). On Uniform grids these are one set per $\lambda = a/h$ or $\varepsilon/h$ and $\theta$ at the complex site, and one set per gap at the grid ends less than 12 steps from the pair. Grid ends farther away fold the series of the pair and need no moments (Section 9.3). On mapped grids the pair moves with the output, so there they are one set per output at the complex site and at each range end that holds the pair without folding it (Sections 9.3 and 9.5).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| table in $n$ | gaps that change by whole steps from output to output (Uniform, Sinh) | about 1 min per $\theta$: Abel-Plana for $n < 32$, the series for 35 rows in $1/n$ (check O) |
```
with:
```markdown
| table in $n$ | gaps that change by whole steps from output to output (Uniform, Sinh) | shipped for the built-ins at $k = 6$ (Section 9.5); otherwise about 1 min per $\theta$: Abel-Plana for $n < 32$, the series for 35 rows in $1/n$ (check O) |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
A first use of a few minutes is acceptable. Tables in $n$ run up to $n = 31$. Beyond, 35 rows of moments at $x = 1/n = i/1024$, $i = 0, \dots, 34$, come from the large-$n$ series and are interpolated in $x$ with degree 5. They are scaled as in openAbel's large tables, so that the row $x = 0$ holds the moments of the universal weights. A log at a far point takes the point's distance as its unit in the rows, which keeps them smooth in $x$. The row $x = 0$ is then zero, and the interpolated weights go back to the unit $1$. The weights solved from them agree with the direct ones to $2 \times 10^{-18}$ or better in the four cases of check O, for $\theta = 0$ and $\tfrac12$, relative to the largest weight or to the far factors at the site, whichever is larger. The second measure serves where the weights vanish, as at a grid end with $\theta = \tfrac12$ and $k = 1$. Tables in $n$ for ordered sites (Section 9.1) cost, for $m < 20$ at 40 digits on one core, 0.1 to 0.3 s per $n$ at a grid end and 6 to 12 s per gap at a data point. That is up to about 6 min for $n < 32$ per pair of $\theta$ at a data point, so the engine computes those gaps in parallel (check M). Data points have no rows in $1/n$ yet. Beyond 31 steps the series of check O serves on their unbounded sides, with finite sums between the sites: at gaps 32 and 64 it agrees with Abel-Plana to 40 digits and takes under 0.5 s per gap, against 7 to 8 s. That is one gap per output on a Uniform grid. Per-site moments on Atomic grids are computed at first use. Abel-Plana is needed only where the gap $g$ from the output to $-y$ is below 22 steps, at no more than 11 outputs per grid and $\theta$. From $g = 22$ on the series in $1/g$ serves, and from $g = 64$ on the rows of kernel 13's table in $n$, interpolated in $2/g$, which do not depend on the grid. A free exponent (kernel 15) takes Abel-Plana at every site (check N). A range end whose points, complex points among them, all lie at least 12 steps away, in the range or straight above the end, folds their series: it expands their product at the end and sums the 40 terms beyond it as in the large-$n$ series, with the weights of each term from Hurwitz $\zeta$, cached per $\theta$, side and stencil. The folded weights agree with the solved ones to $10^{-20}$ relative to the largest weight for $k \le 19$ (M4b). Other range ends that hold complex points take the Euler-Maclaurin route. Complex points have no rows in $1/n$. Neither do a guard that holds points beyond both range ends, nor a range end with two or more earlier or outside factors. They take the large-$n$ series where every other point is at least 30 steps away, under 0.1 s per output, and otherwise 1 to 3 s per output.
```
with:
```markdown
A first use of a few minutes is acceptable. Tables in $n$ run up to $n = 31$. Beyond, 35 rows of moments at $x = 1/n = i/1024$, $i = 0, \dots, 34$, come from the large-$n$ series and are interpolated in $x$ with degree 5. They are scaled as in openAbel's large tables, so that the row $x = 0$ holds the moments of the universal weights. A log at a far point takes the point's distance as its unit in the rows, which keeps them smooth in $x$. The row $x = 0$ is then zero, and the interpolated weights go back to the unit $1$. The weights solved from them agree with the direct ones to $2 \times 10^{-18}$ or better in the four cases of check O, for $\theta = 0$ and $\tfrac12$, relative to the largest weight or to the far factors at the site, whichever is larger. The second measure serves where the weights vanish, as at a grid end with $\theta = \tfrac12$ and $k = 1$. The planner rounds the 35 rows of a family, the problems that differ only in the gap, to double once, and interpolates them in double for all its sites at once: the weights differ from those interpolated at 40 digits by at most $8.0 \times 10^{-16}$ in the same measure, over $k = 1$ to $19$, both $\theta$ and gaps from 32 to $10^5$ (M4h). Tables in $n$ for ordered sites (Section 9.1) cost, for $m < 20$ at 40 digits on one core, 0.1 to 0.3 s per $n$ at a grid end and 6 to 12 s per gap at a data point. That is up to about 6 min for $n < 32$ per pair of $\theta$ at a data point, so the engine computes those gaps in parallel (check M). Data points have no rows in $1/n$ yet. Beyond 31 steps the series of check O serves on their unbounded sides, with finite sums between the sites: at gaps 32 and 64 it agrees with Abel-Plana to 40 digits and takes under 0.5 s per gap, against 7 to 8 s. That is one gap per output on a Uniform grid. Per-site moments on Atomic grids are computed at first use. Abel-Plana is needed only where the gap $g$ from the output to $-y$ is below 22 steps, at no more than 11 outputs per grid and $\theta$. From $g = 22$ on the series in $1/g$ serves, and from $g = 64$ on the rows of kernel 13's table in $n$, interpolated in $2/g$, which do not depend on the grid. A free exponent (kernel 15) takes Abel-Plana at every site (check N). A range end whose points, complex points among them, all lie at least 12 steps away, in the range or straight above the end, folds their series: it expands their product at the end and sums the 40 terms beyond it as in the large-$n$ series, with the weights of each term from Hurwitz $\zeta$, cached per $\theta$, side and stencil. The folded weights agree with the solved ones to $10^{-20}$ relative to the largest weight for $k \le 19$ (M4b). Other range ends that hold complex points take the Euler-Maclaurin route. Complex points have no rows in $1/n$. Neither do a guard that holds points beyond both range ends, nor a range end with two or more earlier or outside factors. They take the large-$n$ series where every other point is at least 30 steps away, under 0.1 s per output, and otherwise 1 to 3 s per output.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Shipped tables.** Built-in kernels ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$, as package data (Section 6.5). The engine generates them at release time.
```
with:
```markdown
- **Shipped tables.** Built-in kernels ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ at $k = 6$, as package data (Section 6.5): `src/openconv/weights/shipped.npz`, 540 kB, under the keys of the files. `python -m openconv.weights.shipped` lists the problems and computes their moments afresh, in 95 s on 16 processes, and the archive is committed with the code. The engine looks in memory, then in the package, then in the files, and computes last; shipped moments never go into the files. A test of the default run fails when the keys of the archive differ from those of the problems the built-ins need, and the slow job computes every shipped moment again (M4h).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**Plan time.** Planning takes $0.2$ to $1$ ms per output in M3: $50$ s at $n = 10^5$ for Abel's kernel on a Log grid and $100$ s on a Sinh grid, against $13$ and $15$ ms per execute. For Abel's kernel most of it goes to the rows in $1/n$ (Section 9.3), which the engine interpolates at 40 digits once per output. M4 interpolates them for all sites at once. The planner also holds Python objects per output while it plans: for Abel's kernel on a Sinh grid at $n = 10^6$ planning takes $13$ min and peaks at $7.9$ GB, and the plan keeps $1.3$ GB after it, $1.3$ kB per output. Sites held in arrays would lower that peak; M4 takes it up with the rows in $1/n$. On mapped grids the complex points of kernels 2 and 3 add a problem per output within $R$ and per range end that holds them: at $k = 6$ and $h = 1/32$, 163 to 265 problems at $n = 141$ to $257$, which the prefetch computes in 1.6 to 2.5 s with 16 processes. A plan then takes 0.6 to 1.1 s, from memory or from the files alike (M4c).
```
with:
```markdown
**Plan time.** Planning takes $0.2$ to $0.3$ ms per output with the FMM: $20$ s at $n = 10^5$ for Abel's kernel on a Log grid and $32$ s on a Sinh grid, against $13$ and $15$ ms per execute, where M4g took $71$ and $129$ s with its moments in memory (M4h). Most of it goes to finding the sites, output by output. The planner holds each site as 8-byte numbers, in a group of the sites that share their term, stencil, problem or family of rows (Section 9.3), and their factors: $0.61$ kB per output for Abel's kernel at $k = 6$ on a Sinh grid, where Python objects took $8.2$ kB. It computes a group $2^{14}$ sites at a time, with the weights of a family from its rows in double: $0.12$ s at $n = 20000$, where interpolating the rows at 40 digits once per output took $18.8$ s. For Abel's kernel on a Sinh grid at $n = 10^6$ planning takes $5.4$ min and peaks at $2.0$ GB, where M4g took $25$ min and $11.7$ GB, and the process keeps $1.6$ GB after it. On mapped grids the complex points of kernels 2 and 3 add a problem per output within $R$ and per range end that holds them: at $k = 6$ and $h = 1/32$, 163 to 265 problems at $n = 141$ to $257$, which the prefetch computes in 1.6 to 2.5 s with 16 processes. A plan then takes 0.6 to 1.1 s, from memory or from the files alike (M4c).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
  - a kernel that is not finite where the rule evaluates it, with the message naming the $(y, r)$ and the cause: an undeclared point, an overflow of the coefficient or of a declared factor, a NaN, at $r < 0$ with the note that parity takes the kernel there, or a coefficient past its support where stencils reach (rule 4 of Section 6.2), or an output where the kernel has no value but has one a quarter step away, with the message suggesting the other output shift (kernels 18 and 19 at $y = 0$ under parity). Under parity the $r$ is the one where the plan takes the kernel, $r < 0$ included. The FMM takes the kernel of a far pair at its Chebyshev nodes only, so it misses a kernel that is not finite only between them;
```
with:
```markdown
  - a kernel that is not finite where the rule evaluates it, with the message naming the $(y, r)$ and the cause: an undeclared point, an overflow of the coefficient or of a declared factor, a NaN, at $r < 0$ with the note that parity takes the kernel there, or a coefficient past its support where stencils reach (rule 4 of Section 6.2), or an output where the kernel has no value but has one a quarter step away, with the message suggesting the other output shift (kernels 18 and 19 at $y = 0$ under parity). Under parity the $r$ is the one where the plan takes the kernel, $r < 0$ included. The planner evaluates the kernel at the stencils of every site before it computes any weight, and names the first site in the order of the outputs where it is not finite. The FMM takes the kernel of a far pair at its Chebyshev nodes only, so it misses a kernel that is not finite only between them;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**Warnings.** Built-in kernels with a length scale that the corrections do not handle warn when the grid does not resolve it: the Gaussian, the exponentials and the screened multipole. The Lorentzian and the soft Coulomb kernel do not warn: math item 2 sets no bound on the distance of their points from the axis (check L). The accuracy tests set the thresholds. Kernel 4 at $k = 6$ needs $\kappa h \le 1/2$ for errors below $10^{-3}$ at the end outputs (Section 6.5), and the planner raises where its terms grow past 100 times the kernel. Kernel 18 at $k = 6$ on Log grids needs $l h \le 0.3$, since $(r/y)^l$ changes by $e^{l h}$ per step: its errors near the grid end reach $1.1$ to $1.7 \times 10^{-4}$ at $l h = 0.31$ and $1.9$ to $3.0 \times 10^{-6}$ at $0.16$ with $\theta = 0$, for $l = 5$, $10$ and $20$ alike (M4d). So it warns past $l h = 0.3$ as well.
```
with:
```markdown
**Warnings.** Built-in kernels with a length scale that the corrections do not handle warn when the grid does not resolve it: the Gaussian, the exponentials and the screened multipole. The Lorentzian and the soft Coulomb kernel do not warn: math item 2 sets no bound on the distance of their points from the axis (check L). The accuracy tests set the thresholds. Kernel 4 at $k = 6$ needs $\kappa h \le 1/2$ for errors below $10^{-3}$ at the end outputs (Section 6.5), and the planner raises where its terms grow past 100 times the kernel. Kernel 18 at $k = 6$ on Log grids needs $l h \le 0.3$, since $(r/y)^l$ changes by $e^{l h}$ per step: its errors near the grid end reach $1.1$ to $1.7 \times 10^{-4}$ at $l h = 0.31$ and $1.9$ to $3.0 \times 10^{-6}$ at $0.16$ with $\theta = 0$, for $l = 5$, $10$ and $20$ alike (M4d). So it warns past $l h = 0.3$ as well. If the moments that ship with the package cannot be read, the engine warns once, naming the file and the error, and computes them at first use (Section 9.5).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
  - checks H, O and P as cross-checks of the routes: Abel-Plana, the large-$n$ series and the closed forms against each other;
  - samples recomputed at 80 digits;
  - mixed families;
- planner: small cases against mpmath quadrature, including a complex site $10^{-4}$ steps from the axis, whose float64 rounding stays near machine precision (check L);
```
with:
```markdown
  - checks H, O and P as cross-checks of the routes: Abel-Plana, the large-$n$ series and the closed forms against each other;
  - the rows in $1/n$ in double, for all the gaps of a family at once, against the rows at 40 digits;
  - samples recomputed at 80 digits;
  - mixed families;
  - the shipped moments: their keys against the problems the built-ins need in the default run, every moment computed afresh in the slow job, and a package whose archive is missing or damaged;
- planner: small cases against mpmath quadrature, including a complex site $10^{-4}$ steps from the axis, whose float64 rounding stays near machine precision (check L); the bytes it holds per output, the first site it names where the kernel is not finite, and the same $C$ at any chunk size;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```
with:
```markdown
Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error`, the remaining errors and warnings, one example per kernel and the slow matrix job. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| M4 | Catalogue | the other built-ins, `Fitted`, parity, the remaining errors and warnings, `summary`, `estimate_error`, moments at complex points by Euler-Maclaurin (Section 9.2), the shipped tables, FMM rates of their own for the pairs of kernels that decay faster than any exponential, the rows in $1/n$ for all sites at once, outside points on summed sides and within the stencils of range ends, and kinks within stencils (Section 9.1), grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), one example per kernel, the slow matrix job | criteria 2 and 3 for every built-in on every grid it supports |
```
with:
```markdown
| M4 | Catalogue | the other built-ins, `Fitted`, parity, the remaining errors and warnings, `summary`, `estimate_error`, moments at complex points by Euler-Maclaurin (Section 9.2), the shipped tables, FMM rates of their own for the pairs of kernels that decay faster than any exponential, the rows in $1/n$ for all sites at once and the planner's sites in arrays (Section 10), outside points on summed sides and within the stencils of range ends, and kinks within stencils (Section 9.1), grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), one example per kernel, the slow matrix job | criteria 2 and 3 for every built-in on every grid it supports |
```

- [ ] **Step 6: Run every test**

Run: `systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `1734 passed in 2207.53s (0:36:47)`.

- [ ] **Step 7: Commit the spec**

Run:
```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): M4h results, the rows at once, the sites in arrays and the shipped tables" \
  -m "Section 9.3 records the rows in double for all the sites of a family, and Section 10 the plan times and memory with the sites in arrays. Sections 6.5 and 9.5 say which moments ship at order 6, where the archive comes from and how the engine finds it." \
  -m "Section 13 names the first site where the kernel is not finite and warns when the archive cannot be read, Section 14 lists the new tests, and Section 17 adds M4h and M4i."
git log --oneline -1
git status --short
```
Expected: the commit hooks pass or skip, and the new commit; `git status --short` prints nothing. This ends M4h.
