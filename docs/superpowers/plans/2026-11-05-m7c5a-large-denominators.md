# M7c5a: Large Denominators in the Compiled Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The first plan of M7c5 (design Section 9): points off the lattice and output shifts that do not snap plan in the core wherever their ratios fit int64, and every ratio that leaves int64 stops the core (design 6.3).

**Architecture:** Task 1 makes the int64 ratios of the core report every overflow. A flag per thread is set by `q_norm` when a result leaves int64, and by the comparisons and roundings when they meet a ratio that already left. `run` fails with "a number past int64" after an output that set it, so the core can drop its limit of 1000 on the denominator of a point off the lattice. Task 2 removes the row "an output shift that does not snap" from `core.reason`. Task 3 times the new plans and updates the documents.

**Tech Stack:** Python 3.14 and 3.14t, Cython 3.3.0, NumPy, SciPy, mpmath, setuptools, uv, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (the design), Sections 6.3, 6.8, 6.10, 7, 8 and 9 (M7c); the core spec `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Section 10 (steps 5 to 7). The behavior reference is `src/openconv/trapezoid.py` (`positions`, `:354-383`, `exact_shift`, `:2071-2076`).

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. Facts probed on an experimental build of `be6a496` whose `positions` fails only where `at.d == 0`:
- The gates: `positions` fails "a point off the lattice" where `at.d == 0 or at.d > C_DENOMINATOR` (`_core/sites.pyx:620`), and `core.reason` has the row `(lambda: exact_shift(theta)[0].denominator > DENOMINATOR, "an output shift that does not snap")` (`core.py:52`). `C_DENOMINATOR` stays in use for the weight class "per site" (`sites.pyx:2319`), as `DENOMINATOR` in Python's `classes`.
- With the limit lifted, the sites, canons, offsets, rows, records, left points, plain nodes and void nodes of the core equal those of the Python planner (`same_sites`) for kernel 12 on grids from 0.3/64 (n = 24 and 60), for data and result forms with points at 0.3 and 0.33 (kernels 6, 9 and 12, orders 2, 4 and 6, n = 40), and for output shifts 1/1024 and 1/3 + 1e-9 (kernels 6, 9 and 12, and 6 with data at 0.3; n = 24, 60 and 200; orders 2 and 6). The executes agree within 7e-16 of the largest output.
- Output shift 0.123456789 is `Fraction` 0x1F9ADD3739635F/2^56: at n = 200 the core falls back with "a number past int64" (`good` in `positions`, at i + shift for i >= 128).
- Kernel 6 with data `power(0.5, at=0.0123 / 64)` on `U(h=1/64, n=60)`, order 2, shift 0.5: the core finds 21 groups, Python 37. At group 18 Python has a "boundary" problem with a factor at -9504511945753155443/576460752303423488 (numerator past int64) where the core has a "universal" one. A difference left int64 without a `good` check, and `q_cmp` compared its garbage. This plan is wrong whenever the store holds the records that its wrong keys name.
- Kernel 6 with the family `power(0.5, at=0.001 / 64)` on the same grid, order 6, shift 0.5: `singular_check` writes `nodes[m] + theta` past int64 into a key, and `buf_ratio` (`_core/keys.pxd:91-97`, used only by `sites.pyx`) raises the ValueError "a key holds ratios of int64 only", which `Conv` passes to the user. With data at 0.0123 or 0.001 steps, kernels 6 and 12 fall back with "a record the store lacks" on every plan, since their wrong keys name records no planner stores.
- `q_floor` and `q_ceil` divide by `d`: on `d == 0` they raise SIGFPE and kill the process. `q_cmp` on `d == 0` returns garbage. `q_of_double` returns `d == 0` for a value that is not finite (`P.reach` of an infinite reach, guarded at `:944`) or whose `n` or `d` passes int64; callers check that themselves (`positions`, `analyse`).
- A double's `Fraction` is dyadic: `n < 2^53`, `d = 2^k`. `q_of_double` fails for k > 62, so a point closer than about 2^-9 steps to node 0 of the lattice, and farther than SNAP = 1e-12 from it, has no ratio: kernel 12 on `U(h=1/64, n=60, start=1e-4/64)` puts -y at -2e-4 steps at output 0.

Tests and scripts run throttled and in a memory cap, because the machine is shared and a hook blocks `nice -n`. Define these in each shell that runs them:

```bash
P2='systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 choom -n 1000 -- timeout 1800 nice --adjustment=19 taskset -c 8-15,24-31'
P4='systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
P6='systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 choom -n 1000 -- timeout 7200 nice --adjustment=19 taskset -c 8-15,24-31'
WS=/home/ohaas/phd/openConv/.superpowers/sdd/2026-11-05-m7c5a-large-denominators
```

`P2` is for probes and single test files, `P4` for the slow runs and `tests/test_core.py` with `-n 4`, `P6` for the default suite with `-n 4`. `uv run` rebuilds the extensions where a `.pyx` or `.pxd` file changed; never run it while a pytest runs in the background. Rebuild with `timeout 900 uv run python -c "import openconv._core.kernel, openconv._core.dense, openconv._core.fmm, openconv._core.sites, openconv._core.assemble"` and run tests with `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest ...`.

**Terms.** Core plan, Python plan, Fallback and agree as in the M7b2 plan. Off the lattice: a point whose position in steps is not within its window of a multiple of 1/lattice, so `positions` holds `Fraction(x)`. Past int64: a ratio whose numerator or denominator does not fit int64, marked `d == 0`.

## Global Constraints

- Python (core spec 16): Python 3.14 only, compiled for 3.14 and 3.14t; every module under `src/openconv/_core/` stays free-threading compatible and keeps no module-level mutable state shared between threads (design 6.10).
- Design 6.3: a ratio that leaves int64 stops the core, and the Python planner plans that whole plan with Fractions.
- Design 6.8 and 6.9: a plan is planned by one planner. Where the core cannot plan, it raises `Fallback`, and the whole plan goes to the Python planner, which raises or warns itself. The core never warns.
- Design 5: no Python object per output, pair, node or term inside the core's loops, and those loops run in `with nogil:` blocks.
- Keys: the canon and every record key the core writes are byte for byte those of the Python planner, so both planners read one record.
- No FFT anywhere; it is never a fast path.
- Release: no upload to PyPI, no GitHub release, no tag; the version stays `0.1.0.dev0`.
- Tooling: ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check`, `ty check src tests` and `mkdocs build --strict`. pytest runs with `-m 'not slow' --strict-markers` and turns every unexpected `UserWarning` into an error. Each `.pyx` keeps its `.pyi` stub in step.
- Commit guard: a hook checks each `git commit` against the lines the branch adds in `*.py` and `*.md` files: no comment sentence over 25 words, no comment block of three or more lines, no docstring of more than 3 non-blank lines, no comments in test files other than `# noqa`, no en or em dashes. The tests hook blocks the first commit of a test change; where its finding is a false positive, run the identical command again.
- Git: the branch `m7c5a-large-denominators` from an up-to-date master (after M7c4b), commits as the tasks say, no attribution lines. No task pushes.

## Review Focus

1. **A ratio that leaves int64 at a later output** (Task 1): the core falls back with "a number past int64" and never plans from a ratio past int64, whichever function made it. Tests: `test_a_ratio_past_int64_within_an_output_stops_the_core` and `test_an_output_shift_past_int64_at_later_outputs_leaves_the_core`.
2. **A plan after such a fallback, in the same thread** (Task 1): `run` clears the flag first, so the next plan is a core plan. Test: `test_a_plan_after_a_ratio_past_int64_plans_in_the_core` (it passes on master and guards the clearing).
3. **Two plans at once in two threads, one past int64** (Task 1): the flag is `_Thread_local`, so the other plan stays a core plan. No test forces the interleaving; the reviewer checks the storage class.
4. **The weight class "per site" of a factor whose position has a large denominator** (Task 1): its records are those of the Python planner. Tests: the "12+off" cases of the sites and agreement tests.
5. **A point closer than 2^-9 steps to node 0** (Task 1): it still falls back with "a point off the lattice", never crashes. Test: `test_the_core_leaves_a_point_off_the_lattice_to_python` on the grid from 1e-4/64.

## Spec changes for review

1. **Every ratio past int64 stops the core** (Task 1, design 6.3): a flag per thread, set where a ratio leaves int64 or a ratio that left meets a comparison or rounding, checked after each output.
2. **Points off the lattice and output shifts that do not snap plan in the core** (Tasks 1 and 2, design 7): where their ratios fit int64.

---

### Task 1: Ratios past int64 stop the core, and points off the lattice plan in it

**Files:**
- Modify: `src/openconv/_core/ratio.pxd` (the C block and its declarations)
- Modify: `src/openconv/_core/keys.pxd:91-97` (`buf_ratio`)
- Modify: `src/openconv/_core/sites.pyx:339-340` (`fail`), `:590-631` (`positions`), `:2644-2648` (`run`), the `cimport` of `openconv._core.ratio` (`:20-33`)
- Test: `tests/test_core.py`

**Interfaces:**
- Produces: in `ratio.pxd`, `void q_mark() noexcept nogil` (sets this thread's flag), `void q_clear() noexcept nogil` (clears it) and `int q_overflowed() noexcept nogil` (returns 1 if a ratio left int64 in this thread since the last call or `q_clear`, and clears the flag). `run` fails with "a number past int64" after an output that set the flag, and `fail` names that reason in place of its own where the flag is set.

- [ ] **Step 1: Write the failing tests**

In `tests/test_core.py`:
- Add `"12+off": (K.abel, {"data": oc.Form(oc.power(1, at=0.3))})` to `DATA`, so `FAST_DATA`, `DATA_PLANS` and `SLOW_DATA` take it.
- Add `("12+off", 0.5, 60, 1 / 64)` to the parameters of `test_a_data_or_result_form_plans_in_the_core`.
- Change the grid of `test_the_core_leaves_a_point_off_the_lattice_to_python` and of the "a point off the lattice" row of `test_the_python_planner_takes_what_the_core_cannot_hold` to `U(h=1 / 64, n=60, start=1e-4 / 64)`.
- Add:

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize(
    ("data", "order"),
    [(oc.Form(oc.power(0.5, at=0.0123 / 64)), 2), (oc.Form(extra=[oc.power(0.5, at=0.001 / 64)]), 6)],
)
def test_a_ratio_past_int64_within_an_output_stops_the_core(data, order):
    with pytest.raises(Fallback, match="a number past int64"):
        analyse(Sites(K.running_integral(), U(h=1 / 64, n=60), order=order, theta=0.5, data=data))


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_a_plan_after_a_ratio_past_int64_plans_in_the_core():
    data = oc.Form(oc.power(0.5, at=0.0123 / 64))
    with pytest.raises(Fallback):
        analyse(Sites(K.running_integral(), U(h=1 / 64, n=60), order=2, theta=0.5, data=data))
    same_sites(Sites(K.abel(), GRID, order=6))
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -k "12+off or past_int64 or off_the_lattice or cannot_hold" -q > $WS/task1-red.txt 2>&1; tail -n 15 $WS/task1-red.txt`
Expected: FAIL for the "12+off" cases (Fallback "a point off the lattice", or a Python planner in the summary) and for both cases of `test_a_ratio_past_int64_within_an_output_stops_the_core` (the Fallback says "a point off the lattice"); the changed off-the-lattice tests and `test_a_plan_after_a_ratio_past_int64_plans_in_the_core` pass.

- [ ] **Step 3: Add the flag to `ratio.pxd`**

In the C block: `static _Thread_local int q_past = 0;` with a comment that it marks a ratio past int64 in this thread. `q_norm` sets it where it returns `{0, 0}`. `q_cmp` sets it and returns 0 where `a.d` or `b.d` is 0; `q_floor` sets it and returns 0 where `a.d` is 0, so neither divides by 0; `q_to_double` sets it where it returns NAN. `q_of`, `q_add`, `q_mul` and `q_of_double` set nothing themselves (a 0 denominator in their input came from `q_norm` or from a caller's check). Add `q_clear` and `q_overflowed` as in the Interfaces block, and declare both in the `cdef extern` part. Add `q_mark` too. Update the comments of `q_cmp` and `q_floor` ("a.d nonzero") to say what a 0 denominator does. In `keys.pxd`, `buf_ratio` calls `q_mark()` and returns 0 without writing where `value.d == 0`, in place of its ValueError (cimport `q_mark` from `openconv._core.ratio`).

- [ ] **Step 4: Check the flag in `run` and lift the limit in `positions`**

`run` calls `q_clear()` before the outputs and, after each `output(P, i)`, `fail(b"a number past int64")` where `q_overflowed()`. `fail` raises `Fallback("a number past int64")` in place of its own reason where `q_overflowed()`, since a ratio past int64 is then the cause (a store miss of a garbage key, a check that a garbage ratio failed). In `positions`, the off-lattice branch fails "a point off the lattice" only where `at.d == 0`, and its comment says the core holds `Fraction(x)` where it fits int64. Rebuild.

- [ ] **Step 5: Run the tests to make sure they pass**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py -n 4 -k "12+off or past_int64 or off_the_lattice or cannot_hold" -q --durations=10 > $WS/task1-green.txt 2>&1; tail -n 25 $WS/task1-green.txt`
Expected: PASS. Where a non-slow "12+off" case of `test_the_core_plans_agree_with_the_python_plans` takes more than 10 s, add "12+off" to `LONG_SOLVES` (its n = 60 cases become slow) and ledger the durations.

- [ ] **Step 6: Run `tests/test_core.py` and the weights tests**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest tests/test_core.py tests/weights -n 4 -q > $WS/task1-suite.txt 2>&1; tail -n 5 $WS/task1-suite.txt`
Expected: all pass. A core plan that falls back with "a number past int64" where it planned before would show as a failed agreement; that is a finding to debug, not a test to change.

- [ ] **Step 7: Commit**

```bash
git add src/openconv/_core/ratio.pxd src/openconv/_core/sites.pyx tests/test_core.py
git commit -m "feat(core): plan points off the lattice where their ratios fit int64"
```

### Task 2: Output shifts that do not snap plan in the core

**Files:**
- Modify: `src/openconv/core.py:17` (imports), `:52` (the row)
- Test: `tests/test_core.py`

**Interfaces:**
- Consumes: the flag of Task 1 (a shift whose sums pass int64 falls back with "a number past int64").

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
@pytest.mark.parametrize("name", ["6", "9", "12"])
@pytest.mark.parametrize("theta", [1 / 1024, 1 / 3 + 1e-9])
def test_an_output_shift_that_does_not_snap_plans_in_the_core(name, theta):
    kernel, grid = case(name)[0], U(h=1 / 64, n=60)
    rule = Sites(kernel, grid, order=6, theta=theta).rule()
    conv = oc.Conv(kernel, grid, order=6, output_shift=theta)
    assert planner(conv) == "planner: core"
    same_matrix(conv._corrections, rule.corrections)  # noqa: SLF001


@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")
def test_an_output_shift_past_int64_at_later_outputs_leaves_the_core():
    conv = oc.Conv(K.abel(), U(h=1 / 64, n=200), order=2, output_shift=0.123456789)
    assert planner(conv) == "planner: Python (a number past int64)"
```

`case("6")`, `case("9")` and `case("12")` are the built-ins of `PLANS`; use the names `PLANS` has for kernels 6, 9 and 12 if they differ.

- [ ] **Step 2: Run them to make sure they fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_core.py -k "does_not_snap or past_int64_at_later" -q > $WS/task2-red.txt 2>&1; tail -n 10 $WS/task2-red.txt`
Expected: FAIL, the summaries say "planner: Python (an output shift that does not snap)".

- [ ] **Step 3: Remove the row**

Delete the row of `core.reason` and the imports it alone used (`DENOMINATOR`, `exact_shift`).

- [ ] **Step 4: Run the tests to make sure they pass**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_core.py -k "does_not_snap or past_int64_at_later" -q --durations=6 > $WS/task2-green.txt 2>&1; tail -n 15 $WS/task2-green.txt`
Expected: PASS. Mark a case slow where it takes more than 10 s, and ledger the durations.

- [ ] **Step 5: Run the default suite**

Run: `PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -n 4 -q > $WS/task2-suite.txt 2>&1; tail -n 5 $WS/task2-suite.txt`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/core.py tests/test_core.py
git commit -m "feat(core): plan output shifts that do not snap in the core"
```

### Task 3: Times and documents

**Files:**
- Create: `$WS/timing.py` (scratch, not committed)
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 6.3, 7, a new 8.8, 9), `docs/reference/changelog.md`, and `docs/backends-and-accuracy.md` where it names what the core leaves to Python

- [ ] **Step 1: Time the plans**

`$WS/timing.py` follows the M7c4b timing script: first plans (cold, Python then core) and warm plans of order 6 on `Uniform(h = 3 / n, n)` for n = 2000 and 10^4, core against Python, interleaved, best of 3 in each of 3 rounds, and the `execute` of one column. Cases: kernel 12 with data `power(1, at=1)` at output shift 0.5 (a point off the lattice: 666.67 steps at n = 2000), and kernel 12 at output shift 1/1024. Print a table row per case and the largest difference of the results relative to the largest output. Run it on a quiet machine: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -u $WS/timing.py > $WS/timing.txt 2>&1; cat $WS/timing.txt; uptime`.
Expected: every core plan is faster than the Python plan; the results agree within 1e-12.

- [ ] **Step 2: Update the design**

Section 6.3: one sentence that since M7c5a a flag per thread marks a ratio past int64, set where `q_norm` overflows or a comparison or rounding meets such a ratio, and checked after each output. Section 7: the M7c4b sentence no longer lists "an output shift that does not snap" among the rows of `core.reason`, and the fallbacks read "a complex offset of the Toeplitz form, a range end that carries, a point closer than about $2^{-9}$ steps to node 0 and any other ratio past int64, such as an output shift of 0.123456789 past output 127"; add "Since M7c5a (Section 8.8) the core also plans points off the lattice and output shifts that do not snap, wherever their ratios fit int64." New Section 8.8 with the table of Step 1 in the form of Section 8.6 and the first plans. Section 9: M7c5 splits into M7c5a (this plan, Section 8.8), M7c5b (range ends that carry), M7c5c (order 0, the complex offset of the Toeplitz form and C values of the built-ins whose values dominate a plan) and M7c5d (parity).

- [ ] **Step 3: Update the changelog and the guide**

A changelog entry under "### Plans and backends", symptom first: plans with a point off the lattice (a data, result or family point between nodes, such as r = 1 on a grid of step 3/2000) and with an output shift that does not snap took the Python planner; they now plan in the core where their ratios fit int64, with the times of Step 1; a plan whose ratios leave int64 still plans in Python, and `summary()` says "a number past int64". End with "No action is needed." Edit the M7c4b entry's remark that such a family plans in Python. In `docs/backends-and-accuracy.md`, update any list of what the core leaves to Python.

- [ ] **Step 4: Build the docs and run the package test**

Run: `.venv/bin/mkdocs build --strict -d $WS/site > $WS/mkdocs.txt 2>&1; tail -n 3 $WS/mkdocs.txt; PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest tests/test_package.py -q 2>&1 | tail -n 2`
Expected: the build ends without warnings, and the package test passes.

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/specs/2026-11-01-compiled-core-design.md docs/reference/changelog.md docs/backends-and-accuracy.md
git commit -m "docs: record the times of plans off the lattice and with shifts that do not snap"
```
