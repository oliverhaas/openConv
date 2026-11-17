# M9c Benchmarks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A docs page with plan and execute times and errors of the Abel transform on every built-in grid, by number of
nodes up to $10^4$ and by accuracy, and the script that measures them.

**Architecture:** `benchmarks/tables.py` follows `benchmarks/vs_openabel.py`: each timed cell runs in a child process,
cold (a new, empty cache folder) and warm (the user's cache, filled by a warm-up), interleaved round by round, the
least time over rounds. The accuracy table scans the errors in the parent and times only the chosen sizes. It prints
both tables as Markdown. `docs/benchmarks.md` holds the tables of one run on a quiet machine.

**Tech Stack:** Python 3.14, NumPy, openConv; mkdocs-material.

**Spec:** docs/superpowers/specs/2026-11-15-non-uniform-chains-design.md (Section 8 gains the M9c line in Task 2).

## Global Constraints

- The problem: Abel transform (`oc.kernels.abel()`) of $e^{-r^2}$, reference $\sqrt\pi e^{-y^2}$; error = largest
  $|g - g_\text{ref}|$ over all outputs divided by $\sqrt\pi$; nodes from the grid's first node to $r = 8$.
- Grids, each with its default `r0` and `t0` and the $h$ that puts the last node at $r = 8$: `Uniform` (start 0),
  `Log`, `Sinh`, `Atomic`, `DoubleExp`. `Mapped` is left out (a user map).
- Defaults otherwise: order 6, default `eps`, `backend="auto"`.
- Sizes of the table by $n$: 500, 1000, 2000, 5000, 10000. Targets of the table by accuracy: $10^{-6}$, $10^{-9}$,
  $10^{-12}$; scan 64 to 16384 nodes, about $\sqrt 2$ apart. The $n$ of a target is the least scanned $n$ from which
  every larger scanned $n$ meets it.
- Times: interleaved, least over 3 rounds, on a quiet machine (load average below 2), cores 8-15,24-31, nice 19.
- Docs: lines at most 120 characters, Simplified Technical English, no padding; changelog symptom first.

## Review Focus

- An error that does not fall monotonically with $n$: the accuracy table's $n$ must hold for every larger scanned $n$
  (Task 1 test of `least_meeting` with a middle size that misses).
- A target that no scanned $n$ meets: the row says so, it does not fail or pick the largest $n$ (Task 1 test).
- FMM rows: the table names the backend per row, so a jump in execute time reads as the backend.
- Cold plans include the first load of the shipped tables; warm plans read the user cache that the warm-up fills.
- The page's numbers come from one run of the committed script; the page names the commit, the CPU and the load.

---

### Task 1: The script

**Files:**
- Create: `benchmarks/tables.py`
- Test: `tests/test_package.py`

**Interfaces:**
- Produces: `python benchmarks/tables.py size [--sizes N ...] [--grids G ...] [--rounds R] [--executes E]` and
  `python benchmarks/tables.py accuracy [--targets T ...] [--scan N ...] [--grids G ...] [--rounds R]
  [--executes E]`, each printing the load average before and after and a Markdown table. Rows by size:
  `| grid | n | backend | cold plan | warm plan | execute | error |`; by accuracy:
  `| grid | target | n | backend | cold plan | warm plan | execute | error |`, times in ms to 3 significant digits,
  errors as `1.2e-09`. A target no scanned size meets prints `| grid | target | none up to <largest> | ...` with the
  error at the largest size. `least_meeting(errors: dict[int, float], target: float) -> int | None`.
  `grid_of(name: str, n: int) -> oc.grids.Grid`.

- [ ] **Step 1: Failing tests** in `tests/test_package.py`:
  - `test_benchmark_grids_end_at_r_8`: for each of the five names, `grid_of(name, 100).r[-1]` is 8 within 1e-12 and
    `grid_of(name, 100).n == 100`.
  - `test_benchmark_size_table_prints_a_row_per_grid`: subprocess `size --sizes 64 --grids Uniform Log --rounds 1
    --executes 1`; two rows `| Uniform | 64 |` and `| Log | 64 |`; backend `dense`; times positive; errors below
    1e-2.
  - `test_benchmark_accuracy_takes_the_least_n_that_holds_from_there_on`: `least_meeting({100: 1e-10, 200: 1e-8,
    400: 1e-11, 800: 1e-13}, 1e-9) == 400`; `least_meeting({100: 1e-5, 200: 1e-6}, 1e-9) is None`.
  - `test_benchmark_accuracy_table_says_when_no_size_meets_a_target`: subprocess `accuracy --targets 1e-3 1e-30 --scan
    32 64 --grids Uniform --rounds 1 --executes 1`; a row `| Uniform | 1e-03 | 32 |` or `| Uniform | 1e-03 | 64 |`,
    and a row starting `| Uniform | 1e-30 | none up to 64 |`.
- [ ] **Step 2: Run them**: FAIL (no script).
- [ ] **Step 3: Implement** `benchmarks/tables.py` on the pattern of `vs_openabel.py`. The DoubleExp $h$ solves
  $t - e^{-t} = \log(8 / r_0)$ for the last node by a fixed point. The scan of the accuracy table runs in the parent
  (errors only); timed cells run in children.
- [ ] **Step 4: Run them**: PASS; ruff check and format.
- [ ] **Step 5: Commit** `feat: benchmark script for tables by size and by accuracy`.

### Task 2: The page

**Files:**
- Create: `docs/benchmarks.md`
- Modify: `mkdocs.yml` (nav, after "Backends and accuracy"), `docs/reference/changelog.md` ("Examples and
  documentation"), `docs/backends-and-accuracy.md` (one link), the spec's Section 8 (M9c line, and the outcome of
  M9b) and Section 9 (the author's request).

- [ ] **Step 1: Measure** on a quiet machine: `size` and `accuracy` with their defaults, outputs kept in the
  scratchpad.
- [ ] **Step 2: Write the page**: the problem and grids, the machine (CPU, Python, commit), the commands, the two
  tables, and what they show: scaling in $n$ per grid, where FMM takes over, cold against warm plans, and that the
  error falls like $h^{6.5}$ at order 6 (raise `order` for fewer nodes at a target).
- [ ] **Step 3: Check**: `tests/test_package.py`, strict mkdocs build.
- [ ] **Step 4: Commit** `docs: benchmarks page`.
