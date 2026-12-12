# M10d: The H² Checks Its Budget As It Builds Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Under `backend="auto"`, a core H² that cannot fit its budget stops as soon as a lower bound of its bytes passes the budget, not after its whole descent, so that plans where `"auto"` keeps the FMM build faster and peak lower; every plan stays the same bit for bit.

**Architecture:** The core planners (`Plan`, `SharedPlan` in `_core/h2.pyx`) keep a running lower bound and check it after admission, after the bases of each level and after the pair checks of each level above the leaves. Until the leaves' pairs are checked, each far pair of the leaves that admission found counts 8 ka kb bytes: it ends as a coupling of ka by kb or as an exact block of size by size, and ka, kb ≤ size. Off Toeplitz forms the H² checks those leaf pairs first, as they cost least; the checks are per pair, so only the order of the work changes.

**Tech Stack:** Cython 3, numpy; `src/openconv/_core/h2.pyx`, `src/openconv/backends/h2.py`.

**Spec:** `docs/superpowers/specs/2026-11-21-black-box-far-field-design.md` (Sections 8, 9 and 13). The author's ruling of 2026-12-09 (Section 9) sets the share; this plan changes when the H² stops, not what `"auto"` keeps.

## Global Constraints

- The version stays 0.1.0.dev0: no tag, no release, no PyPI.
- Docstrings at most 3 lines, lines at most 120 characters, comment sentences at most 25 words, no comments in test files, no `noqa` in new code.
- `.venv/bin/ruff format`, `.venv/bin/ruff check --no-fix` and `.venv/bin/ty check src tests` clean before the merge.
- Every plan the H² finishes is the same bit for bit as before: the order of the couplings of each level, the far pairs, the near pairs and the report.
- A stop needs a lower bound past the budget: no estimate, no kernel kinds.
- After every `.pyx` edit: `source ~/.local/opt/flint.env && uv pip install -e . --python .venv/bin/python` under the 4G build cap.
- Every run exports `LD_LIBRARY_PATH` to the FLINT and GMP/MPFR libraries; probes under the 2G cap, the full suite under 4G, one heavy run at a time.
- Tests of the core carry `@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")`; pytest runs with `-n 2`.

## Spec changes (Section 14 of the spec, Task 2)

1. The H² checks its budget after admission, after the bases of each level, after the checks of the leaves' far pairs and after the checks of each level above the leaves. Its bound there: the buffers built so far, each once; 8 size² bytes per exact block found so far (per offset on shared bases); and, until the leaves' far pairs are checked, 8 ka kb bytes per far pair of the leaves that admission found (on shared bases per offset that no exact block has), with size² where a box has no basis.
2. Off Toeplitz forms the H² checks the far pairs of the leaves that admission found before the levels above, and joins the couplings of the leaves in the order of before.
3. Section 13's spec change 2 ("after its descent") reads "as it builds".

## Review Focus

1. A bound above the bytes of the finished plan stops an H² that `"auto"` would keep: Task 1 runs every `TOEPLITZ` and `GENERAL` case with its own final bound as the budget.
2. Sides: a target box sees partners after it on side 1, a source box partners before it on side 1; swapped sides overcount ka kb (the first probe did, 0.47 against 0.40 MB).
3. Pools of a level with no basis (rank -1) and trees of depth below 2: the bound counts size², and no leaf pools means no pending bytes.
4. Shared plans whose leaf far offsets are also offsets of exact blocks: those count nothing more.
5. Leaf-first and the report: `values`, `checked`, `failed` and `largest` the same as the Python H² (existing tests `test_the_core_h2_takes_the_pairs_and_report_of_the_python_h2`).

---

### Task 1: The running bound and leaf-first checks

**Files:**
- Modify: `src/openconv/_core/h2.pyx`
- Test: `tests/test_core.py`

**Interfaces:**
- Produces: `Plan(kern, points, eps, tree, budget=None)`, `SharedPlan(points, eps, tree, budget=None)`; their `structure()` records the exact blocks and the leaves' far pairs and calls `spend()`, as do `level()` and `check_pairs()` before their work; `spend()` raises `OverBudgetError(bound)` past the budget.
- Produces: `budgeted(arrays, blocks, size, budget, pending=0)`.
- Produces: `Plan.descend(far)`: leaf-first, as `Planner.descend` in result.

- [ ] **Step 1: Write the failing tests** in `tests/test_core.py`, beside the budget tests:
  - `test_the_core_h2_stops_before_its_bases_where_its_exact_blocks_pass_the_budget`, on `("toeplitz", "gaussian")` and `("general", "ridge")`: `core_h2.Plan.level` and `core_h2.SharedPlan.level` monkeypatched to raise `AssertionError`; `CoreH2(..., budget=1)` raises `OverBudgetError`.
  - `test_auto_drops_the_h2_of_abel_before_it_checks_the_pairs_above_its_leaves`: `oc.Conv(K.abel(), U(h=8 / 999, n=1000), backend="auto")` at the default `eps`, with `core_h2.Plan.check_pairs` wrapped to record whether each level with pairs lies above the leaves: only the leaves; the summary holds `"T: FMM"` and `"stopped past"`. There the bound passes the budget right after the leaf checks; from 1000 nodes at `eps` = 1e-10 it passes while the bases build.
  - `test_the_core_h2_checks_the_pairs_of_its_leaves_first_to_the_same_plan`, on every `GENERAL` case: `setup` against `setup` with `core_h2.Plan.descend` patched to `python_h2.Planner.descend`; the couplings, far pairs, near pairs and report equal bit for bit.
  - `test_a_budget_it_meets_leaves_the_core_h2_as_without`: parametrize over every `TOEPLITZ` and `GENERAL` case, as `test_the_bound_of_the_core_h2_lies_below_its_bytes`.
- [ ] **Step 2: Run them**: `pytest tests/test_core.py -k "budget or abel_before" -n 2`. Expected: the two new tests FAIL (the patched `level` or `check_pairs` raises `AssertionError`); the budget test passes on every case.
- [ ] **Step 3: Implement** in `_core/h2.pyx` `pending` in `budgeted`, `budget` in `Plan` and `SharedPlan`, their `structure()` and `spend()`, `Plan.descend` leaf-first with a module function `joined(first, second) -> Couplings` (at of the second shifted by the end of the first), and `setup`/`shared` passing `budget` to the planners. The final `budgeted` call after the descent stays.
- [ ] **Step 4: Run them.** Expected: PASS. Then `pytest tests/test_core.py tests/test_h2.py tests/test_plan.py -k "h2 or shared or auto or budget" -n 2`: PASS.
- [ ] **Step 5: Commit** `feat: the core H² checks its budget as it builds, the leaves' pairs first`.

### Task 2: Measurements and docs

**Files:**
- Modify: `docs/benchmarks.md`, `docs/backends-and-accuracy.md`, `docs/reference/changelog.md`, the spec (Sections 8, 13, 14)

- [ ] **Step 1: Measure** on a quiet machine, master (a worktree build) and the branch interleaved, 3 rounds: `$SP/probes/auto_cost.py` for `abel()` at $10^4$ on the five grids and at $10^5$ on Uniform (T, plan, peak RSS); `benchmarks/far_fields.py gaussian|abel 10000|100000 1e-10 core` for the auto rows; `benchmarks/tables.py` size table.
- [ ] **Step 2: Update the docs** with the new numbers: the M10c changelog entry (unreleased, so its figures change in place), the cost paragraph of the backends page, the build bullet and the tables of the benchmarks page, the spec (M10d line in Section 8, Section 14 with the spec changes and measurements, Section 13 change 2 amended).
- [ ] **Step 3: Check** `mkdocs build --strict` and `pytest tests/test_package.py -n 2`: PASS.
- [ ] **Step 4: Commit** `docs: M10d, the H² stops at its budget as it builds, measured`.
