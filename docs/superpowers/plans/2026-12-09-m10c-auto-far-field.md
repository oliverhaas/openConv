# M10c: The Far Field That "auto" Takes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** On core plans past `CORE_DENSE_LIMIT`, `backend="auto"` keeps the H² where it holds fewer bytes than the core FMM, and the FMM elsewhere, with the H² stopped at the FMM's bytes before its exact blocks.

**Architecture:** `core.choose` builds the core FMM, then the core H² with the FMM's bytes as its budget. The H² counts a lower bound of its bytes after its descent (tables, couplings and the entries of its exact blocks) and raises `OverBudget` past the budget, before it evaluates any exact block. The kept backend names the other in the `summary` line. The Python planner keeps the FMM.

**Tech Stack:** Cython 3, numpy; `_core/h2.pyx`, `core.py`, `diagnostics.py`.

**Spec:** `docs/superpowers/specs/2026-11-21-black-box-far-field-design.md` (goal 5, Sections 8, 9 and 12). The author's ruling of 2026-12-09 (Section 9): in M10c `"auto"` takes the H² where it applies faster and holds less memory than the FMM, and keeps the FMM elsewhere.

## Global Constraints

- The version stays 0.1.0.dev0: no tag, no release, no PyPI.
- Docstrings at most 3 lines, lines at most 120 characters, comment sentences at most 25 words, no comments in test files, no `noqa` in new code.
- `.venv/bin/ruff format`, `.venv/bin/ruff check --no-fix` and `.venv/bin/ty check src tests` clean before the merge.
- No kernel kinds, rates or fits in the choice: it reads bytes only (spec Section 5).
- Explicit `backend="h2"` and `backend="fmm"` keep their plans bit for bit.
- After every `.pyx` edit: `source ~/.local/opt/flint.env && uv pip install -e . --python .venv/bin/python` under the 4G build cap.
- Every run exports `LD_LIBRARY_PATH` to the FLINT and GMP/MPFR libraries; probes under the 2G cap, the full suite under 4G, one heavy run at a time.
- Tests of the core carry `@pytest.mark.skipif(stored.PURE, reason="pure mode keeps the core out")`; pytest runs with `-n 2`.

## Spec changes (Section 13 of the spec, Task 3)

1. In the core, `"auto"` past `CORE_DENSE_LIMIT` builds the FMM, then the H² with the FMM's bytes (`diagnostics.held`) as its budget, and keeps the H² where it holds fewer bytes; at equal bytes the FMM. Section 12 found held bytes and apply time in the same order on 17 of 18 rows; on the 18th (gaussian at $10^4$) the H² holds more and applies 4 % faster, and the ruling asks for both.
2. The H² stops past its budget after its descent and before its exact blocks, from a lower bound of its bytes: tables, couplings and 8 bytes per entry of its exact blocks (per pair, or per offset on shared bases). Explicit `backend="h2"` has no budget.
3. A `Fallback` of the H² under `"auto"` keeps the FMM; its warning reaches the caller only where `"auto"` keeps it.
4. The `summary` line of the far field that `"auto"` kept names the other: `; auto kept it against the H² of 3.83 MB`, or `; auto kept it against the H², stopped past 2.58 MB`, or `; auto kept it against the FMM of 3.61 MB`.
5. The Python planner keeps the FMM past `DENSE_LIMIT`: its H² builds in 65 to 146 s at $10^5$ against 1.5 to 6.1 s (Section 11).
6. `CORE_DENSE_LIMIT` measured again against the far field of `"auto"` (Task 3); the author rules where it moves.

## Review Focus

1. The budget's bound below the bytes held: an H² stopped at a budget it would have met makes `"auto"` keep a larger FMM. Task 1 checks `bound <= held` on every `TOEPLITZ` and `GENERAL` case of `tests/test_core.py`.
2. Layouts with parity, output shifts and separate targets and sources: the exact blocks counted per pair of boxes with their own row and column counts (Task 1, the same cases).
3. A kernel with a term that is not finite under `"auto"`: the FMM's own `Fallback` reaches `plan.py` as before, the H²'s keeps the FMM (Task 2).
4. Warnings: the H² summing most terms exactly at the default `eps` warns only where it is kept (Task 2, sampled at the default `eps`).
5. Copies and pickles of a plan that keeps either backend with its `summary` line (Task 2).

---

### Task 1: The H² stops past a budget

**Files:**
- Modify: `src/openconv/_core/__init__.py`, `src/openconv/_core/h2.pyx`, `src/openconv/_core/h2.pyi`, `src/openconv/core.py`
- Test: `tests/test_core.py`

**Interfaces:**
- Produces: `class OverBudget(Exception)` in `openconv._core` with `bound: int`; `h2.setup(kern, points, eps, budget=None)` and `h2.shared(points, eps, tree, budget=None)`; `CoreH2(kern, points, eps, budget: int | None = None)`; `CoreH2.bound: int`, the lower bound the plan reached.

- [ ] **Step 1: Write the failing tests** in `tests/test_core.py`:
  - `test_the_core_h2_stops_past_its_budget_before_its_exact_blocks`: on `TOEPLITZ["gaussian"]` and `GENERAL["ridge"]`, `CoreH2(..., budget=1)` raises `OverBudget` with `bound > 1`, and `near_field`/`diagonals` are not called (monkeypatched to raise `AssertionError`).
  - `test_the_bound_of_the_core_h2_lies_below_its_bytes` over every `TOEPLITZ` and `GENERAL` case: `backend.bound <= diagnostics.held(backend)`.
  - `test_a_budget_it_meets_leaves_the_core_h2_as_without`: `budget=diagnostics.held(plain)` gives `apply` bit for bit equal to the plan without a budget.
- [ ] **Step 2: Run them**: `pytest tests/test_core.py -k "budget or bound_of_the_core_h2" -n 2`. Expected: FAIL (no `OverBudget`, no `budget`).
- [ ] **Step 3: Implement.** After `plan.descend` in `setup` and `shared`: `bound` = bytes of the tables and couplings (or shifts) plus 8 times the entries of the final near pairs (rows of the target box times columns of the source box; on shared bases once per offset `b - a`, as `diagonals` stores them). Raise `OverBudget(bound)` where `budget is not None and bound > budget`, else return `bound` with the attributes.
- [ ] **Step 4: Run them.** Expected: PASS. Run `pytest tests/test_core.py tests/test_h2.py -k "h2 or shared" -n 2`: PASS.
- [ ] **Step 5: Commit** `feat: the core H² stops past a budget of bytes before its exact blocks`.

### Task 2: "auto" keeps the far field of fewer bytes

**Files:**
- Modify: `src/openconv/core.py`, `src/openconv/diagnostics.py`, `src/openconv/plan.py` (the warning only)
- Test: `tests/test_core.py`, `tests/test_diagnostics.py`

**Interfaces:**
- Consumes: Task 1's `OverBudget`, `CoreH2(..., budget)`.
- Produces: `core.choose(name, kern, points, eps)` with the rule of spec change 1; `CoreFMM.against` and `CoreH2.against`, `str | None`, the text of spec change 4.

- [ ] **Step 1: Write the failing tests**, sizes past `CORE_DENSE_LIMIT` chosen in Step 2 so that each case keeps the backend named:
  - `test_auto_keeps_the_h2_where_it_holds_fewer_bytes` (screened-30 on `ATOMIC`): `"T: H²"` and `"auto kept it against the FMM of"` in `summary()`, outputs within goal 2 of dense.
  - `test_auto_keeps_the_fmm_where_the_h2_holds_more` (`K.gaussian(1.0)` on `U(h=0.01, n, start=-10)`): `"T: FMM"` and `"against the H²"` in `summary()`.
  - `test_auto_keeps_the_fmm_without_the_warning_of_an_h2_it_drops` (`Sampled` of `test_h2.CASES["sampled-10"]` at the default `eps`): no `UserWarning` matching `"backend h2: "`.
  - `test_a_copy_of_an_auto_plan_keeps_its_far_field_and_its_line`: `copy.deepcopy` and `pickle` keep `summary()` and `execute`.
- [ ] **Step 2: Measure the sizes**: `diagnostics.held` of both backends at $n$ = 500, 1000, 2000 for the three cases; take the smallest $n$ with a margin of 1.2 or more. Expected: H² smaller on screened-30, FMM smaller on gaussian and sampled.
- [ ] **Step 3: Run the tests.** Expected: FAIL (`"auto"` takes the FMM, no `against`).
- [ ] **Step 4: Implement** `choose`: for `"auto"` past `CORE_DENSE_LIMIT`, `fmm = CoreFMM(...)`, `budget = diagnostics.held(fmm)`; `CoreH2(..., budget=budget)`; on `OverBudget` or `Fallback` keep `fmm` with `against` from spec change 4; else keep the H² where `held(h2) < budget`. The `summary` T line appends `"; " + backend.against` where set. `plan.py` passes the H²'s messages only where the kept backend is a `CoreH2`, as now.
- [ ] **Step 5: Run them** and `pytest tests/test_core.py tests/test_diagnostics.py tests/test_plan.py -n 2`. Expected: PASS.
- [ ] **Step 6: Commit** `feat: auto keeps the core H² where it holds fewer bytes than the core FMM`.

### Task 3: The dense limit, docs and the spec

**Files:**
- Modify: `src/openconv/core.py` (`CORE_DENSE_LIMIT`, if it moves), `docs/backends-and-accuracy.md`, `docs/benchmarks.md`, `benchmarks/far_fields.py` (an `auto` row), the spec (Sections 8, 9, 13)
- Test: the full suite

- [ ] **Step 1: Measure** on a quiet machine, interleaved, `n` = 200, 300, 400, 600, 800, 1200: plan time and the median execute of `"dense"` against `"auto"` past the limit (monkeypatched `CORE_DENSE_LIMIT = 0`) on the cases of `benchmarks/far_fields.py` and Abel on the five grids of `benchmarks/tables.py`, at the default `eps`. Expected: a table per case; the limit stays where dense still plans and executes faster on most cases.
- [ ] **Step 2: Rerun** `benchmarks/tables.py size` and `accuracy` and `benchmarks/far_fields.py` at $10^4$ and $10^5$ with the `auto` row; update `docs/benchmarks.md` with a section on both far fields.
- [ ] **Step 3: Docs.** `docs/backends-and-accuracy.md`: the table's `"auto" takes it` column for `"fmm"` and `"h2"`, the h2 bullet, the core paragraph; the `summary` line.
- [ ] **Step 4: Spec.** Section 13 "M10c": the spec changes above, the measurements of Steps 1 and 2; Section 8's M10c line as done.
- [ ] **Step 5: Full suite** under the 4G cap and `ty`. Expected: all pass.
- [ ] **Step 6: Commit** `docs: M10c, the far field that auto keeps, measured`.
