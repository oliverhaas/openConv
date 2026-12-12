# M10e: H² floor for rows of both signs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The H²'s floor per row models the float64 noise of real rows of both signs or with zeros, so that oscillating kernels at $\varepsilon \le 10^{-12}$ and at the default `eps` keep low ranks instead of summing most terms exactly.

**Architecture:** `skeleton.floor` gains a second model for real rows that are not of one sign: $(4 c D (n - 1) / M + 1) u$, with $D$ the largest step between neighbouring candidates, $M$ the largest entry, both of the entries as the scan keeps them, $n$ the number of candidates and $c$ the row's condition. Rows of one sign keep the FMM's noise; complex blocks keep $4u$. The C core computes the same number in `floors` (frame, block checks, general pair checks) and in `Side.tolerances` (shared pair checks).

**Tech Stack:** NumPy, Cython 3 (`_core/skeleton.pyx`, `_core/h2.pyx`), pytest.

**Spec:** `docs/superpowers/specs/2026-11-21-black-box-far-field-design.md` (Sections 4, 6.3, 6.5, 11).

## Global Constraints

- Values carry the rounding of their argument, about $\lvert x K'(x) \rvert u$ (spec Section 11). With $\lvert x \rvert \le c \cdot (n - 1) \Delta$ and $\lvert K' \rvert \Delta \le D$, the noise of a row is at most about $c D (n - 1) u$; the factor 4 was measured best of 1, 2, 4 and 8 (sampled-10, sampled-40 and Airy at $n = 2048$ and 8192).
- Python and C give the same floors bit for bit: the same entries kept (finite and at least TINY, else 0), the same order of operations `(4 * c * min(D / M, 2) * (n - 1) + 1) * MACHINE`, maxima only (exact in any order). $\min(D/M, 2)$ changes nothing but an overflow of $D$, since $D \le 2M$.
- The floor is $4u$ at least, and the new term is 0 on rows of one sign and on rows with $M = 0$.
- Docstrings at most 3 non-blank lines, lines at most 120 characters (also in `.pyx`), no comments in tests.
- Accuracy contract: about $10^{-12}$ reliably (user ruling 2026-11-22); goal 2 already allows $10 u \sum \kappa \lvert K w f \rvert$ in the tests (`goal()` in `tests/test_h2.py`) as criterion 4 of the core spec does.

## Review Focus

1. Rows with non-finite entries: Python and C keep them as 0 in both $D$ and $M$, so the floors agree and stay finite.
2. Rows of one sign with underflow zeros (screened kernels at the default `eps`, Gaussians far out) now take the new model; `test_every_case_meets_the_default_bound` and goal 2 must still hold on every case.
3. Exact sample tables with a large $\lvert x K' \rvert$: errors stay within the $\kappa$ term of goal 2.
4. One source at a zero of an oscillating kernel at $10^{-12}$ (spec Section 11): the error against the kernel's local size stays at or below $\varepsilon$.
5. `auto` keeps the H² on oscillating kernels at the default `eps` where it now compresses; plans stay correct either way.

---

### Task 1: The floor of rows of both signs in Python

**Files:**
- Modify: `src/openconv/backends/skeleton.py` (`floor`, about line 107)
- Test: `tests/test_h2.py` (`NOISY` and `test_every_case_meets_goal_2`, about line 520)

**Interfaces:**
- Produces: `skeleton.floor(block, condition) -> np.ndarray` with the same signature; the new term is what Task 2 copies.

- [ ] **Step 1: Write the failing test.** Delete `NOISY` and its branch in `test_every_case_meets_goal_2`; every case asserts `h2.messages == []`. The docstring drops "the cases in NOISY ... warn (spec 6.6)".
- [ ] **Step 2: Run it.** `pytest tests/test_h2.py -k "meets_goal_2 and (sampled or airy) and 1e-12 and 2048" -n 2`. Expected: FAIL on sampled-10, sampled-40 and airy (one message each).
- [ ] **Step 3: Implement.** In `floor`, for real blocks: `a` = the block with entries kept (finite and `abs >= TINY`, else 0); `big` = largest `abs(a)` per row; `step` = largest `abs(diff(a))` per row (`initial=0.0`); `mixed` = not all > 0 and not all < 0; the term `(4 * rows * np.minimum(step / big, 2.0) * (n - 1) + 1) * MACHINE` where `mixed & (big > 0)`, else 0, under `np.errstate(all="ignore")`; the floor is the maximum of `4 * MACHINE`, `noise(...)` and the term.
- [ ] **Step 4: Run it.** The command of Step 2. Expected: PASS. Then `pytest tests/test_h2.py -n 2` (default markers). Expected: PASS.
- [ ] **Step 5: Commit.** `fix: the H² floor models rows of both signs, so oscillating kernels compress at 1e-12`.

### Task 2: The same floor in the C core

**Files:**
- Modify: `src/openconv/_core/skeleton.pyx` (`floors`, about line 124; new `swing`), `src/openconv/_core/skeleton.pxd`, `src/openconv/_core/h2.pyx` (`Side.tolerances`, about line 1234)
- Test: `tests/test_core.py` (`GENERAL`, about line 2737; a new parity test after the shared parity tests)

**Interfaces:**
- Consumes: Task 1's term.
- Produces: `cdef double swing(double condition, double step, double big, int n) noexcept nogil` in `skeleton.pxd`: the term, 0 where `big` is 0.

- [ ] **Step 1: Write the failing test.** Add `"wave": (lambda: K.Fitted(lambda x: np.cos(10 * x) / (1 + x**2 / 25), difference=True), ATOMIC, {"theta": 0.5})` to `GENERAL`, and `test_the_core_h2_takes_the_python_h2_on_rows_of_both_signs`, parametrized over `"wave"` (general) and `"sampled-10"`, `"airy"` (Toeplitz) at `eps = 1e-12`: equal ranks per key, equal far pairs and near pairs, and equal report fields `("checked", "failed", "exact", "boxes", "limits")`.
- [ ] **Step 2: Run it.** `pytest tests/test_core.py -k "rows_of_both_signs or takes_the" -n 2`. Expected: FAIL on the new test (C floors still $4u$ there).
- [ ] **Step 3: Implement.** `swing` in `skeleton.pyx`; `floors` tracks per row the kept previous entry, `step` and `big` in its one pass and takes `max(4u, noise, swing)` on rows not of one sign. `Side.tolerances` computes `step` over `j = 0 .. n - 1` through `at(q, j)` (across runs) for rows not of one sign, with `big = s.r`. Rebuild under the 4G cap.
- [ ] **Step 4: Run it.** The command of Step 2. Expected: PASS, and every existing parity test still passes.
- [ ] **Step 5: Commit.** `fix: the core H² takes the floor of rows of both signs`.

### Task 3: Spec, docs and measurements

**Files:**
- Modify: the spec (Sections 4, 6.3, 11, new Section 15), `docs/backends-and-accuracy.md` where it names noise, `docs/reference/changelog.md` (Unreleased, symptom first)

- [ ] **Step 1: Measure** at $n = 2048$ and 8192 with the core H²: ranks, exact share, warnings and largest error on sampled-10, sampled-40, Airy, screened-30 and gaussian at $10^{-12}$ and the default `eps`; `auto`'s choice on the oscillating kernels at the default `eps`; build time against master (interleaved, quiet machine).
- [ ] **Step 2: Spec.** Goal 2 gains the $\kappa$ term as criterion 4 of the core spec states it; Section 6.3's floor names both models; Section 11 "Noise in the samples" points to Section 15; Section 15 holds the spec changes and Step 1's numbers.
- [ ] **Step 3: Docs and changelog.** Then `mkdocs build --strict` if the docs build runs locally.
- [ ] **Step 4: Commit.** `docs: M10e, the H² floor of rows of both signs, measured`.
