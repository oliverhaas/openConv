# M7d5c: Near Blocks of the Toeplitz Form Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `fmm.diagonals` finds the first pair whose term is not finite in one pass per offset instead of one `np.isin` per entry, so that warm FMM plans of difference kernels that are infinite somewhere in a near block spend no more time there than the rest of the near field. This is the gain that design Section 8.22 names.

**Architecture:** `diagonals` builds one block of the Toeplitz form per offset of near leaves. For each entry of a block that is not finite, it lists the pairs of every target leaf at that entry, keeps those with a weight that are not left out (one `np.isin` against the left-out codes), takes the first, and zeroes the entry. The first pair of all is the minimum of the codes `i * n + j` of the kept pairs, since $0 \le j < n$. The new loop takes all entries of a block at once, tests membership with `np.searchsorted` on the sorted unique left-out codes, and keeps the running minimum, in chunks that bound the arrays.

**Tech Stack:** Python 3.14, NumPy, SciPy, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 8.22 and 9. Behavior reference: `src/openconv/backends/fmm.py` (`diagonals`, `FMM.__init__`), `src/openconv/backends/dense.py` (`NotFiniteError`).

**Paths.** The repository is `/home/ohaas/phd/openConv`. Facts probed on `328599f` with `prof.py` in the session scratchpad's `m7d5c` folder, 2026-11-08, warm plans, best of 4:
- `diagonals` takes 6.6 of 17.4 ms of `riesz(0.5)` and of `logarithmic()` at $n = 2000$, 18.5 of 59.6 ms at $10^4$; 49 of 97 ms of the split kernel of Section 8.22 at 2000; 49 of 62 ms and 98 of 128 ms of the chain at 257 and 1025; 2.0 and 0.2 ms of `gaussian(0.1)`.
- Under a profiler the time goes to `np.isin`, 919 calls in the chain plan at 257.

Tests and scripts run throttled and in a memory cap, as in the M7d5b plan (`P2`, `P4`, `P6`, the GMP environment).

## Global Constraints

- The pair that `NotFiniteError` names stays the pair it names on `328599f`, for every backend: the first in the order of targets, then sources, that has a weight and is not left out.
- The near blocks, `Diagonals` and every result stay bit for bit.
- Memory: no array of the new loop holds more than $2^{20}$ entries at once.
- No FFT anywhere; it is never a fast path.

## Review Focus

1. **A non-finite entry at a leaf offset other than 0**: a kernel infinite at $|u| = 100h$. Expected: the pair that `Dense` names. Test: the "toeplitz far" row of `test_terms_that_are_not_finite_raise_at_the_same_pair_as_dense`.
2. **Every pair of an entry left out or of weight zero**: Expected: no error, the entry zeroed. Test: `test_left_out_pairs_and_zero_weights_can_hold_infinite_terms` and the `left_out_twice` rows.
3. **Pairs past the last target or source**: the padded leaves. Expected: never reported. Test: the "toeplitz" rows at $n = 3000$, which pad the last leaf.
4. **A block with many non-finite entries**: Expected: the chunks bound memory. Test: none beyond the probes; the reviewer checks the chunk bound.
5. **Output shift and first output**: `first > 0` and `theta != 0`. Expected: the same pairs as before. Test: the existing rows with a later first node.

---

### Task 1: One pass per block

**Files:**
- Modify: `src/openconv/backends/fmm.py` (`diagonals`)
- Test: `tests/test_fmm.py`

- [ ] **Step 1: Write the characterization test**

Add a case "toeplitz far" to `bad(case)`: the Toeplitz core `1 / u + 1 / (u * u - (100 * h) ** 2)` on the same steps of $2^{-12}$, the kernel `1 / (t - s) + 1 / ((t - s) ** 2 - (100 * h) ** 2)`, left out on the whole diagonal and at the pairs $(i, i + 100)$ for $i < 10$, and add it to the parameters of `test_terms_that_are_not_finite_raise_at_the_same_pair_as_dense`. Assert also that the pair is $(10, 110)$.

- [ ] **Step 2: Run it on the old code**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_fmm.py -k "not_finite"`
Expected: PASS (it pins the behavior that Step 3 keeps).

- [ ] **Step 3: Rewrite the loop**

In `diagonals`, per offset: `bad = ~np.isfinite(v)`; for chunks of the rows of `np.nonzero(bad)` such that chunk length times `len(at)` stays within $2^{20}$, form `i` and `j` of every target leaf, keep `on`, codes `i * n + j` where `w[j] != 0`, drop the codes in `left_out` by `np.searchsorted`, and keep the minimum; then `v[bad] = 0.0`. Return the minimum code as `(code // n, code % n)`, or None.

- [ ] **Step 4: Run the FMM tests**

Run: `PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_fmm.py`
Expected: PASS.

- [ ] **Step 5: Revert check**

Drop the left-out filter for one run. Expected: the "toeplitz far" row fails at its pair. Restore.

- [ ] **Step 6: Commit**

```bash
git add src/openconv/backends/fmm.py tests/test_fmm.py
git commit -m "perf: find the first infinite term of the near blocks in one pass per block"
```

### Task 2: Timing and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 8, 9), `docs/reference/changelog.md`

- [ ] **Step 1: Time warm plans**

Time on a quiet machine, interleaved, best of 4, old (`328599f`, the main tree) against new: the cases of `prof.py`. Record the plan and the time in `diagonals`.

- [ ] **Step 2: Write the docs**

A new Section 8.23 with the table of Step 1 and what changed. Section 9: M7d5 in three plans, M7d5c the near blocks (Section 8.23). Changelog, symptom first: warm FMM plans of kernels infinite at $t = s$ or elsewhere in a near block set up faster, with the times.

- [ ] **Step 3: Check and run the suite**

Run: ty, `uv run ruff check . && uv run ruff format --check .`, `uv run mkdocs build --strict -d $SP/m7d5c/site`, and the default suite with `P6 ... -n 4`.
Expected: clean, and the suite passes.

- [ ] **Step 4: Commit**

```bash
git add docs
git commit -m "docs: record the near blocks of the Toeplitz form in one pass"
```
