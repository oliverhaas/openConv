# M7d5d: Interpolation of Sampled Kernels in C Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The equidistant polynomials of `Sampled` kernels between their samples come from one C loop instead of a dozen NumPy passes over arrays of 17 columns, so that warm plans of `Sampled` and split kernels spend most of their time outside the interpolation, bit for bit with today's plans and results.

**Architecture:** A new Cython module `openconv._core.lattice` holds `polynomial`, which does per point what `sampled._polynomial` does per array: the barycentric weights $w_k / (s - x_k)$ of the window of `degree + 1` samples around sample `c`, clamped to the samples, their sums in NumPy's pairwise order, the value in the scale of `c`, the Lebesgue constant and the largest |value|. The logs of the samples stay NumPy's: `Lattice` keeps `log |samples|` as a field that `_lattice` computes once, and `polynomial` reads them where the scale is not 0. `np.exp` stays in `Lattice._at`. `sampled._polynomial` goes; `Lattice._at` and `_held` call the C function.

**Tech Stack:** Python 3.14, NumPy, Cython 3, pytest with pytest-xdist, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Sections 8.21, 8.22, 8.23 and 9. Behavior reference: `src/openconv/kernels/sampled.py` (`Lattice`, `_lattice`, `_held`, `_polynomial`, `WEIGHTS`).

**Paths.** The repository is `/home/ohaas/phd/openConv`. Facts probed on `c6561f6` with `prof.py` in the session scratchpad's `m7d5d` folder, 2026-11-08, warm plans, best of 4, on a machine under load (so the shares hold, the times do not):
- `_polynomial` takes 206 of 228 ms of the `gaussian` samples at $n = 10^4$, 52 of 78 ms at 2000; 164 of 274 ms of the split kernel at $10^4$, 36 of 66 ms at 2000; 15 of 31 ms of the chain at 1025.
- `_held` takes 47 ms of the `gaussian` at $10^4$ and 157 ms of the split at $10^4$, almost all of it in `_polynomial`.
- NumPy 2.5.4 sums a row of 15 or 17 float64 as `0.0 + pairwise(row)`: `r[j] = x[j]` for $j < 8$, `r[j] += x[i + j]` for $i = 8, 16, \ldots$ while $i < n - n \bmod 8$, then `((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))`, then the rest in order; a row of negative zeros sums to +0.0. Its `max` of a row propagates NaN.
- This CPU has no AVX-512F; NumPy's `log` and `exp` can differ from libm on machines that have it, so both stay in NumPy.

Tests and scripts run throttled and in a memory cap, as in the M7d5b plan (`P2`, `P4`, `P6`, the GMP environment). A new `.pyx` joins the list of modules that the rebuild command imports.

## Global Constraints

- Every plan and every result stays bit for bit: `polynomial` returns exactly what `_polynomial` returned on `c6561f6`, on the same machine, NaN for NaN.
- `log` and `exp` stay NumPy's; the C loop takes no transcendental function.
- No FMA contraction and no reassociation: `setup.py` already compiles every module with `-ffp-contract=off` and without `-ffast-math`; the loop sums in NumPy's order.
- The C function checks its inputs before the loop: a sample index past the samples, arrays of different lengths, fewer samples than weights, or more than `MAX_WEIGHTS = 64` weights raise `ValueError`, never read past an array.
- No FFT anywhere; it is never a fast path.

## Review Focus

1. **Samples that are NaN, infinite or zero in a window**: a kernel sampled where it is infinite, or log scale next to a zero. Expected: the NaN, inf or -inf that NumPy gives, at the same points. Test: the NaN, inf and zero rows of `test_the_polynomial_between_samples_matches_numpy_bit_for_bit`.
2. **Windows clamped at the first and last samples, and exactly `degree + 1` samples**: Expected: the same clamp as `np.clip(c - degree // 2, 0, n - degree - 1)`. Test: the rows with `c` at 0, 1, $n - 2$, $n - 1$ and the row with 17 samples.
3. **Read-only arrays and arrays from fancy indexing**: samples that a user passed read-only, and `s[between]`. Expected: accepted. Test: the read-only row.
4. **Inputs that would read past an array**: Expected: `ValueError`. Test: `test_the_polynomial_rejects_inputs_that_leave_its_arrays`.
5. **Calls from several threads**: the FMM evaluates kernels while other plans run. Expected: no shared state, the GIL released only around the loop. Test: none; the reviewer checks the module for globals that the loop writes.

---

### Task 1: The polynomial in C

**Files:**
- Create: `src/openconv/_core/lattice.pyx`, `src/openconv/_core/lattice.pyi`
- Modify: `src/openconv/kernels/sampled.py` (`Lattice`, `_lattice`, `_held`; remove `_polynomial`)
- Test: `tests/test_sampled.py`

**Interfaces:**
- Produces: `openconv._core.lattice.polynomial(samples: np.ndarray, logs: np.ndarray, scale: np.ndarray, s: np.ndarray, c: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]`, with `samples`, `logs`, `s`, `weights` float64, `scale` int8 and `c` int64, all one-dimensional and C-contiguous; `degree = len(weights) - 1`. `MAX_WEIGHTS: int = 64`. `Lattice.logs: np.ndarray`, the last field.

- [ ] **Step 1: Write the failing tests**

In `tests/test_sampled.py`, a reference `numpy_polynomial(samples, scale, s, c, degree)` with the body of `_polynomial` on `c6561f6` (it takes `sampled.WEIGHTS`), and a helper `bits(x)` that maps every NaN to `np.nan` and views the result as `np.uint64`.

`test_the_polynomial_between_samples_matches_numpy_bit_for_bit`, parametrized over `degree` in `(DEGREE, DEGREE - 2)` and these sample rows, each with a seeded `np.random.default_rng`:
- 40 samples of mixed sign, scale drawn from `(-1, 0, 1)`;
- 40 positive samples, scale 1, with `samples[20] = 0.0` (log -inf);
- 40 samples with `samples[5] = np.nan` and `samples[30] = np.inf`;
- 17 samples, read-only (`flags.writeable = False`);
and over the point counts `(1, 8, 9, 1000)`: `s` uniform in `[0, n - 1]`, its first entries set to `0.5, 1.25, n - 1.5, n - 1.25` where there is room, `c = np.clip(np.rint(s), 0, n - 1).astype(np.int64)`. Assert `bits` of each of the three arrays of `polynomial(samples, np.log(np.abs(samples)), scale, s, c, WEIGHTS[degree])` equals `bits` of the reference's (logs under `np.errstate(divide="ignore", invalid="ignore")`).

`test_the_polynomial_rejects_inputs_that_leave_its_arrays`, parametrized, each `pytest.raises(ValueError)`: `c` with an entry $-1$; `c` with an entry $n$; `s` and `c` of different lengths; `logs` or `scale` shorter than `samples`; 16 samples with 17 weights; 65 weights.

- [ ] **Step 2: Run them to see them fail**

Run: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_sampled.py -k polynomial`
Expected: FAIL with `ModuleNotFoundError: No module named 'openconv._core.lattice'`.

- [ ] **Step 3: Write `lattice.pyx` and `lattice.pyi`**

Directives as in `dense.pyx` (`boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True`). `polynomial` checks the inputs, allocates the three outputs, and runs the loop under `with nogil` into stack arrays of `MAX_WEIGHTS` doubles per point. Per point: `lo = min(max(c - degree // 2, 0), n - degree - 1)`; `q[k] = weights[k] / (s - (double)(lo + k))`; `v[k] = logs[lo + k]` where `scale[c] != 0`, else `samples[lo + k]`; `total = 0.0 + pairwise(q)`; value `(0.0 + pairwise(q[k] * v[k])) / total`; Lebesgue `(0.0 + pairwise(fabs(q[k]))) / fabs(total)`; size the largest `fabs(v[k])`, NaN once any is NaN. `pairwise(x, m)` is NumPy's for $m \le 128$: a plain sum from 0.0 for $m < 8$, else the eight accumulators of the Paths above. Index errors found in the loop raise after it. The `.pyi` names `MAX_WEIGHTS` and `polynomial`.

- [ ] **Step 4: Build and run the tests**

Run the rebuild with `openconv._core.lattice` added, then: `PYTHONPATH=$PWD/src $P2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_sampled.py -k polynomial`
Expected: PASS.

- [ ] **Step 5: Use it in `sampled.py`**

`Lattice` takes a last field `logs: np.ndarray  # log |samples|, which the polynomial around a sample of scale 1 or -1 takes`. `_lattice` computes `logs = np.log(np.abs(samples))` once under `np.errstate(divide="ignore", invalid="ignore")` and passes it to both `_held` calls (`_held(samples, logs, scale, eps)`) and to `Lattice`. `Lattice._at` and `_held` call `lattice.polynomial(..., WEIGHTS[degree])` with `c` as int64; `_polynomial` goes, and its docstring moves to `polynomial`.

- [ ] **Step 6: Run the Sampled tests**

Run: `OPENCONV_TEST_CACHE=$SP/m7d5d/cache PYTHONPATH=$PWD/src $P4 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4 tests/test_sampled.py tests/test_diagnostics.py tests/test_limits.py`
Expected: PASS.

- [ ] **Step 7: Revert check**

Replace `0.0 + pairwise(q)` by a plain sum in index order for one run. Expected: the bit-for-bit test fails. Restore and rebuild.

- [ ] **Step 8: Commit**

```bash
git add src/openconv/_core/lattice.pyx src/openconv/_core/lattice.pyi src/openconv/kernels/sampled.py tests/test_sampled.py
git commit -m "perf: interpolate Sampled kernels between their samples in C"
```

### Task 2: Probes, timing and docs

**Files:**
- Modify: `docs/superpowers/specs/2026-11-01-compiled-core-design.md` (Sections 8, 9), `docs/reference/changelog.md`

- [ ] **Step 1: Probe bit for bit**

A probe in the scratchpad plans the eight cases of `prof.py` and the `Sampled` kernels of `test_sampled.py` (gaussian, causal_exponential, hilbert, abel, at output shifts 0 and 0.5, dense and FMM) on the main tree (`c6561f6`) and on the branch, each with its own `OPENCONV_CACHE_DIR`, and compares C (as CSR data, indices, indptr), T where dense, and one result per plan bitwise.
Expected: every array identical.

- [ ] **Step 2: Time warm plans**

On a quiet machine (no load above 2 from other jobs), interleaved, best of 4, old against new: the cases of `prof.py`. Record the plan time and the time in `polynomial` (or `_polynomial`), `_held` and `Lattice._at`.

- [ ] **Step 3: Write the docs**

A new Section 8.24 with the table of Step 2, the probe of Step 1 and what changed. Section 9: M7d in thirteen plans, M7d5 in four, M7d5d the interpolation of `Sampled` kernels in C (Section 8.24). Changelog, symptom first: warm plans of `Sampled` and split kernels set up faster, with the times; no action is needed.

- [ ] **Step 4: Check and run the suite**

Run: ty, `uv run ruff check . && uv run ruff format --check .`, `uv run mkdocs build --strict -d $SP/m7d5d/site`, and the default suite with `OPENCONV_TEST_CACHE=$SP/m7d5d/cache PYTHONPATH=$PWD/src $P6 .venv/bin/python -m pytest -p no:cacheprovider -q -n 4`.
Expected: clean, and the suite passes.

- [ ] **Step 5: Commit**

```bash
git add docs
git commit -m "docs: record the interpolation of Sampled kernels in C"
```
