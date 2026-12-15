# M11a: running sums for product kernels Implementation Plan

Date: 2026-12-15. Executed the same day. This plan records the tasks as built, with the spec changes that came out of building them.

**Goal:** `backend="separable"` applies $T$ by two running totals where the kernel is one product $u(y)\, v(r)$ on each side of $r = y$, found and checked from kernel values alone, in the Python planner and the core.

**Architecture:** `backends/separable.py` sorts the points, groups the targets by 4, finds the factors of each side from anchor sources (`Sweep`), checks them as it goes and stores near blocks on the diagonal. `Separable.apply` is the reference in NumPy. `core.CoreSeparable` is the same builder on kernel values from `Kern.outer`, and `_core/separable.pyx` applies $T f + C f$ in one call.

**Spec:** `docs/superpowers/specs/2026-12-15-product-and-exponential-far-fields-design.md` (Sections 3, 5.1, 5.2, 5.5, 5.6, 6).

## Global Constraints

- Goal 2: each output errs by at most $\max(\varepsilon, 10^{-13}) \sum \lvert K w f \rvert$ plus the rounding term of criterion 4.
- A kernel that fails the check raises `ValueError` with the $y$ and $r$ of the worst pair seen.
- Docstrings at most 3 non-blank lines, lines at most 120 characters, no comments in tests.
- `"auto"` stays as it is. It takes the running sums in M11b.

## Tasks

- [x] **1. Builder and NumPy apply** (`backends/separable.py`): `diagonal`, `Sweep.take`, `Sweep.finish`, `Sweep.check`, `near`, `running`. Tests: every product kernel on five grids at four `eps`, kernels that must fail, features of `Points`.
- [x] **2. Planners**: `NAMES`, `choose` in both planners, `NotProductError` named by $y$ and $r$ in `plan.py`, the line of $T$ in `summary()`.
- [x] **3. Core**: `_core/separable.pyx` and its stub, `core.CoreSeparable`, values that are not finite go back to the Python planner.
- [x] **4. Gates of goal 4** at $n = 10^5$, one column, the backends timed in turn (below).
- [x] **5. Docs**: backends page, API reference, example page 105, changelog.

## Results at $n = 10^5$, $\varepsilon = 10^{-12}$

| kernel | grid | running sums (ms) | FMM (ms) | H² (ms) | gain |
|---|---|---|---|---|---|
| `exponential(2)` | Uniform | 0.450 | 4.14 | 2.82 | 6.3 |
| `causal_exponential(1)` | Uniform | 0.412 | 3.04 | 2.38 | 5.8 |
| `running_integral()` | Uniform | 0.431 | 3.08 | 2.30 | 5.3 |
| `multipole(2)` | Log | 0.421 | 4.13 | 2.84 | 6.7 |
| `multipole(2)` | Atomic | 0.444 | 16.0 | 8.33 | 18.8 |
| `screened_multipole(0, 3)` | Atomic | 0.443 | 18.7 | 8.31 | 18.8 |
| `screened_multipole(2, 30)` | Atomic | 0.451 | 77.4 | 8.44 | 18.7 |
| `screened_multipole(0, 100)` | Atomic | 0.502 | 119 | 26.6 | 53 |
| standing wave, $k = 10$ | Atomic | 0.448 | not timed | 6.59 | 14.7 |
| standing wave, $k = 100$ | Atomic | 0.456 | not timed | 6.62 | 14.5 |

$T$ holds 68 bytes per node on all of them and builds in 0.42 s for `exponential(2)` and 0.55 s for `screened_multipole(0, 3)` (timed after the review fixes, on a busy machine). A whole plan takes as long as with the FMM: 1.3 against 0.9 s and 4.7 against 4.5 s, most of it the analysis and the Bessel functions. The gate asked for a gain of 5 and at most 100 bytes.

## Review

Neon (Gemini 4) reviewed the diff read-only and reported 11 findings. Nine held and are fixed with tests:

- The threshold of the check had a term for the largest slope of $\log \lvert K \rvert$ in a block. Next to a zero of the kernel it let products off by up to 10 % pass. The term is gone.
- Weights and scales far from 1 took factors to zero or infinity after the check, and lifted values that the check had dropped. They are shared out by a power of 2, and the smallest value that counts follows their size.
- Infinite factors of rows and columns that the plan leaves out gave NaN or an error.
- A product whose anchor before underflows at every row of a block raised.
- The core took points out of order without sorting them. `CoreSeparable` now hands them to the Python planner.
- The error message and the docs on `eps`.

Two did not: the generated C does check for exceptions after `side()`, and plans without sources do not occur, as a grid has at least 2 nodes.

Checking the fixes showed one more: at $10^5$ nodes `multipole(20)` and higher on Log grids raised, as the roundings of hundreds of carries added up. Carries are now measured against one anchor far back, and ratios fitted over the rows of the check. `multipole(60)` passes.

One limit stays: a product written as one exponential of two large terms that cancel, such as $e^{50 y - 100 r}$ at $y = 7$, can raise.

## Spec changes

Section 8 of the spec lists them, for the author to review.
