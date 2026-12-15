# M11c: `backend="exp"`, sums of exponentials Implementation Plan

Date: 2026-12-15. Executed the same day. This plan records the tasks as built, with the spec changes that came out of building them.

**Goal:** `backend="exp"` sums difference kernels on Uniform grids and homogeneous kernels on Log grids by one sum of exponentials per side of the diagonal. It meets `eps` or raises, and `"auto"` never takes it.

**Architecture:** `backends/exp.py` holds the fit, its check and `apply`, in NumPy and SciPy for both planners. It reads a Toeplitz form through `fft.on_lags`, which the FFT shares. `plan.EVEN` names the two backends that need such a form.

**Spec:** `docs/superpowers/specs/2026-12-15-product-and-exponential-far-fields-design.md` (Sections 3, 5.4 to 5.6, 6).

## Global Constraints

- Goal 7: the error at every lag is at most $\max(\varepsilon, 10^{-13})$ of the envelope, or the plan raises.
- Every count has a limit with a clear `ValueError`.
- Docstrings at most 3 non-blank lines, lines at most 120 characters, no comments in tests.

## Tasks

- [x] **1. Fit and check** on the lags of the grid, with the limits of Section 5.6. Tests: every built-in with a Toeplitz form at four `eps`, kernels that must raise, the `eps` that an error names.
- [x] **2. `apply`** by boxes of 48 targets, with the two-level steps and the near lags in one shared block. Tests: parts of the line, one-sided supports, shifts, zero weights, left-out pairs, complex data, columns, 200,000 nodes as `slow`.
- [x] **3. Plans**: `choose` in both planners, the refusal of plans without Toeplitz sums, `estimate_error`, `summary()`. Tests: plans against the dense backend in both planners.
- [x] **4. Docs**: backends page, API reference, example page 105, changelog, spec.

## Measurements

At $\varepsilon = 10^{-12}$, one column, median of 15 executes on one core:

| kernel | $n$ | plan | `execute` | $T$ | FMM: plan | `execute` | $T$ |
|---|---|---|---|---|---|---|---|
| `riesz(0.5)`, Uniform | 10,000 | 0.25 s | 0.47 ms | 0.36 MB | 0.05 s | 0.55 ms | 2.22 MB |
| `exponential(2)`, Uniform | 10,000 | 0.12 s | 0.34 ms | 0.27 MB | 0.07 s | 0.50 ms | 2.11 MB |
| `abel()`, Log | 10,000 | 0.08 s | 0.29 ms | 0.31 MB | 0.05 s | 0.38 ms | 2.01 MB |
| `stieltjes()`, Log | 10,000 | 0.09 s | 0.40 ms | 0.33 MB | 0.03 s | 0.38 ms | 0.39 MB |
| `thin_disc()`, Log, shift 0.5 | 10,000 | 0.13 s | 0.44 ms | 0.35 MB | 0.06 s | 0.52 ms | 0.61 MB |
| `riesz(0.5)`, Uniform | 100,000 | 0.79 s | 4.39 ms | 2.58 MB | 0.43 s | 5.76 ms | 23.74 MB |
| `exponential(2)`, Uniform | 100,000 | 0.81 s | 2.41 ms | 2.43 MB | 0.72 s | 5.32 ms | 23.00 MB |
| `abel()`, Log | 100,000 | 0.57 s | 2.41 ms | 2.49 MB | 0.44 s | 4.12 ms | 22.78 MB |
| `stieltjes()`, Log | 100,000 | 0.42 s | 2.87 ms | 2.52 MB | 0.28 s | 3.17 ms | 2.20 MB |
| `thin_disc()`, Log, shift 0.5 | 100,000 | 0.75 s | 4.05 ms | 2.56 MB | 0.54 s | 4.45 ms | 3.32 MB |

The results agree with the FMM to $8 \times 10^{-15}$ of the largest output. At $n = 10^6$ the errors of `apply` stay at or below those of the check.

## Review

Neon (high effort) reviewed `e51edb3..bda05b1`. It confirmed the pairs of every layout, the check, the plans of both planners and the numbers in the docs, and found faults at extreme inputs. Each fix has a test that fails without it, where a test can reach it.

| finding | fix |
|---|---|
| `IndexError` where no rate is left: a kernel of a few lags, a far spike, a sign flip per lag, `riemann_liouville(75)` | the plan raises that no sum fits |
| `inf` or lost digits on Log grids over many decades, since $y^{\,q+1}$ came last, and on kernels with values near $10^{308}$ or $10^{-307}$ | the tilt of the FFT, and powers of 2 from $\ell$ and $c$ into $\rho$ |
| errors from SciPy and overflow warnings on kernels that grow by hundreds of e-folds | rates that would overflow drop out, and the padding after the last box overflows in silence |
| `nan` would pass the check | the check asks for an error at or below the bar |
| the `eps` that an error names: above the largest `eps` allowed, or from a second fit that failed or was worse | the better fit counts, and an error of $10^{-2}$ or more says that no sum fits |
| empty slices for targets off the sources (`Points` built by hand only) | the far lags are clamped to the grid |
| docs: `Sampled` kernels, the limits shared with `"fft"`, bytes per node | corrected |

Kept as it is: values of the kernel below $10^{-292}$ of the largest count as that share.

## Spec changes

Section 8 of the spec lists them, for the author to review.
