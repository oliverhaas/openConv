# M11b: running sums and a memory cap under `"auto"` Implementation Plan

Date: 2026-12-15. Executed the same day. This plan records the tasks as built, with the spec changes that came out of building them.

**Goal:** `backend="auto"` takes the running sums where the kernel passes their check, and no plan under `"auto"` holds more than 20 kB per node without saying so.

**Architecture:** `backends.automatic` (Python planner) and `core.automatic` (core) try the running sums, then the far fields on a budget, then `backends.last`: the dense matrix or the error. `memory.Budget` counts the bytes of an FMM as it builds, in `backends/fmm.py` and `_core/fmm.pyx`. The H² already took a budget.

**Spec:** `docs/superpowers/specs/2026-12-15-product-and-exponential-far-fields-design.md` (Sections 3, 5.3, 5.6, 6).

## Global Constraints

- Goal 5: the failed check adds at most 5 % to the time `"auto"` takes to build $T$.
- Goal 6: at most 20 kB per node under `"auto"`, else an error that says what to do.
- A plan that names its backend keeps its result and has no cap.
- Docstrings at most 3 non-blank lines, lines at most 120 characters, no comments in tests.

## Tasks

- [x] **1. Budget of the FMM**: `memory.Budget`, `budget` in `FMM` and `CoreFMM`, the bound per level in `traverse`, the bytes per chunk in `admit`. Tests: both FMMs stop above the leaves on a kernel that does not compress, and build within a budget that fits.
- [x] **2. Order of `"auto"`** in both planners, with `last` for the dense matrix and the error. Tests: what `"auto"` keeps on every built-in, the standing wave at $k = 100$ and $10^5$ nodes under 2 GB, the dense matrix at 2100 nodes and the error at 2600.
- [x] **3. `summary()`** says why `"auto"` took running sums or the dense matrix.
- [x] **4. Goal 5**: the rows and draws of the check are made call by call, so a kernel that fails the first call pays for 16 blocks a side and not for all. Kernel values outside the support are not computed.
- [x] **5. Docs**: backends page, API reference, example page 105, changelog, benchmarks.

## The cost of the check (goal 5)

The failed check against the build of both far fields in the core, best of 5 (of 2 at $10^4$), $\varepsilon = 2.2 \times 10^{-15}$:

| kernel | 500 | 2000 | 10,000 |
|---|---|---|---|
| `gaussian()` on Uniform | 4.9 % | 2.3 % | 1.7 % |
| `riemann_liouville()` on Uniform | 4.8 % | 3.9 % | 3.5 % |
| `abel()` on Log | 7.5 % | 5.3 % | 4.5 % |
| `abel_inverse_kernel()` on Log | 7.6 % | 5.4 % | 4.4 % |
| `cormack()` on Log | 7.5 % | 4.9 % | 3.7 % |
| `erdelyi_kober()` on Log | 7.1 % | 5.1 % | 3.8 % |
| the 11 others | at most 4.6 % | at most 3.0 % | at most 3.0 % |

The check takes 0.5 to 0.9 ms at 500 nodes and 1.2 to 1.7 ms at $10^4$. It was up to 5.3 ms at $10^4$ before task 4.

## Review

Neon (Gemini 4) reviewed the diff read-only. One critical finding, one important one in part and the rest held, and are fixed with tests:

- A one-sided kernel that reaches 2 to 5 steps passed the check on Log and Atomic grids, with results up to 9.5 % off: next to $r_0$ a block has nonzero values at its first 4 targets only, and the check read one of them. It reads all 4 now. M11a has the same fault under `backend="separable"`.
- `"auto"` reported the cap on a kernel that is NaN or infinite on part of the grid. It names the pair now.
- The docs said that `"auto"` counts the nodes of the full line under parity. That holds for the limits on $n$, not for the 20 kB, which are per node of the grid.
- The budget of the FMM on scattered points counted sources of zero weight. It leaves them out now. The bound above the leaves stays about the least and not exactly the least: pairs of boxes near a curve can split and all their children drop. That needs some 140 split boxes per box to refuse an FMM that fits, and then the H² or the named backend takes over.
- The core had no test that the FMM stops above its leaves, and a test docstring was wrong.

## Slow tests

The slow tests are not part of the merge gate. A run of them on master showed 24 failing rows, none of them a wrong result:

- 16 rows of `test_core.py` on plans that the core hands to the Python planner, as its guard on the size of the weights asks, and that were missing from a list in the test. The test now asks the Python planner whether the guard applies.
- 7 order rows that compared steps on both sides of $h = 0.0365$, where the shapes near the axis (M9e) set in. They compare steps on one side now.
- One row that passes alone and in a run of 861 rows. Its failure did not come back.

## Spec changes

Section 8 of the spec lists them, for the author to review.
