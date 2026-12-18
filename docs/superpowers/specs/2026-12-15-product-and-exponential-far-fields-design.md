# Product kernels, a memory cap and exponential sums: design for M11

Date: 2026-12-15. Extends `2026-09-28-openconv-core-design.md` (the core spec), Section 11, and `2026-11-21-black-box-far-field-design.md` (the H² spec), Sections 6.5 and 13. Status: approved by the author on 2026-12-15.

## 1. Intent

The author wants `"auto"` to take oscillating kernels too, and to stop plans that would need far too much memory. They asked whether sums of exponentials can serve as the far field. The probes answer that in two parts:

- **Kernels that are one product on each side of $r = y$**, $K = u(y)\, v(r)$, need no far field at all. Two running sums replace it, and they were 5.9 to 12.6 times faster than the better of the FMM and the H².
- **All other kernels** need 34 to 152 exponentials at $10^{-12}$. That is often faster on even grids, but the fit is fragile and often misses $10^{-12}$.

The author's ruling: a limit on the number of exponentials is fine, a speedup of 1.6 does not matter, and "accuracy and robustness and simplicity become more important". The fit stays in the package for now, but out of `"auto"`.

So M11 adds three things:

1. `backend="separable"`: running sums for product kernels. `"auto"` tries it first.
2. A memory cap for `"auto"`, with a clear error.
3. `backend="exp"`: the sum of exponentials, by name only.

### In plain words

If the kernel is $u(y)\, v(r)$ for all $r < y$, then $\sum_{r < y} u(y)\, v(r)\, f(r)$ is $u(y)$ times a running total of $v f$. Each new output adds a few sources to the total. Nothing is approximated, so there is no far field to build and nothing to tune.

## 2. What the probes showed

Scripts and results: `notes/separable/` in the worktree `probe-separable` (not in git). All at $n = 10^5$, one thread, on a machine in use, with the methods timed in turn. "Worst error" is the largest $\lvert \Delta K_{ij} \rvert$ over the kernel's envelope on 40 whole columns, so it bounds the error for any data.

**Product kernels** (`boxbar.py`, `boxbarv.py`; $\varepsilon = 10^{-12}$ for the FMM and the H²):

| kernel | grid | running sums (ms) | FMM (ms) | H² (ms) | worst error |
|---|---|---|---|---|---|
| `exponential(2)` | Uniform | 0.43 | 4.11 | 2.59 | 4.9e-15 |
| `causal_exponential(1)` | Uniform | 0.36 | 3.11 | 2.23 | 4.4e-15 |
| `running_integral()` | Uniform | 0.35 | 3.02 | 2.10 | 5.3e-15 |
| `multipole(2)` | Log | 0.47 | 4.47 | 2.78 | 9.6e-15 |
| `multipole(2)` | Atomic | 0.74 | 17.9 | 9.30 | 1.6e-14 |

**Products found from kernel values alone** (`probe.py`, Atomic grid, two columns of data). The probe read the step from row to row off the kernel at a shared source, with nothing declared:

| kernel | running sums (ms) | FMM (ms) | H² (ms) | build: sums / FMM / H² (s) | held: sums / FMM / H² (MB) | error per output |
|---|---|---|---|---|---|---|
| `multipole(2)` | 1.8 | 23 | 11 | 0.03 / 0.46 / 7.5 | 15 / 177 / 91 | 4.2e-14 |
| `screened_multipole(0, 3)` | 1.8 | 44 | 11 | 0.29 / 0.45 / 7.8 | 15 / 145 / 91 | 3.0e-14 |
| `screened_multipole(2, 30)` | 1.8 | 164 | 13 | 0.33 / 0.88 / 10 | 15 / 198 / 117 | 3.2e-14 |
| `screened_multipole(0, 100)` | 1.8 | 176 | 38 | 0.31 / 0.80 / 29 | 15 / 173 / 431 | 7.9e-15 |
| $\sin(k r_<) \cos(k r_>)/k$, $k = 10$ | 1.8 | 53 | 9.6 | 0.04 / 3.6 / 8.8 | 15 / 692 / 70 | 1.5e-15 |
| the same, $k = 100$ | 1.8 | killed at 4 GB | 9.5 | 0.04 / none / 9.0 | 15 / none / 70 | 1.2e-16 |

- `"auto"` builds the FMM first, so the last row fails today on a machine with 4 GB, although the H² needs 70 MB.
- The same wave written as a sum, $\sin(k(r_< + r_>)) + \sin(k(r_< - r_>))$, has rounding that is not a product. The probe's row-to-row steps then err by $5 \times 10^{-11}$ to $8 \times 10^{-9}$ of the largest output. A check at a second source showed it ($2 \times 10^{-11}$ to $7.5 \times 10^{-9}$, against at most $1.9 \times 10^{-13}$ on the good kernels). It gave one false alarm, from values that underflow.
- Complex carriers $e^{\pm iky}$ lose digits near the zeros of the wave: $2 \times 10^{-11}$ to $5 \times 10^{-11}$ per output. Real products do not.

**Sums of exponentials**, with matrix products in and out of each box of nodes and one diagonal step per box:

| kernels | terms, both sides | speed against the better of FMM and H² | worst error |
|---|---|---|---|
| 17 on Uniform and Log grids | 41 to 152 | 1.2 to 4.2 times faster, 12 of them more than 2 times | 7e-13 to 3e-10 |
| 7 on the Atomic grid | 34 to 94 | 1.9 times slower to 1.6 times faster | 5e-13 to 1.7e-12 |

- No kernel tested needs between 3 and 33 terms at $10^{-12}$: either one per side, or 34 and more. A limit of 25 terms therefore picks the product kernels and nothing else, and no fit is needed to find those.
- The smooth kernels stop near $10^{-12}$, the waves and $J_0$ near $2 \times 10^{-11}$ and sinc near $3 \times 10^{-10}$. The fit fails on the Gaussian.
- On uneven grids each box needs its own matrices, 0.9 to 1.9 kB per node read at every apply. That is why the gain is gone there.
- The fit took 0.7 to 41 s in the probe's Python.

## 3. Goals

1. **Product kernels.** `backend="separable"` builds $T$ from kernel values alone, on every grid, for every kernel that is one product on each side of $r = y$. One side can be empty. No declaration, rate or fit.
2. **Accuracy of the sums.** The error of each output is at most $\max(\varepsilon, 10^{-13}) \sum_j \lvert K_{ij} w_j f_j \rvert$ plus the rounding term of criterion 4 of the core spec.
3. **Checked.** A kernel that is not a product fails the check of Section 5.2. `"auto"` then goes on to the FMM and the H², and `backend="separable"` raises `ValueError`.
4. **Speed of the sums** (gates of M11a, $n = 10^5$, on the kernels of the first two tables): $T$ applies at least 5 times faster than the better of the core FMM and the H², and holds at most 100 bytes per node.
5. **`"auto"` stays cheap.** On kernels that fail the check, the check adds at most 5 % to the time `"auto"` takes to build $T$.
6. **No plan runs away.** Under `"auto"`, $T$ holds at most 20 kB per node. Where neither far field fits, the plan raises an error that says what to do.
7. **Exponential sums.** `backend="exp"` takes difference kernels on Uniform grids and homogeneous kernels on Log grids. It meets `eps` or raises.

## 4. Non-goals and anti-goals

Non-goals:

- The fit in `"auto"`.
- `backend="exp"` on uneven grids. The probes found no gain worth the code. The scripts stay in the notes.
- Kernels that are a sum of a few products, such as $e^{-ax} \cos(bx)$ with two. They go to the FMM and the H². A way to declare them can come later.
- `backend="exp"` between the samples of a `Sampled` kernel. The fit reads the kernel at whole lags, so it takes a `Sampled` difference or homogeneous kernel on its own grid. Plans that interpolate raise, as they have no Toeplitz form.
- A cap on plans that name their backend. `"dense"`, `"fmm"`, `"h2"`, `"separable"` and `"exp"` keep their own limits.

Anti-goals:

- Lists of kernels that count as products. The check sees only values.
- Silent loss: no product without its check, no fit past `eps`.
- Limits in seconds, which would make a plan depend on the machine. Limits count terms, samples and bytes.

## 5. Design

### 5.1 Running sums

Targets and sources are sorted in $t$. The targets go in groups of 4. For group $g$, the sources before `lo[g]` go into the running total from the left, those from `hi[g]` on into the total from the right, and those between are summed directly. `lo` and `hi` never move back from group to group. They enclose the diagonal of the group and every left-out pair, so left-out pairs need no case of their own. Where the groups together would sum more than $4 (n_t + n_s)$ columns directly, for $n_t$ targets and $n_s$ sources, the left-out pairs lie away from the diagonal and the check fails.

For the side $r < y$, with an anchor source $c$:

- **In.** $z \mathrel{+}= \sum_j \dfrac{K(y, r_j)}{K(y, c)}\, w_j f_j$ over the sources between `lo[g-1]` and `lo[g]`, a dot product. The ratio is a least-squares fit over the rows of the check (5.2), which averages the roundings of the kernel values and gives the largest rows the most weight.
- **Out.** $g_i \mathrel{+}= K(y_i, c)\, z$ for the targets of the group.
- **Carry.** The anchor stays the same for long stretches. Only where a block holds a source 16 times larger does that source take over, and $z$ is multiplied by $K(y, c) / K(y, c')$. A side has 1 to 181 anchors on the kernels of Section 2 at $n = 2048$.

A step at every block would multiply $n / 4$ rounded ratios, and their errors drift. Even a few hundred anchors drift where every ratio carries the same rounding: $r_<^{30} / r_>^{31}$ on a Log grid of $10^5$ nodes missed by $9 \times 10^{-13}$. So both anchors of a carry are measured against one anchor up to a factor $e^{128}$ back, and the carry is the ratio of the two. The errors then add up only once per $e^{128}$.

The weights and the factors of the outputs are shared out by a power of 2, so that their product with the factors of the kernel stays in float64 wherever the terms do.

The side $r > y$ runs the same way from the right. Zeros of an oscillating $u$ or $v$ are never anchors, as the anchor is the largest of its block. A block whose values all lie below the smallest normal float adds nothing.

$T$ holds 68 bytes per node: 32 for the direct sums, 32 for the factors of both sides and 4 for `lo` and `hi`. Groups of 8 hold 98 and were 4.3 to 4.9 times faster than the H² on three of the kernels, short of goal 4, since the apply waits for memory.

### 5.2 The check

A kernel counts as a product only where its values agree with the sums:

- For each block of at most 4 sources, all its sources against the 4 rows of its group, rows past it at distances of $1, 2, 4, \dots$ groups, the last row, and 8 random rows. The generator is that of the H² (H² spec 6.4), so a plan is the same on every run.
- For each block, its anchor against the sums at the same rows, read through every carry between them.
- An entry can miss by $\lvert K \rvert$ times half of $\max(\varepsilon / 10,\ 10^{-13})$ plus 4 roundings of its arguments: $1 + \lvert \log(\lvert K \rvert / \text{the largest of the block}) \rvert$. Values whose terms lie below the smallest normal float count as zero.
- The first 16 blocks of each side are spread over the grid, and the check stops at the first miss.

Two limits of the threshold:

- A value far below the largest of its block can miss by more than $10^{-13}$ of itself, up to $1.3 \times 10^{-12}$ at the ends of float64.
- A product written as one exponential of two large terms that cancel, such as $e^{50 y - 100 r}$ at $y = 7$, carries their rounding and can fail. The plan then raises.

As in the H², this is an error estimate and not a proof. A bump at one place that no checked row reaches is missed: of 492 plans of kernels close to a product, all raised or met goal 2 but 9, all with a bump two nodes wide at one place.

### 5.3 What `"auto"` does

1. Up to `CORE_DENSE_LIMIT` = 400 nodes (`DENSE_LIMIT` = 2000 in the Python planner): the dense matrix, as now.
2. Otherwise the check of Section 5.2. If it passes, running sums.
3. Otherwise the FMM, stopped where a lower bound of its bytes passes the cap of `AUTO_MAX_BYTES` = 20,000 bytes per node, or of the dense matrix where that is less. The bound counts the operators as they are made, and before each level of boxes what its pairs hold at least: a pair of boxes that is not far holds at least $\min(p^2, n_a n_b)$ numbers further down, for $n_a$ targets and $n_b$ sources, and at the leaves all $n_a n_b$.
4. Then the H². Its budget is 0.8 of the bytes of the FMM as now, and never more than the cap. Where the FMM was stopped, the budget is the cap.
5. If both were stopped: the dense matrix where it fits the cap, $8 n \le 20{,}000$, so up to 2500 nodes. Above that, `ValueError`.

The Python planner builds no H² under `"auto"` (H² spec 13). There the FMM stops at the cap, and step 5 follows.

The error names the size and the way out, for example:

> `T needs more than 20 kB per node at n = 100000 (2 GB) with both the FMM and the H², so backend="auto" stopped. A larger eps can help, or a grid that resolves the kernel. backend="fmm", "h2" or "dense" builds the plan without this limit.`

**What changes for users.** Plans whose FMM holds more than 20 kB per node now take the H² if it fits. The docs give up to 130 kB per node for `eps` above $3.5 \times 10^{-4}$. Plans where both exceed the cap used to build slowly, some with a warning, and now raise. The changelog says both.

### 5.4 The `exp` backend

It takes a Toeplitz form (core spec 11), $\ell_i\, c((j - \text{first} - i - \theta) h)\, \rho_j$, and raises on any other plan, as the FFT does.

**Fit**, one per side, on the lags from 5 steps to the length of the grid. A side with fewer than 128 such lags is summed directly.

1. Split the range into windows $[W/16, W]$ with $W$ growing by 2. Sample each evenly at about 600 lags, and double the samples, up to 2400, while the fit misses between them. Lags are whole numbers: the fit never reads the kernel off the grid.
2. Get the rates of each window from a singular value decomposition of its samples (the shift between the rows of their Hankel matrix). Each rate is one exponential, real or a complex pair. Two kinds of rates are rounding and drop out: those that grow by more than $e^{300}$ over the window, and those that flip their sign at every sample, whose sine is 0 at the samples and arbitrary between them.
3. Pick the rates that the kernel needs by a QR decomposition with column pivoting, from the rates of all windows at once. Rates that grow faster than the kernel, or by more than $e^{700}$ against its envelope, drop out first. Where no rate is left, the plan raises.
4. Fit their coefficients by least squares, weighted by the envelope of the check.

The plan fits at `eps` first. Where that fit misses `eps`, it fits once more at $10^{-13}$ and keeps the better of the two. An error names what that one reached, so a plan at the `eps` that it names passes. Where the second fit fails, the first one counts.

**Check.** On a Toeplitz form every entry of $T$ is $c$ at one of at most $2n$ lags, so the plan checks every lag, not a sample. The error counts against the kernel's envelope: the smaller of the largest $\lvert c \rvert$ at closer lags and at farther lags. If the largest error is above $\max(\varepsilon, 10^{-13})$, the plan raises `ValueError` and names the error it reached:

> `the sum of exponentials reaches 3.4e-10 on this kernel, above eps = 1e-12: pass eps=4e-10 or larger, or another backend`

At the default `eps` many fits raise, so the docs tell users to pass `eps`. Values of $c$ below $10^{-292}$ of the largest on their side count as that share.

**Scales.** The plan moves $y^{\,q+1}$ of a homogeneous kernel from $\ell$ into $c$ and $\rho$ and scales the three by powers of 2, as the FMM and the H² do (core spec 11), and scales each column of data as they do. It raises where the move does not hold, since the fit is accurate to a share of the largest $\lvert c \rvert$ only. Without the scales, a Log grid over 40 decades with the data factor $r^8$ gives `inf` where the dense sum is finite.

**Apply**, per side, with the sources as a matrix of $B$ rows and one column per box:

1. One matrix product takes the sources of every box to its coefficients.
2. One diagonal step per box carries the coefficients on, in two levels: through groups of about $\sqrt{n / B}$ boxes, and then from group to group. No coefficient takes more than about $2 \sqrt{n / B}$ steps, so roundings do not add up: at $n = 10^6$ the errors of `apply` stay at those of the check. One step per box in a single chain drifted to $5 \times 10^{-12}$ over 15,000 steps of the per-node version.
3. One matrix product takes the coefficients to the outputs, and one adds the near lags. Pairs that differ from the shared blocks, such as left-out pairs and the ends, are a small sparse matrix.

A near lag that every output leaves out, such as the diagonal of a singular kernel, is set to 0 in the shared block: adding and subtracting it would leave its rounding in small outputs. $B = 48$ was the best box size on most kernels. The gap of the first far source comes from the node indices, not from rounded positions: positions cost a factor of 2 to 5 in error.

### 5.5 Python and C

The running sums have a Python version, the reference, and a C version for core plans. They have one builder, in Python: core plans pass it their kernel for values in C, and it takes 0.42 to 0.55 s at $n = 10^5$. Only their apply is written twice. The exponential sums have one version, in NumPy and SciPy, for both planners.

- `backends/separable.py` and `_core/separable.pyx`
- `backends/exp.py`

### 5.6 Diagnostics and limits

- **`summary`:** `T: running sums, one product on each side of r = y, 49,998 blocks, 1,249,950 rows checked, largest check error 6.5e-15, 6.8 MB`, and `T: 41 and 41 exponentials, largest error 7.3e-13 over all lags, 2084 boxes, memory`. Under `"auto"` the line also says why, as now.
- **New limits:** `AUTO_MAX_BYTES` = 20,000 per node; `MAX_RATES` = 400 over the windows of a side; `MAX_SAMPLES` = 2400 per window. The fit's limits raise `ValueError` with the cause, after at most 4.3 s at $n = 10^6$.

## 6. Tests

- **Products against the dense backend:** the kernels of Section 2, on Uniform, Log, Sinh, Atomic and DoubleExp grids, at $n = 1024$ by default on every output and 8192 as `slow` on every 127th, at $\varepsilon = 10^{-6}$, $10^{-10}$, $10^{-12}$ and the default, with the bound of goal 2.
- **Every feature of `Points`:** one-sided supports, left-out pairs, parity, output shifts, scale, zero weights, complex data, and data of shape `(n, m)`.
- **Range:** `screened_multipole(0, 100)` where $e^{\kappa r}$ overflows but the terms do not.
- **Kernels that must fail the check** at $\varepsilon = 10^{-12}$: every other built-in, the wave written as a sum at $k = 100$, a product plus a ridge of $10^{-9}$, a sum of two products, and a product with noise of $10^{-10}$.
- **Kernels close to a product** raise or meet goal 2: the wave written as a sum at $k = 1$ to $150$, and noise of $10^{-14}$ to $10^{-11}$.
- **Kernels that must pass it:** the product built-ins, the standing wave at $k = 10$ and 100, and products with zeros on grid nodes.
- **`"auto"`:** which backend it keeps on each built-in; the standing wave at $k = 100$ and $n = 10^5$ under a memory limit of 2 GB; a kernel that passes the cap on both far fields raises; the same kernel at $n = 2000$ takes the dense matrix.
- **`exp`:** on the Uniform and Log cases of Section 2, every fit that does not raise meets `eps` against the dense backend. The Gaussian, a step, noise and a wave of 2.5 radians per step raise. The `eps` that an error names passes. Plans without a Toeplitz form raise.
- **Determinism:** two plans give the same outputs bit for bit.

## 7. Milestones

- **M11a. Running sums.** `backend="separable"` in Python and C, the check, and the gates of goal 4.
- **M11b. `"auto"`.** The order of Section 5.3, the cap, the error and the gate of goal 5. Docs: the backends page, the changelog and the benchmarks page with the product kernels.
- **M11c. Exponential sums.** `backend="exp"` and its docs, marked experimental.

M11a and M11b bring the gain for atomic work. M11c stands alone and can wait.

## 8. Who decided what

- 2026-12-13, the author: `"auto"` must take oscillating kernels and stop plans that need too much memory. They approved the order product test, then the H² and the FMM with a limit of 20 kB per node, then a clear error.
- 2026-12-15, the author: many exponentials are not worth it ("exponential with more than 25 terms is probably worse"), and a speedup of 1.6 does not matter against accuracy, robustness and simplicity.
- 2026-12-15, the author: the fit stays in the package, out of `"auto"`.
- 2026-12-15, the author confirmed what the builder proposed: the dense matrix up to 2500 nodes before the error, `backend="exp"` on even grids only, an error where the fit misses `eps`, the errors that plans above the cap now raise under `"auto"`, and the names `"separable"` and `"exp"`.

- 2026-12-15, the builder changed while building M11a, for the author to review:
    1. Groups of 4 targets with direct sums on the diagonal, and anchors that stay for long stretches, in place of blocks with a carry each (5.1).
    2. The threshold of the check counts the roundings of each entry's arguments in place of the floor of the H² (5.2).
    3. One builder in Python for both planners (5.5).
    4. Carries measured against one anchor far back, and ratios fitted over several rows (5.1), after the review found a threshold that let products off by 10 % pass next to a zero of the kernel. The threshold has no term for the slope of the kernel any more (5.2).
    5. The wave written as a sum can pass the check where its error stays within goal 2 (6).

- 2026-12-15, the builder changed while building M11b, for the author to review:
    1. The cap is never more than the dense matrix (5.3), so a kernel that does not compress takes the dense matrix up to 2500 nodes, which is smaller and faster there than a far field that holds every pair. The built-ins stay below it: at most 0.87 of it, for `screened_multipole()` at 600 nodes.
    2. The error also names a grid that resolves the kernel as a way out (5.3).
    3. Goal 5 holds from $n = 2000$ on within the noise of the timing (at most 5.4 %). At $n = 500$ the four kernels `abel()`, `abel_inverse_kernel()`, `cormack()` and `erdelyi_kober()` on Log grids take 7 to 8 %, 0.9 ms against 11 ms. The rest of the time is calls into NumPy that do not depend on $n$, so the builder left it.
    4. Every block checks the 4 rows of its own group (5.2). With the first of them alone, a one-sided kernel that reaches 2 to 5 steps passed on Log and Atomic grids, with results up to 9.5 % off. This concerns `backend="separable"` of M11a as well.
    5. Where every far field passes the cap and the kernel is NaN or infinite at a pair, the error names that pair and not the cap (5.3).
    6. Under parity the 20 kB are per node of the grid, while the limits of 400, 2000 and 2500 nodes count the full line (5.3).

- 2026-12-15, the builder changed while building M11c, for the author to review:
    1. Windows grow by 2 and not by 4, and pivoted QR picks the rates in place of balanced truncation, which lost digits (5.4).
    2. Two attempts, so that a plan at the `eps` that an error names passes (5.4).
    3. No C version and no Kahan sum: two levels of steps in NumPy keep the roundings down, and `execute` runs 1 to 2.2 times as fast as with the FMM at $10^5$ nodes (5.4, 5.5). A C version would gain at most what the author called not worth it.
    4. The fit reads the kernel at the lags of the grid only, and a side with fewer than 128 far lags has no fit (5.4).
    5. 2400 samples per window and 400 rates over the windows of a side, both with an early stop (5.6). Kernels with more than about a thousand waves over the grid raise. So do kernels that grow away from the diagonal, `riemann_liouville(nu)` and `erdelyi_kober(nu)` with $\nu$ of about 2 and more and `cormack(l)` with $l$ of about 6 and more, at $10^{-12}$ on many grids: their terms are as large as the kernel at the far end, and the rounding of these shows next to the diagonal.
    6. Lags that every output leaves out are 0 in the shared block (5.4).
    7. `estimate_error` plans its two coarse grids with `"auto"`, since a fit can miss `eps` there alone.
    8. The accuracy goal is never below $10^{-13}$, as for the running sums (goal 2).
    9. The factor $y^{\,q+1}$ moves into the terms, as in the FFT, and powers of 2 balance the scales (5.4, from the review).
    10. `Sampled` kernels on their own grid are no longer a non-goal (4).

- 2026-12-17, the builder changed after M11, for the author to review:
    1. The FMM and the H² take the same scales as `exp` (5.4), on request of the author: they gave `inf` on the same grid, and lost digits where the data factor falls like $r^{-8}$ (core spec 11).
    2. The move and the scales of `exp`, the FMM and the H² hold where no nonzero factor leaves the normal floats or, below them already, gets smaller, and no row of $\ell$ moves away from both 1 and its old size by more than a factor of 4; elsewhere the FMM and the H² take the form as it is, and `exp` raises (core spec 11). The move takes a multiple of a power of 2 near $(q + 1) h$, at which the factors cancel in each term bit for bit. Without these rules, the scales round the smallest factors to 0 where $\ell$ spans $10^{-250}$ to $10^{250}$, $\rho$ times data near $2^{512}$ leaves the floats, and `exp` gives outputs wrong by their whole size on three grids where it now raises (two reviews by Gemini 4 Neon).
    3. No test takes more than a few seconds, slow tests included, on request of the author. The tests check the FMM's growth from $10^4$ to $10^5$ nodes, where they went to $10^6$ (core spec criterion 5), and the H² at $n = 1024$, where they took 2048 and 8192 (black-box spec Section 7), and off Toeplitz forms at 4096 nodes, where they took $10^5$ (they still take $10^5$ on Toeplitz forms). Rows at many nodes check 20 to 50 spread outputs, and the references of the tests take fewer digits where these agree with more to 10 digits, or the compiled values at twice the precision where mpmath takes seconds (compiled-core spec 8.29). `python -m openconv.weights.shipped --check` replays every shipped table in the publish and slow jobs, where the default suite replays every 400th.

## 9. Left to the builder

Nothing is left. The limits of the fit are set (Section 5.6), from tests on every built-in and on the kernels that must raise.
