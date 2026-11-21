# Black-box far field: design for M10

Date: 2026-11-21. Extends `2026-09-28-openconv-core-design.md` (the core spec), Section 11, and `2026-11-01-compiled-core-design.md`, Section 6.6. Status: approved on 2026-11-21.

## 1. Intent

The author's words: "Black box is super important ... We don't really have fixed kernels." And: "Even though atomic calculations are my goal, this package was about doing arbitrary convolutions efficiently."

The FMM of core spec 11 interpolates the kernel by Chebyshev polynomials in each box, after it divides out one exponential rate per side. That works where the kernel is smooth and changes by about one exponential across the plan. It fails quietly for the kernels of atomic work and for oscillating kernels:

- The free radial Green's function $\sin(k r_<) \cos(k r_>)/k$ oscillates in each variable. At $k = 40$ the FMM keeps all pairs near: the plan is the dense sum.
- The screened Coulomb kernel $i_0(\kappa r_<)\, k_0(\kappa r_>)$ grows in one variable and decays in the other. At $\kappa = 30$ to 100 the FMM keeps 31 to 50 % of the terms near.
- A `Sampled` kernel $\cos(kx)/(1 + x^2/25)$ is fully dense in the FMM from $k = 10$.

Each of these needs a few numbers per box, not a polynomial of degree 13 to 19. M10 adds a far field that finds those few numbers from kernel values alone: an H² matrix with nested bases, built by interpolative decompositions from sampled rows. It needs no rate, no fit and no knowledge of the kernel. It sees only values.

### In plain words

A few points of a box, its skeleton, stand in for all of its points: each far value is a fixed mix of the values at the skeleton. The plan finds the skeleton like adaptive quadrature: a few far rows first, more where the answer is not settled, then a check at fresh random rows. A box that still fails after 8 rounds is summed exactly. Rows and columns are scaled to a largest value of 1 first, so growth, signs and phases do not matter.

## 2. What the probes showed

Scripts in the session scratchpad: `rank_probe.py` (ranks), `h2_probe.py` (round 1), `h2_probe2.py` (round 2), `h2_diag.py` and `h2_prof.py`. All at $\varepsilon = 10^{-10}$, where the FMM takes $p = 13$. The FMM in these tables is the Python FMM of `backends/fmm.py` on the points of the plan.

**Ranks** ($n = 2048$). The numerical rank of each box's far field, per side, after rows and columns are scaled to a largest value of 1:

| kernel | grid | rank per side | FMM |
|---|---|---|---|
| $\sin(k r_<) \cos(k r_>)/k$, $k = 2, 10, 40$ | uniform in $r$ | 1 | 21 to 100 % of terms near at $k = 10$ to 40 |
| `screened_multipole(0, kappa)`, $\kappa = 3, 30, 100$ | Atomic | 1 (median; up to 11 at $\kappa = 100$, rows scaled only) | 31 to 50 % near at $\kappa = 30$ to 100 |
| `Sampled` $\cos(kx)/(1 + x^2/25)$, $k = 2, 10, 40$ | Uniform | 8 to 18 | fully dense from $k = 10$ |
| `Fitted` $\mathrm{Ai}(y - r)$ | Uniform | 10 to 54 | 80 % near |
| `riesz(0.5)`, `logarithmic()` | Uniform | 7 to 9 | $p = 13$ |

**Round 1.** An H² with nested bases from sampled rows met $\varepsilon$ on every case at $n = 8192$, with errors per output of $2 \times 10^{-16}$ to $2.4 \times 10^{-12}$. It found one bug that matters for the design: sample rows in blocks aligned to the tree put a block of half the grid next to boxes at aligned boundaries, and those boxes erred by $10^{-8}$ to $5 \times 10^{-6}$. Blocks that grow from the box itself (Section 6.4) removed it. Nesting is harmless: the composed tables stay below 2.4 in size. Round 1 took 13 to 25 % of the dense sum's kernel values.

At $\kappa = 100$ the rank probe found ranks up to 114 with rows and columns scaled, against 11 with rows only, and round 2 found up to 71. Scales near the ends of float64 can turn rounding into rank; M10a finds the cause (Section 10).

**Round 2** ($n = 8192$, dense sum $6.7 \times 10^7$ terms). Samples per block adaptive from $q_0 = 4$, each basis checked on one random held-out row per block, and one basis per level and side on a Toeplitz form. Both rounds used plain QR with column pivots, no float floor, and a check of the row's error relative to its sum of absolute values. Error per output is the largest $\lvert g_i - g_i^{\text{dense}} \rvert / \sum_j \lvert K_{ij} w_j f_j \rvert$ with $f$ uniform in $[-1, 1]$. Apply work is a count of multiply-adds.

| kernel | grid | kernel values FMM / H² | apply work FMM / H² | error per output FMM / H² | plan in Python FMM / H² |
|---|---|---|---|---|---|
| Green, $k = 10$ | uniform in $r$ | 6.3M / 1.8M | 6.0M / 0.43M | 5.7e-14 / 1.3e-16 | 0.79 / 4.96 s |
| Green, $k = 40$ | uniform in $r$ | 72M / 1.8M | 50M / 0.43M | 8.5e-15 / 1.3e-16 | 15.5 / 4.66 s |
| screened, $\kappa = 3$ | Atomic | 1.3M / 2.0M | 5.5M / 0.56M | 3.0e-15 / 2.4e-16 | 0.68 / 7.79 s |
| screened, $\kappa = 30$ | Atomic | 2.6M / 2.0M | 16M / 0.56M | 8.8e-15 / 7.2e-16 | 0.96 / 7.35 s |
| screened, $\kappa = 100$ | Atomic | 4.6M / 2.1M | 24M / 0.62M | 8.3e-15 / 1.1e-15 | 1.90 / 8.18 s |
| `Sampled` $\cos(10x)/(1 + x^2/25)$ | Uniform | 0.20M / 0.12M | 16M / 1.4M | 1.6e-13 / 1.3e-12 | 0.05 / 0.20 s |
| `Sampled` $\cos(40x)/(1 + x^2/25)$ | Uniform | 0.61M / 0.14M | 67M / 1.8M | 8.0e-17 / 5.1e-14 | 0.18 / 0.19 s |
| `Fitted` $\mathrm{Ai}(y - r)$ | Uniform | 0.27M / 0.25M | 22M / 1.9M | 1.4e-15 / 8.3e-14 | 0.06 / 0.26 s |
| `riesz(0.5)` | Uniform | 0.02M / 0.08M | 3.7M / 1.4M | 7.8e-15 / 8.6e-15 | 0.01 / 0.89 s |
| `gaussian(1)` | Uniform | 0.10M / 0.11M | 4.0M / 1.3M | 1.9e-16 / 7.7e-15 | 0.01 / 0.19 s |

- The H² meets $\varepsilon$ everywhere and applies with 2.6 to 117 times less work. On `Sampled` $\cos(40x)$ the FMM's apply is the dense sum.
- Ranks: 1 for the Green's function and the screened kernel (up to 71 at $\kappa = 100$), 8 to 21 for the `Sampled` kernels and the Gaussian, 9 to 56 for Airy.
- At $\kappa = 100$ the checks failed 48 times. Each failed row joined the samples, and every box then passed. No box was left unresolved on any case.
- The Python plan of the H² takes 5 to 8 s where it builds a basis per box. A profile of $\kappa = 3$ puts 4.5 s in 32,624 small decompositions and 4.9 s in 38,652 kernel calls of about 50 values each: call overhead, not arithmetic. Kernel calls batched per level (Section 6.12) and the C version (M10b) remove it.

## 3. The method

Notation as in core spec 11. Targets $s_i$ and sources $t_j$ in $t$, $K_{ij} = K(s_i, t_j)$ the kernel at the points, and the terms $\text{scale}_i\, K_{ij}\, w_j$, $0$ at left-out pairs.

**Far field of a box.** For a source box $b$ and a side (targets to its left, or to its right), the far rows $F$ are the targets of every far pair of $b$ or of an ancestor of $b$ on that side (Section 6.2). The basis is a skeleton $J \subset b$ and a table $T$ with $K_{F, b} \approx K_{F, J}\, T$. Target boxes have bases in the same way, with columns and rows swapped.

**Nesting.** A leaf picks $J$ from its points. A parent picks $J$ from the union of its children's skeletons, so its table acts on its children's skeletons and the tables compose down the tree.

**Apply.** For each source box, bottom up: the skeleton weights $m_J = T\, (w f)_b$, a parent's from its children's. For each far pair $(a, b)$: the target skeleton of $a$ gets $K_{J_a, J_b}\, m_{J_b}$, exact terms between the two skeletons. Top down, each target box passes its skeleton values to its children and points through the transposed tables. The near field sums exactly.

**Why it is blind to the kernel.** The rank of a matrix does not change when its rows and columns are scaled. Where $K(s, t) = e^{\psi(s) - \chi(t)} S(s, t)$ with $S$ smooth, the scaled block is about as hard as $S$ alone, whatever $\psi$ and $\chi$ are. The FMM must find $\psi$ and $\chi$ as rates; the H² never needs them.

## 4. Goals

1. **Black box.** `backend="h2"` builds $T$ from kernel values only, for every kernel that openConv plans: built-ins, declared kernels, `Fitted`, `Sampled` and the product route. No kernel-specific parameter, rate or fit.
2. **Accuracy.** The error of each output is at most $\varepsilon \sum_j \lvert K_{ij} w_j f_j \rvert$ at $\varepsilon = 10^{-6}$, $10^{-10}$ and $10^{-12}$, on the cases of Section 2 and on every case of the FMM's tests, for real, complex and growing data (Section 7). At the default `eps` the H² and the dense sum differ per output by at most $100u$ times that sum.
3. **Checked.** A box that fails the checks of Section 6.5 is summed exactly, never compressed with a known miss. Kernels built to fool the samples (Section 7) meet goal 2.
4. **Every feature of `Points`:** left-out pairs, curves real and complex, supports, layouts with parity and output shifts, Toeplitz forms, scale, zero weights, empty boxes, and separate targets and sources.
5. **Speed** (gates of M10b, against the core FMM at $n = 10^4$ and $10^5$ on the benchmark cases of Section 7):
   - apply time and memory at most the core FMM's on every case, and apply time at most a fifth of it where the FMM keeps more than half of its terms near;
   - building $T$ at most twice the core FMM's on Toeplitz forms, and at most the core FMM's where it stores an operator per pair.
6. **Complex terms.** The Python version takes `Points` whose kernel returns complex values. openConv's kernels stay real (core spec 13); this keeps the far field ready for complex kernels.
7. **Default** (M10c). `"auto"` takes the H² in place of the FMM where the gates of goal 5 hold.

## 5. Non-goals and anti-goals

Non-goals:

- Complex kernels in the public API, and complex terms in the C version (goal 6).
- Removing the FMM or the FFT. `backend="fmm"` stays, for comparison and for plans where M10c keeps it.
- Trees of varying depth. The H² takes the FMM's tree.
- A check of every far row at plan time. On a Toeplitz form that costs about $3 \times 10^4\, n$ multiply-adds per plan (an estimate: every row of the far field at each level, side and role, times rank times candidates), more than the core FMM's whole setup at $n = 10^4$. The tests do it (Section 7).
- Changes to $C$, the weights or `execute` outside $T$.

Anti-goals:

- Rates, fits or tuning per kernel kind, and lists of kernel kinds. The H² sees only values.
- Silent loss. A basis that fails its checks is not used.
- Plans that change from run to run. The random rows come from a fixed counter-based generator (Section 6.4).
- An FFT path.
- A count, size or round with no `MAX_` limit and a clear `ValueError`.

## 6. Design

### 6.1 Tree and far pairs

The H² takes the FMM's tree (core spec 11): boxes of equal width in $t$, uniform depth, leaves padded on a layout. The leaf size is left to the builder; the probes used the FMM's tree, about 16 points per leaf at $n = 8192$.

A pair of boxes $(a, b)$ at a level is far where all of these hold, else it splits, and at the leaves it is near:

- the boxes are not neighbours, $\lvert a - b \rvert \ge 2$, and the pair of their parents was not far;
- every declared curve passes the FMM's test: outside the Bernstein ellipse of parameter 3.7 around $b$ for $s$ over $a$ widened by $w/2$, and `shared_clear` on a Toeplitz form;
- the pair holds no left-out pair.

A pair drops out under the FMM's rule: terms below the smallest normal float, or points outside a support that all the terms share.

There is no test of resolution and no rate. Whether a far pair compresses is the business of the bases (Sections 6.3 to 6.6).

### 6.2 Far rows

The far rows of a source box $b$ on a side are the targets of every far pair $(a, b')$ on that side, where $b'$ is $b$ or an ancestor of $b$. Rows of pairs that split, curves and left-out pairs never enter the samples. A child's far rows hold its parent's, so the bases nest. Target boxes take far columns in the same way.

### 6.3 Bases

- **Candidates:** the points of a leaf, or the union of the children's skeletons.
- **Scaling.** The sampled block (sample rows by candidates) is scaled so that each row, and then each column, has a largest absolute value of 1. Rows and columns that are all zero drop out. Values below the smallest normal float count as zero (criterion 4 of the core spec).
- **Decomposition.** A strong rank-revealing QR with column pivots (Gu and Eisenstat 1996) of the scaled block, with the bound $f = 2$: every entry of the scaled table is at most 2. The rank $k$ is the number of diagonal entries of $R$ above $\tau\, \lvert R_{00} \rvert$, with $\tau = \max(10^{-3} \varepsilon, \text{floor})$. The floor is the FMM's: the larger of $4u$ and the float64 noise of the samples (core spec 11).
- **Skeleton and table.** $J$ is the first $k$ pivots and $T = R_{11}^{-1} R_{12}$ in the scaled frame, stored unscaled (Section 6.9).
- A rank equal to the candidates is valid: the table is the identity, and the box costs what its points cost.

### 6.4 Samples

- **Blocks.** The far rows of a box on a side split into blocks at distances $[2^m, 2^{m+1})$ box widths from the box, $m = 1, 2, \dots$, clipped to the far rows. Blocks grow from the box, not from the tree's boundaries (Section 2, round 1).
- **Rows.** Each block starts with $q_0 = 4$ rows at random positions in it. A block whose rows alone have full rank doubles its rows, until its rank stays below its rows or it holds all of them.
- **Generator.** A counter-based generator of (level, box, side, role, block, round) picks the rows. A plan is the same on every run, and the Python and C versions pick the same rows.

### 6.5 Checks

- After the decomposition, one fresh random row per block, not among the samples, is checked: the error of the row in the scaling of Section 6.3 must be at most $\varepsilon / 10$, or the floor of Section 6.3 where that is larger.
- A row that fails joins the samples, and the decomposition runs again, up to `MAX_ROUNDS` = 8 rounds.
- The checks are the plan's error estimate, as in adaptive quadrature. `summary` reports the rows checked, the rows that failed and the largest error of a passed check.
- The check measures one level: the row against the candidates. The tests measure the composed error, through every table down to the points (Section 7).

### 6.6 Boxes that do not compress

A box whose checks still fail after `MAX_ROUNDS` rounds, or whose samples hold a value that is not finite, takes no basis on that side. Its far pairs on that side split to its children, and its parent takes no basis on that side either. At the leaves those pairs are near and summed exactly, where a term that is not finite at a kept pair raises as in the dense backend.

Where pairs summed exactly for this reason hold more than a quarter of all terms, the plan warns: it names the boxes and levels, says that time and memory then grow like $n^2$, and that noise in the samples, float32 rounding or a feature the steps do not resolve can cause it, and that a larger `eps` lets the bases hold noise.

### 6.7 Toeplitz forms

On a Toeplitz form (core spec 11), the terms are $\ell_i\, c((j - \text{first} - i - \theta) h)\, \rho_j$. The H² works on $c$ in slot space, with $\ell$ and $\rho$ as diagonal factors at the ends of the apply:

- **One basis per level, side and role,** from a representative box: box 0 or the last box, whichever has the larger far field on that side. Every other box takes the same skeleton and table shifted by its first slot, since its far rows are a shifted subset of the representative's.
- **Couplings** are cached by level, side and $b - a$.
- **Near blocks** are the FMM's: a block per offset of leaves, less a sparse matrix of the terms at left-out pairs.
- Where $c$ overflows at a kept pair, the H² builds a basis per box, as the FMM stores an operator per pair (core spec 11).

### 6.8 Couplings and near field

A far pair's coupling holds the exact terms between the target skeleton of $a$ and the source skeleton of $b$: rank times rank values. The near field is the FMM's near field as it is: blocks per pair of leaves on a layout, blocks per offset on a Toeplitz form, and a sparse matrix off a layout.

### 6.9 Scales and the float64 range

The tables are stored as they act on the data: $T = D_J\, T_{\text{scaled}}\, D_b^{-1}$ with the column scales $D$ of the samples. Within a box the scales of a side can spread by $e^{\kappa w}$ for a kernel that grows like $e^{\kappa r}$, and the skeleton weights carry that spread. A box whose column scales spread past a bound on a side takes no basis there (Section 6.6). The bound, and data columns scaled by exact powers of 2 as in the FMM (`SPAN`), keep every intermediate value of the apply within float64 wherever the terms and the outputs are finite.

### 6.10 Apply

Up pass, couplings, down pass, near field, the left-out correction on a Toeplitz form, then scale. `f` of shape `(n,)` or `(n, m)`, real or complex; real tables act on the real and imaginary parts. Each level is one batch of matrix products, as in the FMM.

### 6.11 Complex terms

The Python version decomposes complex blocks unchanged: QR over complex numbers, and absolute values for the scaling. openConv's kernels return real values, so plans take the real path. The tests run the Python version on `Points` with complex terms (Section 7). The C version follows when openConv takes complex kernels (Section 5).

### 6.12 Python and C

- **Python** (`backends/h2.py`): the reference, for plans of the Python planner and `OPENCONV_PURE=1`, as the Python FMM. It evaluates the kernel once per level and phase for all boxes of the level, so that calls are few and large.
- **C** (`_core`): for core plans, beside the core FMM, on the core kernel (compiled-core spec 6.6). It takes the same rows from the same generator. It and the Python version agree within $\varepsilon$ per output on the tests.

### 6.13 Diagnostics, errors and limits

- **`summary`:** `T: H² with L levels, shared or per-box bases, ranks (median, largest), rows checked and failed, largest check error, boxes summed exactly, memory`.
- **New `MAX_` limits,** each with a `ValueError` that names it: the rank of a box, the rows of a block, the rounds of checks (8), and the bound of Section 6.9. The tree keeps the FMM's limits.

## 7. Tests

- **Accuracy.** The cases of Section 2 at $n = 2048$ in the default suite and at $8192$ as `slow`, at $\varepsilon = 10^{-6}$, $10^{-10}$, $10^{-12}$ and the default, against the dense sum, with goal 2's bounds.
- **Data:** uniform in $[-1, 1]$, complex, of shape `(n, 3)`, and data that grow like $e^{\kappa r}$ against `screened_multipole(0, kappa)`, which weight the small terms.
- **Every feature against the dense backend:** left-out pairs away from the diagonal, real and complex curves, both supports, layouts with parity (`first > 0`) at $\theta = 0$ and $\tfrac12$, scale, zero weights, empty boxes, separate targets and sources. Every test that runs the FMM against the dense backend also runs the H².
- **Kernels built to fool the samples:** a smooth kernel plus an undeclared ridge $A e^{-((t - s - d)/\delta)^2}$ a few steps wide, at several lags $d$ in the far field. The checks catch it, or its boxes are summed exactly; goal 2 holds either way. A `Sampled` kernel with noise of $10^{-8}$ at $\varepsilon = 10^{-10}$: summed exactly, and the plan warns.
- **Full check:** on the cases at $n = 2048$, every row of every far block, through the composed tables down to the points, meets 10 times the check threshold. This shows that the random checks missed nothing.
- **Tables:** every scaled table has entries of at most 2.
- **Range:** `screened_multipole(0, 100)` on the Atomic grid of Section 2 to $r = 10.5$, where $e^{\kappa r}$ overflows but the terms do not: finite outputs and goal 2.
- **Determinism:** two plans give the same outputs bit for bit. Python and C agree within $\varepsilon$ per output.
- **Complex terms** (Python): $e^{\mathrm{i} k \lvert s - t \rvert}$ at $k = 10$ and 40 on a uniform grid, goal 2.
- **Errors, warnings and limits:** each `MAX_` limit, the warning of Section 6.6, and the `summary` line.
- **Benchmarks** (M10b, M10c): the cases of Section 2 and the Abel transform of the benchmarks page at $n = 10^4$ and $10^5$: build time, apply time and memory for the core FMM and the H², with errors against the dense sum on 256 random rows.

## 8. Milestones

- **M10a. The H² in Python.** `backend="h2"`, Sections 6.1 to 6.13 except the C version, and the tests of Section 7. It measures build time, apply time, memory and kernel values at $n = 2048$, 8192, $10^4$ and $10^5$ against the Python FMM and the core FMM, and the default `eps` against goal 2.
- **M10b. The H² in C** for core plans (Section 6.12), with the gates of goal 5. Where a gate misses, the author rules, as for M8c.
- **M10c. The default.** `"auto"` takes the H² above `CORE_DENSE_LIMIT` (and `DENSE_LIMIT` for the Python planner) where the gates hold, with both limits measured again for the H². Docs: the backends page, the `summary` line, and the benchmarks page with both far fields.

## 9. Who decided what

- 2026-11-21, the author: kernels are arbitrary ("We don't really have fixed kernels"), black box is essential, and atomic calculations are the main use. Fitted rates per side were judged not black box.
- 2026-11-21, the author: complex numbers matter ("What if we allow complex numbers as well?"); goal 6 keeps the far field ready for them.
- 2026-11-21, the author: sampling carries the risk of adaptive quadrature and no more, so the checks are an error estimate, not a proof.
- 2026-11-21, the builder proposed and the author agreed: a strong rank-revealing QR, checks at random held-out rows with refinement, declared curves summed exactly, boxes that do not compress summed exactly, and a full check only where it is cheap; Section 5 finds it is not cheap at plan time, so it runs in the tests.

## 10. Left to the builder

- $q_0$, the rank tolerance $10^{-3} \varepsilon$ and the check threshold $\varepsilon / 10$: the probes' values, to tune with measurements.
- The leaf size, the block layout past the first blocks, and the bound and data scaling of Section 6.9.
- The `MAX_` values, the generator, the module names, and which tests run as `slow`.
- Whether a parent's check also runs through the composed tables, where M10a shows that one level misses errors the full check finds.
- The norm of the check: the scaled entry error of Section 6.5 or the probes' error relative to the row's sum. M10a measures both and keeps one.
- The cause of the large ranks at $\kappa = 100$ (Section 2), and whether the float floor of Section 6.3 removes them.
