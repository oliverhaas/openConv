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
2. **Accuracy.** The error of each output is at most $\varepsilon \sum_j \lvert K_{ij} w_j f_j \rvert + 10 u \sum_j \kappa_{ij} \lvert K_{ij} w_j f_j \rvert$, with $\kappa$ the rounding of the kernel's values in its arguments as criterion 4 of the core spec defines it (from the slope of the samples where the kernel has values only at its lattice), at $\varepsilon = 10^{-6}$, $10^{-10}$ and $10^{-12}$, on the cases of Section 2 and on every case of the FMM's tests, for real, complex and growing data (Section 7). At the default `eps` the bound holds with $100u$ in place of $\varepsilon$, or with $2 (k + 1) u$ at the largest rank $k$ where that is larger, and on a Toeplitz form whose kernel takes both signs with the largest threshold of the checks of its far pairs, $2 (k + 1) u + 2\, \text{floor}_i$, where that is larger (Section 6.5).
3. **Checked.** A pair that fails the checks of Section 6.5 splits, and at the leaves it is summed exactly; no basis is used with a known miss. A feature that crosses the rows of a far pair, such as an undeclared ridge, meets the checks, and the kernels of Section 7 meet goal 2. A feature confined to a few rows and columns is caught only where a checked row or column reaches it, as adaptive quadrature misses a spike between its nodes (Sections 9 and 11).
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
- A count, size or round with no `MAX_` limit (Section 6.13).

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

- **Candidates:** the points of a leaf, or the union of the children's skeletons. Off a Toeplitz form, sources of zero weight and targets of zero scale leave out.
- **Floor per row.** Each sample row $i$ has its own floor, at least $4u$, and $4u$ in complex blocks. On real rows of one sign it is the FMM's float64 noise of that row across the candidates at the row's own condition $c_i$ (core spec 11). On other real rows of a Toeplitz form it is $(4 c_i D_i (n - 1) / M_i + 1)\, u$, with $D_i$ the largest step between neighbouring candidates, $M_i$ the largest entry and $n$ the number of candidates; entries that are not finite or below TINY count as zero, and the floor is $4u$ where $M_i = 0$. A value carries the rounding of its argument, about $\lvert x K'(x) \rvert u$; where $\lvert x \rvert$ is at most $c_i$ times the span of the candidates, $n - 1$ spacings, and $\lvert K' \rvert$ times a spacing at most $D_i$, that is at most about $c_i D_i (n - 1) u$ (Section 15). On general points $c_i$ counts coordinates, not lags, and this bound passes the rounding of most values by far, so their rows not of one sign take $4u$. Its tolerance is $\tau_i = \max(10^{-3} \varepsilon, \text{floor}_i)$. A floor taken over all rows of a box was up to $2^{\text{level}}$ too loose for quiet rows.
- **Frame.** Each row is divided by its largest absolute value and weighted by $\tau_{\min} / \tau_i$, so that every row's rounding sits at the least tolerance; then each column is divided by its largest absolute value. Rows and columns that are all zero drop out. Values below the smallest normal float count as zero (criterion 4 of the core spec).
- **Decomposition.** A QR with column pivots of the block in that frame. The rank $k$ is the number of diagonal entries of $R$ above $\tau_{\min}\, \lvert R_{00} \rvert$.
- **Swaps in the data frame** (Gu and Eisenstat 1996). The table as it acts on the data is $T = T_s\, c_{\text{rest}} / c_J$, with $T_s = R_{11}^{-1} R_{12}$ and $c$ the column divisors. While an entry of $T$ exceeds $F = 2$, its skeleton column and its column swap. Each swap multiplies $\lvert \det R_{11} \rvert$ in the data frame by more than $F$, so the swaps end; `MAX_SWAPS` = 64 bounds them.
- **Forced columns.** A column whose samples the basis misses at the check of Section 6.5 joins the skeleton with its own unit row, so the basis reproduces every sample within its check. `MAX_RANK` = 256 applies after forcing.
- **Skeleton and table.** $J$, sorted, and $T$ as it acts on the data, every entry at most 2 (Section 6.9).
- A rank equal to the candidates is valid: the table is the identity, and the box costs what its points cost.
- The two-sided frame sets the accuracy in the norm of the checks; the swaps in the data frame bound the table. A frame of rows only and a rank cut relative to the largest entry of the block were measured and rejected (Section 11).

### 6.4 Samples

- **Blocks.** The far rows of a box on a side split into blocks at distances $[2^m, 2^{m+1})$ box widths from the box, $m = 0, 1, \dots$, clipped to the far rows. The first block is the box past the neighbour. Blocks grow from the box, not from the tree's boundaries (Section 2, round 1).
- **Rows.** Each block starts with $q_0$ = `Q0` = 4 rows at random positions in it. A block whose rows alone reach a rank of at least its rows less one doubles its rows, up to `MAX_ROWS` = 512 or all of them.
- **Generator.** SplitMix64 over the counter (level, box, side, role, block, round, use), with use 0 for samples, 1 for block checks and 2 for pair checks, picks the rows (the M10a plan's Decisions give the constants). A plan is the same on every run, and the Python and C versions pick the same rows.

### 6.5 Checks

- **Block checks.** After the decomposition, one fresh random row per block, not among the samples, is checked against the candidates. A row that fails joins the samples, and the decomposition runs again, up to `MAX_ROUNDS` = 8 rounds.
- **Pair checks.** After the bases, every far pair is checked through the composed tables down to the points: rows of the target box against all points of the source box, and columns of the source box against all points of the target box. The rows are graded from both ends, at offsets $0, 1, 2, 4, \dots$ while twice the offset is below half the box's points, plus `QC` = 8 stratified random rows (all rows of a box of at most 8 points). A pair that fails splits into its four children, which are checked in turn with the same bases; at the leaves it is near. Block checks alone miss a ridge the samples do not hold, and adding the failed rows to the samples does not converge (Section 7's ridges).
- **Norm.** An entry $e_{ij}$ with approximation $a_{ij}$ fails where $\lvert e_{ij} - a_{ij} \rvert > \text{CHECK}_i\, s_{ij} + \text{TINY}$, or where either is not finite; entries below TINY count as zero. On real rows of one sign $s_{ij} = \lvert e_{ij} \rvert$: goal 2 holds each term of such a row to $\varepsilon$. On other rows $s_{ij} = r_i c_j$, with $r_i$ the largest $\lvert e \rvert$ of the row and $c_j$ the largest of the column after rows are divided by $r$, or the column divisor of the samples where that is larger. The pair checks take $s_{ij} = \min\big(r_i c_j,\ \max(10\, h_{ij},\ 10 u\, g_{ij} / \text{CHECK}_i)\big)$ there, the entries of the row in order of their positions $x_j$: the coordinates of the points on general points, the lags less $\theta$ on a Toeplitz form. $h_{ij}$ is the hull of the row, the smaller of the largest $\lvert e \rvert$ from either end of the row up to $j$. $g_{ij} = \lvert x_j \rvert \min\big(\lvert e_{ij} - e_{i,j-1} \rvert / \lvert x_j - x_{j-1} \rvert,\ \lvert e_{i,j+1} - e_{ij} \rvert / \lvert x_{j+1} - x_j \rvert,\ \lvert e_{i,j+1} - e_{i,j-1} \rvert / \lvert x_{j+1} - x_{j-1} \rvert\big)$, the smallest of the slopes to its neighbours in the row and between them, and $u\, g_{ij}$ estimates the change of $e_{ij}$ that a change of $x_j$ by $u \lvert x_j \rvert$ makes. At either end of the row the neighbour is the entry just past it: that of the next point of nonzero factor on general points, of the next lag on a Toeplitz form. A slope counts as 0 where it is not finite: where there is no next point or that entry is not finite, or where the two positions are equal or so close that the slope overflows (Section 16).
- **Threshold.** $\text{CHECK}_i = \max(\varepsilon / 10,\ 2 (k + 1) u + 2\, \text{floor}_i)$: the floors of the fresh entry and of the skeleton entries, and the rounding of $k$ products.
- The checks are the plan's error estimate, as in adaptive quadrature. `summary` reports the rows checked, the rows that failed and the largest error of a passed check.

### 6.6 Boxes that do not compress

A box whose block checks still fail after `MAX_ROUNDS` rounds, whose samples hold a value that is not finite, or that reaches `MAX_ROWS`, `MAX_SWAPS` or `MAX_RANK` takes no basis on that side. Its far pairs on that side split to its children, and its parent takes no basis on that side either. At the leaves those pairs are near and summed exactly, where a term that is not finite at a kept pair raises as in the dense backend.

The plan warns where more than a quarter of all terms are summed exactly: the terms of pairs that split for failed checks, missing bases or limits, and of far pairs whose bases are full rank on both sides, which cost what the exact sum costs. The warning names the boxes, levels and limits, says that time and memory then grow like $n^2$, and names the causes: noise in the samples, float32 rounding, a feature the steps do not resolve, or a kernel that falls by many orders of magnitude across a box, whose every term must meet `eps`. It says that a larger `eps` lets the bases hold the noise, and that the dense backend suits a kernel that falls so steeply.

### 6.7 Toeplitz forms

On a Toeplitz form (core spec 11), the terms are $\ell_i\, c((j - \text{first} - i - \theta) h)\, \rho_j$. The H² works on $c$ in slot space, with $\ell$ and $\rho$ as diagonal factors at the ends of the apply:

- **One basis per level, side and role,** sampled over the union of every box's far offsets, restricted to the slots that hold partner points: left-out pairs, supports and dropped pairs make the far sets differ between boxes. Every box takes the same skeleton and table shifted by its first slot.
- The samples take only boxes whose slots all hold points, so they read $c$ only at lags a `Sampled` kernel holds. Boxes with padding slots take the same basis and pass or split by the pair checks.
- **Checks and couplings** run once per level, side and $b - a$.
- **Near blocks** are the FMM's: a block per offset of leaves. A near pair that holds left-out pairs takes its own block with those entries zero, which the FMM and the core share; adding and subtracting the left-out terms rounded small kept sums away at about $u$ times the left-out term.
- Where $c$ overflows at a kept pair, the planner drops the form, and the H² builds a basis per box, as the FMM stores an operator per pair (core spec 11).

### 6.8 Couplings and near field

A far pair's coupling holds the exact terms between the target skeleton of $a$ and the source skeleton of $b$: rank times rank values. The near field is the FMM's near field as it is: blocks per pair of leaves on a layout, blocks per offset on a Toeplitz form, and a sparse matrix off a layout.

### 6.9 Scales and the float64 range

The tables are stored as they act on the data, and the swaps of Section 6.3 bound every entry by 2 in that frame, so a skeleton weight is a sum of at most twice the data of its box, whatever the spread of the column scales. With data columns scaled by exact powers of 2 as in the FMM (`SPAN`), every intermediate value of the apply stays within float64 wherever the terms and the outputs are finite. The spread of the column scales needs no bound (Section 11).

### 6.10 Apply

Up pass, couplings, down pass, near field, the left-out correction on a Toeplitz form, then scale. `f` of shape `(n,)` or `(n, m)`, real or complex; real tables act on the real and imaginary parts. Each level is one batch of matrix products, as in the FMM.

### 6.11 Complex terms

The Python version decomposes complex blocks unchanged: QR over complex numbers, and absolute values for the scaling. openConv's kernels return real values, so plans take the real path. The tests run the Python version on `Points` with complex terms (Section 7). The C version follows when openConv takes complex kernels (Section 5).

### 6.12 Python and C

- **Python** (`backends/h2.py`): the reference, for plans of the Python planner and `OPENCONV_PURE=1`, as the Python FMM. It evaluates the kernel once per level and phase for all boxes of the level, so that calls are few and large.
- **C** (`_core`): for core plans, beside the core FMM, on the core kernel (compiled-core spec 6.6). It takes the same rows from the same generator. It and the Python version agree within $\varepsilon$ per output on the tests.

### 6.13 Diagnostics, errors and limits

- **`summary`:** `T: H² with L levels, shared or per-box bases, ranks (median, largest), rows checked and failed, largest check error, boxes summed exactly, memory`.
- **New `MAX_` limits:** `MAX_RANK` = 256 for the rank of a box, `MAX_ROWS` = 512 for the rows of a block, `MAX_ROUNDS` = 8 for the rounds of block checks and `MAX_SWAPS` = 64. A limit gives no basis on that side (Section 6.6), and the warning names the limits it hit: a kernel the dense sum takes plans whether or not its far field compresses, and the exact sums are bounded by $n^2$. The tree keeps the FMM's limits and their `ValueError`.

## 7. Tests

- **Accuracy.** The cases of Section 2 at $n = 1024$, at $\varepsilon = 10^{-6}$, $10^{-10}$, $10^{-12}$ and the default, against the dense sum, with goal 2's bounds.
- **Data:** uniform in $[-1, 1]$, complex, of shape `(n, 3)`, and data that grow like $e^{\kappa r}$ against `screened_multipole(0, kappa)`, which weight the small terms.
- **Every feature against the dense backend:** left-out pairs away from the diagonal, real and complex curves, both supports, layouts with parity (`first > 0`) at $\theta = 0$ and $\tfrac12$, scale, zero weights, empty boxes, separate targets and sources. Every test that runs the FMM against the dense backend also runs the H².
- **Kernels built to fool the samples:** a smooth kernel plus an undeclared ridge $A e^{-((t - s - d)/\delta)^2}$ a few steps wide, at several lags $d$ in the far field. The checks catch it, or its boxes are summed exactly; goal 2 holds either way. A bump $A e^{-((s - s_0)^2 + (t - t_0)^2)/\delta^2}$ meets goal 2 at two positions where the checks reach it; elsewhere they can miss it (Section 11). A `Sampled` kernel with noise of $10^{-8}$ at $\varepsilon = 10^{-10}$: summed exactly, and the plan warns.
- **Full check:** on three of the cases at $n = 1024$, every row of every far block, through the composed tables down to the points, meets 10 times the check threshold. This shows that the random checks missed nothing.
- **Tables:** every scaled table has entries of at most 2.
- **Range:** `screened_multipole(0, 100)` on the Atomic grid of Section 2 to $r = 10.5$, where $e^{\kappa r}$ overflows but the terms do not: finite outputs and goal 2.
- **Determinism:** two plans give the same outputs bit for bit. Python and C agree within $\varepsilon$ per output.
- **Complex terms** (Python): $e^{\mathrm{i} k \lvert s - t \rvert}$ at $k = 10$ and 40 on a uniform grid, goal 2.
- **Errors, warnings and limits:** each `MAX_` limit, the warning of Section 6.6, and the `summary` line.
- **Benchmarks** (M10b, M10c): the cases of Section 2 and the Abel transform of the benchmarks page at $n = 10^4$ and $10^5$: build time, apply time and memory for the core FMM and the H², with errors against the dense sum on 256 random rows.

## 8. Milestones

- **M10a. The H² in Python.** `backend="h2"`, Sections 6.1 to 6.13 except the C version, and the tests of Section 7. It measures build time, apply time, memory and kernel values at $n = 2048$, 8192, $10^4$ and $10^5$ against the Python FMM and the core FMM, and the default `eps` against goal 2.
- **M10b. The H² in C** for core plans (Section 6.12), with the gates of goal 5. Where a gate misses, the author rules, as for M8c.
- **M10c. The default.** `"auto"` takes the H² above `CORE_DENSE_LIMIT` (and `DENSE_LIMIT` for the Python planner) where the gates hold, with both limits measured again for the H². Docs: the backends page, the `summary` line, and the benchmarks page with both far fields. Done 2026-12-09 in the core, with the share of the author's ruling (Sections 9 and 13).
- **M10d. The budget as the H² builds.** Under `"auto"` the core H² stops as soon as a lower bound of its bytes passes its budget, and checks the far pairs of its leaves first off Toeplitz forms. Plans stay the same bit for bit.

## 9. Who decided what

- 2026-11-21, the author: kernels are arbitrary ("We don't really have fixed kernels"), black box is essential, and atomic calculations are the main use. Fitted rates per side were judged not black box.
- 2026-11-21, the author: complex numbers matter ("What if we allow complex numbers as well?"); goal 6 keeps the far field ready for them.
- 2026-11-21, the author: sampling carries the risk of adaptive quadrature and no more, so the checks are an error estimate, not a proof.
- 2026-11-21, the builder proposed and the author agreed: a strong rank-revealing QR, checks at random held-out rows with refinement, declared curves summed exactly, boxes that do not compress summed exactly, and a full check only where it is cheap; Section 5 finds it is not cheap at plan time, so it runs in the tests.

- 2026-11-21, the author confirmed the six spec changes of the M10a plan: pair checks, the norm, limits that fall back, Toeplitz samples over the union of offsets, the warning's count of full-rank pairs, and blocks from $m = 0$.
- 2026-12-09, the author accepted the misses of the build gates of goal 5 in M10b (Section 12): the H² builds from kernel values only. In M10c `"auto"` takes the H² where it applies faster and holds less memory than the FMM, and keeps the FMM elsewhere.
- 2026-12-09, the author chose "Build both, keep clear wins" after the rule of fewer bytes (spec change 1 of the M10c plan) kept the H² of `abel()` at 500 to 5000 nodes on Uniform, Sinh, Atomic and DoubleExp grids: 0.87 to 0.94 of the bytes of the FMM, 8 to 18 % slower to apply, and warm plans 2.7 to 10 times slower. `"auto"` builds both far fields past `CORE_DENSE_LIMIT` and keeps the H² where it holds at most 0.8 of the bytes of the FMM (Section 13).
- 2026-12-18, the author accepted the six spec changes of Section 16: the norm of the pair checks with the hull and the swing, the factor 10, and the room the swing gives where the points are far from zero.

## 10. Left to the builder

M10a settled these:

- $q_0 = 4$, the rank tolerance $\max(10^{-3} \varepsilon, \text{floor}_i)$ and the threshold of Section 6.5.
- The FMM's leaf size, blocks from $m = 0$ (Section 6.4), no bound on the column scales and the FMM's `SPAN` (Section 6.9).
- The `MAX_` values of Section 6.13, SplitMix64 (Section 6.4), the modules `backends/h2.py` and `backends/skeleton.py`, and $n = 8192$ as `slow`.
- A parent's check runs through the composed tables: the pair checks of Section 6.5.
- The norm: the scaled entry, measured by each entry on real rows of one sign (Section 6.5).
- The large ranks at $\kappa = 100$: Section 11.
- Samples from full boxes on Toeplitz forms (Section 6.7), since a `Sampled` kernel holds no value at the padding lags (Section 11).

## 11. M10a measurements

### Time, memory and kernel values

`benchmarks/far_fields.py`, one case and size per process, at $\varepsilon = 10^{-10}$ on a quiet machine. Build in seconds, apply as the median of 5 in milliseconds, memory held and the planning peak of the Python heap in MiB (the core allocates outside it), kernel values evaluated, the shares of them in the pair checks and in the block checks, and the largest error per output on 256 random rows over $\sum_j \lvert K_{ij} w_j f_j \rvert$. The core FMM's apply is `execute` ($T f + C f$), and its error is the Python FMM's to rounding.

$n = 2048$:

| case | n | backend | build s | apply ms | held MiB | peak MiB | kernel values | checks | error |
|---|---|---|---|---|---|---|---|---|---|
| green-10 | 2,048 | FMM | 0.345 | 1.95 | 28.1 | 76.5 | 4,465,096 |  | 2.5e-14 |
| green-10 | 2,048 | H2 | 1.16 | 0.229 | 1.24 | 21.9 | 1,631,257 | 70%, 3% | 4.4e-17 |
| green-40 | 2,048 | FMM | 0.78 | 3.04 | 49 | 137 | 7,760,072 |  | 1.2e-16 |
| green-40 | 2,048 | H2 | 1.15 | 0.236 | 1.24 | 21.9 | 1,631,257 | 70%, 3% | 1.4e-16 |
| screened-3 | 2,048 | FMM | 0.127 | 1.64 | 3.06 | 13.5 | 415,188 |  | 2.7e-15 |
| screened-3 | 2,048 | core FMM | 0.0183 | 0.465 | 3.09 | 5.7 | in C |  | as FMM |
| screened-3 | 2,048 | H2 | 1.76 | 0.262 | 1.12 | 45.7 | 1,891,661 | 71%, 3% | 1.0e-16 |
| screened-30 | 2,048 | FMM | 0.991 | 2.41 | 13 | 97.1 | 2,800,168 |  | 1.2e-15 |
| screened-30 | 2,048 | core FMM | 0.0907 | 1.11 | 13 | 31.5 | in C |  | as FMM |
| screened-30 | 2,048 | H2 | 1.81 | 0.253 | 1.12 | 45.7 | 1,891,661 | 71%, 3% | 4.4e-16 |
| screened-100 | 2,048 | FMM | 1.56 | 2.45 | 18.2 | 110 | 4,170,943 |  | 9.6e-15 |
| screened-100 | 2,048 | core FMM | 0.149 | 1.14 | 18.1 | 44.7 | in C |  | as FMM |
| screened-100 | 2,048 | H2 | 1.92 | 0.256 | 1.12 | 51.4 | 1,980,957 | 72%, 3% | 1.1e-15 |
| sampled-10 | 2,048 | FMM | 0.0432 | 2.9 | 0.943 | 5.93 | 150,662 |  | 3.9e-17 |
| sampled-10 | 2,048 | core FMM | 0.0379 | 0.311 | 1.03 | 6.66 | in C |  | as FMM |
| sampled-10 | 2,048 | H2 | 0.115 | 0.459 | 0.127 | 3.69 | 314,122 | 81%, 1% | 1.7e-14 |
| sampled-40 | 2,048 | FMM | 0.0357 | 2.9 | 0.943 | 5.27 | 150,630 |  | 1.2e-16 |
| sampled-40 | 2,048 | core FMM | 0.0326 | 0.302 | 1.03 | 6 | in C |  | as FMM |
| sampled-40 | 2,048 | H2 | 0.116 | 0.462 | 0.126 | 3.98 | 305,883 | 78%, 1% | 3.5e-14 |
| airy | 2,048 | FMM | 0.201 | 2.98 | 0.975 | 3.83 | 143,750 |  | 1.0e-15 |
| airy | 2,048 | core FMM | 0.0524 | 0.327 | 1.01 | 6.29 | in C |  | as FMM |
| airy | 2,048 | H2 | 1.14 | 0.757 | 0.13 | 10.7 | 796,014 | 80%, 1% | 4.2e-14 |
| riesz | 2,048 | FMM | 0.00626 | 0.805 | 0.182 | 0.269 | 9,260 |  | 6.6e-16 |
| riesz | 2,048 | core FMM | 0.004 | 0.138 | 0.214 | 2.24 | in C |  | as FMM |
| riesz | 2,048 | H2 | 0.095 | 0.432 | 0.127 | 3.11 | 231,076 | 88%, 1% | 1.2e-14 |
| gaussian | 2,048 | FMM | 0.0164 | 2.16 | 0.697 | 2.03 | 94,768 |  | 2.0e-16 |
| gaussian | 2,048 | core FMM | 0.0124 | 0.229 | 0.656 | 2.76 | in C |  | as FMM |
| gaussian | 2,048 | H2 | 0.171 | 0.799 | 0.135 | 7.09 | 631,800 | 84%, 1% | 2.9e-14 |
| abel | 2,048 | FMM | 0.00729 | 0.463 | 0.377 | 0.531 | 5,014 |  | 6.6e-16 |
| abel | 2,048 | core FMM | 0.00911 | 0.107 | 0.378 | 1.17 | in C |  | as FMM |
| abel | 2,048 | H2 | 0.0564 | 0.261 | 0.363 | 3.65 | 111,749 | 90%, 1% | 7.6e-15 |

$n = 8192$:

| case | n | backend | build s | apply ms | held MiB | peak MiB | kernel values | checks | error |
|---|---|---|---|---|---|---|---|---|---|
| green-10 | 8,192 | FMM | 0.403 | 4.64 | 43.2 | 62.4 | 6,331,416 |  | 3.5e-15 |
| green-10 | 8,192 | H2 | 5.98 | 0.54 | 4.99 | 112 | 9,536,121 | 76%, 3% | 2.1e-17 |
| green-40 | 8,192 | FMM | 7.52 | 74.5 | 434 | 564 | 72,012,140 |  | 6.3e-15 |
| green-40 | 8,192 | H2 | 6.61 | 0.527 | 4.99 | 112 | 9,536,121 | 76%, 3% | 1.9e-17 |
| screened-3 | 8,192 | FMM | 0.379 | 3.15 | 10.3 | 52.1 | 1,323,516 |  | 1.7e-15 |
| screened-3 | 8,192 | core FMM | 0.0414 | 1.42 | 10.3 | 21.5 | in C |  | as FMM |
| screened-3 | 8,192 | H2 | 9.05 | 0.609 | 4.51 | 230 | 11,321,486 | 77%, 3% | 8.2e-17 |
| screened-30 | 8,192 | FMM | 0.893 | 8.25 | 17.4 | 64 | 2,565,744 |  | 4.6e-15 |
| screened-30 | 8,192 | core FMM | 0.106 | 6.6 | 17.4 | 29.6 | in C |  | as FMM |
| screened-30 | 8,192 | H2 | 9.48 | 0.636 | 4.51 | 230 | 11,321,486 | 77%, 3% | 3.4e-16 |
| screened-100 | 8,192 | FMM | 1.85 | 13.5 | 28.3 | 84.7 | 4,637,300 |  | 4.6e-15 |
| screened-100 | 8,192 | core FMM | 0.222 | 11.3 | 28.2 | 46.6 | in C |  | as FMM |
| screened-100 | 8,192 | H2 | 10.2 | 1.3 | 4.51 | 247 | 11,469,266 | 77%, 2% | 8.3e-16 |
| sampled-10 | 8,192 | FMM | 0.0399 | 11.5 | 4.34 | 12.7 | 200,588 |  | 1.3e-13 |
| sampled-10 | 8,192 | core FMM | 0.028 | 1.68 | 3.4 | 15.7 | in C |  | as FMM |
| sampled-10 | 8,192 | H2 | 0.197 | 1.01 | 0.495 | 14.9 | 1,297,279 | 94%, 0% | 2.3e-14 |
| sampled-40 | 8,192 | FMM | 0.176 | 28.7 | 8.26 | 29.8 | 606,516 |  | 9.1e-17 |
| sampled-40 | 8,192 | core FMM | 0.155 | 3.78 | 9.53 | 32.1 | in C |  | as FMM |
| sampled-40 | 8,192 | H2 | 0.195 | 0.999 | 0.486 | 15.1 | 1,286,975 | 93%, 0% | 2.7e-14 |
| airy | 8,192 | FMM | 0.353 | 16.8 | 6.11 | 14.3 | 268,163 |  | 1.0e-15 |
| airy | 8,192 | core FMM | 0.0346 | 1.87 | 4.76 | 21 | in C |  | as FMM |
| airy | 8,192 | H2 | 3.2 | 1.62 | 0.519 | 27 | 2,563,455 | 93%, 0% | 1.4e-14 |
| riesz | 8,192 | FMM | 0.00834 | 1.94 | 0.574 | 0.818 | 11,964 |  | 3.4e-16 |
| riesz | 8,192 | core FMM | 0.00526 | 0.38 | 0.504 | 10.2 | in C |  | as FMM |
| riesz | 8,192 | H2 | 0.167 | 0.98 | 0.485 | 14 | 1,066,763 | 96%, 0% | 1.4e-14 |
| gaussian | 8,192 | FMM | 0.0122 | 3.77 | 1.31 | 2.91 | 103,634 |  | 1.3e-16 |
| gaussian | 8,192 | core FMM | 0.0064 | 0.419 | 1.06 | 10.1 | in C |  | as FMM |
| gaussian | 8,192 | H2 | 0.292 | 1.36 | 0.496 | 23.1 | 2,469,662 | 95%, 0% | 3.5e-15 |
| abel | 8,192 | FMM | 0.012 | 1.11 | 1.43 | 2 | 6,366 |  | 7.9e-16 |
| abel | 8,192 | core FMM | 0.00822 | 0.277 | 1.34 | 5.89 | in C |  | as FMM |
| abel | 8,192 | H2 | 0.12 | 0.636 | 1.45 | 16.9 | 508,944 | 96%, 0% | 2.5e-14 |

$n = 10^4$:

| case | n | backend | build s | apply ms | held MiB | peak MiB | kernel values | checks | error |
|---|---|---|---|---|---|---|---|---|---|
| green-10 | 10,000 | FMM | 0.467 | 4.44 | 46.3 | 75.5 | 6,571,116 |  | 6.7e-14 |
| green-10 | 10,000 | H2 | 6.34 | 0.665 | 7.28 | 148 | 12,436,072 | 77%, 3% | 3.1e-17 |
| green-40 | 10,000 | FMM | 5.29 | 38.1 | 509 | 639 | 78,460,041 |  | 3.9e-14 |
| green-40 | 10,000 | H2 | 5.91 | 0.641 | 7.28 | 148 | 12,436,072 | 77%, 3% | 5.0e-17 |
| screened-3 | 10,000 | FMM | 0.441 | 3.82 | 12.4 | 75.8 | 1,602,032 |  | 2.2e-15 |
| screened-3 | 10,000 | core FMM | 0.046 | 1.84 | 12.5 | 28.5 | in C |  | as FMM |
| screened-3 | 10,000 | H2 | 10.5 | 0.646 | 6.69 | 306 | 14,845,130 | 79%, 2% | 5.1e-17 |
| screened-30 | 10,000 | FMM | 0.958 | 9.13 | 19.1 | 90 | 2,782,702 |  | 4.8e-15 |
| screened-30 | 10,000 | core FMM | 0.109 | 7.38 | 19.2 | 36.8 | in C |  | as FMM |
| screened-30 | 10,000 | H2 | 10.7 | 0.667 | 6.69 | 306 | 14,845,130 | 79%, 2% | 3.0e-16 |
| screened-100 | 10,000 | FMM | 1.96 | 15.3 | 31.3 | 117 | 5,024,164 |  | 3.2e-15 |
| screened-100 | 10,000 | core FMM | 0.232 | 13 | 31.4 | 52.1 | in C |  | as FMM |
| screened-100 | 10,000 | H2 | 11 | 0.665 | 6.69 | 305 | 15,131,412 | 79%, 2% | 5.3e-16 |
| sampled-10 | 10,000 | FMM | 0.0403 | 12 | 4.55 | 12.5 | 203,902 |  | 8.5e-14 |
| sampled-10 | 10,000 | core FMM | 0.0288 | 1.94 | 3.57 | 16.2 | in C |  | as FMM |
| sampled-10 | 10,000 | H2 | 0.222 | 1.09 | 0.571 | 18.4 | 2,237,503 | 96%, 0% | 1.7e-14 |
| sampled-40 | 10,000 | FMM | 0.174 | 31.3 | 9.08 | 28.8 | 736,792 |  | 5.2e-17 |
| sampled-40 | 10,000 | core FMM | 0.158 | 5.08 | 10.3 | 31.9 | in C |  | as FMM |
| sampled-40 | 10,000 | H2 | 0.235 | 1.16 | 0.571 | 17.8 | 2,406,847 | 96%, 0% | 5.9e-15 |
| airy | 10,000 | FMM | 0.352 | 16 | 6.07 | 14.2 | 265,953 |  | 1.0e-15 |
| airy | 10,000 | core FMM | 0.0346 | 1.84 | 4.72 | 21.6 | in C |  | as FMM |
| airy | 10,000 | H2 | 3.99 | 1.47 | 0.582 | 34.3 | 3,269,203 | 95%, 0% | 5.3e-15 |
| riesz | 10,000 | FMM | 0.00859 | 2.04 | 0.631 | 0.831 | 12,684 |  | 2.9e-16 |
| riesz | 10,000 | core FMM | 0.00549 | 0.409 | 0.534 | 12.5 | in C |  | as FMM |
| riesz | 10,000 | H2 | 0.202 | 1.09 | 0.579 | 15.9 | 1,955,894 | 97%, 0% | 1.9e-14 |
| gaussian | 10,000 | FMM | 0.0122 | 3.8 | 1.34 | 2.91 | 102,282 |  | 1.1e-16 |
| gaussian | 10,000 | core FMM | 0.00648 | 0.425 | 1.07 | 12.4 | in C |  | as FMM |
| gaussian | 10,000 | H2 | 0.322 | 1.49 | 0.586 | 25.9 | 3,223,541 | 97%, 0% | 3.2e-15 |
| abel | 10,000 | FMM | 0.0124 | 1.13 | 2.01 | 2.69 | 6,798 |  | 7.6e-16 |
| abel | 10,000 | core FMM | 0.00879 | 0.313 | 1.89 | 7.23 | in C |  | as FMM |
| abel | 10,000 | H2 | 0.138 | 0.653 | 2.05 | 21.4 | 707,536 | 97%, 0% | 1.0e-14 |

$n = 10^5$:

| case | n | backend | build s | apply ms | held MiB | peak MiB | kernel values | checks | error |
|---|---|---|---|---|---|---|---|---|---|
| green-10 | 100,000 | FMM | 1.45 | 14.2 | 183 | 361 | 16,798,779 |  | 4.3e-16 |
| green-10 | 100,000 | H2 | 68.7 | 7 | 89.5 | 1.75e+03 | 193,495,829 | 82%, 2% | 9.4e-18 |
| green-40 | 100,000 | FMM | 5.82 | 64.4 | 697 | 873 | 103,968,574 |  | 2.0e-15 |
| green-40 | 100,000 | H2 | 64.9 | 7.37 | 89.5 | 1.75e+03 | 193,495,829 | 82%, 2% | 3.0e-17 |
| screened-3 | 100,000 | FMM | 4.07 | 25.7 | 123 | 343 | 15,527,048 |  | 6.5e-16 |
| screened-3 | 100,000 | core FMM | 0.411 | 20 | 123 | 211 | in C |  | as FMM |
| screened-3 | 100,000 | H2 | 130 | 8.27 | 82 | 2.43e+03 | 236,002,629 | 84%, 2% | 4.7e-17 |
| screened-30 | 100,000 | FMM | 5.07 | 59.4 | 129 | 350 | 16,636,702 |  | 1.2e-14 |
| screened-30 | 100,000 | core FMM | 0.519 | 65.6 | 130 | 217 | in C |  | as FMM |
| screened-30 | 100,000 | H2 | 146 | 8.21 | 82 | 2.43e+03 | 236,002,629 | 84%, 2% | 1.6e-16 |
| screened-100 | 100,000 | FMM | 6.12 | 90.1 | 140 | 361 | 18,715,933 |  | 2.3e-14 |
| screened-100 | 100,000 | core FMM | 0.666 | 103 | 140 | 228 | in C |  | as FMM |
| screened-100 | 100,000 | H2 | 145 | 8.19 | 82 | 2.42e+03 | 235,045,441 | 84%, 2% | 6.2e-16 |
| sampled-10 | 100,000 | FMM | 0.0415 | 15.2 | 7.31 | 13.8 | 199,288 |  | 1.2e-15 |
| sampled-10 | 100,000 | core FMM | 0.0375 | 3.13 | 4.93 | 133 | in C |  | as FMM |
| sampled-10 | 100,000 | H2 | 1.19 | 6.34 | 5.42 | 184 | 25,670,728 | 100%, 0% | 1.4e-15 |
| sampled-40 | 100,000 | FMM | 0.291 | 147 | 62.1 | 106 | 812,318 |  | 1.0e-14 |
| sampled-40 | 100,000 | core FMM | 0.563 | 38.8 | 45.8 | 157 | in C |  | as FMM |
| sampled-40 | 100,000 | H2 | 1.17 | 6.38 | 5.42 | 194 | 24,771,303 | 100%, 0% | 4.1e-15 |
| airy | 100,000 | FMM | 0.355 | 19.5 | 8.86 | 15.6 | 266,888 |  | 2.9e-16 |
| airy | 100,000 | core FMM | 0.0365 | 3.11 | 6.12 | 132 | in C |  | as FMM |
| airy | 100,000 | H2 | 43.3 | 6.95 | 5.44 | 337 | 37,617,910 | 99%, 0% | 3.6e-15 |
| riesz | 100,000 | FMM | 0.0195 | 13.5 | 5.15 | 6.51 | 17,865 |  | 1.2e-16 |
| riesz | 100,000 | core FMM | 0.0269 | 3.35 | 3.44 | 133 | in C |  | as FMM |
| riesz | 100,000 | H2 | 1.25 | 6.72 | 5.42 | 193 | 20,573,325 | 100%, 0% | 3.9e-15 |
| gaussian | 100,000 | FMM | 0.0149 | 7.4 | 4.09 | 4.28 | 102,282 |  | 3.1e-17 |
| gaussian | 100,000 | core FMM | 0.0153 | 1.81 | 2.46 | 132 | in C |  | as FMM |
| gaussian | 100,000 | H2 | 2.02 | 6.84 | 5.43 | 283 | 38,954,118 | 100%, 0% | 2.2e-15 |
| abel | 100,000 | FMM | 0.0496 | 8.19 | 23.3 | 30.1 | 9,501 |  | 5.0e-16 |
| abel | 100,000 | core FMM | 0.0438 | 3.15 | 21.6 | 78.1 | in C |  | as FMM |
| abel | 100,000 | H2 | 1.3 | 5.82 | 24.2 | 252 | 8,761,162 | 100%, 0% | 7.4e-15 |

The H² applies faster than the Python FMM on every case and size, by 1.1 to 140 times, and faster than the core FMM on screened at every size, by 1.8 to 12 times. On shared bases the core FMM applies 1.5 to 3.8 times faster, except on sampled and Airy at 8192 and $10^4$ and on sampled-40 at $10^5$, where the H² is 1.1 to 6 times faster. The H² holds 0.13 to 24 MiB with shared bases and 1.1 to 90 MiB without them, against up to 697 MiB for the FMM on green-40.

The build is slower. With shared bases it takes 1.2 to 2 s at $10^5$ (43 s on Airy, whose values are dear) against 0.015 to 0.56 s for the core FMM; without them 65 to 146 s against 1.5 to 6.1 s for the Python FMM, with a planning peak of 1.75 to 2.4 GiB. At $n = 2048$ the H² evaluates 0.21 to 0.68 times the FMM's kernel values on green, screened-30 and screened-100, and 2 to 25 times on the others; at $10^5$ it evaluates 1.9 to 1200 times as many.

### The cost of the checks

The pair checks take 70 to 84 % of the H²'s kernel values without shared bases and 78 to 100 % with them; the block checks take 0 to 3 %.

### Samples past the last point

At $n$ not a power of 2 the last box of a role holds padding slots past the grid end, where a `Sampled` kernel has no value. Samples that read those slots fail the shared basis at every level: sampled-10 and sampled-40 at $10^{-10}$ then sum 45 to 98 % of the terms exactly from $n = 500$ to 3000, and at $n = 10^5$ hold 390 MiB and apply in 1.7 to 1.8 s with no warning, since the exact share is 0.5 %. With samples from full boxes (Section 6.7) they build in 1.2 s at $10^5$, apply in 6.4 ms and hold 5.4 MiB.

### The default `eps` against goal 2

At the default `eps` ($10u$) the H² and the dense sum differ per output by at most $100u$ times $\sum_j \lvert K_{ij} w_j f_j \rvert$ on every case, so goal 2 holds. The share of the terms summed exactly at $n = 2048$ is 0.03 on riesz, 0.06 on gaussian (`MAX_RANK`), 0.12, 0.24 and 0.34 on screened 3, 30 and 100 (`MAX_ROUNDS` from 30), 0.51 on airy and 0.95 on the sampled kernels. Three cases warn.

### One source at a zero of the kernel

With one nonzero source, goal 2 bounds the error of an output by `eps` times a single term. Where that term lies at a zero of an oscillating kernel, it is far below the kernel's size nearby, and at $n = 8192$ neither backend meets goal 2 there. The FMM misses by 2.7 times on sampled-10 at $10^{-6}$ and by 14 times at $10^{-10}$. The H² misses by 5.0 and 1.6 times on sampled-10 at $10^{-6}$ and $10^{-10}$, by 1.8 times on sampled-40 at $10^{-6}$, and by 18 times on Airy at $10^{-6}$, where the FMM sums 75 to 80 % of the terms directly and meets it. Against the size of the kernel near the output, the H² error is $0.04\,\varepsilon$ or less. The tests of goal 2 take data over many sources, as Section 7 defines it; the default bound of $100u$ holds on single sources too. The coarse kernel of `test_fmm`, eight steps a period, has its zeros on the grid: at $10^{-8}$ single sources miss on 1334 of 3000 outputs, all at those zeros, by up to $10^{13}$ times one rounded zero and at most $0.012\,\varepsilon$ of the kernel's local size. The FMM sums that kernel directly.

### Noise in the samples

The sampled kernels and Airy at $\varepsilon = 10^{-12}$ sum 52 to 98 % of the terms exactly and warn (`MAX_RANK` at level 2); goal 2 holds. Their values carry the float64 rounding of the argument, about $\lvert x K'(x) \rvert u$: $\cos(kx)$ at $x = m h$ with $\lvert kx \rvert$ up to 400 to 1600, and SciPy's Airy function at $x = -80$, $7.5 \times 10^{-14}$ of its envelope. That is above the cut $10^{-3} \varepsilon = 10^{-15}$, and the floor of Section 6.3 models samples of one sign only, so on rows of both signs it is $4u$. The same samples in long double give ranks of 19 to 22 and no exact sums. The Green's functions keep rank 1, since their noise factors into a row and a column part. The FMM sums these cases directly too: all terms on the sampled kernels and 75 to 80 % on Airy at $10^{-10}$ and $10^{-12}$.

A measured floor for rows of both signs, from $\lvert x K' \rvert u$ or from the plateau of the diagonal of $R$, would change Section 6.3; until then such kernels at $\varepsilon \le 10^{-12}$ and at the default `eps` run near $n^2$ with the warning.

### Features the checks can miss

The kernel $1/(1 + x^2/25)$ plus the bump of Section 7, at 30 random positions, $n = 2048$ and $\varepsilon = 10^{-10}$:

| width $\delta$ | $A$ | missed | by |
|---|---|---|---|
| 1 step | 1 | 12 of 30 | $1.9 \times 10^7$ to $3.8 \times 10^9$ times goal 2, up to $0.39 \sum_j \lvert K_{ij} w_j f_j \rvert$ |
| 3 steps | $10^{-4}$ | 1 of 30 | $1.2 \times 10^6$ times goal 2 |
| 3 steps | 1 | 0 of 30 | |

A bump is caught only where a checked row or column lies within its reach, and a ridge crosses every row. The FMM misses the same bumps by the same amount, 0.155 and 0.388 of $\sum_j \lvert K_{ij} w_j f_j \rvert$ at two of the positions, and neither backend warns.

### Ranks at $\kappa = 100$

`screened_multipole(0, 100)` on the Atomic grid of Section 2, largest rank per level:

| $n$ | `eps` | floor of 6.3 | $4u$ only | rows only |
|---|---|---|---|---|
| 2048 | $10^{-10}$ | 19 | 19 | 16 |
| 8192 | $10^{-10}$ | 11 | 11 | 12 |
| 2048 | $10u$ | 68 (34 % exact) | 217 (42 %) | 74 (35 %) |
| 8192 | $10u$ | 73 (31 %) | 239 (32 %) | 44 (31 %) |

At $10^{-10}$ the median rank is 1 or 2 at every level, no term is summed exactly, and the floor changes nothing. The ranks of 114 in the probes came from the column-scaled frame without the floor. At the default `eps` the floor keeps the ranks below 75, where $4u$ alone reaches `MAX_RANK` and `MAX_SWAPS`. What remains summed exactly there comes from rows of one sign that fall by many orders of magnitude across a box, each of whose terms must meet `eps` (`MAX_ROUNDS`), not from the ranks.

At $\kappa = 100$ the column divisors spread past $2^{256}$. A table bounded in the two-sided frame reaches $10^{20}$ to $10^{26}$ in the data frame and underflows the local coefficients; tables bounded in the data frame (Sections 6.3 and 6.9) meet goal 2.

## 12. M10b measurements

### Time and memory against the core FMM

`benchmarks/far_fields.py <case> <n> 1e-10 core`, one case and size per process, at $\varepsilon = 10^{-10}$, on a quiet machine with one BLAS thread. Build is $T$ in seconds as `summary` gives it, apply the median of `execute` ($T f + C f$) in milliseconds, held the memory of $T$ in MiB, the error as in Section 11, and each ratio the H² over the core FMM. The green cases have no core plan. Screened-3, 30 and 100 sit on the Atomic grid, where the FMM stores an operator per pair; the others sit on uniform grids, as Toeplitz forms.

| case | n | build s FMM | build s H² | ratio | apply ms FMM | apply ms H² | ratio | held MiB FMM | held MiB H² | ratio | error H² |
|---|---|---|---|---|---|---|---|---|---|---|---|
| screened-3 | 10,000 | 0.0561 | 0.498 | 8.9 | 1.87 | 0.686 | 0.37 | 12.5 | 7.24 | 0.58 | 3.0e-16 |
| screened-30 | 10,000 | 0.114 | 0.539 | 4.7 | 7.29 | 0.692 | 0.095 | 19.2 | 7.24 | 0.38 | 5.7e-15 |
| screened-100 | 10,000 | 0.246 | 0.538 | 2.2 | 12.7 | 0.698 | 0.055 | 31.4 | 7.25 | 0.23 | 9.0e-15 |
| sampled-10 | 10,000 | 0.0368 | 0.0457 | 1.2 | 1.94 | 0.37 | 0.19 | 3.57 | 0.48 | 0.13 | 1.7e-14 |
| sampled-40 | 10,000 | 0.162 | 0.0488 | 0.3 | 5.22 | 0.408 | 0.078 | 10.3 | 0.531 | 0.052 | 5.8e-15 |
| airy | 10,000 | 0.0413 | 0.085 | 2.1 | 1.84 | 0.505 | 0.27 | 4.72 | 1.89 | 0.4 | 2.7e-14 |
| riesz | 10,000 | 0.0056 | 0.0378 | 6.8 | 0.41 | 0.373 | 0.91 | 0.534 | 0.377 | 0.71 | 1.9e-14 |
| gaussian | 10,000 | 0.0069 | 0.0773 | 11 | 0.441 | 0.424 | 0.96 | 1.07 | 1.18 | 1.1 | 3.2e-15 |
| abel | 10,000 | 0.0137 | 0.0246 | 1.8 | 0.316 | 0.295 | 0.93 | 1.89 | 1.78 | 0.94 | 1.0e-14 |
| screened-3 | 100,000 | 0.395 | 7.25 | 18 | 20 | 8.62 | 0.43 | 123 | 86.7 | 0.7 | 9.7e-17 |
| screened-30 | 100,000 | 0.486 | 7.91 | 16 | 65.9 | 8.48 | 0.13 | 130 | 86.7 | 0.67 | 1.6e-15 |
| screened-100 | 100,000 | 0.628 | 8.29 | 13 | 102 | 8.49 | 0.083 | 140 | 86.7 | 0.62 | 6.4e-15 |
| sampled-10 | 100,000 | 0.0354 | 0.186 | 5.3 | 3.26 | 2.56 | 0.79 | 4.93 | 2.76 | 0.56 | 1.4e-15 |
| sampled-40 | 100,000 | 0.248 | 0.182 | 0.73 | 29.3 | 2.56 | 0.087 | 45.8 | 2.8 | 0.061 | 4.1e-15 |
| airy | 100,000 | 0.0364 | 0.318 | 8.7 | 3.16 | 2.79 | 0.88 | 6.12 | 4.29 | 0.7 | 1.8e-15 |
| riesz | 100,000 | 0.0139 | 0.176 | 13 | 3.42 | 2.78 | 0.81 | 3.44 | 2.65 | 0.77 | 3.9e-15 |
| gaussian | 100,000 | 0.00985 | 0.285 | 29 | 1.67 | 2.64 | 1.6 | 2.46 | 3.65 | 1.5 | 2.2e-15 |
| abel | 100,000 | 0.0472 | 0.134 | 2.8 | 3.17 | 2.83 | 0.89 | 21.6 | 21.3 | 0.99 | 7.3e-15 |

The share of the terms the core FMM keeps near is 1.0 on sampled-40 at $10^4$, 0.0007 to 0.011 on the other cases at $10^4$ and at most 0.0012 at $10^5$.

### The gates of goal 5

- Apply time at most the FMM's: holds on 17 of 18, misses on gaussian at $10^5$ by 1.6 times (2.64 against 1.67 ms).
- Memory at most the FMM's: holds on 16 of 18, misses on gaussian by 1.1 times at $10^4$ and 1.5 times at $10^5$.
- Apply at most a fifth of the FMM's where it keeps more than half of its terms near: only sampled-40 at $10^4$ qualifies, at 0.078; holds.
- Build at most twice the FMM's on Toeplitz forms: holds on sampled-10 at $10^4$, sampled-40 at both sizes and abel at $10^4$; misses on the other 8 by 2.1 to 29 times.
- Build at most the FMM's where it stores an operator per pair: misses on all 6 screened rows, by 2.2 to 18 times.

The H² builds $T$ in at most 0.32 s on Toeplitz forms and 8.3 s on screened at $10^5$; the core FMM takes at most 0.63 s, from rates per kernel that a black box does not have (goal 1). On screened the H² applies 2.3 to 18 times faster and holds 0.23 to 0.7 of the memory. The author accepted the misses of the build gates (Section 9).

### Pair checks level by level

On Toeplitz forms the pair checks carry the coupling down the tables of each level to the leaves instead of composing the tables to the slots, and take the floors and misses of each row in one pass over the lags. At $10^5$ this builds $T$ 1.2 to 2.2 times faster (gaussian 0.61 to 0.29 s, airy 0.70 to 0.32 s), with the same pairs, couplings and checks. At $\varepsilon \le 10^{-12}$ the count of failed rows and the largest error of the report differ in rounding, on rows of pairs that fail either way. The table above includes it.

### The default `eps` at rank 236

Sampled-10 at $n = 8192$ and the default `eps` reaches rank 236. Its checks keep errors up to $412u$ at that rank, below their threshold of about $474u$, and one output of a single source reached $120u$ times $\sum_j \lvert K_{ij} w_j f_j \rvert$, 1.06 times the bound of the tests ($100u$ of that sum and $10u$ of the conditioned sum) with threaded BLAS and 0.93 times with one thread. The bound of goal 2 at the default `eps` is therefore $100u$ or the threshold of the checks at the largest rank, where that is larger.

## 13. M10c measurements

### Spec changes

1. In the core, `"auto"` past `CORE_DENSE_LIMIT` builds the FMM, then the H² with `AUTO_H2_SHARE` = 0.8 of the bytes of the FMM (`memory.held`) as its budget, and keeps the H² where it holds at most that, else the FMM. The plan had the H² where it holds fewer bytes; the author's ruling of Section 9 set the share.
2. The H² stops past its budget, from a lower bound of its bytes: tables, couplings and 8 bytes per entry of its exact blocks (per pair, or per distinct offset on shared bases). M10d checks that bound as the H² builds; M10c checked it after the descent, before the exact blocks (Section 14). Explicit `backend="h2"` has no budget.
3. A `Fallback` of the H² under `"auto"` keeps the FMM; the H²'s warnings reach the caller only where `"auto"` keeps it.
4. The `summary` line of the far field that `"auto"` kept names the other: `; auto kept it against the FMM of 7.28 MB`, `; auto kept it against the H² of 3.83 MB`, `; auto kept it against the H², stopped past 2.77 MB`, or `; auto kept it against an H² that the core does not build here (<why>)`.
5. The Python planner keeps the FMM past `DENSE_LIMIT`: its H² builds in 65 to 146 s at $10^5$ against 1.5 to 6.1 s (Section 11).
6. `CORE_DENSE_LIMIT` stays 400 (below).

### The dense limit

Dense against `"auto"` with `CORE_DENSE_LIMIT = 0`, 3 rounds interleaved, at the default `eps`, on the 14 cases of `benchmarks/far_fields.py` (the green cases have no core plan) and `abel()` on the five grids of `benchmarks/tables.py`. Build is $T$ in ms; the ratio is the execute of `"auto"` over that of dense.

| n | build dense | build auto | execute ratio | auto executes faster | auto keeps the H² |
|---|---|---|---|---|---|
| 200 | 0.13 to 1.1 | 5.4 to 13 | 1.15 to 1.56 | 0 of 14 | 10 |
| 300 | 0.17 to 2.3 | 5.7 to 16 | 0.85 to 1.12 | 10 of 14 | 6 |
| 400 | 0.23 to 4.0 | 11 to 26 | 0.61 to 0.96 | 14 of 14 | 9 |
| 600 | 0.40 to 8.6 | 12 to 37 | 0.51 to 0.79 | 14 of 14 | 6 |
| 800 | 0.65 to 16 | 15 to 79 | 0.36 to 0.67 | 14 of 14 | 7 |
| 1200 | 1.4 to 35 | 15 to 128 | 0.20 to 0.47 | 14 of 14 | 4 |

Dense builds faster at every size. From 400 nodes the far field that `"auto"` keeps executes faster on every case, so the limit stays.

### Both far fields

`benchmarks/far_fields.py <case> <n> 1e-10 core` at $10^4$ and $10^5$, as in Section 12, with a row for `"auto"`; the table is in `docs/benchmarks.md`. `"auto"` keeps the H² on screened, sampled, airy and riesz at both sizes: execute 0.06 to 0.92 of the FMM's, memory 0.05 to 0.77. It keeps the FMM on gaussian (the H² holds 1.1 and 1.5 times its bytes) and abel (0.94 and 0.99). The build of `"auto"` is 1.2 to 30 times that of the FMM alone: 7.7 to 9.3 s against 0.39 to 0.62 s on screened at $10^5$.

### Tables of `abel()`

`benchmarks/tables.py size` and `accuracy` at commit `014a353`. The errors match the earlier tables (`067b094`). `"auto"` keeps the H² on Log grids of 500 and 1000 nodes, on Log at 512 nodes for $10^{-9}$, and at $10^{-12}$ on every grid but Uniform (Log 1448, the others 724 nodes). Warm plans take 1.6 to 9.7 times as long as those of the FMM alone: 7.6 against 19.5 ms on Uniform at 500 nodes and 83 against 809 ms at 10000, where the H² with per-box bases takes most of the time and is dropped.

### Bytes and apply time at small n

The share does not order apply time below a few thousand nodes. $T$ applied in turn, 5 rounds of 41 calls, the least time:

| case | n | H² bytes / FMM | H² apply / FMM |
|---|---|---|---|
| abel, Log | 500 | 0.67 | 1.00 |
| abel, Log | 1000 | 0.78 | 1.02 |
| abel, Log | 1448 | 0.77 | 0.97 |
| abel, Sinh | 724 | 0.78 | 1.07 |
| abel, Atomic | 724 | 0.79 | 1.07 |
| abel, DoubleExp | 724 | 0.74 | 1.06 |
| riesz | 500 | 0.43 | 1.13 |
| riesz | 1000 | 0.46 | 1.09 |
| riesz | 2000 | 0.50 | 1.02 |
| screened-3, 30, 100 | 500 to 2000 | 0.25 to 0.44 | 0.25 to 0.80 |

Where `"auto"` keeps the H² it applies up to 13 % slower on these rows; on the screened kernels it applies 1.25 to 4 times faster.

## 14. M10d measurements

### Spec changes

1. The H² checks its budget after admission, before the bases of each level, before the pair checks of each level and after its descent. Its bound there: the buffers built so far, each counted one time; 8 size² bytes per exact block found so far (per offset on shared bases); and, until the far pairs of the leaves are checked, 8 ka kb bytes per far pair of the leaves that admission found (on shared bases per offset that no exact block has), with size² where a box has no basis.
2. Off Toeplitz forms the H² checks the far pairs of the leaves that admission found before the levels above, and joins the couplings of the leaves in the order of before. On shared bases the checks of an offset use the slots of all its pairs, so the order stays top-down.
3. Section 13's spec change 2 reads "as it builds".

### Build and peak

`abel()` at the default `eps` under `"auto"`, master (M10c) and M10d interleaved, 3 rounds, one plan per process, load average 1.0 to 2.0; $T$ as `summary()` gives it (median), and the peak RSS of the process. `"auto"` keeps the FMM on every row.

| grid | n | T master (s) | T M10d (s) | T FMM alone (s) | peak master (MB) | peak M10d (MB) | peak FMM alone (MB) |
|---|---|---|---|---|---|---|---|
| Uniform | $10^4$ | 0.775 | 0.334 | 0.0355 | 165 | 130 | 110 |
| Log | $10^4$ | 0.0442 | 0.0449 | 0.0100 | 100 | 100 | 96 |
| Sinh | $10^4$ | 0.805 | 0.354 | 0.0470 | 168 | 131 | 110 |
| Atomic | $10^4$ | 0.774 | 0.348 | 0.0418 | 179 | 141 | 122 |
| DoubleExp | $10^4$ | 0.870 | 0.836 | 0.0979 | 168 | 168 | 110 |
| Uniform | $10^5$ | 9.70 | 2.72 | 0.161 | 596 | 593 | 317 |

- On Uniform, Sinh and Atomic grids the H² stops after the checks of the leaves' far pairs: $T$ takes 2.2 to 2.3 times less, 7.5 to 9.4 times that of the FMM alone against 17 to 22 times.
- On DoubleExp grids the bound passes the budget only after the descent, with the couplings of every level; $T$ takes 4 % less.
- On Log grids the H² shares its bases, and both builds are cheap; nothing changes.
- On the Uniform grid of $10^5$ nodes the H² stops while it builds the bases of level 11, and $T$ takes 3.6 times less. The peak stays: before the bases of the leaves the bound is 40 MB of a budget of 65.5 MB, and building those bases takes the process from 300 to 545 MB, about 2.5 kB per node of working memory that the H² does not keep. A lower bound of the bytes the H² keeps cannot stop it earlier; a build of the leaves' bases that caps its working memory would.

`benchmarks/far_fields.py ... 1e-10 core`, the same rounds: the build of `"auto"` on the Gaussian at $10^4$ takes 0.0778 s against 0.0856 s, on the Gaussian at $10^5$ and `abel()` on Log grids it is the same within 4 %, and on screened-30 at $10^5$, where `"auto"` keeps the H², 8.42 to 8.61 s against 8.45 to 8.62 s: the checks cost nothing measurable.

### Tables of `abel()`

`benchmarks/tables.py size` and `accuracy` at commit `c2311ab`, and `size` with `backend="fmm"` in the same session. The errors and the far fields that `"auto"` keeps match Section 13. Warm plans of `"auto"` take 1.6 to 7.5 times as long as those of the FMM alone, against 1.6 to 9.7: 19.4 against 7.6 ms on Uniform at 500 nodes and 373 against 82 ms at 10000 (809 ms in Section 13). From 500 to 2000 nodes the warm plans of Sinh and Atomic grids take 15 to 30 % less, and those of Uniform grids 0.5 % at 500 nodes (the H² stops only after its descent), 31 % at 1000 and 41 % at 2000. At 5000 nodes the H² holds at least 0.82 of the bytes of the FMM and its bound passes the budget only after the descent (4.69 MB of 4.57 MB on Uniform), so the warm plans take at most 4 % less. The accuracy table keeps the H² wherever it did, and its times match.

## 15. M10e measurements

### Spec changes

1. The floor per row of Section 6.3 takes real rows of a Toeplitz form not of one sign, with zeros or both signs, as $(4 c_i D_i (n - 1) / M_i + 1)\, u$; rows of one sign keep the FMM's noise, complex blocks and the other rows of general points $4u$. The factor 4 measured best of 1, 2, 4 and 8 on sampled-10, sampled-40 and Airy at $n$ = 2048 and 8192.
2. Goal 2 carries the $\kappa$ term of criterion 4 of the core spec, $10 u \sum_j \kappa_{ij} \lvert K_{ij} w_j f_j \rvert$, which the tests took already. Where a kernel has values only at its lattice, such as a `Sampled` kernel between its lags, $\kappa$ comes from the slope of the neighbouring samples; the tests took $\kappa = 0$ there.
3. At the default `eps` the bound of goal 2 takes, on a Toeplitz form whose kernel takes both signs, the threshold of the checks of Section 6.5, $2 (k + 1) u + 2\, \text{floor}_i$, where that is above $100u$ and $2 (k + 1) u$. No factor of the floor meets $100u$ on data at one source, a spike or a narrow bump: a rank cut at the noise of a row spreads that noise over the row, and only full rank keeps it where it was. At factor 4 single sources on sampled-10, sampled-40 and Airy at $n = 2048$ miss $100u$ by 8.3 to 15 times and reach 0.45 to 0.80 of this bound.
4. Section 11 asked for this floor ("Noise in the samples"); with it the sampled kernels and Airy no longer run near $n^2$ at $\varepsilon \le 10^{-12}$ and at the default `eps` (below).
5. On general points $c_i$ counts coordinates, not lags, and the floor of change 1 there passed the rounding of most values by far: the H² of the Gabor kernel of the tests missed goal 2 at $10^{-12}$ on random points. The final review of M10e found it; those rows keep $4u$, as in M10d, and the tests take the bound of change 3 only on Toeplitz forms whose kernel takes both signs.

### Floors

The Python H² at the default `eps` on the cases of Section 2 at $n = 2048$, after the fix of change 5. The largest floor per case, in units of $u$: 4 on riesz, 230 on gaussian, 214, 2066 and 6868 on screened 3, 30 and 100, 271 and 22 on green 10 and 40, 1444 and 4028 on sampled 10 and 40, 2698 on airy, and 4311 on the Gabor kernel of the tests at 3000 random points. Only the sampled kernels and airy take the floor of change 1; the others are general points or of one sign. The share of the terms summed exactly is 0 on the sampled kernels (ranks 18 to 25) and the Green's functions (rank 1), 0.031 on airy and 0.37 on the Gabor kernel; on riesz, gaussian and the screened kernels it is that of Section 11.

### The core H² at $10^{-12}$ and the default `eps`

`backend="h2"` and `"auto"` at order 0 on the plans of `benchmarks/far_fields.py`, master (M10d) and M10e interleaved, 3 rounds, one case and size per process, load average 0.7 to 1.1. Ranks are the median and the largest; build is $T$ as `summary()` gives it, the median of the 3 rounds; error is the largest per output over $\sum_j \lvert K_{ij} w_j f_j \rvert$ at 256 rows, for data uniform in $[-1, 1]$.

| case | n | eps | exact master | exact M10e | ranks master | ranks M10e | bytes master | bytes M10e | build master (s) | build M10e (s) | error M10e |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sampled-10 | 2048 | $10^{-12}$ | 98 % | 0 % | 64, 256 | 17, 21 | 9.85 MB | 270 kB | 0.322 | 0.0300 | 1.2e-15 |
| sampled-10 | 2048 | default | 95 % | 0 % | 96, 256 | 18, 20 | 9.84 MB | 261 kB | 0.299 | 0.0265 | 1.4e-15 |
| sampled-10 | 8192 | $10^{-12}$ | 2 % | 0 % | 80, 226 | 16, 20 | 15.7 MB | 663 kB | 0.318 | 0.0993 | 6.9e-16 |
| sampled-10 | 8192 | default | 3 % | 0 % | 102, 236 | 18, 20 | 16.9 MB | 502 kB | 0.300 | 0.0596 | 6.3e-16 |
| sampled-40 | 2048 | $10^{-12}$ | 98 % | 0 % | 64, 256 | 19, 27 | 9.85 MB | 314 kB | 0.533 | 0.0302 | 3.9e-15 |
| sampled-40 | 2048 | default | 95 % | 0 % | 96, 256 | 20, 25 | 9.84 MB | 298 kB | 0.494 | 0.0257 | 3.3e-15 |
| sampled-40 | 8192 | $10^{-12}$ | 99 % | 0 % | 64, 256 | 17, 30 | 35.2 MB | 536 kB | 0.439 | 0.0505 | 2.6e-15 |
| sampled-40 | 8192 | default | 99 % | 0 % | 96, 256 | 18, 25 | 35.2 MB | 491 kB | 0.542 | 0.0481 | 2.4e-15 |
| airy | 2048 | $10^{-12}$ | 53 % | 4 % | 62, 256 | 35, 230 | 7.67 MB | 3.17 MB | 0.287 | 0.0894 | 4.6e-15 |
| airy | 2048 | default | 51 % | 3 % | 90, 256 | 49, 236 | 8.11 MB | 3.63 MB | 0.250 | 0.0779 | 4.5e-15 |
| airy | 8192 | $10^{-12}$ | 53 % | 7 % | 57, 256 | 26, 247 | 23 MB | 6.43 MB | 0.462 | 0.318 | 3.0e-15 |
| airy | 8192 | default | 61 % | 19 % | 64, 256 | 34, 215 | 21.7 MB | 5.53 MB | 0.413 | 0.251 | 1.5e-15 |

- Master warns on every H² of the table but sampled-10 at 8192 nodes; M10e warns on none. The errors of master are $3 \times 10^{-17}$ to $1.5 \times 10^{-15}$.
- `"auto"` kept the FMM on every row of master. M10e keeps the H² on the sampled kernels, where it holds 0.05 to 0.29 of the bytes of the FMM, and the FMM on Airy. Its build takes 0.23 to 0.85 of master's, except on sampled-10 at 8192 nodes and $10^{-12}$, where master dropped the H² past its budget and M10e builds and keeps it: 0.138 s against 0.112 s.
- On screened-30 and the Gaussian ranks, shares, bytes and errors are those of master, and the builds take up to 3 % longer: 1.51 s against 1.48 s for the H² of screened-30 at 8192 nodes and the default `eps`.

### Far fields at $10^{-10}$

The table "Both far fields" of `docs/benchmarks.md`, `benchmarks/far_fields.py` at `eps=1e-10` on its nine kernels, rerun on M10e at a load average of 0.9 to 1.4; the H² row of sampled-10 at $10^5$ nodes was taken again in a second process after a load spike. The bytes are those of M10d within 3 %, and `"auto"` keeps the same far fields. On the sampled kernels and Airy the floors pass $\tau = 10^{-3} \varepsilon$: on sampled-10 at $10^5$ nodes the median rank falls from 11 to 10, 35 of 4,044 checked rows fail against 30, the bytes fall from 2.89 to 2.88 MB, and the H² builds in 0.212 and 0.213 s against 0.194 and 0.188 s in two quiet interleaved rounds. On sampled-40 at $10^5$ nodes no checked row fails against 27. The largest error, $8.5 \times 10^{-14}$ of the FMM on sampled-10 at $10^4$ nodes, is that of M10d; the page gave $3 \times 10^{-14}$ as its bound.

## 16. Outputs far below their column

### Spec changes

1. The pair checks of Section 6.5 take $s_{ij} = \min\big(r_i c_j,\ \max(10\, h_{ij},\ 10 u\, g_{ij} / \text{CHECK}_i)\big)$ on rows that are not real and of one sign, with the hull $h$ and the swing $g$ of the Norm bullet; the block checks keep $r_i c_j$. The planners order the points of each leaf by their coordinates, so the entries of every checked row and column are in order of their positions.
2. Where the envelope of a kernel falls by orders across a far pair, $r_i c_j$ passes $\lvert e_{ij} \rvert$ by as many orders, and errors that pass the checks miss goal 2 at outputs far below the largest of their column. The Gabor kernel $e^{-x^2 / (2 w^2)} \cos(x / p)$ of the tests, $w = 0.01$ and $p = 0.004$, missed it by up to $5.5 \times 10^{19}$ times at 512 random points, at outputs $10^{-28}$ to $10^{-195}$ of the largest of their column.
3. As $h_{ij} \ge \lvert e_{ij} \rvert$ and $r_i c_j \ge \lvert e_{ij} \rvert$, $s_{ij}$ lies between $\lvert e_{ij} \rvert$ and $r_i c_j$: no check passes an error that $r_i c_j$ fails, and none holds an entry to less than its own size. In order of the positions it bridges the zeros inside a row at the smaller of the peaks next to them, and on a row of both signs under an envelope of one peak it is about that envelope. The factor 10 is the largest of 1, 10 and 100 that meets goal 2 with the hull alone on every Gabor case below at $10^{-10}$ and $10^{-12}$; at 100 the wide case misses it 7.6 times at $10^{-10}$.
4. The hull alone holds an entry next to a zero at an end of a row to about its own size, which the rounding of the kernel's values cannot meet; oscillating kernels on fine grids have many such rows. The H² then summed many more terms exactly: at 65536 points and $10^{-12}$ the H² of sampled-10 took 23.5 MB instead of 2.46 MB and applied in 17.3 ms instead of 2.24 ms. Goal 2 allows these errors, as its term $10 u\, \kappa_{ij} \lvert K_{ij} \rvert$ holds $\lvert x K'(x) \rvert$, and $10 u\, g_{ij}$ is that term at the checked entry. With the swing the H² of these kernels keeps the bytes and execute times of $r_i c_j$ (below).
5. A hull that also bridges the ends of a row, at its first and last peak, needs no swing on the sampled kernels and Airy, but on the Gabor kernel at 512 random points and the default `eps` it passes errors $3.8 \times 10^{12}$ times the bound of goal 2: rows of 68 entries that fall from $10^{-217}$ below TINY without a peak inside.
6. The swing takes the smallest of the slopes to the two neighbours of an entry and between them, and at either end of a row the entry just past it. Where $\lvert e \rvert$ changes by $e^{\lambda \Delta}$ between neighbours $\Delta$ apart, the slope between them passes $\lvert x K' \rvert$ by $\sinh(\lambda \Delta) / (\lambda \Delta)$ and the slope toward the larger neighbour by $(e^{\lambda \Delta} - 1) / (\lambda \Delta)$, so an entry next to one many orders larger is held to the larger one; the slope toward the smaller neighbour stays below $\lvert x K' \rvert$ there. At a peak, where $K'$ is 0, both slopes to the neighbours are about $\lvert K'' \rvert \Delta / 2$ and the slope between them is about 0. A slope of 0 at the ends of a row, without the entries past them, costs what the hull alone costs: the Python H² of sampled-10 at 65536 points and $10^{-12}$ fails 11,042 of 63,580 checked rows against 538 of 7,222. On the Gabor kernel at 128, 256, 384, 512 and 768 random points, $(w, p)$ = (0.01, 0.004), (0.005, 0.002) and (0.02, 0.008), seeds 0 to 5, at $10^{-10}$ and $10^{-12}$, the largest error of the 180 cases is 0.57 of the bound of goal 2 with this swing and with the central difference, one-sided at the ends; this swing lowers it in 5 cases, at most from 0.33 to $1.1 \times 10^{-3}$, and raises it in none. The tables below keep their errors, shares and bytes, and the core H² of sampled-10 at 65536 points builds in 0.392 s instead of 0.373 s at $10^{-12}$.

### The Gabor kernel

The Python H² of master and of this change against the dense sum at all rows: the largest error per output over the bound of goal 2, and the share of terms summed exactly. Points: sources $x^2$ for $x$ uniform in $[0, 1]$, targets uniform in $[-0.2, 1.1]$ (seed 2 at 512 points). Toeplitz: $n$ nodes of step $1/n$; the wide case takes $w = 0.03$, $p = 0.01$.

| case | n | eps | error master | error new | exact master | exact new |
|---|---|---|---|---|---|---|
| points | 512 | $10^{-10}$ | 4.3e17 | 2.6e-4 | 0.416 | 0.441 |
| points | 512 | $10^{-12}$ | 5.5e19 | 1.2e-3 | 0.400 | 0.455 |
| points | 512 | default | 3.0e16 | 0.15 | 0.343 | 0.384 |
| points | 1024 | $10^{-10}$ | 2.1 | 9.3e-2 | 0.439 | 0.455 |
| points | 1024 | $10^{-12}$ | 220 | 1.1e-2 | 0.434 | 0.461 |
| points | 1024 | default | 7.3 | 0.16 | 0.423 | 0.453 |
| Toeplitz | 1024 | $10^{-10}$ | 11 | 4.8e-5 | 0.514 | 0.573 |
| Toeplitz | 1024 | $10^{-12}$ | 31 | 3.6e-4 | 0.543 | 0.573 |
| Toeplitz | 1024 | default | 11 | 5.9e-2 | 0.508 | 0.537 |
| Toeplitz | 4096 | $10^{-10}$ | 0.69 | 0.69 | 0.210 | 0.222 |
| Toeplitz | 4096 | $10^{-12}$ | 0.30 | 0.30 | 0.558 | 0.558 |
| Toeplitz | 4096 | default | 0.53 | 0.53 | 0.576 | 0.576 |
| wide | 4096 | $10^{-10}$ | 7.6 | 0.59 | 0.000 | 0.000 |
| wide | 4096 | $10^{-12}$ | 0.52 | 0.52 | 0.027 | 0.027 |
| wide | 4096 | default | 7.6 | 2.3 | 0.120 | 0.124 |

The wide case at the default `eps` misses the bound 2.3 times, below the floor of $10^{-12}$. At $10^{-10}$ and $10^{-12}$ the errors are those of the hull alone.

The kernels of the core's tests at 1024 nodes: `Sampled` on a Uniform grid of step 0.04 with $p = 0.4 w$, a Toeplitz form, and `Fitted` on the same grid and on `Atomic(r0=0.01, h=0.0068, n=1024)`, general points. The core H² takes the pairs and the share of terms summed exactly of the Python H² on every row; its errors are those of the Python H² within 4 %.

| case | $w$ | eps | error master | error new | exact master | exact new |
|---|---|---|---|---|---|---|
| `Sampled` | 0.4 | $10^{-10}$ | 63 | 4.2e-6 | 0.524 | 0.583 |
| `Sampled` | 0.4 | $10^{-12}$ | 6.4 | 3.4e-4 | 0.553 | 0.583 |
| `Sampled` | 0.2 | $10^{-10}$ | 1.9e10 | 3.9e-6 | 0.260 | 0.319 |
| `Sampled` | 0.2 | $10^{-12}$ | 3.6e-4 | 3.6e-4 | 0.344 | 0.344 |
| `Fitted`, Uniform | 0.4 | $10^{-10}$ | 6.2 | 4.3e-6 | 0.543 | 0.573 |
| `Fitted`, Uniform | 0.4 | $10^{-12}$ | 8.2 | 3.8e-4 | 0.543 | 0.573 |
| `Fitted`, Atomic | 0.4 | $10^{-10}$ | 9.6e-2 | 9.6e-2 | 0.063 | 0.066 |
| `Fitted`, Atomic | 0.4 | $10^{-12}$ | 4.3e-2 | 4.3e-2 | 0.214 | 0.216 |
| `Fitted`, Atomic | 0.1 | $10^{-10}$ | 2.0e13 | 0.40 | 0.225 | 0.231 |
| `Fitted`, Atomic | 0.1 | $10^{-12}$ | 4.6e20 | 5.8e-2 | 0.301 | 0.314 |
| `Fitted`, Atomic | 0.05 | $10^{-10}$ | 7.5e22 | 0.28 | 0.198 | 0.209 |
| `Fitted`, Atomic | 0.05 | $10^{-12}$ | 2.4e19 | 5.9e-2 | 0.282 | 0.295 |

### Cost

The core H² at order 0 on the plans of `benchmarks/far_fields.py`, with $r_i c_j$, with the hull alone and with this change, one process per case, $r_i c_j$ and this change interleaved; bytes and the execute of one column as `benchmarks/far_fields.py` takes them, and the build of $T$ from `summary()`. `"auto"` keeps the far field of $r_i c_j$ on every row.

| case | n | eps | bytes $r c$ | bytes hull | bytes new | execute $r c$ (ms) | execute hull | execute new | build $r c$ (s) | build new |
|---|---|---|---|---|---|---|---|---|---|---|
| sampled-10 | 8192 | $10^{-12}$ | 663 kB | 1.32 MB | 663 kB | 0.453 | 0.956 | 0.457 | 0.110 | 0.117 |
| sampled-10 | 8192 | default | 502 kB | 1.09 MB | 502 kB | 0.360 | 0.667 | 0.363 | 0.068 | 0.075 |
| sampled-40 | 8192 | $10^{-12}$ | 536 kB | 656 kB | 536 kB | 0.411 | 0.476 | 0.394 | 0.058 | 0.064 |
| sampled-40 | 8192 | default | 491 kB | 684 kB | 491 kB | 0.330 | 0.462 | 0.329 | 0.055 | 0.062 |
| airy | 8192 | $10^{-12}$ | 6.43 MB | 6.73 MB | 6.43 MB | 1.68 | 1.67 | 1.44 | 0.337 | 0.345 |
| airy | 8192 | default | 5.53 MB | 5.75 MB | 5.53 MB | 1.75 | 1.82 | 1.58 | 0.284 | 0.289 |
| sampled-10 | 65536 | $10^{-12}$ | 2.46 MB | 23.5 MB | 2.46 MB | 2.24 | 17.3 | 2.27 | 0.303 | 0.392 |
| sampled-10 | 65536 | default | 2.92 MB | 22 MB | 2.92 MB | 3.50 | 22.6 | 3.50 | 0.325 | 0.419 |
| sampled-40 | 65536 | $10^{-12}$ | 83.6 MB | 128 MB | 83.6 MB | 57.7 | 95.4 | 57.4 | 3.92 | 3.56 |
| sampled-40 | 65536 | default | 17.8 MB | 34.7 MB | 17.8 MB | 33.7 | 65.2 | 33.7 | 1.02 | 1.13 |
| airy | 65536 | $10^{-12}$ | 69.1 MB | 77.7 MB | 69.1 MB | 34.3 | 41.5 | 34.3 | 3.73 | 3.76 |
| airy | 65536 | default | 30.8 MB | 41.8 MB | 30.8 MB | 22.5 | 33.5 | 22.6 | 1.86 | 1.92 |

- The swing and the positions make the build up to 30 % longer: 0.303 to 0.392 s on sampled-10 at 65536 points (the build of this change from the timing of change 6).
- At $10^{-10}$ this change keeps the bytes of $r_i c_j$ within 1 %, the hull alone within 3 %.
- The Python H² at 65536 points shows the same at $10^{-12}$ and the default `eps`: with this change it sums exactly the share of terms of $r_i c_j$ (0 to 0.089 on the sampled kernels, 0.087 and 0.246 on Airy), and its pair checks fail on as many rows within one.
