# Backends and accuracy

A plan computes $g = T f + C f$. $T$ is the trapezoidal sum over all pairs of nodes, and $C$ holds the corrections near
the singular points and the grid ends, a few entries per output. The backend applies $T$, and `scipy.sparse` applies
$C$. `execute` calls no kernel, so its cost is the cost of the two products.

## The backends

| backend | `"auto"` takes it | time per execute | memory |
|---|---|---|---|
| `"dense"` | up to $n = 2000$, in the compiled core up to $n = 400$ | $n^2$ | $8 n^2$ bytes, 32 MB at $n = 2000$ |
| `"fmm"` | above $n = 2000$, in the compiled core above $n = 400$ where it keeps no H² | $n p$ | a few hundred bytes to 10 kB per node, up to 130 kB for `eps` above $3.5 \times 10^{-4}$ |
| `"fft"` | never | $n \log n$ | $n$ |
| `"h2"` | in the compiled core, where it holds at most 0.8 of the memory of the FMM | $n k$, $k$ the rank of the far field | 30 to 250 bytes per node where the boxes share their bases, 600 to 950 bytes per node otherwise; planning peaks at 2 to 26 kB per node |

On the full line of data that are even or odd, `"auto"` counts its $2n - 1$ or $2n$ nodes
([grids](grids.md#data-that-is-even-or-odd)). Plans that the compiled core takes (`planner: core` in `summary()`) build
$T$ and apply $T f + C f$ in compiled code. There `"auto"` takes the dense matrix up to $n = 400$. Above, it builds
the FMM, then the H² with 0.8 of the bytes of the FMM as its budget, and keeps the H² where it holds at most that,
else the FMM. The H² stops as it builds, as soon as a lower bound of its bytes passes its budget. The plan builds
both far fields, so it takes longer and needs more memory than with the FMM alone
([benchmarks](benchmarks.md#both-far-fields)). Its $T$ takes 1.2 to 30 times as long on the kernels of the
benchmarks, and for `abel()` on grids other than Log, where the H² does not share its bases and is dropped, 7.5 to
9.4 times as long at $n = 10^4$ and 17 times on a Uniform grid of $10^5$ nodes: 2.7 s against 0.16 s. There the H²
builds the bases of its leaves before its bytes pass the budget, and that build needs about 2.5 kB per node: the plan
peaks at 593 MB against 317 MB. Below a few thousand nodes, an H² that `"auto"` keeps can apply up to 13 % slower
than the FMM.
`backend="fmm"` builds the FMM alone. The line of $T$ in `summary()` names the far field that `"auto"` did not
keep, as in
`T: H² with 5 levels and per-box bases, ..., 2.39 MB; auto kept it against the FMM of 7.28 MB` or
`T: FMM with p = 19, 7 levels and per-pair operators, 3.46 MB; auto kept it against the H², stopped past 2.77 MB`.

- **dense** stores $T$ as a matrix and sums it with NumPy, so its error is the rounding of the sums. The tests take it
  as the reference.
- **fmm** is a fast multipole method with Chebyshev interpolation of $p$ nodes per box, $p = 19$ at the default `eps`.
  Where the kernel is a function of $y - r$ on a Uniform grid, or homogeneous on a Log grid, the boxes share their
  operators, and the FMM takes a few hundred bytes per node. Other kernels store an operator per pair of boxes, 15 to 30
  times $n p$ bytes, plus 0.5 to 2 kB per node near the diagonal. At the default `eps`, a narrow Gaussian on a grid that
  does not share operators takes the most, up to about 10 kB per node. For `eps` above $3.5 \times 10^{-4}$ the FMM
  interpolates with $p = 4$ and can keep far more, mostly near the diagonal, and a wide Gaussian takes the most: with
  $\sigma = 0.05$ on a Sinh grid of 20000 nodes it keeps 56 kB per node, 14 times as much as at the default `eps`, and
  up to about 130 kB per node at other widths. It reads the kernel of the far pairs at its interpolation nodes only, so
  it can miss a kernel that is not finite at a node, which the dense backend reports.
- **h2** builds the far field from kernel values only: nested bases on the FMM's tree, from interpolative decompositions
  of sampled rows. It needs no rate, no fit and no knowledge of the kernel, so oscillating, growing and sampled kernels,
  which keep most pairs near in the FMM, take a few numbers per box. As in adaptive quadrature, it checks every far pair
  against exact terms at rows it draws, splits the pairs that fail, and sums them exactly at the leaves. So it can miss
  a feature that no drawn row or column reaches, such as a bump a few steps wide at one place in the kernel. It takes
  complex terms. Plans of the compiled core (`planner: core` in `summary()`) build it in C, and `"auto"` takes it there
  where it holds at most 0.8 of the bytes of the FMM. Where more than a quarter of the terms are summed exactly, a plan
  that keeps it warns: noise in the samples beyond the rounding of their arguments, float32 rounding, a feature the
  steps do not resolve or a kernel that falls by many orders of magnitude across a box causes it.
- **fft** is a comparison only. It applies to difference kernels on Uniform grids and homogeneous kernels on Log grids
  where the terms are the same at every output. It raises otherwise and names the dense and FMM backends, which take
  these sums: on a Log grid with $(n + 1) h$ above 709.78, at the limit rows of a result form, where $y^{q + 1}$ of a
  homogeneous kernel of degree $q$, over $R$, leaves the normal floats, and where the kernel is finite at a pair but its
  value as a function of $t - s$ overflows, as for `erdelyi_kober(nu)` of high order. `"auto"` never takes it. Its error
  scales with the largest output, not with each output. The convolution also sums outputs past the end of the grid. The
  FFT drops them, but their error spreads to every output, so it raises where these sums exceed 10 times the largest
  output: at plan time for some homogeneous kernels of positive degree on Log grids, and at execute time for data that
  fall fast where the kernel grows.

The Gaussian $e^{-(y - r)^2 / (2 \sigma^2)}$ with $\sigma = 1/2$ applied to $e^{-r^2}$ on $[0, 8]$ shows the difference.
The result peaks at 0.69 near $y = 0.47$ and falls to $3 \times 10^{-19}$ at $y = 8$:

```python
import numpy as np
from scipy.special import erf

import openconv as oc

sigma = 0.5
grid = oc.grids.Uniform(h=1 / 512, n=4097)  # from r = 0 to 8
f = np.exp(-(grid.r**2))
y = grid.r
c, m = 1 + 1 / (2 * sigma**2), y / (1 + 2 * sigma**2)
reference = np.exp(-c * m * (y - m)) * np.sqrt(np.pi / c) / 2 * (erf(np.sqrt(c) * (8 - m)) + erf(np.sqrt(c) * m))
for backend in ["dense", "fmm", "fft"]:
    g = oc.Conv(oc.kernels.gaussian(sigma), grid, backend=backend).execute(f)
    print(f"{backend}: largest error divided by the result {np.max(np.abs(g - reference) / reference):.1e}")
```

It prints $6.4 \times 10^{-15}$ for the dense backend, $5.6 \times 10^{-15}$ for the FMM and 210 for the FFT. The FFT
misses each output by up to $4.4 \times 10^{-16}$, about the rounding of the largest output, so the outputs near $y = 8$
are off by up to 210 times their size. On the machine that built these pages the FMM planned in 0.6 s and executed in 3
ms, and the dense backend took 1.2 s and 8 ms. [example105](examples/example105.md) plots the times to plan and to
execute from 257 to 4097 nodes, and the error at every output. [Benchmarks](benchmarks.md) gives the times and errors on
every grid up to $10^4$ nodes.

## Order and eps

`order`, $k$ from 0 to 19, sets the corrections. Near a point with the exponent $\alpha$ the error falls like
$h^{k + 1 + \alpha}$, and like $h^{k + 1}$ at a grid end with smooth data, so a higher order gains digits fast on data
that are smooth on the scale of the steps. The Abel transform of [getting started](getting-started.md) on its Log grid
misses by

| `order` | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|
| largest error | $3.2 \times 10^{-5}$ | $1.1 \times 10^{-7}$ | $1.2 \times 10^{-9}$ | $2.1 \times 10^{-11}$ | $6.9 \times 10^{-13}$ |

A grid needs $n \ge k + 2$ nodes, and data with features on the scale of a few steps gain little from a higher order.
The default is 6.

`eps`, from the machine epsilon to $10^{-2}$, is the accuracy goal of each output beside the error of the order: about
$\varepsilon \sum_j |K_{ij} f_j|$, plus the rounding of the points of the kernel. The default is $2.22 \times 10^{-15}$,
ten times the machine epsilon. The dense backend and the corrections meet it by construction. The FMM takes its $p$ from
it, 5 at $10^{-4}$, 10 at $10^{-8}$ and 19 at the default, and keeps every output within about ten times the goal, also
in the tails of kernels that decay exponentially. The H² does so down to the default `eps`. Below it, and where its
ranks pass 50, its checks stop at the rounding of the products of its bases, $2 (k + 1) u$ at rank $k$: on an
oscillating kernel at rank 236 single sources reach $120u$. On a Toeplitz form ([math](math.md#grids)) whose kernel
takes both signs, they also stop at the rounding of the samples in rows of both signs, which grows with the spread
of the values in a row. At the default `eps` on 2048 nodes, `Sampled` values of $\cos(kx) / (1 + x^2 / 25)$ at
$k = 10$ and 40 and a `Fitted` Airy function keep the outputs of random data, blocks, spikes and a cosine within
$92u$ to $500u$ of the largest $\sum_j |K_{ij} f_j|$ of the result, about $2 \times 10^{-14}$ to
$1.1 \times 10^{-13}$. An output whose terms are all zero,
such as $y = 0$ on an Atomic grid for `multipole(l)` and `screened_multipole(l)` with $l \ge 1$, gets the rounding of
the interpolation instead, up to $1.4 \times 10^{-17}$ for data near 1 at `eps` from $10^{-12}$ to $10^{-6}$. `eps` also
sets how far the corrections at the grid ends look for the points of the kernel in the range: 163 steps at the default
order and `eps`, 55 at order 10, and more than 4000 at order 3 and below, where on Log, Sinh and Atomic grids the
corrections at the range ends hold every pair of an output: about 2.5 ms per output on a Log grid at order 2, against
0.1 to 0.6 ms at order 6. They hold a point beyond the other end of the range within their stencils, or farther where
its factor is steep, such as $\lvert r + 0.3 \rvert^{-2}$; past that, in $u$, it costs order $k + 1$ ([the
math](math.md#sites-with-several-points)). The error of the corrections at order $k$, which `eps` does not bound,
usually decides the accuracy, so a larger `eps` gains little.

## The error estimate

`estimate_error(f)` runs the transform again on every second and every fourth node, with the same kernel and options,
and returns `Estimate(y, error, order)` at every fourth output, where the three grids share their outputs. With $g_1$,
$g_2$ and $g_4$ the results on the three grids, the order is $\log_2 \left(|g_2 - g_4| / |g_1 - g_2|\right)$, and the
error is $|g_1 - g_2| / (2^q - 1)$, with $q$ the order clipped to $[1, k + 2]$. The order is NaN where the differences
reach the floor $\varepsilon \max |g_1|$.

An order well below the order of the plan points to a singular point that the plan does not know of. The running
integral of $\sqrt{r}\, e^{-r}$ has the point $r^{1/2}$ at the grid end:

```python
grid = oc.grids.Uniform(h=1 / 16, n=257)  # from r = 0 to 16
r = grid.r
undeclared = oc.Conv(oc.kernels.running_integral(), grid)
declared = oc.Conv(oc.kernels.running_integral(), grid, data=oc.Form(oc.power(0.5, at=0)))
for name, conv, samples in [("undeclared", undeclared, np.sqrt(r) * np.exp(-r)), ("declared", declared, np.exp(-r))]:
    estimate = conv.estimate_error(samples)
    print(f"{name}: largest estimate {estimate.error.max():.1e}, median order {np.nanmedian(estimate.order):.1f}")
```

Undeclared, it prints the largest estimate $1.2 \times 10^{-3}$ and the median order 1.5, the order of the corrections
at the point $r^{1/2}$ that they treat as smooth. With the point declared in the data form ([forms and
chains](forms-and-chains.md)) it prints $5.4 \times 10^{-12}$ and 7.1. The true errors are $1.2 \times 10^{-3}$ and
$7.3 \times 10^{-12}$. The declared plan computes the moments of its corrections on its first run, for about half a
minute. [example106](examples/example106.md) plots the estimates against the errors.

How far the estimate holds:

- With the outputs on the nodes, `output_shift=0`, on a grid that does not start half a step from $r = 0$, the estimate
  follows the error. Measured on the built-in kernels at order 6, the median of the estimate over the error lies
  between 1.0 and 1.8, and the largest estimate between 0.9 and 5.4 times the largest error. One exception: where the
  largest error lies at a grid end, as for `multipole(2)`, the estimate can fall to a quarter of it.
- With the outputs half a step off the nodes, the outputs lie a half, a quarter and an eighth of a step off the nodes of
  the three grids, where the errors of the corrections differ. A grid that starts half a step from $r = 0$ has the same
  effect, also with the outputs on the nodes, since its coarser grids start a quarter and an eighth of their step from
  it. Then the estimate gives the order of magnitude: at order 6 the median of the estimate over the error lies between
  0.06 and 12. For `screened_multipole` on an Atomic grid from half a step it is 0.06 to 1.8 in the tests, so the
  estimate can be ten times low at most outputs, but the largest estimate stays above the largest error.
- Within a few coarse steps of a grid end or a meeting point the order can fall to $k$ without a wrong declaration.
- Where the errors reach the rounding of the result, the estimate is its floor, ten times the machine epsilon times the
  largest output at the default `eps`.

It needs $n - 1$ divisible by 4. Otherwise it uses the largest leading part of the grid that is, and warns. It raises
below $4k + 5$ nodes, where every fourth node leaves fewer than $k + 2$, and under parity on a grid that starts half
a step from $r = 0$. Where a plan on fewer nodes raises, the message names its nodes. The plans on every second and
every fourth node are built on the first call and kept, and they repeat the warnings of the plan, since every fourth
node can leave the kernel short of steps where the grid itself resolves it. `summary()` lists them and their memory.

## The cache

The corrections come from the moments of the singular factors over the nodes near each site, computed with mpmath at 40
digits. The moments depend on the local problem in units of the step: the types of the points near a site and their
offsets from the nodes. So one set serves every grid with the same local problem, and every order up to 19.

- **Shipped.** The built-in kernels ship the moments that depend on no parameter for their natural grids, with the
  outputs on the nodes or half a step off them, so most of their plans compute none. Kernels 2, 3, 7, 8, 14, 15, 18
  and 19 compute the moments of their parameters at the first plan ([the kernel
  catalogue](kernels.md#grids-steps-and-moments)).
- **Cached.** Other moments are computed at first use and written to `.npy` files in `$OPENCONV_CACHE_DIR`, or in
  `platformdirs.user_cache_dir("openconv")` if it is not set. Files are written atomically, so parallel processes share
  the cache. Deleting the directory clears it.
- **Solved weights.** The weights solved from the moments are kept too. The package ships those of the built-ins, and
  other weights go to one file, `core-1.bin`, in the same folder. Parallel processes append to it under a lock, and it
  stops growing at 64 MiB, with one warning. Past it a process keeps the weights it solves in memory, and deleting
  the file starts it again. A plan whose weights an earlier run solved solves none.

`summary()` counts the weights that the plan reads and where they came from, as in
`weights: 4 shipped, 0 cached, 33 computed` for the first run of the declared plan above. A later run reads them from
the cache in milliseconds: `weights: 4 shipped, 33 cached, 0 computed`. The next line names the planner: `planner: core`
where the compiled core found the sites and built $C$, which it does for kernels on Uniform and mapped grids, points
that are not affine in $y$, complex points within reach of the grid, real points beyond it, difference kernels, kernels
of several terms, kernels with a value, `Sampled` kernels, principal values, jumps, log factors, data and result forms,
extra families of a data form or of the kernel, points off the lattice, output shifts such as 1/1024 or 0.7071, exact
numbers past int64, kinks that a range end carries, plans of order 0 and parity on every grid among them, else
`planner: Python` and the reason the core left the plan, such as "a record the store lacks" where the store keeps no
more solved weights. A first plan whose weights the store lacks stays in the core: the Python planner solves them for
the outputs that need them: few for a kernel alone, every output with a data form or extra families. A `Sampled`
kernel with a grid of its own plans by the product route instead and solves no weights: `planner: product route in
the core`, or `planner: product route in Python` and the reason, such as "a Mapped grid".

## Memory and threads

`summary()` gives the memory of $T$ and $C$ as the bytes of their arrays, the backend and its parameters, and the time
each part of the plan took. A plan holds no state that `execute` changes, so threads can share one plan.
`estimate_error` builds its plans once, under a lock, and `copy.deepcopy` copies a plan with them.
