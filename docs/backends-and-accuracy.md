# Backends and accuracy

Most plans need none of the options on this page: leave `backend="auto"` and `eps` at their defaults, and start with
`order=6`.

A plan computes $g = T f + C f$. $T$ is the trapezoidal sum over all pairs of nodes, and $C$ holds the corrections near
the singular points and the grid ends, a few entries per output. The backend applies $T$, and `scipy.sparse` applies
$C$. `execute` calls no kernel, so its cost is the cost of the two products.

## The backends

Leave `backend="auto"`: it takes the dense matrix on small grids and a fast method on large ones. Pass
`backend="dense"` to test a kernel of your own on a small grid, and `backend="fmm"` where a plan on a large grid must
build fast.

| backend | use it for | time per execute | memory |
|---|---|---|---|
| `"dense"` | small grids, and as the reference in tests | $n^2$ | $8 n^2$ bytes, 32 MB at $n = 2000$ |
| `"fmm"` | large grids, with a fast build | $n p$ | a few hundred bytes to 10 kB per node, up to 130 kB for `eps` above $3.5 \times 10^{-4}$ |
| `"h2"` | large grids, with the least memory on kernels that oscillate or grow and on sampled kernels | $n k$, $k$ the rank of the far field | 30 to 950 bytes per node; the build peaks at 2 to 26 kB per node |
| `"separable"` | kernels that are one product $u(y)\, v(r)$ on each side of $r = y$ | $n$ | about 70 bytes per node |
| `"exp"`, experimental | difference kernels on Uniform grids and homogeneous kernels on Log grids, with the least memory | $n m$, $m$ the number of exponentials | about 25 bytes per node at $n = 10^5$, up to 100 at 2000 |
| `"fft"` | comparisons only | $n \log n$ | $n$ |

The compiled core makes nearly every plan, and `summary()` shows `planner: core`. Where it does not, the Python planner
makes the plan, and `summary()` shows `planner: Python` and the reason, such as `backend="fft"`. Both planners give the
same result, up to rounding.

`"auto"` takes the dense matrix up to $n = 400$, and up to 2000 in the Python planner. Above that:

1. It tests whether the kernel is one product on each side of $r = y$, and takes the running sums of `"separable"` if
   so. On other kernels the test ends after 1 to 2 ms on $10^4$ nodes.
2. Else it builds both the FMM and the H², and keeps the H² where it needs at most 0.8 of the memory of the FMM, else
   the FMM. A build of both takes 1.2 to 31 times as long as the FMM alone
   ([benchmarks](benchmarks.md#both-far-fields)). The Python planner builds the FMM alone.
3. It stops either one at 20 kB per node, or at the size of the dense matrix if that is less, and takes the other.
   Where both stop, it takes the dense matrix up to 2500 nodes and raises `ValueError` on larger grids. A grid with too
   few nodes per wavelength of the kernel causes that, and so can a small `eps`. `backend="fmm"`, `"h2"` and `"dense"`
   build without this limit.

On data that are even or odd, the limits of 400, 2000 and 2500 nodes count the $2n - 1$ or $2n$ nodes of the full line
([grids](grids.md#data-that-is-even-or-odd)), and the 20 kB are per node of the grid. The line of $T$ in `summary()` says what `"auto"` took and why, as in
`T: H² with 5 levels and per-box bases, ..., 2.39 MB; auto kept it against the FMM of 7.28 MB`.

- **dense** stores $T$ as a matrix and sums it with NumPy, so its error is the rounding of the sums. The tests take it
  as the reference.
- **fmm** is a fast multipole method. It groups the nodes into boxes and, between boxes far apart, interpolates the
  kernel on $p$ nodes per box, $p = 19$ at the default `eps` ([the math](math.md#the-fast-multipole-method)). Where the
  kernel is a function of $y - r$ on a Uniform grid, or homogeneous on a Log grid, the boxes share their operators and
  the FMM takes a few hundred bytes per node. It reads the kernel of boxes far apart at its interpolation nodes only,
  so it can miss a kernel that is not finite at a node. The dense backend reports such a kernel.
- **h2** compresses the blocks of $T$ between boxes far apart from samples of the kernel alone, so it needs nothing
  known about the kernel. Kernels that oscillate or grow, and sampled kernels, which the FMM sums mostly pair by pair,
  take a few numbers per box. It checks each block against exact sums at rows that it draws, and sums the blocks that
  fail exactly. So it can miss a feature that no drawn row reaches, such as a bump a few steps wide at one place in the
  kernel. It takes complex terms. Where it sums more than a quarter of the terms exactly, a plan that keeps it warns.
  Noise in the samples beyond rounding, float32 samples, a feature that the steps do not resolve or a kernel that falls
  by many orders of magnitude across a box causes that ([the math](math.md#the-h2-matrix)).
- **separable** takes kernels that are one product $u(y)\, v(r)$ for $r < y$ and one for $r > y$, such as
  `exponential()`, `causal_exponential()`, `running_integral()`, `multipole()` and `screened_multipole()`. A running
  total of $v f$ on each side then replaces the far field: on grids of $10^5$ nodes $T$ applies 5 to 50 times faster than
  with the better of the FMM and the H². It finds the products from kernel values, so a kernel of your own needs no
  declaration. It checks them against other kernel values, at rows that it draws, and raises `ValueError` where the
  kernel is no such product. Like the H², it can miss a feature that no drawn row reaches.
- **exp** is experimental, and `"auto"` never takes it. It fits a sum of 1 to about 80 exponentials to the kernel on each
  side of the diagonal, as a function of the distance in $t$, and carries one running total per exponential through the
  grid. So it takes the same grids as the FFT: difference kernels on Uniform grids and homogeneous kernels on Log grids.
  On grids of $10^5$ nodes $T$ needs a tenth of the memory of the FMM on `riesz()` and `abel()`, about the same on
  `stieltjes()` and `thin_disc()`, and `execute` runs 1 to 2.2 times as fast. The plan checks the sum at every distance
  on the grid and raises `ValueError` where it misses `eps`, with the `eps` that it can meet. It also raises where its terms
  span past the floats, on Log grids over many decades with large data or result factors. No sum fits a Gaussian,
  noise, features of a few steps or hundreds of waves. Pass `eps=1e-12`, as many sums miss the default.
- **fft** is for comparisons only, and `"auto"` never takes it. It applies to difference kernels on Uniform grids and
  homogeneous kernels on Log grids, where the terms are the same at every output, and raises on the plans that it
  cannot sum ([the API reference](reference/api.md#openconvconv)). Its error scales with the largest output, not with
  each output, so small outputs lose their digits.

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
are off by up to 210 times their size. [example105](examples/example105.md) plots the times to plan and to execute from
257 to 4097 nodes, and the error at every output. [Benchmarks](benchmarks.md) gives the times and errors on every grid
up to $10^4$ nodes.

## Order and eps

Raise `order` for more digits on data that are smooth on the scale of the steps, and refine the grid for data with
features a few steps wide. Leave `eps` at its default.

`order`, from 0 to 19, sets the corrections. Near a point with the exponent $\alpha$ the error falls like
$h^{\mathrm{order} + 1 + \alpha}$, and like $h^{\mathrm{order} + 1}$ at a grid end with smooth data. The Abel transform
of [getting started](getting-started.md) on its Log grid misses by

| `order` | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|
| largest error | $3.2 \times 10^{-5}$ | $1.1 \times 10^{-7}$ | $1.2 \times 10^{-9}$ | $2.1 \times 10^{-11}$ | $6.9 \times 10^{-13}$ |

A higher order costs little: on that grid a first plan at orders 10 to 19 takes under 0.1 s, and $C$ grows from 3,423
entries at order 6 to 10,602 at order 19. A grid needs at least `order + 2` nodes, and data with features on the scale
of a few steps gain little from a higher order. Orders 3 and below plan slowly on Log, Sinh and Atomic grids, where the
corrections at the grid ends reach every node: 2.5 s on that grid at order 2, against 0.25 s at order 6.

`eps`, from the machine epsilon to $10^{-2}$, is the accuracy goal of the sums of each output, relative to the size of
its terms: about `eps` times $\sum_j |K_{ij} f_j|$, plus the rounding of the points of the kernel. The default is
$2.22 \times 10^{-15}$, ten times the machine epsilon. The error of the corrections at the chosen order, which `eps`
does not bound, usually decides the accuracy, so a larger `eps` gains little. A `Sampled` kernel takes the `eps` that
its samples hold ([the API reference](reference/api.md#sampled)).

- The dense backend and the corrections meet the goal by construction.
- The FMM takes its $p$ from `eps`: 5 at $10^{-4}$, 10 at $10^{-8}$ and 19 at the default. It keeps every output within
  about ten times the goal, also in the tails of kernels that decay exponentially.
- The H² meets the goal down to the default `eps`. Below it, and on kernels that need a high rank, its own rounding sets
  the floor: up to $1.1 \times 10^{-13}$ of the largest sum of terms in the tests ([the math](math.md#the-h2-matrix)).
- The running sums meet the goal down to $10^{-13}$, and a smaller `eps` gains nothing there. A plan on a kernel that
  misses a product by more raises `ValueError`.
- The exponential sums meet the goal down to $10^{-13}$ as well, or the plan raises. Most built-ins that they take
  reach $10^{-12}$ on grids of up to $10^6$ nodes. `riemann_liouville(nu)` and `erdelyi_kober(nu)` with $\nu$ of 2 and
  more and `cormack(l)` with $l$ of 6 and more, which grow away from the diagonal, can end at $10^{-12}$ to $10^{-6}$:
  the rounding of the large terms at the far end shows next to the diagonal. Where a kernel passes through zero, the error counts against the size of the
  kernel around that distance, not against its value there.
- An output whose terms are all zero, such as $y = 0$ on an Atomic grid for `multipole(l)` and
  `screened_multipole(l)` with $l \ge 1$, gets the rounding of the interpolation, up to $1.4 \times 10^{-17}$ for data
  near 1.

`eps` also sets how far the corrections at the grid ends look for the points of the kernel: 163 steps at the default
order and `eps`, and 55 at order 10 ([the math](math.md#sites-with-several-points)).

## The error estimate

`estimate_error(f)` estimates the error at every fourth output without a reference result. An estimated order well
below the order of the plan points to a singular point that the plan does not know of.

It runs the transform again on every second and every fourth node, with the same kernel and options (`backend="exp"`
takes `"auto"` there), and returns
`Estimate(y, error, order)` at every fourth output, where the three grids share their outputs. With $g_1$, $g_2$ and
$g_4$ the results on the three grids, the order is $q = \log_2 \left(|g_2 - g_4| / |g_1 - g_2|\right)$, and the error
is $|g_1 - g_2| / (2^q - 1)$, with $q$ clipped to $[1, \mathrm{order} + 2]$. The order is NaN where the differences
reach the floor $\mathrm{eps} \cdot \max |g_1|$.

The running integral of $\sqrt{r}\, e^{-r}$ has the point $r^{1/2}$ at the grid end:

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
$7.3 \times 10^{-12}$. [example106](examples/example106.md) plots the estimates against the errors.

How far the estimate holds:

- With the outputs on the nodes, `output_shift=0`, on a grid that does not start half a step from $r = 0$, the
  estimate follows the error. At order 6 on the built-in kernels it lies at 1.0 to 1.8 times the error at the median
  output, and the largest estimate at 0.9 to 5.4 times the largest error. Where the largest error lies at a grid end,
  as for `multipole(2)`, the estimate can fall to a quarter of it.
- With the outputs half a step off the nodes, or on a grid that starts half a step from $r = 0$, the outputs lie at
  different places between the nodes of the three grids, and the estimate gives only the order of magnitude: at order
  6 the median of the estimate over the error lies between 0.06 and 12. It can be ten times low at most outputs, as for
  `screened_multipole` on an Atomic grid from half a step, but there the largest estimate stays above the largest
  error.
- Within a few coarse steps of a grid end or a meeting point, the order can fall to `order` without a wrong
  declaration.
- Where the errors reach the rounding of the result, the estimate gives its floor, `eps` times the largest output.

It needs $n - 1$ divisible by 4, as on a grid of 289 nodes ([choosing a grid](grids.md#choosing-a-grid-and-its-size)).
Otherwise it uses the largest leading part of the grid that is, and warns. It raises below `4 * order + 5` nodes, where
every fourth node leaves fewer than `order + 2`, and under parity on a grid that starts half a step from $r = 0$. Where
a plan on fewer nodes raises, the message names its nodes. The first call builds the plans on every second and every
fourth node and keeps them, and `summary()` lists them with their memory. They repeat the warnings of the plan, since
every fourth node can leave the kernel short of steps where the grid itself resolves it.

## The cache

The first plan of a kernel on a grid computes the weights of its corrections and stores them on disk, so later plans,
also in other processes, read them in milliseconds. The weights come from moments: integrals of the singular factors
of the kernel times powers of $r$ over the steps near each singular point, computed to 40 digits. Moments and weights
depend only on the local problem in units of the step: the types of the points near a site and their offsets from the
nodes. So one set of moments serves every grid with the same local problem, and every order up to 19.

- **Shipped.** The package ships the moments of the built-in kernels that depend on no parameter of the kernel, on
  their natural grids, with the outputs on the nodes or half a step off them, and the weights solved from them at the
  default order. `lorentzian`, `soft_coulomb`, `riesz`, `riemann_liouville`, `cormack`, `erdelyi_kober`, `multipole`
  and `screened_multipole` compute the moments for their parameters at the first plan ([the kernel
  catalogue](kernels.md#grids-steps-and-weights)).
- **Cached.** Other moments and weights are computed at first use and stored in `$OPENCONV_CACHE_DIR`, or in
  `platformdirs.user_cache_dir("openconv")` where it is not set. Parallel processes share the cache. Delete the folder
  to clear it. [The API reference](reference/api.md#convsummary) gives its files and their limits.

`summary()` counts the weights that the plan reads and where they came from, as in `weights: 4 shipped, 0 cached, 33
computed` for the first run of the declared plan above. A later run reads them from the cache:
`weights: 4 shipped, 33 cached, 0 computed`.

## Memory and threads

`summary()` gives the memory of $T$ and $C$ as the bytes of their arrays, the backend and its parameters, and the time
each part of the plan took. A plan holds no state that `execute` changes, so threads can share one plan.
`estimate_error` builds its plans once, under a lock, and `copy.deepcopy` copies a plan with them.
