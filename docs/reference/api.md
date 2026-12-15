# API reference

The public API of openConv is the plan `oc.Conv`, the declarations `oc.Kernel`, `oc.Term`, `oc.power`, `oc.log` and
`oc.Form`, the function `oc.interpolate`, and the modules `oc.grids` and `oc.kernels`. Other modules are internal, and so are the methods that this
page does not list, such as `Kernel.by_terms`. The code blocks run in order, as one script.

```python
import numpy as np

import openconv as oc

oc.__version__  # "0.1.0.dev0"
oc.__all__  # ["Conv", "Form", "Kernel", "Term", "grids", "interpolate", "kernels", "log", "power"]
```

## `openconv.Conv`

```python
grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)
conv = oc.Conv(
    oc.kernels.abel(),
    grid,
    order=6,
    output_shift=0.0,
    eps=10 * np.finfo(float).eps,
    parity=None,
    backend="auto",
    data=None,
    result=None,
)
```

The plan of one transform on one grid,

$$
g(y_i) = \int_a^b K(y_i, r)\, f(r)\, \mathrm{d}r,
$$

on the range $[a, b]$ of the grid. Making the plan computes the corrections and sets up the backend, and `execute` then
applies them to any number of data sets. The parameters after `grid` are keyword-only, and the call above passes their
defaults.

| Parameter | Type | Description |
|---|---|---|
| `kernel` | `Kernel` | A built-in from `oc.kernels`, a declaration with `oc.Kernel`, or a `Fitted` or `Sampled` kernel. |
| `grid` | `Grid` | The grid of the data, from `oc.grids`. |
| `order` | `int` | The order $k$ of the corrections, from 0 to 19, default 6. The grid needs $n \ge k + 2$ nodes. |
| `output_shift` | `float` | $\theta$, from 0 to below 1, default 0: the outputs lie $\theta$ steps past the nodes in $t$. A shift within $10^{-12}$ of a fraction with a denominator up to 1000 is that fraction. |
| `eps` | `float` | The accuracy goal of each output, from the machine epsilon to $10^{-2}$, default ten times the machine epsilon. It sets the interpolation order of the FMM and how far the corrections at the grid ends look for points of the kernel. |
| `parity` | `str` or `None` | `"even"` or `"odd"` declares the data even or odd about $r = 0$, and the integral runs over both halves of the line. Default `None`. |
| `backend` | `str` | `"auto"`, the default, takes `"dense"` up to $n = 400$. Above, it takes `"separable"` where the kernel passes its check. Else it builds `"fmm"` and `"h2"` and keeps the H² where it holds at most 0.8 of the bytes of the FMM, else the FMM. Plans of the Python planner (`planner: Python` in `summary()`) take `"dense"` up to $n = 2000$, and above it `"separable"` or `"fmm"`. `"auto"` keeps no far field of more than 20 kB per node or more than the dense matrix holds: where none stays within that, it takes `"dense"` up to $n = 2500$ and raises `ValueError` above. Under parity the limits on $n$ count the $2n - 1$ or $2n$ nodes of the full line, and the 20 kB are per node of the grid. `"h2"` builds the far field from kernel values only and checks it against exact terms. `"separable"` sums kernels that are one product $u(y)\, v(r)$ on each side of $r = y$ by running totals, checks that from kernel values, and raises `ValueError` on other kernels. `"exp"`, experimental, fits a sum of exponentials to a difference kernel on a Uniform grid or a homogeneous kernel on a Log grid, and raises `ValueError` where the sum misses `eps`, or $10^{-13}$ for a smaller `eps`, at a distance on the grid, and where the terms are not the same at every output. The sums that `"fft"` cannot take raise there too, except those past the end of the grid. `"fft"` is a comparison only, for difference kernels on Uniform grids and homogeneous kernels on Log grids where the terms are the same at every output. It raises `ValueError` otherwise, and on the sums that it cannot take: on a Log grid with $(n + 1) h$ above 709.78; at the limit rows of a result form, where the factor $y^{q + 1}$ of a homogeneous kernel of degree $q$ that it moves into the terms leaves the floats; where the kernel is finite at a pair but its value as a function of $t - s$ overflows, as for `erdelyi_kober(nu)` of high order; and where the sums that it drops past the end of the grid exceed 10 times the largest output, at plan time for some homogeneous kernels of positive degree on Log grids and at execute time for data that fall fast where the kernel grows. The message names the dense and FMM backends, which take these sums ([backends and accuracy](../backends-and-accuracy.md#the-backends)). |
| `data` | `Form` or `None` | The singular form $S$ of the data: `execute` then takes the samples of $f / S$. |
| `result` | `Form` or `None` | The form $R$ of the result: `execute` then returns the samples of $g / R$. |

The plan raises `TypeError` for a `kernel`, `grid`, `data` or `result` of the wrong type. It raises `ValueError` for a
parameter out of its range, for a grid with fewer than $k + 2$ nodes, and for declarations that cannot hold: a kernel
that is not finite at a node away from its declared points, points that meet at an output where the integral diverges,
or a result form that is zero at an output. The message names the output or the node, and the remedy where there is one,
such as `output_shift=0.5`. The dense backend checks the kernel at every pair of output and node, and the FMM at the
pairs that it sums directly and at its interpolation nodes for the others. `NotImplementedError` marks the cases
that the plan does not treat, such as log factors of a result form at an output. [Grids](../grids.md), [backends and
accuracy](../backends-and-accuracy.md) and [forms and chains](../forms-and-chains.md) give the details.

| Attribute | Type | Description |
|---|---|---|
| `y` | `numpy.ndarray` | The $n$ outputs $y_i = \varphi(t_0 + (i + \theta) h)$. |
| `output_grid` | `Grid` | The grid of the outputs, `grid.shifted(output_shift)`, for the next plan of a chain. |

A plan holds no state that `execute` changes, so threads can share one plan, and `copy.deepcopy` copies it.

### `Conv.execute`

```python
f = np.exp(-(grid.r**2))
g = conv.execute(f)
```

Returns $g = T f + C f$ at the outputs `conv.y`, as a new array of the shape of `f`. `f` holds the samples at `grid.r`,
of shape `(n,)`, or `(n, m)` for $m$ data sets at once, real or complex. `execute` copies `f` and never changes it. With
a data form, `f` holds the samples of $f / S$, and with a result form, `g` holds the samples of $g / R$. Raises
`ValueError` for a wrong shape, for numbers beyond the range of float64, for a sample that is not finite, since the
plan reads every sample but those on the point of an extra family of the data form that is not 0 there, and, with
`backend="fft"`, for data whose sums past the end of the grid exceed 10 times the largest output. Raises
`TypeError` for an `f` that is not a numeric array.

### `Conv.estimate_error`

```python
estimate = conv.estimate_error(f)
print(f"largest estimate {estimate.error.max():.1e}, median order {np.nanmedian(estimate.order):.1f}")
```

It prints a largest estimate of $1.4 \times 10^{-9}$ and the median order 6.7. `estimate_error` returns
`Estimate(y, error, order)`, a named tuple of three arrays at every fourth output: the outputs, the estimated error and
the observed order, which is NaN where the differences reach the rounding of the result. The plans on every second and
every fourth node are built at the first call and kept. Raises `ValueError` below $4k + 5$ nodes, and under parity on
a grid that starts half a step from $r = 0$, whose every second node would start a quarter step from it. An error of
the plans on fewer nodes comes as the same exception, with the message naming their nodes. Warns where $n - 1$ is not
divisible by 4. On the product route under parity, on a data grid that starts past $r = 0$, the estimate is the larger
of the Richardson estimate and the error of the fit below the first node. [The error
estimate](../backends-and-accuracy.md#the-error-estimate) gives the formulas and how far the estimate holds.

### `Conv.summary`

```python
print(conv.summary())
```

For the plan above it prints

```text
abel() on Log(r0=0.001, h=0.03125, n=289): order 6, output_shift 0, eps 2.22e-15, parity None, backend 'auto'
T: dense, a 289 x 289 matrix, 668 kB
C: 3,423 entries, 57.6 kB
sites by weight class:
  universal                            125
  table in n                            24
  per site                               0
  per site, Euler-Maclaurin            299
  folded                               128
  mixed                                  0
weights: 2 shipped, 0 cached, 144 computed
planner: core
meeting points, where the result can carry the terms |y - y*|^e:
  y* = 8.10308: kernel point y, grid end 8.10308, support r > y; e = 1/2, 3/2, 5/2, 7/2, 9/2, 11/2; warning: no family declared
plan time 0.206 s: sites 0.204 s, weights and C 0.000801 s, T 0.000749 s
estimate_error: plans on every second and every fourth node, 254 kB
```

`summary()` returns a text report of the plan: the kernel, the grid and the options, the backend, the memory of $T$ and
$C$, why `"auto"` took that backend, the sites of the corrections and where their weights came
from, the time of each part of the plan, the meeting points of the result, and the plans of `estimate_error` with their
memory where they exist. The line `planner:` names what planned the sites and C: `core`, the compiled core, for a plan
of its slice (kernels on Uniform and mapped grids, complex points within reach of the grid, real points beyond it,
difference kernels, kernels of several terms, kernels with a value, principal values, jumps, log factors, data and
result forms and extra families of a data form among them), else `Python` and why the core left the plan.

The cache folder, `$OPENCONV_CACHE_DIR` or `platformdirs.user_cache_dir("openconv")`, holds the moments as `.npy`
files, written atomically, and the solved weights in one file, `core-1.bin`, which processes append to under a lock.
`core-1.bin` stops growing at 64 MiB, with one warning, and deleting it starts it again. Past it a process keeps the
weights that it solves in memory, up to another 64 MiB. Past that, with a second warning, a plan that needs weights
the store lacks leaves the core: `planner: Python (a record the store lacks)`. A `Sampled` kernel with a grid of its
own plans by the product route and solves no weights: `planner: product route in the core`, or
`planner: product route in Python` and the reason.

## Declarations

### `openconv.Kernel`

```python
abel = oc.Kernel(
    oc.Term(2.0, oc.power(1, at=0), oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
    value=None,
    support="r > y",
    difference=False,
    homogeneous=0,
)
```

$K(y, r)$ as a sum of terms. The declaration above is the built-in `abel()`, $2r / \sqrt{r^2 - y^2}$ on $r > y$. A
kernel holds no grid, planning never changes it, and `kernel(y, r)` returns its values. Kernels are real, and data can
be complex.

| Parameter | Type | Description |
|---|---|---|
| `*terms` | `Term` | The terms, at least one. The kernel is their sum. |
| `value` | callable or `None` | The whole kernel as a vectorized `value(y, r)`, for kernels whose terms add up to it only near their points. The trapezoidal sum then takes `value`, and so do the corrections at the sites that hold no point of the kernel. |
| `support` | `str` | `"all"`, the default, `"r > y"` or `"r < y"`: the kernel is zero outside it. |
| `difference` | `bool` | `True` declares $K(y, r) = \kappa(y - r)$. |
| `homogeneous` | `float` or `None` | $q$ declares $K(\lambda y, \lambda r) = \lambda^q K(y, r)$ for $\lambda > 0$. |

The plan checks `difference` and `homogeneous` on sample points and raises where they do not hold. [Declaring
kernels](../declaring-kernels.md) gives the rules that keep a declaration complete.

### `openconv.Term`

```python
term = oc.Term(lambda y, r: np.exp(-((y - r) ** 2)), oc.log(at=lambda y: y), support=None)
```

| Parameter | Type | Description |
|---|---|---|
| `coefficient` | number or callable | A real number, or a vectorized `c(y, r)` that is smooth over the stencils of the sites where the term is corrected. |
| `*factors` | `Power` | The power and log factors of the term. |
| `support` | `str` or `None` | Overrides the support of the kernel for this term. |

### `openconv.power` and `openconv.log`

```python
factor = oc.power(-0.5, at=lambda y: y, odd=False, logs=0)
logarithm = oc.log(at=lambda y: y)
```

`power(alpha, at, *, odd=False, logs=0)` returns the factor $\lvert r - \sigma \rvert^\alpha$, and `log(at)` returns
$\log \lvert r - \sigma \rvert$, which is `power(0, at, logs=1)`. Both return an `oc.kernels.Power`, a frozen dataclass
with the fields `alpha`, `at`, `odd` and `logs`.

| Parameter | Type | Description |
|---|---|---|
| `alpha` | `float` | The exponent. |
| `at` | number or callable | The point $\sigma$: a real or complex number, or a vectorized callable of $y$ such as `lambda y: y`. A complex point stands for itself and its conjugate, the pair of points of a real kernel. |
| `odd` | `bool` | Multiplies the factor by $\operatorname{sign}(r - \sigma)$. It needs a real point. |
| `logs` | `int` | Multiplies the factor by $\log^p \lvert r - \sigma \rvert$ with $p$ = `logs`, from 0 to 10. |

Both raise `TypeError` for a point that is neither a number nor a callable, and `ValueError` for an exponent or a point
that is not finite.

### `openconv.Form`

```python
form = oc.Form(oc.power(0.5, at=0), extra=[oc.power(1.5, at=0)])
```

A function $S(r)$ or $R(y)$ as a product of factors, and the extra families $R_e$ that the function still carries:

$$
f(r) = S(r) \Big[ f_0(r) + \sum_e R_e(r)\, f_e(r) \Big].
$$

| Parameter | Type | Description |
|---|---|---|
| `*factors` | `Power` | The factors of $S$ or $R$, at constant real or complex points. |
| `extra` | iterable of `Power` | The extra families, each a single factor, up to 8, with their mirror images in a data form under parity. |

`Conv` takes a form as `data` or `result`, and `Sampled` takes one as `form`. A form holds no grid. [Forms and
chains](../forms-and-chains.md) gives the rules.

At an output where the factors of a result form are infinite, the plan takes the limit of $g/R$ as the output approaches
the point, a limit row. A result form raises a `ValueError`:

- where $R$ is zero at an output, with a hint to the output shift that moves the outputs off the point;
- where the result grows faster than $R$ toward one of its points;
- where the limits of $g/R$ from below and above an output differ;
- where $R$ is zero or not finite at an output away from its points;
- where the slope in $y$ of a point is not finite at a limit row;
- where a limit row reads a coefficient of the kernel that is not finite.

Log factors of $R$ at an output, and limit rows whose integrals are principal values or carry logs, raise
`NotImplementedError`. So does a limit row that interpolates the data at nodes near an extra family of the data form.

## `openconv.grids`

```python
uniform = oc.grids.Uniform(h=0.01, n=1000, start=0.0)
log_grid = oc.grids.Log(r0=1e-6, h=0.02, n=1500)
sinh = oc.grids.Sinh(r0=0.01, h=0.02, n=800, t0=0.0)
atomic = oc.grids.Atomic(r0=0.01, h=0.02, n=800, t0=0.0)
double_exp = oc.grids.DoubleExp(r0=1.0, h=0.02, n=400, t0=-3.0)  # r from 9.4e-11 to 148
mapped = oc.grids.Mapped(np.tanh, lambda t: 1 / np.cosh(t) ** 2, np.arctanh, h=0.01, n=1000, t0=-5.0)
```

| Grid | Nodes |
|---|---|
| `Uniform(h=0.01, n=1000, start=0.0)` | $r_j = \mathrm{start} + j h$ |
| `Log(r0=1e-6, h=0.02, n=1500)` | $r_j = r_0 e^{j h}$ |
| `Sinh(r0=0.01, h=0.02, n=800, t0=0.0)` | $r_j = r_0 \sinh(t_0 + j h)$ |
| `Atomic(r0=0.01, h=0.02, n=800, t0=0.0)` | $r_j = r_0 (e^{t_0 + j h} - 1)$ |
| `DoubleExp(r0=1.0, h=0.02, n=400, t0=-3.0)` | $r_j = r_0 \exp(t_j - e^{-t_j})$ |
| `Mapped(phi, dphi, inverse, h=0.01, n=1000, t0=0.0)` | $r_j = \varphi(t_0 + j h)$ |

Grids are frozen dataclasses with these attributes:

| Attribute | Type | Description |
|---|---|---|
| `t` | `numpy.ndarray` | The nodes $t_j = t_0 + j h$, read-only. |
| `r` | `numpy.ndarray` | The points $r_j = \varphi(t_j)$ of the samples, read-only. |
| `h`, `n`, `t0` | `float`, `int`, `float` | The step in $t$, the number of nodes and the first node in $t$. |
| `start` | `float` | The first point of a Uniform grid, its `t0`. |
| `map` | `Map` | The map $\varphi$, with the vectorized callables `phi`, `dphi` and `inverse`. |
| `shifted(theta)` | method | The grid of the outputs $\theta$ steps past the nodes in $t$. |

The grids raise `ValueError` for a step or an $r_0$ that is not positive, for $n$ outside 2 to $10^{11}$, and, for
`Mapped`, for a map that is not increasing and finite on the grid, and, for `DoubleExp`, for a first node below the
normal floats ($t_0$ below about $-6.5$) or a last node that overflows. A plan raises it for the other grids where a node
overflows float64, or where two nodes are the same float since the step lies below the spacing of the floats there.
`oc.grids.linear()`, `exponential(r0)`, `hyperbolic(r0)`, `shifted_exponential(r0)` and `double_exponential(r0)` return
the maps of the built-in grids. [Grids](../grids.md) gives the uses of each grid and the conditions on a map of your own.

A plan places a point of a kernel on a node of a `Mapped` grid where it lies within $10^{-12}$ steps of it, or within
the rounding of $t$, $t_0$ and $r / \varphi'(t)$ where that is larger. More than a step from a point $\tau$, the plan
takes the quotient $(\varphi(t) - \varphi(\tau)) / (t - \tau)$, which loses digits where $\varphi$ is large against
its changes: $1000 + \sinh(t) / 10$ loses about 3, to $6 \times 10^{-13}$, and $e^{40 t}$ leaves
$2.8 \times 10^{-10}$ at complex points with $40 \operatorname{Im} \tau$ near a multiple of $2 \pi$.

## `openconv.kernels`

The 20 built-in kernels of [the catalogue](../kernels.md):

| Constructor | Parameters |
|---|---|
| `gaussian(sigma)`, `lorentzian(a)`, `soft_coulomb(eps)`, `exponential(kappa)`, `causal_exponential(tau)` | positive numbers |
| `riesz(alpha)` | $0 < \alpha < 1$ |
| `riemann_liouville(nu)`, `erdelyi_kober(nu)` | $0 < \nu \le 171$ |
| `cormack(n)`, `multipole(l)` | integers from 0 to 1000 |
| `screened_multipole(l, kappa)` | an integer from 0 to 1000 and $\kappa > 0$ |
| `running_integral()`, `logarithmic()`, `hilbert()`, `finite_hilbert()`, `abel()`, `abel_inverse_kernel()`, `stieltjes()`, `kramers_kronig()`, `thin_disc()` | none |

A built-in is a `Kernel` with its points declared, and it warns on a grid that its accuracy tests do not cover.

### `Fitted`

```python
from scipy.special import airy

fitted = oc.kernels.Fitted(lambda x: airy(x)[0], difference=True, homogeneous=None, support="all", tail=None, tol=1e-14)
```

A smooth function $s$ of one variable times declared factors $F_c$, fitted when the plan is made.

| Parameter | Type | Description |
|---|---|---|
| `smooth` | callable | The function $s$, vectorized. The plan calls it at plan time only. |
| `*factors` | `Power` | The declared factors $F_c$. |
| `difference` | `bool` | `True` gives $K(y, r) = s(y - r) \prod_c F_c(y, r)$. |
| `homogeneous` | `float` or `None` | $q$ gives $K(y, r) = y^{q - \sum_c \alpha_c}\, s(\log(r / y)) \prod_c F_c(y, r)$, on Log grids only. |
| `support` | `str` | As for `Kernel`, default `"all"`. |
| `tail` | `float` or `None` | $\kappa$ declares $s(x) = G(x)\, e^{-\kappa \lvert x \rvert}$ with $G$ smooth across 0. |
| `tol` | `float` | The relative tolerance of the fit, from the machine epsilon to $10^{-2}$, default $10^{-14}$. |

A Fitted kernel takes either `difference=True` or `homogeneous`, not both. The plan raises where the fit fails: values
that are complex or not finite, or more than $10^6$ panels.

### `Sampled`

```python
x = (np.arange(2 * 97 - 1) - 96) / 32  # the offsets y - r of Uniform(h=1 / 32, n=97)
sampled = oc.kernels.Sampled(np.exp(-(x**2)), difference=None, homogeneous=None, parity=None, support="all", form=None)
```

A kernel from its values at the offsets of one grid.

| Parameter | Type | Description |
|---|---|---|
| `values` | `numpy.ndarray` | The values at the offsets $y_i - r_j$ of a Uniform grid, or at the ratios $r_j / y_i$ of a Log grid, as in [the table](../declaring-kernels.md#sampled-kernels). |
| `difference` | `bool` or `None` | A difference kernel on a Uniform grid, the default where neither flag is given. |
| `homogeneous` | `float` or `None` | $q$ gives a homogeneous kernel on a Log grid. |
| `parity` | `str` or `None` | `"even"` or `"odd"` declares $\kappa(-x) = \pm \kappa(x)$, and the values cover $x \ge 0$ only. |
| `support` | `str` | As for `Kernel`, default `"all"`. |
| `form` | `Form` or `None` | The singular structure of the kernel in $x = y - r$, or in $\rho = r / y$, with up to 8 extra families. |
| `grid` | `Grid` or `None` | The values at the nodes $x_k$ of a grid of their own, for a difference kernel: the plan then takes any data grid. |

A wrong count of values raises a `ValueError` that names the count and the offsets that the plan needs.

```python
own = oc.grids.Log(r0=1e-6, h=1 / 32, n=750)  # x from 1e-6 to 1.5e4
gaussian = oc.kernels.Sampled(np.exp(-(own.r**2)), grid=own, difference=True, parity="even")
sinh = oc.grids.Sinh(r0=0.5, h=1 / 32, n=113)  # r from 0 to 8
conv = oc.Conv(gaussian, sinh, parity="even")
out = conv.execute(np.exp(-(sinh.r**2)))
float(np.abs(out - np.sqrt(np.pi / 2) * np.exp(-(sinh.r**2) / 2)).max())  # 1.2e-13
```

With `grid`, the plan integrates the product of the interpolated kernel and the interpolated data on the data grid:
the trapezoid in $t$, with windows of tanh-sinh pieces at $r = y$, at $r = 0$ and at the grid ends. It needs the
offsets $y - r$ within the kernel grid, at $x < 0$ too where the kernel has no parity, and raises `ValueError` past
them. A `form` at $x = 0$ declares the singular factor and the families of the kernel there. The compiled core makes
this plan on every built-in grid. On a `Mapped` grid the Python planner makes it, and `summary()` shows
`planner: product route in Python (a Mapped grid)`. Pass the `eps` that the samples hold: at the default the check of
the samples warns even for samples exact to rounding on most grids through $x = 0$
([samples on a grid of their own](../declaring-kernels.md#samples-on-a-grid-of-their-own)).

A kernel grid that starts past $x = 0$ takes the kernel below its first node $x_1$ as 0 where its first 16 samples lie
below `eps` times the largest. Elsewhere it takes, of fits on 16 or more nodes from its first nodes to those up to about
$3 x_1$ under parity and $9 x_1$ without, the one whose error estimate from the fits two and four degrees lower is
least, and the plan warns where that estimate passes `eps`.

## `openconv.interpolate`

```python
samples = np.exp(-log_grid.r)
moved = oc.interpolate(samples, log_grid, uniform.r, None, order=6, eps=10 * np.finfo(float).eps)
float(np.abs(moved - np.exp(-uniform.r)).max())  # 2.8e-14
```

`oc.interpolate(values, grid, r, form=None, *, order=6, eps=...)` gives the samples on `grid`, of shape `(n,)` or `(n, m)`
and real or complex, at the points `r`: local polynomials of degree `order + 3` in $t$ on the nearest nodes. Near
$r = 0$ it fits the families that `form` declares at $r = 0$, and below the first node of a grid that starts past
$r = 0$ it fits a polynomial in $r$. There each column takes, of fits on 16 or more nodes from the first ones to those
up to about $9 r_1$, the one whose error estimate from the fits two and four degrees lower is least, and it warns where
that estimate passes `eps` times the column's largest sample. On such a grid the fit with the families holds up to
`order + 4` steps from
$r = 0$. Past the last node it gives 0 where the last 16 samples lie below `eps` times the
largest, and raises `ValueError` elsewhere.

## Limits

Every count and size has an upper limit, and a value past it raises a `ValueError` that names the limit:

| Quantity | Limit |
|---|---|
| `order` | 19 |
| `eps`, and `tol` of `Fitted` | $10^{-2}$ |
| nodes of a grid | $10^{11}$ |
| `logs` of a factor | 10 |
| factors of a `Term`, a `Form` or a `Fitted` kernel | 16 |
| terms of a `Kernel`, with their mirror images under parity | 1000 |
| extra families of a form, and of a data form with their mirror images under parity | 8 |
| weight sets at one site, one for each tuple of log powers of the site and the points it holds | 121 |
| panels of the fit of a `Fitted` kernel | $10^6$ |
| `n` of `cormack`, `l` of `multipole` and `screened_multipole` | 1000 |
| `nu` of `riemann_liouville` and `erdelyi_kober` | 171 |
| values of a `Sampled` kernel | $3 \times 10^{11}$ |

## Warnings

All warnings are `UserWarning`s, and the messages name the cause and the remedy:

- a built-in kernel on a grid that its accuracy tests do not cover;
- a built-in or `Fitted` kernel that changes faster than the steps of the grid resolve;
- mixed weights of the extra families of a data form or a `Sampled` kernel that lose digits to the rounding of the
  samples;
- a `Sampled` kernel that the FMM cannot interpolate between its samples, so the FMM sums those pairs directly;
- `estimate_error` on the leading nodes only, and the warnings of its plans on every fourth node;
- the moments that the package ships, where it cannot read them, a cache file that cannot be read, or a cache folder
  that is not writable.

`warnings.simplefilter("error", UserWarning)` turns them into errors.
