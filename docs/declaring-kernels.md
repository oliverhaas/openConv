# Declaring kernels

A kernel that is not in [the catalogue](kernels.md) enters a plan in one of three ways. Pick the one that fits what you
have:

- **A formula with known singular points:** `oc.Kernel` declares the kernel as a sum of terms, each a smooth
  coefficient times power and log factors at points. The plan corrects every declared point to the order of the plan.
- **A smooth function that you can call**, such as one from SciPy, of $y - r$ or of $r / y$, times known singular
  factors: `oc.kernels.Fitted` fits it when the plan is made.
- **Values only**, such as the result of another plan: `oc.kernels.Sampled` takes them at the offsets of the grid of
  the plan, or on a grid of their own.

## Terms and factors

A declared kernel is a sum of terms,

$$
K(y, r) = \sum_i c_i(y, r) \prod_j F_{ij}(y, r),
$$

with smooth coefficients $c_i$ and factors $F_{ij}$ that are singular at one point each:

- `oc.Term(coefficient, *factors, support=None)` is a term. The coefficient is a number or a vectorized callable
  `c(y, r)` that takes NumPy arrays `y` and `r` of shapes that broadcast together.
- `oc.power(alpha, at, *, odd=False, logs=0)` is the factor $|r - \sigma|^\alpha \log^\ell |r - \sigma|$, with $\ell$
  the number `logs`. With `odd=True` it is
  $\operatorname{sgn}(r - \sigma)\, |r - \sigma|^\alpha \log^\ell |r - \sigma|$: $\alpha = -1$ then gives the principal
  value of $1/(r - \sigma)$, and $\alpha = 0$ a jump from $-1$ to 1.
- `oc.log(at)` is `oc.power(0, at, logs=1)`.
- The point `at` is a number, or a function $\sigma(y)$ of the output.

The Abel kernel $2r/\sqrt{r^2 - y^2}$ on $r > y$ is $2\, |r|\, |r - y|^{-1/2}\, |r + y|^{-1/2}$ there, one term with
three factors:

```python
import numpy as np

import openconv as oc

abel = oc.Kernel(
    oc.Term(2.0, oc.power(1, at=0), oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)),
    support="r > y",
    homogeneous=0,
)
grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)
f = np.exp(-(grid.r**2))
g = oc.Conv(abel, grid).execute(f)
builtin = oc.Conv(oc.kernels.abel(), grid).execute(f)
print(f"largest difference {np.abs(g - builtin).max():.1e}")
```

It prints a largest difference of 0: `oc.kernels.abel()` is this declaration. The built-in kernels are all declarations
of this kind, which also know the grids they support.

A point can be complex. Then $|r - \sigma|^\alpha$ means $\left((r - \sigma)(r - \bar\sigma)\right)^{\alpha/2}$, which
is real on the real axis: one factor declares the pair of points $\sigma$ and $\bar\sigma$, each with the exponent
$\alpha/2$. The log factor means $\frac{1}{2} \log\left((r - \sigma)(r - \bar\sigma)\right)$, and an odd factor needs a
real point. The Lorentzian $\frac{a}{\pi} \frac{1}{(y - r)^2 + a^2}$ has simple poles at $y \pm ia$, so it is the
factor $|r - (y + ia)|^{-2}$ with $\alpha = -2$. Its transform of $e^{-r^2}$ over the line is the Voigt profile
$\operatorname{Re} w(y + ia)$, with the Faddeeva function $w$:

```python
from scipy.special import wofz

a = 0.25
lorentzian = oc.Kernel(oc.Term(a / np.pi, oc.power(-2, at=lambda y: y + 1j * a)), difference=True)
grid = oc.grids.Uniform(h=1 / 32, n=385, start=-6.0)
conv = oc.Conv(lorentzian, grid)
g = conv.execute(np.exp(-(grid.r**2)))
reference = wofz(conv.y + 1j * a).real
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of $4.4 \times 10^{-16}$. The poles $y \pm ia$ lie 8 steps from the real axis. The first plan
takes under a second, as it computes the weights at the complex points, which depend on $a/h$; later plans read them
from the cache.

## Support, value and flags

`oc.Kernel(*terms, value=None, support="all", difference=False, homogeneous=None)` takes the terms and four options:

- `support` is `"all"`, `"r > y"` or `"r < y"`, and cuts the kernel off at $r = y$. A term's own `support` overrides the
  kernel's for that term.
- `difference=True` declares $K(y, r) = \kappa(y - r)$, and `homogeneous=q` declares
  $K(\lambda y, \lambda r) = \lambda^q K(y, r)$. The plan checks both on sample points. A difference kernel has the same
  corrections at every output of a Uniform grid, and a homogeneous one on a Log grid, so the plan computes them once
  there, and the fast methods for large grids share their work the same way.
- `value` is the whole kernel, a vectorized callable `value(y, r)`. The trapezoidal sum then takes `value`, and the
  corrections take the terms one by one near the points of the kernel, and `value` elsewhere. Pass it when the terms add
  up to the kernel only near their points, or when they cancel.

A kernel holds no grid, so one kernel serves any number of plans.

A kink, a jump in the first derivative, is a factor with $\alpha = 1$. The kernel $e^{-\kappa |y - r|}$ splits into two
smooth parts,

$$
e^{-\kappa |y - r|} = \cosh\left(\kappa (r - y)\right) - |r - y|\, \frac{\sinh\left(\kappa (r - y)\right)}{r - y},
$$

the second one times the kink $|r - y|$. The parts grow like $e^{\kappa |r - y|}$ and cancel, so the declaration passes
the kernel as `value` too:

```python
kappa = 2.0


def even(y, r):
    return np.cosh(kappa * (r - y))


def kink(y, r):
    x = kappa * (r - y)
    return -kappa * np.where(x == 0, 1.0, np.sinh(x) / np.where(x == 0, 1.0, x))


exponential = oc.Kernel(
    oc.Term(even),
    oc.Term(kink, oc.power(1, at=lambda y: y)),
    value=lambda y, r: np.exp(-kappa * np.abs(r - y)),
    difference=True,
)
grid = oc.grids.Uniform(h=1 / 32, n=257, start=-4.0)
f = np.exp(-(grid.r**2))
g = oc.Conv(exponential, grid).execute(f)
builtin = oc.Conv(oc.kernels.exponential(kappa), grid).execute(f)
print(f"largest difference {np.abs(g - builtin).max():.1e}")
```

It prints a largest difference of 0 against the built-in `exponential(2)`, which declares the kernel the same way.

## Rules

The plan corrects only what the declaration names. Five rules keep a declaration complete:

1. **Every nearby point.** Declare every point where the kernel is singular or has a kink and that can come within reach
   of the grid, including points outside the range of the data, such as Abel's $r = -y$.
2. **Zeros.** Declare a zero that meets a singular point. Abel's $2r$ is `power(1, at=0)`: at $y = 0$ the points $\pm y$
   merge into the pole $|r|^{-1}$, and the zero cancels it.
3. **Terms near the points.** The terms add up to the kernel near every declared point. When they hold only near the
   points, pass `value`: the planner checks that the terms add up to it where it corrects them one by one, and grid ends
   past the reach of a point, 163 steps at the default order and `eps`, take the kernel from `value`.
4. **Smooth coefficients.** The corrections evaluate a coefficient at nodes a few steps past the support boundary
   $r = y$. So continue the coefficient smoothly past $r = y$, and let `support` cut the kernel off, not an `np.where`
   in the coefficient. A coefficient with singular points of its own declares them as factors.
5. **Kinks.** Declare a kink as a factor with $\alpha = 1$, as above. Where the split puts singular points into the
   parts, declare pieces with their own support instead: $r_<^l / r_>^{l + 1}$ is the term $y^l r^{-l-1}$ on $r > y$
   plus the term $r^l y^{-l-1}$ on $r < y$, since both parts of a split would have a pole at $r = 0$. When the parts
   grow apart and cancel, as $\cosh$ and $\sinh$ do, pass `value` too.

The plan raises where it can tell that a declaration is wrong: a kernel that is not finite at a node away from its
declared points, points that meet where their exponents add up to a divergence, or a coefficient that is not finite past
the support. [example101](examples/example101.md) plans a declaration with each of these errors. The fast methods for
large grids read the kernel at a few points of each far block only, so plan a new declaration on a small grid with
`backend="dense"`, which checks it at every pair of nodes. A missed point that leaves the kernel finite shows in the
error estimate instead: $e^{-2 |y - r|}$ declared as one smooth term, without its kink, gives the median order 2.0 in
`estimate_error` on the grid above, where the declaration with the kink gives 8.0 ([backends and
accuracy](backends-and-accuracy.md)).

## Fitted kernels

`oc.kernels.Fitted(smooth, *factors, difference=False, homogeneous=None, support="all", tail=None, tol=1e-14)` takes the
kernel as a smooth function $s$ of one variable times declared factors $F_c$. A difference kernel, `difference=True`, is

$$
K(y, r) = s(y - r) \prod_c F_c(y, r),
$$

and a homogeneous one, `homogeneous=q`, with $\alpha_c$ the exponents of the factors, is

$$
K(y, r) = y^{q - \sum_c \alpha_c}\, s\left(\log \frac{r}{y}\right) \prod_c F_c(y, r).
$$

Here $s$ takes $\log(r / y)$, the variable in which a Log grid is uniform. The plan fits $s$ when it is made, by
piecewise Chebyshev polynomials over the offsets that the grid can reach, to the relative tolerance `tol`. `execute`
never calls `smooth`; each new plan, the coarser plans of `estimate_error` included, fits it again. Any vectorized
callable works, such as a function from SciPy or a NumPy Chebyshev series. The Airy function as a kernel,
$K(y, r) = \operatorname{Ai}(y - r)$, takes $e^{-r^2}$ to $\sqrt{\pi}\, e^{y/4 + 1/96} \operatorname{Ai}(y + 1/16)$:

```python
from scipy.special import airy

grid = oc.grids.Uniform(h=1 / 16, n=257, start=-8.0)
fitted = oc.kernels.Fitted(lambda x: airy(x)[0], difference=True)
conv = oc.Conv(fitted, grid)
g = conv.execute(np.exp(-(grid.r**2)))
y = conv.y
reference = np.sqrt(np.pi) * np.exp(y / 4 + 1 / 96) * airy(y + 1 / 16)[0]
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of $1.3 \times 10^{-15}$. The fit calls the function 8 times, at 2064 points in all, where a
dense plan of a declared kernel evaluates its coefficient at every pair of nodes. [example102](examples/example102.md)
plots this example.

- $s$ must be smooth across 0 on the scale of the steps. Declare its jumps and kinks as factors, or pass `tail=kappa`
  for $s(x) = G(x)\, e^{-\kappa |x|}$ with $G$ smooth across 0.
- A homogeneous Fitted kernel plans on Log grids only, and with data that is even or odd only when its support is
  `"r > y"`.
- The plan raises where the fit fails: a Chebyshev piece that does not converge down to 1/1024 of the smallest step,
  values that are complex or not finite, or more than $10^6$ pieces. Noise past `tol` relative to the values of $s$
  reads as roughness, so a black box with an absolute error fails where $s$ decays
  ([example102](examples/example102.md)). For a noisy function, raise `tol`, or sample it and use `Sampled`.

## Sampled kernels

`oc.kernels.Sampled(values, *, difference=None, homogeneous=None, parity=None, support="all", form=None, grid=None)`
takes a kernel from its values, in one of two ways:

- Without `grid`, the values lie at the offsets $y_i - r_j$ of the grid of the plan, or at the ratios $r_j / y_i$ for a
  homogeneous kernel. The plan solves weights as for a declared kernel, and the kernel serves the plans on that grid
  only.
- With `grid=W`, the values lie at the nodes of a grid $W$ of their own, and the plan takes any data grid ([samples on
  a grid of their own](#samples-on-a-grid-of-their-own)).

Without `grid`, a difference kernel, the default, plans on a Uniform grid, and a homogeneous one, `homogeneous=q`, on a
Log grid. With $\theta$ the output shift, `output_shift`, the values are:

| kernel | grid | `values[m]` | $m$ |
|---|---|---|---|
| difference | Uniform | $\kappa\left((m - (n - 1) + \theta) h\right)$ | $0, \dots, 2n - 2$ |
| difference, `parity="even"` or `"odd"` | Uniform | $\kappa\left((m + \theta) h\right)$ | $0, \dots, n - 1$ |
| homogeneous | Log | $K\left(1, e^{(m - (n - 1) - \theta) h}\right)$ | $0, \dots, 2n - 2$ |

The values cover every offset $y_i - r_j$, or every ratio $r_j / y_i$, of the plan. Here `parity` declares the kernel
even or odd, $\kappa(-x) = \pm \kappa(x)$, which needs $\theta = 0$ or $1/2$. With data that is even or odd, the nodes
span the full line, and the values cover its offsets too. A wrong count raises a `ValueError` that names the count and
the offsets that the plan needs. A one-sided support, `"r > y"` or `"r < y"`, takes values that continue the kernel
smoothly past $r = y$.

A singular kernel declares its singular structure with `form`, an `oc.Form` in the variable $x = y - r$ with its point
at 0, or $\rho = r / y$ with its point at 1 for a homogeneous kernel. The values then hold the kernel divided by the
factors of the form, which is smooth. The kernel $e^{-(y - r)^2} \log |y - r|$ from its samples:

```python
grid = oc.grids.Uniform(h=1 / 32, n=97)
x = (np.arange(2 * grid.n - 1) - (grid.n - 1)) * grid.h  # the offsets y - r, from -3 to 3
sampled = oc.kernels.Sampled(np.exp(-(x**2)), form=oc.Form(oc.log(at=0)))
declared = oc.Kernel(oc.Term(lambda y, r: np.exp(-((y - r) ** 2)), oc.log(at=lambda y: y)), difference=True)
f = np.exp(-(grid.r**2))
g = oc.Conv(sampled, grid).execute(f)
reference = oc.Conv(declared, grid).execute(f)
print(f"largest difference {np.abs(g - reference).max():.1e}")
```

It prints a largest difference of 0 or about $4 \times 10^{-16}$: the two plans hold the same weights and differ only in
the order of their sums. The Hilbert kernel $1/(\pi x)$ in the same way takes `parity="odd"`, the form
`oc.Form(oc.power(-1, at=0, odd=True))` and the values $1/\pi$.

- **Extra families.** The result of another plan can carry terms such as $x^2 \log |x|$ at $x = 0$ that its samples
  cannot show. The form declares them as extra families, `oc.Form(extra=[oc.power(2, at=0, logs=1)])` ([forms and
  chains](forms-and-chains.md)). For a difference kernel with support `"all"` and no factors, the plan splits the values
  into $g + \sum_i c_i F_i$ and fits the coefficients $c_i$ to up to 16 samples on each side of $x = 0$. It raises when
  the fit holds over less than $k + 2$ steps, with $k$ the order. Noise or float32 rounding in the samples shortens that
  reach, and more so on finer grids. Where a family is infinite at $x = 0$, the plan reads no sample there, and any
  finite value stands in. In the other cases, the plan corrects the families at $r = y$ the way it corrects families of
  the data: data with factors, orders above 14, families with more than two members in all, as
  `power(0.5, at=0, logs=2)` has three, too few samples on a side, and other Sampled kernels.
  [example201](examples/example201.md) convolves the projection of $e^{-r}$, the result of an Abel transform with the
  family $y^2 \log y$, this way.
- **Between the samples.** On large grids the fast methods read the kernel between the samples. They interpolate the
  values, or their logarithm, with polynomials of degree 16. Where the polynomials miss `eps`, the plan warns and sums
  those pairs directly, which takes more time and memory. Where the kernel is smooth, samples on a finer grid avoid
  that. Noise, float32 rounding or a kink keep the polynomials from holding the samples.

### Samples on a grid of their own

With `grid=W`, the values are the kernel at the nodes $x_k$ of W, for a difference kernel (`difference=True`), at
$x \ge 0$ only under parity. The plan then takes any data grid and solves no weights. On this product route it
integrates the product of the interpolated kernel and the interpolated data by the trapezoidal rule in $t$. Near
$r = y$, near $r = 0$ and at the grid ends, windows of tanh-sinh quadrature take over from the trapezoid. The projection
$2|x| K_1(|x|)$ of $e^{-r}$, sampled on an Atomic grid and convolved with itself on a Sinh grid:

```python
from scipy.special import k1


def projection(x):
    a = np.abs(x)
    return np.where(a > 0, 2 * a * k1(np.where(a > 0, a, 1.0)), 2.0)


own = oc.grids.Atomic(r0=0.5, h=1 / 64, n=321)  # x from 0 to 74
sinh = oc.grids.Sinh(r0=0.5, h=1 / 64, n=321)  # r from 0 to 37
family = oc.Form(extra=[oc.power(2, at=0, logs=1)])
kernel = oc.kernels.Sampled(projection(own.r), grid=own, difference=True, parity="even", form=family)
conv = oc.Conv(kernel, sinh, parity="even", data=family, eps=1e-12)
print(conv.summary())
```

Among the lines of its summary:

```text
route: product
windows per output: 2 to 3, half-width 10, Euler-Maclaurin to B_12, tanh-sinh 129 nodes per piece
interpolation: degree 9, check passed
planner: product route in the core
```

```python
y = conv.y
out = conv.execute(projection(sinh.r))
print(f"largest error {np.abs(out - np.pi**2 / 4 * np.exp(-y) * (3 + 3 * y + y**2)).max():.1e}")
```

It prints a largest error of $1.8 \times 10^{-13}$ against the convolution of the projection with itself on the line,
$\frac{\pi^2}{4} e^{-y} (3 + 3y + y^2)$.

- **Reach.** The plan reads the kernel at $y - r$, and under parity at $y + r$, up to twice the range of the data.
  Past the last node of W the kernel counts as 0 where the last 16 samples lie below `eps` times the largest, and
  elsewhere the plan raises a `ValueError` that names the offset. Without parity, W holds the offsets $x < 0$ too.
- **Families.** The form declares the families of the kernel at $x = 0$, and the data form those of the data at $r = 0$.
  On the grids whose map is linear at $r = 0$ the data need them. On Log and DoubleExp grids they need none where the
  data integrate to below `eps` below the first node, as $r^2 \log r$ does, and on every grid a power $r^\alpha$ with
  $\alpha < 0$ takes a factor ([ends on the product route](#ends-on-the-product-route)). The plan checks the samples: at
  the midpoints of W it compares their interpolant of degree 9 with one of degree 11 and warns, with the point, where
  the two differ by more than `eps` times the largest sample. Without the family in the kernel form, the plan above
  warns near $x = 0.007$ and misses by $2.4 \times 10^{-8}$. Without the family in the data form, nothing warns and it
  misses as much; `estimate_error` shows it by its order 3 ([example107](examples/example107.md)). A W that starts past
  $x = 0$ takes the kernel below its first node as 0 where its first 16 samples lie below `eps` times the largest.
  Elsewhere it extrapolates the kernel there by a fit on the first nodes of W, and warns where the error estimate of the
  fit passes `eps` ([the API reference](reference/api.md#sampled)).
- **eps.** Pass the `eps` that the samples hold on the steps of W. At the default, $10 \epsilon_{\text{mach}}$, the
  check warns even for samples exact to rounding where the interpolant on the steps of W holds them to less: for the
  projection above it passes from $10^{-12}$ on the Sinh and Atomic grids of [example203](examples/example203.md),
  from $10^{-10}$ on its Uniform grid with steps $1/16$, and at the default on its Log and DoubleExp grids.
- **Planner.** The compiled core makes the plan on every built-in grid, and the Python planner on a `Mapped` grid;
  `summary()` names which and why. The backends are those of other plans
  ([backends and accuracy](backends-and-accuracy.md)).

### Ends on the product route

The product route solves no weights for the ends. What it needs at the ends of the data depends on the map near
$r = 0$, not on the name of the grid:

| grid | map near $r = 0$ | singular data at $r = 0$ ($r^2 \log r$, $r^\alpha$) | top end, decaying data | top end, data that stop at a finite value |
|---|---|---|---|---|
| Uniform | linear | a factor or a family in the data form | nothing | a window, which the plan places |
| Sinh, Atomic | linear: $r = r_0 \sinh t$, $r_0 (e^t - 1)$ | a factor or a family in the data form | nothing | a window, which the plan places |
| Log | $r = r_0 e^t$: $r = 0$ at $t = -\infty$ | nothing if they integrate to below `eps` below the first node, as $r^2 \log r$ does; else a factor in the data form | nothing | a window, which the plan places |
| DoubleExp | $r = r_0 \exp(t - e^{-t})$ | as on Log grids | nothing | a window, which the plan places |

The Sinh grid passes through $r = 0$ with a finite slope, as a Uniform grid does, and grades its steps only far from 0.
The steps of a DoubleExp grid shrink double exponentially towards $r = 0$, faster than those of a Log grid. A grid that
runs out where the data have decayed needs nothing at its top end. The point $r = y$ of the kernel moves with the
output, so every grid takes a window there, which the plan places too. [example203](examples/example203.md) runs one
chain on each grid, with the family $r^2 \log r$ in the forms on the Uniform, Sinh and Atomic grids and with no forms on
the Log and DoubleExp grids.

On a grid that starts less than 10 steps past $r = 0$ at the default order, such as Uniform with `start=h / 2` or Sinh
and Atomic with `t0=h / 2`, the families of a form work as on a grid through 0. The convolution of the projections
$2 r K_1(r)$ of example203 from half a step, with exact samples and the family $r^2 \log r$ in the kernel's form and the
data form, errs by $1.7 \times 10^{-13}$ on Sinh and Atomic grids with $h = 1/64$.

Below the first node $r_{\mathrm{first}}$ = `grid.r[0]` the plan has no samples. It takes the data there as smooth in
$r$, unless the data form declares their form at $r = 0$. On Log and DoubleExp grids it so drops, with no warning, what
a singular part integrates to over $[0, r_{\mathrm{first}}]$. For $r^2 \log r$ that lies below rounding. For $r^\alpha$
with $\alpha < 0$ it is about $r_{\mathrm{first}}^{\alpha + 1} / (\alpha + 1)$, so the data form takes the factor
`oc.power(alpha, at=0)`, and the samples the smooth rest. A family cannot do this: on the product route a family holds
only terms that are finite at $r = 0$, so on Uniform, Sinh and Atomic grids such data take a factor too. A Gaussian
kernel from samples on a Log grid with the data $|r|^{-1/2} e^{-r^2}$, against
$\sqrt{\pi/2}\, e^{-3y^2/4} \left(D_{-1/2}(y) + D_{-1/2}(-y)\right)$ with the parabolic cylinder function $D_{-1/2}$:

```python
from scipy.special import pbdv

log_grid = oc.grids.Log(r0=1e-6, h=1 / 32, n=520)  # r from 1e-6 to 11
gauss = oc.kernels.Sampled(np.exp(-(log_grid.r**2)), grid=log_grid, difference=True, parity="even")
root = oc.Form(oc.power(-0.5, at=0))
for data, samples in ((None, log_grid.r**-0.5 * np.exp(-(log_grid.r**2))), (root, np.exp(-(log_grid.r**2)))):
    conv = oc.Conv(gauss, log_grid, parity="even", data=data, eps=1e-12)
    y = conv.y
    reference = np.sqrt(np.pi / 2) * np.exp(-0.75 * y**2) * (pbdv(-0.5, y)[0] + pbdv(-0.5, -y)[0])
    print(f"largest error {np.abs(conv.execute(samples) - reference).max():.1e}")
```

It prints a largest error of $1.5 \times 10^{-3}$ without the factor, near the
$2 \sqrt{r_{\mathrm{first}}} = 2 \times 10^{-3}$ that $r^{-1/2}$ holds below $r_{\mathrm{first}} = 10^{-6}$, and
$7.5 \times 10^{-14}$ with it.

Under parity, the data below the first node of a grid that starts past $r = 0$ come from a least-squares fit on 16 or
more nodes up to about $3 r_{\mathrm{first}}$, or on the first 16 where these reach farther: an even or odd polynomial
in $r$, plus each family of the data form times one. For $e^{-r^2}$ on a Uniform grid from $r_{\mathrm{first}} = 0.3$
the convolution with a Gaussian errs by $5 \times 10^{-12}$ at $h = 1/32$ and $9.2 \times 10^{-13}$ at $h = 1/128$. A
family gives the fit less to go on, as it must tell the family from the polynomial on samples away from $r = 0$:
$\sqrt r\, e^{-r^2}$ with $h = 1/32$ from $r_{\mathrm{first}} = 0.3$ errs by $5.5 \times 10^{-8}$. The plan is linear in
the data, so the fit cannot adapt to them: data that vary within its nodes lose accuracy there. A narrow peak
$e^{-(r - 1)^2 / 0.01}$ from $r_{\mathrm{first}} = 0.3$ errs by $5.7 \times 10^{-3}$ at $h = 1/128$. `estimate_error`
adds the error of the fit, from the fits two and four degrees lower, and shows $5.3 \times 10^{-3}$ there; `summary`
names the fit. A grid from 0 or from half a step needs no such fit.
