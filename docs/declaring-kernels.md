# Declaring kernels

A kernel that is not in [the catalogue](kernels.md) enters a plan in one of three ways:

- **`oc.Kernel`** declares it by its singular points: a sum of terms, each a smooth coefficient times power and log
  factors at points. The plan corrects every declared point to the order of the plan.
- **`oc.kernels.Fitted`** takes a smooth function of one variable, such as a function from SciPy, times declared
  factors, and fits it when the plan is made.
- **`oc.kernels.Sampled`** takes the values of a kernel at the offsets of one grid, such as the result of another plan.

## Terms and factors

A declared kernel is a sum of terms,

$$
K(y, r) = \sum_i c_i(y, r) \prod_j F_{ij}(y, r),
$$

with smooth coefficients $c_i$ and factors $F_{ij}$ that are singular at one point each:

- `oc.Term(coefficient, *factors, support=None)` is a term. The coefficient is a number or a vectorized callable
  `c(y, r)` that broadcasts its arguments.
- `oc.power(alpha, at, *, odd=False, logs=0)` is the factor $|r - \sigma|^\alpha \log^\ell |r - \sigma|$, with $\ell$
  the number `logs`. With `odd=True` it takes the sign of $r - \sigma$ too: $\alpha = -1$ then gives a principal value,
  and $\alpha = 0$ a jump.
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
is real on the real axis, so one factor declares the pair of points $\sigma$ and $\bar\sigma$. The log factor means
$\frac{1}{2} \log\left((r - \sigma)(r - \bar\sigma)\right)$, and an odd factor needs a real point. The Lorentzian
$\frac{a}{\pi} \frac{1}{(y - r)^2 + a^2}$ is the factor $|r - (y + ia)|^{-2}$, and its transform of $e^{-r^2}$ over the
line is the Voigt profile $\operatorname{Re} w(y + ia)$, with the Faddeeva function $w$:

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

It prints a largest error of $4.4 \times 10^{-16}$. The poles $y \pm ia$ lie 8 steps from the real axis. The plan takes
a few seconds, most of it for the weights at the complex points, whose moments depend on $a/h$.

## Support, value and flags

`oc.Kernel(*terms, value=None, support="all", difference=False, homogeneous=None)` takes the terms and four options:

- `support` is `"all"`, `"r > y"` or `"r < y"`, and cuts the kernel off at $r = y$. A term's own `support` overrides the
  kernel's for that term.
- `difference=True` declares $K(y, r) = \kappa(y - r)$, and `homogeneous=q` declares
  $K(\lambda y, \lambda r) = \lambda^q K(y, r)$. The plan checks both on sample points. A difference kernel has the same
  corrections at every output of a Uniform grid, and a homogeneous one on a Log grid, so the plan computes them once
  there, and the FMM shares its operators the same way.
- `value` is the whole kernel, a vectorized callable `value(y, r)`. The trapezoidal sum then takes `value`, and the
  corrections take the terms one by one at the sites that hold a point of the kernel, and `value` at the others. Pass it
  when the terms add up to the kernel only near their points, or when they cancel.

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
4. **Smooth coefficients.** A coefficient is smooth over the stencils of the sites where its term is corrected. The
   stencils reach a few nodes past the support boundary, so continue the coefficient smoothly past $r = y$. A
   coefficient with singular points of its own declares them as factors.
5. **Kinks.** Declare a kink as a factor with $\alpha = 1$, as above. Where the split puts singular points into the
   parts, declare pieces with their own support instead: $r_<^l / r_>^{l + 1}$ is the term $y^l r^{-l-1}$ on $r > y$
   plus the term $r^l y^{-l-1}$ on $r < y$, since both parts of a split would have a pole at $r = 0$. When the parts
   grow apart and cancel, as $\cosh$ and $\sinh$ do, pass `value` too.

The plan raises where it can tell that a declaration is wrong: a kernel that is not finite at a node away from its
declared points, points that meet where their exponents add up to a divergence, or a coefficient that is not finite past
the support. [example101](examples/example101.md) plans a declaration with each of these errors. The FMM reads the
kernel of the far pairs at its interpolation nodes only, so `backend="dense"` checks a declaration at every pair. A
missed point that leaves the kernel finite shows in the error estimate instead: $e^{-2 |y - r|}$ declared as one smooth
term, without its kink, gives the median order 2.0 in `estimate_error` on the grid above, where the declaration with the
kink gives 8.0 ([backends and accuracy](backends-and-accuracy.md)).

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

The plan fits $s$ when it is made, by piecewise Chebyshev polynomials over the offsets that the grid can reach, to the
relative tolerance `tol`. `execute` never calls `smooth`; each new plan, the coarser plans of `estimate_error`
included, fits it again. Any vectorized callable works, such as a function from SciPy
or a NumPy Chebyshev series. The Airy function as a kernel, $K(y, r) = \operatorname{Ai}(y - r)$, takes $e^{-r^2}$ to
$\sqrt{\pi}\, e^{y/4 + 1/96} \operatorname{Ai}(y + 1/16)$:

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
- The plan raises where the fit fails: a panel that does not converge at 1/1024 of the smallest step, values that are
  complex or not finite, or more than $10^6$ panels. Noise past `tol` relative to the values of $s$ reads as roughness,
  so a black box with an absolute error fails where $s$ decays ([example102](examples/example102.md)).

## Sampled kernels

`oc.kernels.Sampled(values, *, difference=None, homogeneous=None, parity=None, support="all", form=None, grid=None)`
takes the kernel from its values at the offsets of one grid. A difference kernel, the default, plans on a Uniform grid, and a
homogeneous one, `homogeneous=q`, on a Log grid:

| kernel | grid | `values[m]` | $m$ |
|---|---|---|---|
| difference | Uniform | $\kappa\left((m - (n - 1) + \theta) h\right)$ | $0, \dots, 2n - 2$ |
| difference, `parity="even"` or `"odd"` | Uniform | $\kappa\left((m + \theta) h\right)$ | $0, \dots, n - 1$ |
| homogeneous | Log | $K\left(1, e^{(m - (n - 1) - \theta) h}\right)$ | $0, \dots, 2n - 2$ |

Here $\theta$ is the output shift, and the values cover every offset $y_i - r_j$, or every ratio $r_j / y_i$, of the
plan. `parity` declares $\kappa(-x) = \pm \kappa(x)$, which needs $\theta = 0$ or $1/2$. With data that is even or odd,
the nodes span the full line, and the values cover its offsets too. A wrong count raises a `ValueError` that names the
count and the offsets that the plan needs. A one-sided support, `"r > y"` or `"r < y"`, takes values that continue the
kernel smoothly past $r = y$. Without `grid`, the values belong to one grid, so a Sampled kernel serves the plans on that grid only.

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

It prints a largest difference of 0 or about $4 \times 10^{-16}$: the two plans hold the same $T$ and $C$, and the
compiled core, which plans the declaration, sums them in another order than NumPy. The Hilbert kernel $1/(\pi x)$ in
the same way takes `parity="odd"`, the form `oc.Form(oc.power(-1, at=0, odd=True))` and the values $1/\pi$.

- **Extra families.** The result of another plan can carry terms such as $x^2 \log |x|$ at $x = 0$, which its samples
  cannot show. The form declares them as extra families, `oc.Form(extra=[oc.power(2, at=0, logs=1)])`. For a difference
  kernel with support `"all"` and no factors, the plan splits the values into $g + \sum_i c_i F_i$ and fits the
  coefficients $c_i$ to up to 16 samples on each side of $x = 0$. It raises when the fit holds over less than $k + 2$
  steps, with $k$ the order. Noise or float32 rounding in the samples shortens that reach, and more so on finer grids.
  Where a family is infinite at $x = 0$, the plan reads no sample there, and any finite value stands in. The plan
  corrects the families at $r = y$ like the families of data instead where the data has factors, where the order is
  above 14, where the families have more than two members in all, as `power(0.5, at=0, logs=2)` has three, where a side
  has too few samples for the fit, and for other Sampled kernels. [example201](examples/example201.md) convolves the
  projection of $e^{-r}$, the result of an Abel transform with the family $y^2 \log y$, this way.
- **Between the samples.** The FMM reads the kernel between the samples. It interpolates them with polynomials of degree
  16, of the values or of their logarithm, and where the polynomials miss `eps` it warns and sums those pairs directly,
  which takes more time and memory. Where the kernel is smooth, samples on a finer grid avoid that. Noise in the
  samples, float32 rounding or a kink keep the polynomials from holding them.

### Samples on a grid of their own

With `grid=W`, the values are the kernel at the nodes $x_k$ of W, for a difference kernel (`difference=True`), at
$x \ge 0$ only under parity. The plan then takes any data grid and solves no weights: it integrates the product of the
interpolated kernel and the interpolated data on the data grid, the trapezoid in $t$ with windows of tanh-sinh pieces
at $r = y$, at $r = 0$ and at the grid ends. The projection $2|x| K_1(|x|)$ of $e^{-r}$, sampled on an Atomic grid and
convolved with itself on a Sinh grid:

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
route: product (spec M8)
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
- **Families.** The form declares the families of the kernel at $x = 0$, and the data form those of the data at
  $r = 0$. On the grids whose map is linear at $r = 0$ the data need them. On Log and DoubleExp grids they need none
  where the data integrate to below `eps` below the first node, as $r^2 \log r$ does, and on every grid a power
  $r^\alpha$ with $\alpha < 0$ takes a factor ([ends on the product route](grids.md#ends-on-the-product-route)).
  The plan checks the samples: at the midpoints of W it compares their interpolant of degree 9 with one of degree 11
  and warns, with the point, where the two differ by more than `eps` times the largest sample. Without the family in the kernel form, the plan above warns near
  $x = 0.007$ and misses by $2.4 \times 10^{-8}$. Without the family in the data form, nothing warns and it misses as
  much; `estimate_error` shows it by its order 3 ([example107](examples/example107.md)). A W that starts past
  $x = 0$ takes the kernel below its first node as 0 where its first 16 samples lie below `eps` times the largest.
  Elsewhere it takes, of fits on 16 or more nodes from W's first nodes to those up to about $3 x_1$ under parity and
  $9 x_1$ without, the one whose error estimate from the fits two and four degrees lower is least, and the plan warns
  where that estimate passes `eps`.
- **eps.** Pass the `eps` that the samples hold on the steps of W. At the default, $10 \epsilon_{\text{mach}}$, the
  check warns even for samples exact to rounding where the interpolant on the steps of W holds them to less: for the
  projection above it passes from $10^{-12}$ on the Sinh and Atomic grids of [example203](examples/example203.md),
  from $10^{-10}$ on its Uniform grid with steps $1/16$, and at the default on its Log and DoubleExp grids.
- **Planner.** The compiled core makes the plan on every built-in grid, and the Python planner on a `Mapped` grid;
  `summary()` names which and why. The backends are those of other plans
  ([backends and accuracy](backends-and-accuracy.md)).
