# Forms and chains

A plan corrects the singular points of its kernel. Data and results with singular points of their own declare them with
a form, `oc.Form(*factors, extra=())`, which describes a function as

$$
f(r) = S(r) \Big[ f_0(r) + \sum_e R_e(r)\, f_e(r) \Big],
$$

with smooth $f_0$ and $f_e$. The factors $S$ are `power` and `log` factors at constant real or complex points, and the
extra families $R_e$ are single factors, listed in `extra`. A form holds no grid.

The plans on this page compute the moments of their corrections on their first run, for about half a minute each, and
keep them in [the cache](backends-and-accuracy.md#the-cache) for later runs. Where a point of the data meets a point of
the kernel that moves with the output, such as $r = y$, each output has a moment problem of its own, about 0.5
to 2.5 s each on the first run.

## Data forms

With `data=form`, `execute` takes the samples of $f / S$. The plan adds $S$ to every term of the kernel, so it corrects
the points of $S$ where they meet the points of the kernel and the grid ends, as it corrects the kernel's own. The
samples hold an extra family only as one part of a sum, so the plan corrects it with weights of their own, which hold
the smooth part and the family at once, at sites near its point.

The running integral of $\sqrt{r}\, e^{-r}$ from 0 to $y$ is $\gamma(3/2, y)$, the lower incomplete gamma function. The
factor $r^{1/2}$ goes into the data form:

```python
import numpy as np
from scipy.special import gamma, gammainc

import openconv as oc

grid = oc.grids.Uniform(h=1 / 16, n=257)  # from r = 0 to 16
family = oc.Form(extra=[oc.power(1.5, at=0)])
first = oc.Conv(oc.kernels.running_integral(), grid, data=oc.Form(oc.power(0.5, at=0)), result=family)
g = first.execute(np.exp(-grid.r))  # the samples of f / S, with S = r^(1/2)

reference = gamma(1.5) * gammainc(1.5, first.y)
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of $7.3 \times 10^{-12}$. The same plan without the data form, on the samples of
$\sqrt{r}\, e^{-r}$, misses by $1.2 \times 10^{-3}$: the square root at the grid end drops the order of the corrections
there from 7 to 1.5. The result form `family` changes no number here. It declares the family $y^{3/2}$ that the result
carries at $y = 0$, for the next plan in [a chain](#chains).

## Result forms

With `result=form`, `execute` returns the samples of $g / R$, where $R$ is the product of the factors of the form. The
coefficient of each term gains the factor $1 / R(y)$, so a result form returns a result that is infinite or zero at a
point, or one that varies over many orders of magnitude, as smooth samples.

openAbel's modified forward transform, its mode $-2$, is the kernel $2y / \sqrt{r^2 - y^2}$ on $r > y$, with the data
form $r^{-2}$ and the result form $y^{-1}$. The factor $y$ of the kernel goes into the result form, so the plan takes
the kernel $2 / \sqrt{r^2 - y^2}$ and the result form $y^{-2}$. The field of a hydrogen atom in its ground state is
$h / r^2$, where $h = e^{-2r} (1 + 2r + 2r^2)$ is the charge within $r$: the nucleus and the part of the electron cloud
inside $r$. The plan takes $h$ and returns $H$, $y$ times the field across a straight line at the distance $y$ from the
nucleus, summed along it:

```python
from scipy.special import k0, k1

grid = oc.grids.Uniform(h=1 / 16, n=321)  # from r = 0 to 20
mode = oc.Conv(
    oc.Kernel(oc.Term(2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)), support="r > y"),
    grid,
    order=10,
    data=oc.Form(oc.power(-2, at=0)),  # execute takes h, where the field is h / r^2
    result=oc.Form(oc.power(-2, at=0), extra=[oc.power(4, at=0, logs=1)]),  # it returns H, finite at y = 0
)
H = mode.execute(np.exp(-2 * grid.r) * (1 + 2 * grid.r + 2 * grid.r**2))

x = 2 * mode.y[1:]
reference = np.concatenate([[2.0], 2 * x * k1(x) + x**2 * k0(x)])  # with x = 2y, and H(0) = 2 h(0) = 2
print(f"largest error {np.abs(H - reference).max():.1e}, H(0) = {H[0]}")
```

It prints a largest error of $2.5 \times 10^{-11}$ and $H(0) = 2.0$. At $y = 0$ the result form is infinite, and the row
of that output is the limit of the rows as the output approaches 0, a limit row: it returns $H(0) = 2 h(0)$ exactly.
[example202](examples/example202.md) plots this plan against openAbel's mode $-2$.

The plan raises a `ValueError` where a result form cannot hold:

- where $R$ is zero at an output, where the plan does not take the limit of $g / R$, with a hint to the output shift
  that moves the outputs off the point;
- where the result grows faster than $R$ toward one of its points;
- where the limits of $g / R$ from below and above an output differ;
- where $R$ is zero or not finite at an output away from its points;
- where the slope in $y$ of a point is not finite at a limit row;
- where a limit row reads a coefficient of the kernel that is not finite.

Log factors of $R$ at an output, and limit rows whose integrals are principal values or carry logs, raise
`NotImplementedError`. So does a limit row that interpolates the data at nodes near an extra family of the data form.

## Meeting points

Results turn singular where declared points meet as $y$ varies. Near such a point $y_*$,

$$
g(y) = g_0(y) + |y - y_*|^{\gamma} \left(\log |y - y_*|\right)^p g_1(y), \qquad \gamma = 1 + \sum_i \alpha_i,
$$

where the sum runs over the exponents of the factors that meet, $g_0$ and $g_1$ are smooth, and $p$ counts the logs of
the factors that meet, with one more where $\gamma + m$, for $m = 0, 1, \dots$, equals a power in the series of $g_0$. A
complex point counts $\alpha / 2$, since its declaration stands for the conjugate pair. For the samples $g / R$, the
order $s$ of $1 / R$ at $y_*$ adds to $\gamma$, and where $s$ is not whole, $g_0 / R$ adds the terms
$|y - y_*|^{s + m}$. Points meet in four ways: kernel points with data points, kernel points with each other, points
with grid ends or the support boundary, and complex points with the real axis.

`summary()` lists the meeting points within a step of the outputs, the points that meet at each, and the exponents $e$
of the terms $|y - y_*|^e$ that the result can carry there, with the families that the result form declares. The
summary of the first plan above

```python
print(first.summary())
```

has the lines

```text
meeting points (spec 8), where the result can carry the terms |y - y*|^e:
  y* = 0: data point 0, grid end 0, support r < y; e = 3/2, 5/2, 7/2, 9/2, 11/2, 13/2; declared 3/2
```

and the summary of the mode $-2$ plan

```python
print(mode.summary())
```

has the lines

```text
meeting points (spec 8), where the result can carry the terms |y - y*|^e:
  y* = 0: kernel points y and -y, data point 0, support r > y; e = 0, 1, 2 log, 3 log, 4 log, 5 log, 6 log, 7 log, 8 log, 9 log; declared 4 log
  y* = 20: kernel point y, grid end 20, support r > y; e = 1/2, 3/2, 5/2, 7/2, 9/2, 11/2, 13/2, 15/2, 17/2, 19/2; warning: no family declared
```

The list is a superset, since terms can cancel. In $H$ the terms $y^2 \log y$ cancel, and $y^4 \log y$ is the first
singular term at 0, so its result form declares that family only. A meeting point where the result form declares no
family is flagged with `warning: no family declared`, in the text of the summary and not as a `UserWarning`, since the
result is right either way. Only a next plan that takes the result as its data needs the family. A complex meeting point
$y_*$ stands for the conjugate pair, and its family is declared like a data factor there, with the exponent $2\gamma$:
the Abel transform of $1 / (1 + r^2)$ is $\pi / \sqrt{y^2 + 1} = \pi\, |y - i|^{-1}$, declared as `power(-1, at=1j)`.

## Chains

The samples that a plan returns are the samples that the next plan takes when the next plan's data form is the previous
plan's result form and its grid is the previous `output_grid`. The running integral of the first plan's result is
$y\, \gamma(3/2, y) - \gamma(5/2, y)$:

```python
second = oc.Conv(oc.kernels.running_integral(), first.output_grid, data=family)
g2 = second.execute(g)

y = second.y
reference = y * gamma(1.5) * gammainc(1.5, y) - gamma(2.5) * gammainc(2.5, y)
print(f"largest error {np.abs(g2 - reference).max():.1e}")
```

It prints a largest error of $1.1 \times 10^{-10}$. Without the family in the data form, the second plan misses by
$7.6 \times 10^{-6}$.

A plan returns samples and passes the families on as declarations. It does not split a result into its parts $g_0$ and
$g_1$: the split holds only near $y_*$, and a polynomial for $g_1$ from $k$ nodes, extended over $L$ nodes, multiplies
the rounding errors by about $(2L)^k$. [example201](examples/example201.md) chains four plans, with a Sampled kernel
between them, for the self-convolution of $e^{-r}$ in the plane. [example203](examples/example203.md) chains two Abel
transforms and a convolution on each of the five grids, with a kernel from samples on a grid of its own, and
[example107](examples/example107.md) shows that kernel alone.
