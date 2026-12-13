# Forms and chains

A plan corrects the singular points of its kernel by itself. A singular point of the data or of the result it knows only
from a form. A form names the singular factors, for example $\sqrt{r}$ at $r = 0$ in `oc.Form(oc.power(0.5, at=0))`:

- With `data=form`, `execute` takes the samples of the smooth rest $f(r) / \sqrt{r}$, and the plan builds $\sqrt{r}$
  into its weights.
- With `result=form`, `execute` returns the samples of $g(y) / R(y)$, which stay smooth where $g$ is singular or varies
  over many orders of magnitude.

`oc.power(alpha, at=a)` is the factor $|r - a|^{\alpha}$ and `oc.log(at=a)` the factor $\log |r - a|$, at a constant
real or complex point $a$. In general a form describes a function as

$$
f(r) = S(r) \Big[ f_0(r) + \sum_e R_e(r)\, f_e(r) \Big],
$$

with smooth $f_0$ and $f_e$. $S$ is the product of the factors of the form, and the extra families $R_e$ are single
factors, listed in `extra`: parts of the function that are singular in a way the factors do not cover. A form holds no
grid, so one form serves any grid.

| part of the form | use it for | as `data`, `execute` takes | as `result`, `execute` returns |
|---|---|---|---|
| factors, `oc.Form(oc.power(0.5, at=0))` | a singular factor of the whole function, as in $\sqrt{r}\, e^{-r}$ | $f / S$ | $g / R$ |
| extra families, `oc.Form(extra=[oc.power(1.5, at=0)])` | a singular part added to a smooth one, as in $e^{-r} + r^{3/2} \cos r$ | $f$ | $g$ |

An extra family multiplies a smooth function, so one family covers a whole ladder of exponents: `power(1.5, at=0)`
covers $r^{3/2}, r^{5/2}, r^{7/2}, \dots$. Declare the lowest exponent only.

The first plan for a form computes the weights that the package does not ship and keeps them in [the
cache](backends-and-accuracy.md#the-cache), in under a second for each plan on this page. A data point that meets a
kernel point that moves with the output, such as $r = y$, takes longer: a plan of `abel()` or `hilbert()` on 161 nodes
with a data point at $r = 2$ takes 1.6 to 3.5 s.

## Data forms

With `data=form`, `execute` takes the samples of $f / S$. The plan adds $S$ to every term of the kernel, so it corrects
the points of $S$ where they meet the points of the kernel and the grid ends, as it corrects the kernel's own. An extra
family stays in the samples as one part of a sum. Near its point the plan uses weights that hold the smooth part and
the family at once.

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

With `result=form`, `execute` returns the samples of $g / R$, where $R$ is the product of the factors of the form. So
a result that is infinite or zero at a point, or one that varies over many orders of magnitude, comes back as smooth
samples. The extra families of a result form change no number: they declare terms that the result carries, for
`summary()` and for a next plan in [a chain](#chains).

The field of a hydrogen atom in its ground state is $h(r) / r^2$, where $h = e^{-2r} (1 + 2r + 2r^2)$ is the charge
within $r$: the nucleus and the part of the electron cloud inside $r$. Across a straight line at the distance $y$ from
the nucleus, the component of the field, summed along the line, is $y\, g(y)$ with

$$
g(y) = \int_y^\infty \frac{2}{\sqrt{r^2 - y^2}}\, \frac{h(r)}{r^2}\, \mathrm{d}r,
$$

which grows like $2 h(0) / y^2$ as $y \to 0$. With the data form $r^{-2}$, `execute` takes $h$. With the result form
$y^{-2}$, it returns $H = y^2 g$, which is finite. The result carries the family $y^4 \log y$ at $y = 0$, and the
result form declares it for a next plan:

```python
from scipy.special import k0, k1

grid = oc.grids.Uniform(h=1 / 16, n=321)  # from r = 0 to 20
field = oc.Conv(
    oc.Kernel(oc.Term(2.0, oc.power(-0.5, at=lambda y: y), oc.power(-0.5, at=lambda y: -y)), support="r > y"),
    grid,
    order=10,
    data=oc.Form(oc.power(-2, at=0)),  # execute takes h, where the field is h / r^2
    result=oc.Form(oc.power(-2, at=0), extra=[oc.power(4, at=0, logs=1)]),  # it returns H = y^2 g
)
H = field.execute(np.exp(-2 * grid.r) * (1 + 2 * grid.r + 2 * grid.r**2))

x = 2 * field.y[1:]
reference = np.concatenate([[2.0], 2 * x * k1(x) + x**2 * k0(x)])  # with x = 2y, and H(0) = 2 h(0) = 2
print(f"largest error {np.abs(H - reference).max():.1e}, H(0) = {H[0]}")
```

It prints a largest error of $2.5 \times 10^{-11}$ and $H(0) = 2.0$. At $y = 0$, where $R = y^{-2}$ is infinite, the
plan computes the limit of $g / R$ as $y \to 0$ instead of dividing, and returns $H(0) = 2 h(0)$ exactly. At the default
order 6 the plan misses by $1.3 \times 10^{-7}$ on this grid, and `order=10` makes the error fall faster with the step
([order and eps](backends-and-accuracy.md#order-and-eps)). This plan is openAbel's modified forward transform, its mode
$-2$, and [example202](examples/example202.md) plots the two against each other.

The plan raises a `ValueError` where a result form cannot hold, for example:

- where $R$ is zero at an output, with a hint to the output shift that moves the outputs off the point;
- where the result grows faster than $R$ toward one of its points;
- where the limits of $g / R$ from below and above an output differ.

[The API reference](reference/api.md#openconvform) lists the other cases.

## Meeting points

Results turn singular where declared points meet as $y$ varies. The running integral of $\sqrt{r}$ from 0 to $y$ is
$\frac{2}{3} y^{3/2}$: the moving end $r = y$ of the integral meets the point $r = 0$ of the data at $y = 0$, and the
result carries $y^{3/2}$ there. Points meet in four ways: kernel points with data points, kernel points with each other,
points with grid ends or the support boundary, and complex points with the real axis. The exponents of the result
follow from those of the points that meet ([the math](math.md#singular-data-and-results)), and `summary()` lists them:
the meeting points within a step of the outputs, the points that meet at each, the exponents $e$ of the terms
$|y - y_*|^e$ that the result can carry there, and the families that the result form declares. The summary of the first
plan above

```python
print(first.summary())
```

has the lines

```text
meeting points, where the result can carry the terms |y - y*|^e:
  y* = 0: data point 0, grid end 0, support r < y; e = 3/2, 5/2, 7/2, 9/2, 11/2, 13/2; declared 3/2
```

It declares $3/2$ only, since that family covers the whole ladder. The summary of the hydrogen plan

```python
print(field.summary())
```

has the lines

```text
meeting points, where the result can carry the terms |y - y*|^e:
  y* = 0: kernel points y and -y, data point 0, support r > y; e = 0, 1, 2 log, 3 log, 4 log, 5 log, 6 log, 7 log, 8 log, 9 log; declared 4 log
  y* = 20: kernel point y, grid end 20, support r > y; e = 1/2, 3/2, 5/2, 7/2, 9/2, 11/2, 13/2, 15/2, 17/2, 19/2; warning: no family declared
```

The list is a superset, since terms can cancel. In $H$ the terms $y^2 \log y$ cancel, and $y^4 \log y$ is the first
singular term at 0, so its result form declares that family only. A meeting point where the result form declares no
family is flagged with `warning: no family declared`, in the text of the summary and not as a `UserWarning`, since the
result is right either way. Only a next plan that takes the result as its data needs the family. A family at a complex
meeting point is a factor at a complex point: the Abel transform of $1 / (1 + r^2)$ is
$\pi / \sqrt{y^2 + 1} = \pi\, |y - i|^{-1}$, declared as `power(-1, at=1j)`.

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

A plan returns samples and passes the families on as declarations. It does not split a result into its smooth and
singular parts, which would cost accuracy ([the math](math.md#singular-data-and-results)).
[example201](examples/example201.md) chains four plans, with a Sampled kernel between them, for the self-convolution of
$e^{-r}$ in the plane. [example203](examples/example203.md) chains two Abel transforms and a convolution on each of the
five grids, with a kernel from samples on a grid of its own, and [example107](examples/example107.md) shows that kernel
alone.
