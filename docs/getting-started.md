# Getting started

## Install

```bash
pip install openconv
```

openConv needs Python 3.14 on Linux or macOS; the free-threaded build 3.14t works too. pip installs a wheel on Linux
x86_64 and on macOS 15 or later on arm64, together with NumPy, SciPy, mpmath and platformdirs. On other systems pip
builds openConv from source. That build needs GCC or Clang and the headers of GMP, MPFR and FLINT 3.0 or later:

| system | install first |
|---|---|
| Debian 13, Ubuntu 24.04 | `apt install libgmp-dev libmpfr-dev libflint-dev` |
| Fedora | `dnf install gmp-devel mpfr-devel flint-devel` |
| macOS | `brew install gmp mpfr flint` |

On macOS, also tell the compiler where Homebrew keeps the headers and libraries:

```bash
export CPATH=$(brew --prefix)/include LIBRARY_PATH=$(brew --prefix)/lib
```

## A first transform

The Abel transform

$$
g(y) = \int_y^\infty \frac{2r\, f(r)}{\sqrt{r^2 - y^2}}\, \mathrm{d}r
$$

of $f(r) = e^{-r^2}$ is $\sqrt{\pi}\, e^{-y^2}$. Its kernel is a built-in. A Log grid puts its nodes at
$r_j = r_0 e^{jh}$ for $j = 0, \dots, n - 1$, so it holds the data from near $r = 0$ to far out with few nodes. The grid
below has 289 nodes from $r = 0.001$ to $0.001\, e^{288/32} = 8.1$:

```python
import numpy as np

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)  # from r = 0.001 to 8.1
abel = oc.Conv(oc.kernels.abel(), grid)
f = np.exp(-(grid.r**2))
g = abel.execute(f)

reference = np.sqrt(np.pi) * np.exp(-(abel.y**2))
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of about $10^{-9}$.

The two calls do the work:

1. `oc.Conv(kernel, grid)` makes a plan. The plan holds the weights of the trapezoidal sum over the nodes, plus
   correction weights near the points where the kernel is singular, here $r = y$, and near the two grid ends.
2. `abel.execute(f)` takes the samples of $f$ at the nodes `grid.r` and returns $g$ at the outputs `abel.y`, here the
   nodes themselves.

Make the plan once and execute it on any number of data sets: `execute` reuses everything that the plan computed.
Samples of shape `(n, m)` transform `m` data sets in one call.

The `order` of the plan, 6 by default, sets how fast the error falls as the step $h$ shrinks. Here the error falls like
$h^{6.5}$, so each halving of $h$ divides it by about 90. A higher order, up to 19, makes the error fall faster
([order and eps](backends-and-accuracy.md#order-and-eps)). The [kernel catalogue](kernels.md) gives the grid that suits
each built-in kernel.

## What the plan did

`summary()` reports how the plan computes the sum:

```python
print(abel.summary())
```

Among its lines are these:

```text
T: dense, a 289 x 289 matrix, 668 kB
C: 3,423 entries, 57.6 kB
meeting points, where the result can carry the terms |y - y*|^e:
  y* = 8.10308: kernel point y, grid end 8.10308, support r > y; e = 1/2, 3/2, 5/2, 7/2, 9/2, 11/2; warning: no family declared
```

The plan computes $g = T f + C f$. $T$ is the trapezoidal sum over all nodes, here a dense matrix, and $C$ holds the
correction weights near the singular points and the grid ends. On large grids a fast method takes the place of the dense
$T$ ([backends and accuracy](backends-and-accuracy.md)). The other lines give the time of each part of the plan and
where the weights came from.

The meeting points tell where the result $g$ itself can turn singular. The grid stops at $r = 8.1$, and the singular
point $r = y$ of the kernel meets that end at $y = 8.1$. So $g$ can carry the terms $(8.1 - y)^{1/2}$,
$(8.1 - y)^{3/2}$ and so on there. A plan that takes this $g$ as its data must know these terms
([forms and chains](forms-and-chains.md)).

## How accurate the result is

`estimate_error(f)` reruns the transform on every second and every fourth node and returns, for every fourth output, an
estimate of the error and the order that the three grids show. It needs $n - 1$ divisible by 4, as 289 nodes have:

```python
estimate = abel.estimate_error(f)
print(f"largest estimate {estimate.error.max():.1e}, median order {np.nanmedian(estimate.order):.1f}")
```

It prints the largest estimate $1.4 \times 10^{-9}$ and the median order 6.8, close to the 6.5 to 7 that a plan of order
6 gives here. Where the estimate is too large:

- halve the step $h$, with $2n - 1$ nodes over the same range;
- raise the `order`;
- where the order that the grids show lies well below that of the plan, look for a singular point of the data that the
  plan does not know about, and name it in a form (next section).

[Backends and accuracy](backends-and-accuracy.md#the-error-estimate) says how far the estimate holds.

## Singular data

The plan corrects the singular points of its kernel by itself, but it takes the data as smooth. Where the data carry a
known singular factor, such as $\sqrt{r}$ at $r = 0$, name that factor in a form. With
`data=oc.Form(oc.power(0.5, at=0))`, the plan builds $\sqrt{r}$ into its weights, and `execute` takes the samples of
the smooth rest $f(r) / \sqrt{r}$. The running integral of $\sqrt{r}\, e^{-r}$
from 0 to $y$ is $\gamma(3/2, y)$, the lower incomplete gamma function:

```python
from scipy.special import gamma, gammainc

grid = oc.grids.Uniform(h=1 / 16, n=257)  # from r = 0 to 16
running = oc.Conv(oc.kernels.running_integral(), grid, data=oc.Form(oc.power(0.5, at=0)))
g = running.execute(np.exp(-grid.r))  # the samples of f / sqrt(r)

reference = gamma(1.5) * gammainc(1.5, running.y)
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of $7.3 \times 10^{-12}$. The same plan without the form, on the samples of
$\sqrt{r}\, e^{-r}$, misses by $1.2 \times 10^{-3}$. A result form does the same for the result: it divides a known
singular factor out of $g$, so that `execute` returns smooth samples that the next plan can take as its data.
[Forms and chains](forms-and-chains.md) shows both.

## Outputs between the nodes

The Hilbert transform

$$
g(y) = \frac{1}{\pi} \, \mathrm{p.v.} \int_0^3 \frac{f(r)}{y - r}\, \mathrm{d}r
$$

is a principal value, which needs nodes on both sides of $y$. The outputs can sit a fixed fraction of a step past the
nodes, here half a step, at $y = h/2, 3h/2, \dots$. The integral still runs over $[0, 3]$:

```python
from scipy.special import expi

grid = oc.grids.Uniform(h=1 / 32, n=97)  # from r = 0 to 3
hilbert = oc.Conv(oc.kernels.hilbert(), grid, output_shift=0.5)
g = hilbert.execute(np.exp(grid.r))

y = hilbert.y
reference = -np.exp(y) / np.pi * (expi(3 - y) - expi(-y))
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of about $10^{-10}$. The last output lies half a step past the grid end. With `output_shift=0`
the first output sits on the grid end $r = 0$, where the principal value has nodes on one side only, and the plan raises
a `ValueError` that names the output and suggests `output_shift=0.5`.

## Next steps

- [Grids](grids.md) shows the grids, how to size them, the outputs, and data that are even or odd about $r = 0$.
- [The kernel catalogue](kernels.md) lists the 20 built-in kernels and the grids each one supports.
- [Forms and chains](forms-and-chains.md) shows how a plan takes data and returns results that are singular at known
  points, so that the result of one plan is the data of the next.
- [Backends and accuracy](backends-and-accuracy.md) shows how the order and the accuracy goal set the error, how to
  estimate the error of a result, and when a fast method takes the place of the dense sum.
- [Declaring kernels](declaring-kernels.md) shows how to declare a kernel of your own by its singular points, fit one
  from a function, or take one from its samples.
- [The math](math.md) derives the corrections and their weights.
- [The examples](examples/index.md) show each kernel and each of these tasks in a script with its plot.
- [The API reference](reference/api.md) lists the signatures, the defaults and the errors.
