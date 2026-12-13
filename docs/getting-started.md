# Getting started

## Install

openConv needs Python 3.14 on Linux or macOS; the free-threaded build 3.14t works too. pip installs a wheel on Linux
x86_64 and on macOS 15 or later on arm64, and elsewhere builds the package from the sdist, which needs GCC or Clang and
the headers of GMP, MPFR and FLINT 3.0 or later: `libgmp-dev libmpfr-dev libflint-dev` on Debian 13 and Ubuntu 24.04,
`gmp-devel mpfr-devel flint-devel` on Fedora, and on macOS `brew install gmp mpfr flint` with
`export CPATH=$(brew --prefix)/include LIBRARY_PATH=$(brew --prefix)/lib`, as the compiler does not search the folders
of Homebrew on arm64. It installs NumPy, SciPy, mpmath and platformdirs with it.

```bash
pip install openconv
```

A checkout of the repository installs the package with the tools for the tests, the examples and the docs. It
builds the compiled modules, so it needs the GMP, MPFR and FLINT headers as well:

```bash
git clone https://github.com/oliverhaas/openConv
cd openConv
uv sync
uv run pytest -n 4
```

`-n 4` runs the tests on 4 cores; each worker takes up to about 1 GB of memory.

## A first transform

The Abel transform

$$
g(y) = \int_y^\infty \frac{2r\, f(r)}{\sqrt{r^2 - y^2}}\, \mathrm{d}r
$$

of $f(r) = e^{-r^2}$ is $\sqrt{\pi}\, e^{-y^2}$. Its kernel is a built-in, and a Log grid holds the data from near
$r = 0$ to far out with few nodes:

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

It prints a largest error of about $10^{-9}$, and each halving of the step $h$ divides it by about 90, as the order 6.5
of the corrections at the point $r = y$ predicts. `oc.Conv` makes the plan: it takes the kernel and the grid, computes
the weights that correct the trapezoidal sum near the singular points of the kernel and near the grid ends, and keeps
them. `execute` applies the plan to the samples at the nodes `grid.r` and returns the result at the outputs `abel.y`,
here the nodes themselves. One plan serves any number of data sets, each at the cost of a matrix product, and samples of
shape `(n, m)` transform `m` data sets in one call.

## What the plan did

`summary()` reports the backend, the memory, the sites of the corrections and where their moments came from, the points
where the result can turn singular, and the time that each part of the plan took:

```python
print(abel.summary())
```

The line of the meeting points says that the result can carry the terms $(8.1 - y)^{1/2}$, $(8.1 - y)^{3/2}$ and so on
near the grid end, where the point $r = y$ of the kernel meets it. A plan that takes this result as its data declares
them ([forms and chains](forms-and-chains.md)).

`estimate_error(f)` reruns the transform on every second and every fourth node and returns, for every fourth output, an
estimate of the error and the order that the three grids show:

```python
estimate = abel.estimate_error(f)
print(f"largest estimate {estimate.error.max():.1e}, median order {np.nanmedian(estimate.order):.1f}")
```

It prints the largest estimate $1.4 \times 10^{-9}$ and the median order 6.8. An order well below the order of the plan,
6 by default, points to a singular point of the kernel or of the data that the plan does not know of. [Backends and
accuracy](backends-and-accuracy.md) says how far the estimate holds.

## Singular data

The plan corrects the singular points of its kernel by itself. Singular points of the data, such as $\sqrt{r}$ at
$r = 0$, it knows only from a form: with `data=oc.Form(oc.power(0.5, at=0))`, `execute` takes the samples of the smooth
rest $f(r) / \sqrt{r}$, and the plan builds $\sqrt{r}$ into its weights. The running integral of $\sqrt{r}\, e^{-r}$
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
$\sqrt{r}\, e^{-r}$, misses by $1.2 \times 10^{-3}$. A result form returns a result that is singular at a known point as
smooth samples, so that it can be the data of the next plan. [Forms and chains](forms-and-chains.md) shows both.

## Outputs between the nodes

The Hilbert transform

$$
g(y) = \frac{1}{\pi} \, \mathrm{p.v.} \int_0^3 \frac{f(r)}{y - r}\, \mathrm{d}r
$$

is a principal value, which needs nodes on both sides of $y$. The outputs can sit a fixed fraction of a step past the
nodes, here half a step:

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

- [The kernel catalogue](kernels.md) lists the 20 built-in kernels and the grids each one supports.
- [Grids](grids.md) shows the grids, the outputs and the data that are even or odd about $r = 0$.
- [Declaring kernels](declaring-kernels.md) shows how to declare a kernel of your own by its singular points, fit one
  from a function, or take one from its samples.
- [Forms and chains](forms-and-chains.md) shows how a plan takes data and returns results that are singular at known
  points, so that the result of one plan is the data of the next.
- [Backends and accuracy](backends-and-accuracy.md) compares the backends and shows how the order and the accuracy goal
  set the error.
- [The math](math.md) derives the corrections and their weights.
- [The examples](examples/index.md) show each kernel and each of these tasks in a script with its plot.
- [The API reference](reference/api.md) lists the signatures, the defaults and the errors.
