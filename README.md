# openConv

[![CI](https://github.com/oliverhaas/openConv/actions/workflows/ci.yml/badge.svg)](https://github.com/oliverhaas/openConv/actions/workflows/ci.yml)

openConv computes integral transforms

$$
g(y) = \int_a^b K(y, r) f(r) \mathrm{d}r
$$

of a function $f$ that is known only at the nodes of a grid, for kernels $K$ that are singular, such as
$1/\sqrt{r^2 - y^2}$ in the Abel transform or $1/(y - r)$ in the Hilbert transform. Near such a point a plain sum over
the nodes converges slowly, often only as fast as the square root of the step. openConv adds correction weights near
each singular point and at the grid ends, so that the error falls with the 6th power of the step by default, or a
higher power up to the 19th. On large grids a fast multipole method or an H² matrix computes all outputs in a time that
grows about linearly with the number of nodes.

- **20 built-in kernels**, among them the Abel, Hilbert and Stieltjes transforms, the Kramers-Kronig relations,
  fractional integrals, the Gaussian and the Lorentzian.
- **Kernels of your own**, declared by their singular points, fitted from a smooth function, or taken from samples.
- **Grids** with equal steps or with steps that grow with $r$, and grids of your own; outputs on the nodes or between
  them.
- **Singular data**, such as $\sqrt{r}$ near $r = 0$: a form names the singular factor, and the plan builds it into its
  weights. The result of one transform can then be the data of the next.
- **An error estimate** from the same transform on coarser grids.

## Install

```bash
pip install openconv
```

openConv needs Python 3.14 on Linux or macOS. pip installs a ready-built wheel on Linux x86_64 and on macOS 15 or later
on arm64. Other systems build the package from source, which needs a C compiler and three math libraries
([getting started](https://oliverhaas.github.io/openConv/latest/getting-started/) lists them).

## Example

The Abel transform

$$
g(y) = \int_y^\infty \frac{2r\, f(r)}{\sqrt{r^2 - y^2}}\, \mathrm{d}r
$$

of $f(r) = e^{-r^2}$ is $\sqrt{\pi}\, e^{-y^2}$:

```python
import numpy as np

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)  # nodes from r = 0.001 to 8.1
abel = oc.Conv(oc.kernels.abel(), grid)  # the plan: kernel, grid and correction weights
g = abel.execute(np.exp(-(grid.r**2)))  # f at the nodes grid.r in, g at the outputs abel.y out

reference = np.sqrt(np.pi) * np.exp(-(abel.y**2))
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of about $10^{-9}$. One plan serves any number of data sets: `execute` reuses everything
that the plan computed.

## Documentation

The [documentation](https://oliverhaas.github.io/openConv/) starts with
[getting started](https://oliverhaas.github.io/openConv/latest/getting-started/). The
[examples](https://oliverhaas.github.io/openConv/latest/examples/) have a script with its plot for each kernel and each
task.

## Development

A checkout builds the compiled modules, so it needs the same libraries as a build from source:

```bash
git clone https://github.com/oliverhaas/openConv
cd openConv
uv sync
uv run pytest -n 4         # on 4 cores, up to about 1 GB of memory each; -m "" adds the slow tests
uv run pre-commit install  # ruff and the other hooks on commit, ty on push
uv run mkdocs serve        # the documentation at http://127.0.0.1:8000
```

With `OPENCONV_TEST_CACHE` set to a folder, test runs keep the weights that they compute there, and later runs read
them, which takes minutes off a run. After a change to the weights, start from an empty folder. The design is in the
[core design
spec](https://github.com/oliverhaas/openConv/blob/master/docs/superpowers/specs/2026-09-28-openconv-core-design.md).

## Copyright and license

Copyright 2016-2026 Oliver Sebastian Haas.

openConv is published under the GNU GPL version 3 or later
([LICENSE](https://github.com/oliverhaas/openConv/blob/master/LICENSE)).
