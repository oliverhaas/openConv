# openConv

[![CI](https://github.com/oliverhaas/openConv/actions/workflows/ci.yml/badge.svg)](https://github.com/oliverhaas/openConv/actions/workflows/ci.yml)

One-dimensional integral transforms of sampled data with singular kernels: trapezoidal sums with end corrections of
arbitrary order.

openConv computes

$$
g(y) = \int_a^b K(y, r) f(r) \mathrm{d}r
$$

from the samples of $f$ on a grid, for kernels with singular points, kinks, jumps or principal values at known points. A
plan corrects the trapezoidal sum near each singular point of the kernel and of the data and at the grid ends, at an
order up to 19, and a fast multipole method applies the sum in $O(n)$ time.

- **20 built-in kernels**: among them the Gaussian, the Lorentzian, the Hilbert, Abel and Stieltjes transforms, the
  Riesz and Riemann-Liouville fractional integrals, the Kramers-Kronig relations, multipole kernels and the thin disc.
  The moments of their corrections that depend on no parameter ship with the package for their natural grids.
- **Kernels of your own**: declared by their singular points, fitted from a smooth function such as one from SciPy, or
  taken from their samples.
- **Grids**: Uniform, Log, Sinh and Atomic grids and maps of your own, outputs between the nodes, and data that are even
  or odd about $r = 0$.
- **Singular data and results**: declared forms, so that the result of one plan is the data of the next.
- **Accuracy**: a dense backend, a fast multipole method that keeps each output within about ten times its accuracy
  goal, and an error estimate from the same transform on coarser grids.

## Quick start

openConv needs Python 3.14 on Linux or macOS; the free-threaded build 3.14t works too. pip installs a wheel on Linux
x86_64 and on macOS 15 or later on arm64, and elsewhere builds the package from the sdist, which needs GCC or Clang and
the headers of GMP, MPFR and FLINT 3.0 or later: `libgmp-dev libmpfr-dev libflint-dev` on Debian 13 and Ubuntu 24.04,
`gmp-devel mpfr-devel flint-devel` on Fedora, and on macOS `brew install gmp mpfr flint` with
`export CPATH=$(brew --prefix)/include LIBRARY_PATH=$(brew --prefix)/lib`, as the compiler does not search the folders
of Homebrew on arm64. It installs NumPy, SciPy, mpmath and platformdirs with it.

```bash
pip install openconv
```

The Abel transform of $e^{-r^2}$ is $\sqrt{\pi} e^{-y^2}$:

```python
import numpy as np

import openconv as oc

grid = oc.grids.Log(r0=1e-3, h=1 / 32, n=289)  # from r = 0.001 to 8.1
abel = oc.Conv(oc.kernels.abel(), grid)
g = abel.execute(np.exp(-(grid.r**2)))

reference = np.sqrt(np.pi) * np.exp(-(abel.y**2))
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of about $10^{-9}$. The [documentation](https://oliverhaas.github.io/openConv/) starts with
[getting started](https://oliverhaas.github.io/openConv/latest/getting-started/) and has a script with its plot for each
kernel and each task in the [examples](https://oliverhaas.github.io/openConv/latest/examples/).

## Development

A checkout builds the compiled modules in `uv sync`, which needs the GMP, MPFR and FLINT headers of the quick start:

```bash
git clone https://github.com/oliverhaas/openConv
cd openConv
uv sync
uv run pytest              # the tests marked slow are skipped, uv run pytest -m "" runs them too
uv run pre-commit install  # ruff and the other hooks on commit, ty on push
uv run mkdocs serve        # the documentation at http://127.0.0.1:8000
```

The workers of a test run share one empty cache folder for the moments and weights that the package does not ship. With
`OPENCONV_TEST_CACHE` set to a folder, a run keeps them there and later runs read them, which takes minutes off a run.
After a change to the moments or the weights, start from an empty folder.

The design is in the [core design
spec](https://github.com/oliverhaas/openConv/blob/master/docs/superpowers/specs/2026-09-28-openconv-core-design.md). The
2020 code is in the git history at [commit 0d44c57](https://github.com/oliverhaas/openConv/tree/0d44c57).

## Copyright and license

Copyright 2016-2026 Oliver Sebastian Haas.

openConv is published under the GNU GPL version 3 or later
([LICENSE](https://github.com/oliverhaas/openConv/blob/master/LICENSE)).
