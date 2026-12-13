# Grids

A grid holds $n$ nodes. Each grid is uniform in a variable $t$, with nodes $t_j = t_0 + j h$, and puts them at the
points $r_j = \varphi(t_j)$ of a map $\varphi$. The data are the samples at `grid.r`. The corrections work in $t$,
where the steps are equal: the map moves the singular points of the kernel and of the data to $t$ and keeps their type,
so a power stays a power.

## The grids

| grid | nodes | use |
|---|---|---|
| `Uniform(h=0.01, n=1000, start=0.0)` | $r_j = \mathrm{start} + j h$ | difference kernels on an interval or a line |
| `Log(r0=1e-6, h=0.02, n=1500)` | $r_j = r_0 e^{j h}$ | homogeneous kernels, data over many decades |
| `Sinh(r0=0.01, h=0.02, n=800, t0=0.0)` | $r_j = r_0 \sinh(t_0 + j h)$ | steps of about $r_0 h$ near $r = 0$ and $r h$ far out, on a half line or a line |
| `Atomic(r0=0.01, h=0.02, n=800, t0=0.0)` | $r_j = r_0 (e^{t_0 + j h} - 1)$ | radial data from $r = 0$, with steps of about $r_0 h$ near it and $r h$ far out |
| `DoubleExp(r0=1.0, h=0.02, n=400, t0=-3.0)` | $r_j = r_0 \exp(t_j - e^{-t_j})$ | data from near $r = 0$ to far out: the steps shrink double exponentially towards $r = 0$, so the start needs no corrections |
| `Mapped(phi, dphi, inverse, h=0.01, n=1000, t0=0.0)` | $r_j = \varphi(t_0 + j h)$ | a map of your own |

A grid exposes `t`, `r`, `h`, `n` and its map `grid.map`, with `phi`, `dphi` and `inverse`. Grids are frozen
dataclasses, and `n` runs from 2 to $10^{11}$.

- **Log grids** have no $r = 0$, so an integral that starts at 0 misses $[0, r_0]$. Choose $r_0$ where that part of the
  integral is below the accuracy you need. Each decade of $r$ costs about $2.3/h$ nodes.
- **DoubleExp grids** have no $r = 0$ either, but their nodes crowd towards it double exponentially: from $t_0 = -3$ the
  first node lies at $9.4 \times 10^{-11} r_0$, so the part that a Log grid misses shrinks to $[0, \varphi(t_0)]$. Far
  out they step like a Log grid.
- **Sinh and Atomic grids** reach $r = 0$: `t0=0` puts the first node at $r = 0$, and `t0=h / 2` half a step past it in
  $t$. A Sinh grid with a negative `t0` spans a line with $r = 0$ in its middle. For a Uniform grid `start` is $t_0$, so
  `start=0` and `start=h / 2` do the same.
- **Natural grids.** Each built-in kernel supports some of these grids and warns on the others. For its natural grid the
  package ships the weights that depend on no parameter, so a first plan there is fast ([the kernel
  catalogue](kernels.md)).

On some grids a point of the kernel lies at a complex $t$: on a Log grid, $r = -y$ lies at $t = \ln y + i \pi$. With
large steps such a point comes within reach of the corrections ([the math](math.md#grids)), which matters in two cases:

- On DoubleExp grids from $h = 0.077$ at $t_0 = -3$, a point at $r = -y$ with a power outside $[-1, 0]$, as in
  `erdelyi_kober(nu)` with $\nu > 1$, makes the plan warn and name the step to take instead. With log factors, an
  odd sign or an extra family, such a point raises `NotImplementedError` with that step.
- On Log and Atomic grids from $h = 0.037$, the weights at a point $r = y$ with a power from $-1$ to 0 and no logs, as
  in `abel()` and `kramers_kronig()`, depend on $h$. The package does not ship them, so a first plan computes them.

## Choosing a grid and its size

Take the grid that the [kernel catalogue](kernels.md) names for the kernel, and a step $h$ over which the data change
little. Then choose $n$ so that the grid reaches the far end $b$ of the data:

| grid | $n - 1$ for a last node at $b$ |
|---|---|
| `Uniform(h, n, start)` | $(b - \mathrm{start}) / h$ |
| `Log(r0, h, n)` | $\ln(b / r_0) / h$ |
| `Sinh(r0, h, n, t0=0)` | $\operatorname{arsinh}(b / r_0) / h$ |
| `Atomic(r0, h, n, t0=0)` | $\ln(1 + b / r_0) / h$ |
| `DoubleExp(r0, h, n, t0)` | $(t_b - t_0) / h$, with $t_b - e^{-t_b} = \ln(b / r_0)$ |

Round $n - 1$ up to a multiple of 4: `estimate_error` reruns the plan on every second and every fourth node, which needs
$n - 1$ divisible by 4. The Log grid of [getting started](getting-started.md) has
$n - 1 = \ln(8.1 / 0.001) \cdot 32 = 288$. Halve $h$ and double $n - 1$ to check a result: the error then falls by about
$2^{k + 1}$, with $k$ the order of the plan, where the data and the kernel are smooth.

## Outputs

`output_shift` $\theta$, from 0 to below 1, puts the outputs at $\varphi(t_0 + (i + \theta) h)$ for
$i = 0, \dots, n - 1$, a fixed fraction of a step past the nodes in $t$. On a Log grid that is a fixed ratio
$e^{\theta h}$. `conv.y` holds the outputs and `conv.output_grid` is their grid, `grid.shifted(theta)`. With
$\theta > 0$ the last output lies past the grid end, and the integral still runs over the range of the grid only.

The outputs move off the nodes where an output on a node would meet a point at which the integral diverges: a principal
value at a grid end, as for the Hilbert kernel, or a point of the kernel that meets a point of the data. The plan raises
in those cases, names the output, and suggests `output_shift=0.5`.

## Ends

The integral runs over the range of the grid, from $\varphi(t_0)$ to $\varphi(t_{n - 1})$, and the data outside it count
as zero. Both ends get their corrections automatically, so data that do not vanish at an end cost no accuracy, as long
as they are smooth there or their singular form there is declared ([forms and chains](forms-and-chains.md)). An end near
a point of the kernel, such as $r = y$ at the outputs next to it, gets corrections that hold the point. A `Sampled`
kernel with a grid of its own needs other things at the ends ([ends on the product
route](declaring-kernels.md#ends-on-the-product-route)).

## Data that is even or odd

`parity="even"` or `parity="odd"` on `Conv` declares the data even or odd about $r = 0$, $f(-r) = \pm f(r)$. On a
`Sampled` kernel the same keyword declares the kernel even or odd instead ([sampled
kernels](declaring-kernels.md#sampled-kernels)). The plan then computes

$$
g(y) = \int_{-R}^{R} K(y, r)\, f(r)\, \mathrm{d}r
$$

from the samples on $r \ge 0$, with $R$ the far end of the grid. The Hilbert transform of the odd function $r e^{-r^2}$
on the whole line is $(2 y D(y) - 1)/\sqrt{\pi}$, with Dawson's function $D$:

```python
import numpy as np
from scipy.special import dawsn

import openconv as oc

grid = oc.grids.Uniform(h=1 / 16, n=129)  # from r = 0 to 8
hilbert = oc.Conv(oc.kernels.hilbert(), grid, output_shift=0.5, parity="odd")
g = hilbert.execute(grid.r * np.exp(-(grid.r**2)))

y = hilbert.y
reference = (2 * y * dawsn(y) - 1) / np.sqrt(np.pi)
print(f"largest error {np.abs(g - reference).max():.1e}")
```

It prints a largest error of $2.4 \times 10^{-16}$. The plan uses one of two methods:

- **The full line.** On Uniform grids with `start` 0 or $h/2$ and Sinh grids with `t0` 0 or $h/2$, the plan sums over
  the grid and its mirror image: $2n - 1$ nodes from $r = 0$, and $2n$ from half a step. The full line has no end at
  $r = 0$, so where the data are smooth there the error falls to rounding. `backend="auto"` counts the doubled nodes
  when it picks a fast method ([backends and accuracy](backends-and-accuracy.md)).
- **The fold.** On Log, DoubleExp, Atomic and Mapped grids the plan adds $K(y, -r)$ to the kernel,
  $K(y, r) \pm K(y, -r)$ on $r > 0$, with the points of $K(y, -r)$ declared too. So the Hilbert kernel with odd data
  becomes the Kramers-Kronig kernel, up to its sign. The fold keeps the $n$ nodes, but it has an end at $r = 0$, where
  it converges at the order of the plan only. A Log or DoubleExp grid leaves out
  $[-r_{\mathrm{first}}, r_{\mathrm{first}}]$, with $r_{\mathrm{first}}$ = `grid.r[0]` its first node.

Parity needs a grid that starts at $r = 0$ or half a step past it (`start` or `t0` $= h/2$), or a Log or DoubleExp
grid. A kernel that is zero for $r < y$, such as `abel()` or `cormack(n)`, never reaches $r < 0$ from the outputs, and
parity leaves it as it is. Near $r = 0$, $K(y, -r)$ can cancel $K(y, r)$, as in the odd fold of `exponential(1)` at
small $y$; the plan then raises and points to the full line. A data form ([forms and chains](forms-and-chains.md)) on
the full line must be even or odd too: a factor at $\sigma \ne 0$ needs an equal factor at $-\sigma$. An odd factor at
$r = 0$, such as `power(1, at=0, odd=True)`, flips the parity of the samples. [example104](examples/example104.md)
compares the full line, the fold and the half line.

## Maps of your own

`Mapped(phi, dphi, inverse, h, n, t0)` takes the map $\varphi$, its derivative and its inverse:

- All three must be vectorized and analytic, and accept complex arguments, since the points of a kernel can be complex
  or map to complex $t$.
- $\varphi$ must be increasing on the real axis, or the grid raises.
- The inverse must invert $\varphi$ to the rounding of float64, since the plan places the points of a kernel in $t$
  with it.

`oc.grids.linear()`, `exponential(r0)`, `hyperbolic(r0)`, `shifted_exponential(r0)` and `double_exponential(r0)` are the
maps of the built-in grids. A map that is large against its changes, such as $1000 + \sinh(t) / 10$, loses digits: the
plan takes differences $\varphi(t) - \varphi(\tau)$, and loses about 3 digits for that map ([the API
reference](reference/api.md#openconvgrids) gives the limits).

The map $\varphi(t) = \tanh t$ puts the nodes close together near both ends of $(-1, 1)$, where the data
$1/\sqrt{1 - r^2}$ are steep, while $f(\varphi(t))\, \varphi'(t) = 1/\cosh t$ is smooth in $t$. A kernel of your own
([declaring kernels](declaring-kernels.md)) gives the running integral, whose reference is
$\arcsin y - \arcsin(\tanh(-3))$:

```python
running = oc.Kernel(oc.Term(1.0), support="r < y", difference=True)


def f(r):
    return 1 / np.sqrt(1 - r**2)


grid = oc.grids.Mapped(np.tanh, lambda t: 1 / np.cosh(t) ** 2, np.arctanh, h=1 / 16, n=97, t0=-3)
conv = oc.Conv(running, grid)
g = conv.execute(f(grid.r))
reference = np.arcsin(conv.y) - np.arcsin(grid.r[0])
print(f"largest error {np.abs(g - reference).max():.1e}")

uniform = oc.grids.Uniform(h=2 * grid.r[-1] / 96, n=97, start=grid.r[0])
plain = oc.Conv(running, uniform)
g = plain.execute(f(uniform.r))
reference = np.arcsin(plain.y) - np.arcsin(uniform.r[0])
print(f"largest error {np.abs(g - reference).max():.1e}")
```

Both grids span $-0.995$ to $0.995$ with 97 nodes. The mapped grid misses by $3.5 \times 10^{-10}$, and the Uniform grid
by $1.5 \times 10^{-2}$. No built-in kernel supports Mapped grids, so a built-in on one plans and warns that its
accuracy there is not known. A kernel of your own does not warn ([declaring kernels](declaring-kernels.md)).
