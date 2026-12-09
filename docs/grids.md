# Grids

A grid holds $n$ nodes $t_j = t_0 + j h$, uniform in a variable $t$, and their points $r_j = \varphi(t_j)$ under a map
$\varphi$. The data are the samples at `grid.r`. The corrections work in $t$, where the steps are uniform: the map moves
the singular points of the kernel and of the data to $t$, and keeps their type, so a power stays a power.

## The grids

| grid | nodes | use |
|---|---|---|
| `Uniform(h=0.01, n=1000, start=0.0)` | $r_j = \mathrm{start} + j h$ | difference kernels on an interval or a line |
| `Log(r0=1e-6, h=0.02, n=1500)` | $r_j = r_0 e^{j h}$ | homogeneous kernels, data over many decades |
| `Sinh(r0=0.01, h=0.02, n=800, t0=0.0)` | $r_j = r_0 \sinh(t_0 + j h)$ | steps of about $r_0 h$ near $r = 0$ and $r h$ far out, on a half line or a line |
| `Atomic(r0=0.01, h=0.02, n=800, t0=0.0)` | $r_j = r_0 (e^{t_0 + j h} - 1)$ | radial data from $r = 0$, with steps of about $r_0 h$ near it and $r h$ far out |
| `DoubleExp(r0=1.0, h=0.02, n=400, t0=-3.0)` | $r_j = r_0 \exp(t_j - e^{-t_j})$ | data that decay like $e^{-r}$: $r = 0$ lies at $t = -\infty$, where $r$ falls double exponentially, so the start needs no corrections |
| `Mapped(phi, dphi, inverse, h=0.01, n=1000, t0=0.0)` | $r_j = \varphi(t_0 + j h)$ | a map of your own |

A grid exposes `t`, `r`, `h`, `n` and its map `grid.map`, with `phi`, `dphi` and `inverse`. Grids are frozen
dataclasses, and `n` runs from 2 to $10^{11}$.

- **Log grids** have no $r = 0$, so an integral that starts at 0 misses $[0, r_0]$. Choose $r_0$ where that part of the
  integral is below the accuracy you need. Each decade of $r$ costs about $2.3/h$ nodes.
- **DoubleExp grids** have no $r = 0$ either, but their nodes fall double exponentially towards it: from $t_0 = -3$ the
  first node lies at $9.4 \times 10^{-11} r_0$, and the part $[0, r_0]$ that a Log grid misses shrinks to
  $[0, \varphi(t_0)]$. Far out they step like a Log grid. Kernels 12 to 17 have a point at $r = -y$, which the map
  sends off the axis, and near the first outputs it comes within reach of the nodes. Near the first node the map
  also sends $-y$ to further points, about three times as far off the axis. Where the power at $-y$ lies from $-1$
  to $0$, as for kernels 12, 13, 14, 16 and 17 and for `erdelyi_kober(nu)` with $\nu < 1$, the plan holds the whole
  factor $\lvert r + y \rvert^{\alpha}$, every such point at once. Other powers it holds at the nearest point alone:
  from $h = 0.077$ at $t_0 = -3$ the second point comes within reach too, and the plan leaves it far and warns with
  the step below which it lies beyond reach. A point off the axis within reach with log factors, an odd sign or an extra
  family raises `NotImplementedError` with that step. The kernel point $r = y$ has further preimages off the axis too,
  which near the first node come within reach. For powers from $-1$ to $0$ without logs, such as the principal value of
  `kramers_kronig()` and the point of `abel()`, the plan holds the whole factor $\lvert r - y \rvert^{\alpha}$ there.
  On Log and Atomic grids these preimages lie $2\pi/h$ steps off the axis, within end reach from $h = 0.037$ at the
  default order and `eps`, and the plan holds the factor at every kernel point. The weights of such a plan depend on
  $h$, so the package does not ship them and a cold plan computes them.
- **Sinh and Atomic grids** reach $r = 0$: `t0=0` puts the first node at $r = 0$, and `t0=h / 2` half a step past it in
  $t$. A Sinh grid with a negative `t0` spans a line with $r = 0$ in its middle. For a Uniform grid `start` is $t_0$, so
  `start=0` and `start=h / 2` do the same.
- **Natural grids.** Each built-in kernel supports some of these grids and warns on the others, and the moments of its
  corrections that depend on no parameter ship with the package for its natural grid ([the kernel
  catalogue](kernels.md)).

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
a point of the kernel, such as $r = y$ at the outputs next to it, gets corrections that hold the point.

## Ends on the product route

A `Sampled` kernel with a grid of its own ([samples on a grid of their
own](declaring-kernels.md#samples-on-a-grid-of-their-own)) plans by the product route: the trapezoid in $t$ on the data
grid, corrected in windows of tanh-sinh pieces. It solves no weights for the ends, and what it needs at the ends
of the data depends on the map near $r = 0$, not on the name of the grid:

| grid | map near $r = 0$ | singular data at $r = 0$ ($r^2 \log r$, $r^\alpha$) | top end, decaying data | top end, data that stop at a finite value |
|---|---|---|---|---|
| Uniform | linear | a factor or a family in the data form | nothing | a window, which the plan places |
| Sinh, Atomic | linear: $r = r_0 \sinh t$, $r_0 (e^t - 1)$ | a factor or a family in the data form | nothing | a window, which the plan places |
| Log | $r = r_0 e^t$: $r = 0$ at $t = -\infty$ | nothing if they integrate to below eps over $[0, r_1]$, as $r^2 \log r$ does; else a factor in the data form | nothing | a window, which the plan places |
| DoubleExp | $r = r_0 \exp(t - e^{-t})$ | nothing if they integrate to below eps over $[0, r_1]$, as $r^2 \log r$ does; else a factor in the data form | nothing | a window, which the plan places |

The Sinh grid is not a sinh-tanh grid: it passes through $r = 0$ with a finite slope, as a Uniform grid does, and grades
its steps only far from 0. The DoubleExp grid is the sinh-tanh type. A grid that runs out where the data have decayed
needs nothing at its top end. The point $r = y$ of the kernel moves with the output, and no map places it at
$t = \pm\infty$, so every grid takes a window there, which the plan places too. [example203](examples/example203.md)
runs one chain on each grid, with the family $r^2 \log r$ in the forms on the Uniform, Sinh and Atomic grids and with no
forms on the Log and DoubleExp grids.

On a grid that starts less than $p + 1$ steps past $r = 0$, with $p = 9$ at the default order 6, the families of a form
hold on the nodes up to $p + 1$ steps from $r = 0$ too, as on a grid through 0. Uniform grids with `start=h / 2` and
Sinh and Atomic grids with `t0=h / 2` are such grids. The convolution of the projections $2 r K_1(r)$ of example203
from half a step, with exact samples and the family $r^2 \log r$ in the kernel's form and the data form, errs by
$1.7 \times 10^{-13}$ on Sinh and Atomic grids with $h = 1/64$.

Below the first node $r_1$ the plan has no samples, and it takes the data there as smooth in $r$ unless the data form
declares their form at $r = 0$. On Log and DoubleExp grids it so drops what a singular part integrates to over
$[0, r_1]$, and nothing warns. For $r^2 \log r$ that lies below rounding. For $r^\alpha$ with $\alpha < 0$ it is about
$r_1^{\alpha + 1} / (\alpha + 1)$, so the data form takes the factor `oc.power(alpha, at=0)` and the samples the
smooth rest. A family cannot serve: it holds only terms that are finite at $r = 0$, so on Uniform, Sinh and Atomic grids
such data take a factor too. A Gaussian kernel from samples on a Log grid with the data $|r|^{-1/2} e^{-r^2}$, against
$\sqrt{\pi/2}\, e^{-3y^2/4} \left(D_{-1/2}(y) + D_{-1/2}(-y)\right)$ with the parabolic cylinder function $D_{-1/2}$:

```python
import numpy as np
from scipy.special import pbdv

import openconv as oc

log_grid = oc.grids.Log(r0=1e-6, h=1 / 32, n=520)  # r from 1e-6 to 11
gauss = oc.kernels.Sampled(np.exp(-(log_grid.r**2)), grid=log_grid, difference=True, parity="even")
root = oc.Form(oc.power(-0.5, at=0))
for data, samples in ((None, log_grid.r**-0.5 * np.exp(-(log_grid.r**2))), (root, np.exp(-(log_grid.r**2)))):
    conv = oc.Conv(gauss, log_grid, parity="even", data=data, eps=1e-12)
    y = conv.y
    reference = np.sqrt(np.pi / 2) * np.exp(-0.75 * y**2) * (pbdv(-0.5, y)[0] + pbdv(-0.5, -y)[0])
    print(f"largest error {np.abs(conv.execute(samples) - reference).max():.1e}")
```

It prints a largest error of $1.5 \times 10^{-3}$ without the factor, near the $2 \sqrt{r_1} = 2 \times 10^{-3}$ that
$r^{-1/2}$ holds below $r_1 = 10^{-6}$, and $7.5 \times 10^{-14}$ with it.

Under parity the data on $[0, r_1]$ of a grid that starts at $r_1 > 0$ come from a least-squares fit on 16 or more
nodes up to about $3 r_1$, or on the first 16 where these reach farther: an even or odd polynomial in $r$, plus each
family of the data form times one. For $e^{-r^2}$ on a Uniform grid from $r_1 = 0.3$ the convolution with a Gaussian
errs by $5 \times 10^{-12}$ at $h = 1/32$ and $9.2 \times 10^{-13}$ at $h = 1/128$. A family gives the fit less to go
on, as it must tell the family from the polynomial on samples away from $r = 0$: $\sqrt r\, e^{-r^2}$ with $h = 1/32$
from $r_1 = 0.3$ errs by $5.5 \times 10^{-8}$. The plan is linear in the data, so the fit cannot change with them: data
that vary within its nodes lose accuracy there. A narrow peak $e^{-(r - 1)^2 / 0.01}$ from $r_1 = 0.3$ errs by
$5.7 \times 10^{-3}$ at $h = 1/128$. `estimate_error` adds the error of the fit, from the fits two and four degrees
lower, and shows $5.3 \times 10^{-3}$ there; `summary` names the fit. A grid from 0 or from half a step has no such
piece.

## Data that is even or odd

`parity="even"` or `parity="odd"` declares the data even or odd about $r = 0$, $F(-r) = \pm F(r)$. The plan then
computes

$$
g(y) = \int_{-R}^{R} K(y, r)\, F(r)\, \mathrm{d}r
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

- **The full line.** On Uniform grids with `start` 0 or $h/2$ and Sinh grids with `t0` 0 or $h/2$, the map is odd about
  $r = 0$, and the plan sums over the grid and its mirror image: $2n - 1$ nodes from $r = 0$, and $2n$ from half a step.
  The full line has no end at $r = 0$, so where the data are smooth on it the errors fall to rounding. It doubles the
  nodes, and `backend="auto"` counts them, so it takes a far field from $n > 1000$ on, or from $n > 200$ on in the
  compiled core ([backends](backends-and-accuracy.md)).
- **The fold.** On Log, DoubleExp, Atomic and Mapped grids the plan folds the kernel into $K(y, r) \pm K(y, -r)$ on the grid, and
  declares the mirror images of its points. So the Hilbert kernel with odd data becomes the Kramers-Kronig kernel, up to
  its sign. The fold keeps the nodes of the grid and has its end at $r = 0$, where it converges at the order of the
  plan: at $h = 1/64$ and order 6 the fold misses by $6.2 \times 10^{-11}$ where the full line misses by
  $6.6 \times 10^{-14}$. A Log grid leaves out $[-r_0, r_0]$, a DoubleExp grid $[-r_1, r_1]$ with $r_1$ its first node.

Parity needs a grid that starts at $r = 0$ or half a step past it (`start` or `t0` $= h/2$), or a Log or DoubleExp
grid. A kernel
that is zero for $r < y$, such as kernels 12 to 15, never reaches $r < 0$ from the outputs, and parity leaves it as it
is. Near $r = 0$ the image can cancel the kernel, as the odd fold of `exponential(1)` does at small $y$, and then the
plan raises and points to the full line. On the full line a data form must be even or odd too: a factor at
$\sigma \ne 0$ needs an equal factor at $-\sigma$. An odd factor at $r = 0$, such as `power(1, at=0, odd=True)`, flips
the parity of the samples. [example104](examples/example104.md) compares the full line, the fold and the half line.

## Maps of your own

`Mapped(phi, dphi, inverse, h, n, t0)` takes the map $\varphi$, its derivative and its inverse. All three must be
vectorized and analytic, and accept complex arguments, since the points of a kernel can be complex or map to complex
$t$. $\varphi$ must be increasing on the real axis, or the grid raises. The inverse must invert $\varphi$ to the
rounding of float64: the plan places the points of a kernel in $t$ with it, and a point lies on a node where it meets
the node within $10^{-12}$ steps, or within the rounding of $t$, $t_0$ and $r / \varphi'(t)$ where that is larger.
`oc.grids.linear()`, `exponential(r0)`, `hyperbolic(r0)` and `shifted_exponential(r0)` are the maps of the built-in
grids. More than a step from a point, the plan takes the quotient $(\varphi(t) - \varphi(\tau)) / (t - \tau)$, which
loses digits where $\varphi$ is large against its changes: $1000 + \sinh(t) / 10$ loses about 3, to $6 \times 10^{-13}$,
and $e^{40 t}$ leaves $2.8 \times 10^{-10}$ at complex points with $40 \operatorname{Im} \tau$ near a multiple of
$2 \pi$.

The map $\varphi(t) = \tanh t$ puts the nodes close together near both ends of $(-1, 1)$, where the data
$1/\sqrt{1 - r^2}$ are steep, while $f(\varphi(t))\, \varphi'(t) = 1/\cosh t$ is smooth in $t$. A kernel of your own
gives the running integral, whose reference is $\arcsin y - \arcsin r_0$:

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
