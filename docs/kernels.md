# The kernel catalogue

A plan computes

$$
g(y) = \int_a^b K(y, r)\, f(r)\, \mathrm{d}r
$$

on the range $[a, b]$ of its grid. The 20 kernels in `oc.kernels` come with their singular points declared, so a plan
corrects the trapezoidal sum at each of them without further input:

| # | constructor | $K(y, r)$ | singular points | structure | natural grid |
|---|---|---|---|---|---|
| 1 | `gaussian(sigma)` | $e^{-(y - r)^2 / (2\sigma^2)}$ | none | difference | Uniform |
| 2 | `lorentzian(a)` | $\frac{a}{\pi ((y - r)^2 + a^2)}$ | poles at $y \pm \mathrm{i} a$ | difference | Uniform |
| 3 | `soft_coulomb(eps)` | $((y - r)^2 + \varepsilon^2)^{-1/2}$ | branch points at $y \pm \mathrm{i} \varepsilon$ | difference | Uniform |
| 4 | `exponential(kappa)` | $e^{-\kappa \lvert y - r \rvert}$ | kink at $y$ | difference | Uniform |
| 5 | `causal_exponential(tau)` | $e^{-(y - r)/\tau}$, $r < y$ | jump at $y$ | difference | Uniform |
| 6 | `running_integral()` | $1$, $r < y$ | jump at $y$ | difference | Uniform |
| 7 | `riesz(alpha)` | $\lvert y - r \rvert^{-\alpha}$, $0 < \alpha < 1$ | power at $y$ | difference | Uniform |
| 8 | `riemann_liouville(nu)` | $(y - r)^{\nu - 1} / \Gamma(\nu)$, $r < y$ | one-sided power at $y$, meets the grid start | difference | Uniform |
| 9 | `logarithmic()` | $\log \lvert y - r \rvert$ | log at $y$ | difference | Uniform |
| 10 | `hilbert()` | $\frac{1}{\pi (y - r)}$ | principal value at $y$ | difference | Uniform |
| 11 | `finite_hilbert()` | $\frac{1}{\pi (y - r)}$ on $[-1, 1]$ | principal value at $y$, meets the ends | difference | Uniform |
| 12 | `abel()` | $\frac{2r}{\sqrt{r^2 - y^2}}$, $r > y$ | power at $y$, meets $-y$ | homogeneous, $q = 0$ | Log |
| 13 | `abel_inverse_kernel()` | $\frac{1}{\sqrt{r^2 - y^2}}$, $r > y$ | as 12 | homogeneous, $q = -1$ | Log |
| 14 | `cormack(n)` | $\frac{2r\, T_n(y/r)}{\sqrt{r^2 - y^2}}$, $r > y$ | as 12, and a pole of order $n - 1$ at $r = 0$ for $n \ge 2$ | homogeneous, $q = 0$ | Log |
| 15 | `erdelyi_kober(nu)` | $\frac{2r\, (r^2 - y^2)^{\nu - 1}}{\Gamma(\nu)}$, $r > y$ | power at $y$, meets $-y$ | homogeneous, $q = 2\nu - 1$ | Log |
| 16 | `stieltjes()` | $\frac{1}{y + r}$ | pole at $-y$, meets the end $r = 0$ | homogeneous, $q = -1$ | Log |
| 17 | `kramers_kronig()` | $\frac{2}{\pi} \frac{r}{r^2 - y^2}$ | principal value at $y$, pole at $-y$ | homogeneous, $q = -1$ | Log |
| 18 | `multipole(l)` | $r_<^l / r_>^{l + 1}$ | kink at $y$ | homogeneous, $q = -1$ | Log |
| 19 | `screened_multipole(l, kappa)` | $(2l + 1)\, \kappa\, i_l(\kappa r_<)\, k_l(\kappa r_>)$ | kink at $y$ | none | Atomic |
| 20 | `thin_disc()` | $\frac{4r}{r + y}\, K\bigl(\frac{4ry}{(r + y)^2}\bigr)$ | log at $y$, meets $-y$ | homogeneous, $q = 0$ | Log |

**Structure.** A difference kernel depends on $y - r$ alone. A homogeneous kernel of degree $q$ satisfies
$K(\lambda y, \lambda r) = \lambda^q K(y, r)$ for $\lambda > 0$. On a grid that matches the structure, a Uniform grid
for a difference kernel and a Log grid for a homogeneous one, the corrections repeat from output to output, and the plan
computes them once.

**Special functions.** $r_< = \min(r, y)$ and $r_> = \max(r, y)$. $T_n$ is the Chebyshev polynomial of the first kind.
The modified spherical Bessel functions are $i_l(x) = \sqrt{\pi/(2x)}\, I_{l + 1/2}(x)$ and
$k_l(x) = \sqrt{2/(\pi x)}\, K_{l + 1/2}(x)$, so kernel 19 tends to kernel 18 as $\kappa \to 0$. $K(m)$ is the complete
elliptic integral of the first kind with parameter $m$, as in `scipy.special.ellipk`.

## Grids, steps and moments

**Grids.** Each kernel supports the grids that its accuracy tests cover. On another grid it plans, and warns that its
accuracy there is not known. No built-in supports Mapped grids. A grid "from $r = 0$" has its first node at $r = 0$, and
a grid "from half a step" has it half a step past $r = 0$ in $t$: `Uniform` with `start=0` or `start=h / 2`, and `Sinh`
or `Atomic` with `t0=0` or `t0=h / 2` ([grids](grids.md)).

| kernels | Uniform | Log | DoubleExp | Sinh | Atomic |
|---|---|---|---|---|---|
| 1, 4 to 11 | any start | | | | |
| 2, 3 | any start | yes | yes | any start | from $r = 0$ and from half a step |
| 12, 13, 15 | from $r = 0$ and from half a step | yes | | | from $r = 0$ and from half a step |
| 14 | from $r = 0$ and from half a step | yes | yes | | from $r = 0$ and from half a step |
| 16, 18, 19 | | yes | yes | | from $r = 0$ and from half a step |
| 17 | from $r = 0$ | yes | yes | from $r = 0$ and from half a step | |
| 20 | | yes | yes | | |

Data that is even or odd about $r = 0$ ([grids](grids.md#data-that-is-even-or-odd)) adds grids for kernels 5 and 10, and
rules out kernels 16, 17 and 20, as their sections say.

**Steps.** The corrections handle the singular points of a kernel, not its length scales. Kernels 1, 4, 5, 18 and 19
warn where the largest step passes a bound, and kernel 14 where the last six steps span too much, as their sections say.
At order 6 the bounds keep the errors near the grid ends at about $10^{-3}$ or below in the tests and probes that set
them, and the errors grow fast past them.

**Moments.** The package ships the moments of the corrections of the built-ins at the default order 6, for the outputs
on the nodes and half a step past them, on their natural grids. Moments that depend on a parameter are computed at the
first plan that needs them and cached on disk: those of the exponents of kernels 7, 8 and 15, of the powers at $r = 0$
of kernels 14, 18 and 19, and of the complex points of kernels 2 and 3. That first plan can take a minute or more
([backends and accuracy](backends-and-accuracy.md#the-cache)).

## 1. Gaussian

$$
K(y, r) = e^{-(y - r)^2 / (2\sigma^2)}
$$

`gaussian(sigma)` has no singular points, so its plans correct only at the grid ends. It is a difference kernel and
supports Uniform grids. The steps need $h \le \sigma/2$. [example001](examples/example001.md) applies it with
$\sigma = 1/2$ to $e^{-r^2}$ on a Uniform grid from 0 to 3, against the closed form in erf.

![Kernel 1: the result against the reference, and the error.](examples/example001_gaussian.png)

## 2. Lorentzian

$$
K(y, r) = \frac{a}{\pi \bigl((y - r)^2 + a^2\bigr)}
$$

`lorentzian(a)` has poles at $y \pm \mathrm{i} a$, off the real axis. One complex point declares the pair. As $a$
shrinks the poles come near the axis, and the corrections keep their accuracy at any distance, so the steps need not
resolve $a$. It is a difference kernel. It supports Uniform and Sinh grids from any start, such as lines with $r = 0$ in
their middle, Log and DoubleExp grids, and Atomic grids from $r = 0$ and from half a step. On Uniform grids the moments
depend on $a/h$. On the other grids the poles move with the output in $t$, and a first plan computes moments for each
output. [example002](examples/example002.md) applies it with $a = 0.1$ to $e^{-r^2}$ on a Uniform grid from $-6$ to 6,
against the Voigt profile, the real part of the Faddeeva function.

![Kernel 2: the result against the reference, and the error.](examples/example002_lorentzian.png)

## 3. Soft Coulomb

$$
K(y, r) = \bigl((y - r)^2 + \varepsilon^2\bigr)^{-1/2}
$$

`soft_coulomb(eps)` has branch points at $y \pm \mathrm{i} \varepsilon$, which one complex point declares, as for kernel
2. It is a difference kernel and supports the grids of kernel 2. [example003](examples/example003.md) applies it with
   $\varepsilon = 0.1$ to $e^{-r^2}$ on a Uniform grid from $-6$ to 6, against SciPy's quadrature in $v$, where
   $r = y + \varepsilon \sinh v$.

![Kernel 3: the result against the reference, and the error.](examples/example003_soft_coulomb.png)

## 4. Exponential

$$
K(y, r) = e^{-\kappa \lvert y - r \rvert}
$$

`exponential(kappa)` has a kink at $y$, where its first derivative jumps. It is declared as two terms,
$\cosh(\kappa (r - y))$ and a smooth coefficient times the factor $\lvert r - y \rvert$, with the kernel itself as
`value` where they cancel, so the rule reaches order $k + 2$ at the kink, and $k + 1$ near the grid ends. It is a
difference kernel and supports Uniform grids. The steps need $\kappa h \le 1/2$: near the grid ends the terms grow to
about $e^{(k - 1) \kappa h}$ times the kernel, and where they pass 100 times, from about $\kappa h = 0.92$ at order 6,
the plan raises. [example004](examples/example004.md) applies it with $\kappa = 2$ to $e^{-r^2}$ on a Uniform grid from
0 to 3, against the closed form in erfc.

![Kernel 4: the result against the reference, and the error.](examples/example004_exponential.png)

## 5. Causal exponential

$$
K(y, r) = e^{-(y - r)/\tau} \quad \text{for } r < y, \qquad 0 \quad \text{for } r > y
$$

`causal_exponential(tau)` jumps at $y$. It is a difference kernel and supports Uniform grids, and for data that is even
or odd about $r = 0$ also Log grids, DoubleExp grids and Atomic grids from $r = 0$ and from half a step. The steps need
$h \le \tau/2$. [example005](examples/example005.md) applies it with $\tau = 1/2$ to $e^{-r^2}$ on a Uniform grid from 0
to 3, against the closed form in erf.

![Kernel 5: the result against the reference, and the error.](examples/example005_causal_exponential.png)

## 6. Running integral

$$
K(y, r) = 1 \quad \text{for } r < y, \qquad 0 \quad \text{for } r > y
$$

so that $g(y) = \int_a^y f(r)\, \mathrm{d}r$. `running_integral()` jumps at $y$. It is a difference kernel and supports
Uniform grids. [example006](examples/example006.md) applies it to $e^{-r^2}$ on a Uniform grid from 0 to 3, against
$\sqrt{\pi}\, \mathrm{erf}(y) / 2$.

![Kernel 6: the result against the reference, and the error.](examples/example006_running_integral.png)

## 7. Riesz

$$
K(y, r) = \lvert y - r \rvert^{-\alpha}, \quad 0 < \alpha < 1
$$

`riesz(alpha)` has a power at $y$. It is a difference kernel and supports Uniform grids. A first plan computes the
moments of its exponent. [example007](examples/example007.md) applies it with $\alpha = 1/2$ to $e^r$ on a Uniform grid
from 0 to 3, against the closed form in the incomplete gamma function and ${}_1F_1$.

![Kernel 7: the result against the reference, and the error.](examples/example007_riesz.png)

## 8. Riemann-Liouville

$$
K(y, r) = \frac{(y - r)^{\nu - 1}}{\Gamma(\nu)} \quad \text{for } r < y, \qquad 0 \quad \text{for } r > y
$$

`riemann_liouville(nu)`, for $0 < \nu \le 171$, is the fractional integral of order $\nu$. Its one-sided power at $y$
meets the grid start at $y = a$. It is a difference kernel and supports Uniform grids. A first plan computes the moments
of its exponent. [example008](examples/example008.md) applies it with $\nu = 1/2$ to $e^r$ on a Uniform grid from 0 to
3, against $e^y P(\nu, y)$, with the regularized incomplete gamma function $P$.

![Kernel 8: the result against the reference, and the error.](examples/example008_riemann_liouville.png)

## 9. Logarithm

$$
K(y, r) = \log \lvert y - r \rvert
$$

`logarithmic()` has a log at $y$. It is a difference kernel and supports Uniform grids.
[example009](examples/example009.md) applies it to $e^r$ on a Uniform grid from 0 to 3, with the outputs half a step
past the nodes, against the closed form in exponential integrals.

![Kernel 9: the result against the reference, and the error.](examples/example009_logarithmic.png)

## 10. Hilbert

$$
K(y, r) = \frac{1}{\pi (y - r)}
$$

`hilbert()` has a principal value at $y$, which needs nodes on both sides of $y$. On an output at a grid end the
integral diverges, and the plan raises and suggests `output_shift=0.5`. It is a difference kernel and supports Uniform
grids, and for data that is even or odd about $r = 0$ also Log grids, DoubleExp grids, Atomic grids from $r = 0$ and
from half a step, and Sinh grids from $r = 0$ and from half a step. [example010](examples/example010.md) applies it to
$e^r$ on a Uniform grid from 0 to 3, with the outputs half a step past the nodes, against the closed form in exponential
integrals.

![Kernel 10: the result against the reference, and the error.](examples/example010_hilbert.png)

## 11. Finite Hilbert

$$
K(y, r) = \frac{1}{\pi (y - r)}, \quad -1 \le r \le 1
$$

`finite_hilbert()` is kernel 10 on a grid from $-1$ to 1, where the principal value meets the ends. It is a difference
kernel and supports Uniform grids. [example011](examples/example011.md) applies it to $e^r$, with the outputs half a
step past the nodes, against the closed form in exponential integrals.

![Kernel 11: the result against the reference, and the error.](examples/example011_finite_hilbert.png)

## 12. Abel

$$
K(y, r) = \frac{2r}{\sqrt{r^2 - y^2}} \quad \text{for } r > y, \qquad 0 \quad \text{for } r < y
$$

`abel()` gives the integral of a radial function $f(r)$ in the plane along a line at distance $y$ from its center. It
has powers at $y$ and at $-y$, which meets $y$ at $y = 0$, and declares the zero of $2r$ at $r = 0$. It is homogeneous
of degree 0 and supports Log grids, and Atomic and Uniform grids from $r = 0$ and from half a step. On DoubleExp grids
its orders miss those of its accuracy tests by a little, with errors near $3 \times 10^{-12}$ at order 6 and $h = 1/64$,
so it warns there. [example012](examples/example012.md) applies it to $e^{-r^2}$ on a Log grid from $10^{-3}$ to 8.1,
against $\sqrt{\pi}\, e^{-y^2}$.

![Kernel 12: the result against the reference, and the error.](examples/example012_abel.png)

## 13. Inverse Abel kernel

$$
K(y, r) = \frac{1}{\sqrt{r^2 - y^2}} \quad \text{for } r > y, \qquad 0 \quad \text{for } r < y
$$

`abel_inverse_kernel()` has the points of kernel 12. Applied to the derivative $F'(r)$ of a projection $F$, it gives
$-\pi$ times the radial function. It is homogeneous of degree $-1$ and supports the grids of kernel 12. On a grid from
$r = 0$ with the outputs on the nodes, its integral at $y = 0$ diverges unless the data vanish at $r = 0$, and the data
form declares that zero ([forms and chains](forms-and-chains.md)). [example013](examples/example013.md) applies it to
$e^{-r}$ on a Log grid from $10^{-3}$ to 41, against the Bessel function $K_0(y)$.

![Kernel 13: the result against the reference, and the error.](examples/example013_abel_inverse_kernel.png)

## 14. Cormack

$$
K(y, r) = \frac{2r\, T_n(y/r)}{\sqrt{r^2 - y^2}} \quad \text{for } r > y, \qquad 0 \quad \text{for } r < y
$$

`cormack(n)` gives the projections of the angular harmonics of order $n$ in the plane, so `cormack(0)` is kernel 12. It
has the points of kernel 12, and for $n \ge 2$ a pole of order $n - 1$ at $r = 0$, which it declares. For large $n$ the
pole leaves float64 at the first nodes of a grid from $r = 0$: $r^{1 - n}$ passes $10^{308}$ at $r = 0.01$ from
$n = 156$ on, and the plan refuses such a grid with an error that names the factor. It is homogeneous of degree 0 and
supports the grids of kernel 12 and DoubleExp grids. Data of order $n$ vanish like $r^n$ at $r = 0$, and on the grids
from $r = 0$ or half a step the data form declares that zero, such as `power(3, at=0)` for `cormack(3)`. Without it the
order of `cormack(3)` near the grid start drops from about 6.7 to between 4 and 5.3 at order 6. Next to $r = y$,
$T_n(y/r)$ changes on about $1/(2n^2)$ in $\log r$, and data of order $n$ put the largest errors at the outputs near the
grid end. So for $n \ge 2$ it warns where the last six steps span more than $\ln\cosh(6/n)$ in $\log r$, about $3/n^2$
per step for large $n$. At order 6 that keeps its errors near $10^{-3}$ or below, up to $3.4 \times 10^{-3}$ on grids of
9 to 21 nodes for $n = 3$ to 6, and they grow 5 to 27 times at 1.5 times the bound. [example014](examples/example014.md)
applies it with $n = 3$ to $r^3 e^{-r^2}$ on a Log grid from $10^{-3}$ to 8.1, against
$\sqrt{\pi}\, y (y^2 - 3/2)\, e^{-y^2}$, a Hermite polynomial times a Gaussian.

![Kernel 14: the result against the reference, and the error.](examples/example014_cormack.png)

## 15. Erdélyi-Kober

$$
K(y, r) = \frac{2r\, (r^2 - y^2)^{\nu - 1}}{\Gamma(\nu)} \quad \text{for } r > y, \qquad 0 \quad \text{for } r < y
$$

`erdelyi_kober(nu)`, for $0 < \nu \le 171$, is the fractional integral of order $\nu$ in $r^2$, and $\nu = 1/2$ gives
$1/\sqrt{\pi}$ times kernel 12. It has powers at $y$ and $-y$, and declares the zero of $2r$ at $r = 0$. It is
homogeneous of degree $2\nu - 1$ and supports the grids of kernel 12. A first plan computes the moments of its exponent.
[example015](examples/example015.md) applies it with $\nu = 1/4$ to $e^{-r^2}$ on a Log grid from $10^{-3}$ to 8.1,
against $e^{-y^2}$.

![Kernel 15: the result against the reference, and the error.](examples/example015_erdelyi_kober.png)

## 16. Stieltjes

$$
K(y, r) = \frac{1}{y + r}
$$

`stieltjes()` has a pole at $r = -y$, which meets the grid start $r = 0$ at $y = 0$. It is homogeneous of degree $-1$
and supports Log and DoubleExp grids, and Atomic grids from $r = 0$ and from half a step. On the Atomic grids the data
form declares a zero of the data at $r = 0$, such as `power(1, at=0)` for $r e^{-r}$. With data that is even or odd
about $r = 0$ the line holds the pole, and the plan raises. [example016](examples/example016.md) applies it to
$r e^{-r}$ on a Log grid from $10^{-3}$ to 41, against the closed form in exponential integrals.

![Kernel 16: the result against the reference, and the error.](examples/example016_stieltjes.png)

## 17. Kramers-Kronig

$$
K(y, r) = \frac{2}{\pi} \frac{r}{r^2 - y^2}
$$

`kramers_kronig()` gives the real part of a causal response from its imaginary part:

$$
\chi'(\omega) = \frac{2}{\pi}\, \mathrm{p.v.} \int_0^\infty \frac{\omega' \chi''(\omega')}{\omega'^2 - \omega^2}\, \mathrm{d}\omega'
$$

It has a principal value at $y$ and a pole at $-y$, and declares the zero of $r$ at $r = 0$. It is homogeneous of degree
$-1$ and supports Log and DoubleExp grids, Uniform grids from $r = 0$, and Sinh grids from $r = 0$ and from half a step,
all with `output_shift=0.5`. With data that is even or odd about $r = 0$ the line holds its pole $-y$, and the plan
raises. [example017](examples/example017.md) applies it to $r e^{-r}$ on a Log grid from $10^{-3}$ to 41, with the
outputs half a step past the nodes, against the closed form in exponential integrals.

![Kernel 17: the result against the reference, and the error.](examples/example017_kramers_kronig.png)

## 18. Multipole

$$
K(y, r) = \frac{r_<^l}{r_>^{l + 1}}
$$

`multipole(l)` is the coefficient of $P_l(\cos \gamma)$ in the expansion of
$1 / \lvert \mathbf{x} - \mathbf{x}' \rvert$. For a charge density $\rho(r) P_l(\cos \theta)$ in space, the data
$r^2 \rho(r)$ give the potential $\frac{4\pi}{2l + 1}\, g(y)\, P_l(\cos \theta)$. It has a kink at $y$, and is declared
as two pieces with their own support: the piece for $r < y$ declares its zero $r^l$ at $r = 0$, and the piece for
$r > y$ its pole $r^{-(l + 1)}$. It is homogeneous of degree $-1$ and supports Log and DoubleExp grids, and Atomic grids
from $r = 0$ and from half a step. The steps need $l h \le 0.3$ in $t$ on Log and Atomic grids, since $(r/y)^l$
changes by $e^{l h}$ from step to step. On DoubleExp grids the first step in $\log r$ is the largest,
$h + e^{-t_0} (1 - e^{-h})$ or about $21 h$ from $t_0 = -3$, and $l$ times it must stay below 0.3. Data that vanish like
$r^{l + 2}$ at $r = 0$, as $r^2 \rho$ of a smooth density does, keep their accuracy past that bound, but the plan warns.
[example018](examples/example018.md) applies it with $l = 2$ to $r^4 e^{-r^2}$ on a Log grid from $10^{-3}$ to 8.1, the
quadrupole potential of the density $r^2 e^{-r^2}$, against the closed form in the incomplete gamma function.

![Kernel 18: the result against the reference, and the error.](examples/example018_multipole.png)

## 19. Screened multipole

$$
K(y, r) = (2l + 1)\, \kappa\, i_l(\kappa r_<)\, k_l(\kappa r_>)
$$

`screened_multipole(l, kappa)` is the coefficient of $P_l(\cos \gamma)$ in the expansion of the Yukawa potential
$e^{-\kappa \lvert \mathbf{x} - \mathbf{x}' \rvert} / \lvert \mathbf{x} - \mathbf{x}' \rvert$, and tends to kernel 18 as
$\kappa \to 0$. It has a kink at $y$, and is declared as two pieces, with the zero and the pole at $r = 0$ of kernel 18.
It has no structure, and supports Log and DoubleExp grids, and Atomic grids from $r = 0$ and from half a step. The steps
need what kernel 18 needs for $l$, and $\kappa \Delta r \le 1/2$ for the largest step $\Delta r$, as for kernel 4. A
first plan computes the moments of its powers at $r = 0$. [example019](examples/example019.md) applies it with $l = 0$
and $\kappa = 3$ to $r^2 e^{-r^2}$ on an Atomic grid from 0 to 5, the Yukawa potential of the density $e^{-r^2}$, with
the factor $r^2$ in the data form, against the closed form in erf.

![Kernel 19: the result against the reference, and the error.](examples/example019_screened_multipole.png)

## 20. Thin disc

$$
K(y, r) = \frac{4r}{r + y}\, K\Bigl(\frac{4ry}{(r + y)^2}\Bigr)
$$

`thin_disc()` gives the potential in its plane of a thin disc with the surface density $f(r)$. It has a log at $y$. It
is declared as the log times its coefficient in closed form, and a rest that is smooth at $y$. Its terms grow with
$\lvert \log r \rvert$ and cancel, so units in which the grid ends near $r = 1$ keep them small. It is homogeneous of
degree 0 and supports Log and DoubleExp grids only: its coefficient behaves like $r \log r$ at $r = 0$, so a plan on a
grid from $r = 0$ raises. So does a plan of data that are even or odd about $r = 0$, since the kernel is NaN at $r < 0$.
[example020](examples/example020.md) applies it to 1 on a Log grid from $10^{-3}$ to 2.98, the potential of a uniform
annulus, against the closed form in complete elliptic integrals.

![Kernel 20: the result against the reference, and the error.](examples/example020_thin_disc.png)
