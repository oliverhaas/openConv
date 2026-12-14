# The math

A plan computes

$$
g(y) = \int_a^b K(y, r)\, f(r)\, \mathrm{d}r
$$

from the samples of $f$ with the trapezoidal rule, plus corrections near each point where the integrand is singular and
near the ends of the range. The corrections at a site come from one linear system, with the regularized moments of the
singular factors on its right side. The same system gives the weights of a single singular point, the weights where
points merge, the weights on mapped grids and the weights for data with singular points of their own. It also gives the
tables that openAbel and the 2020 openConv stored.

## The corrected trapezoidal rule

Near one end of the range, let $x \ge 0$ be the distance into it, and write the integrand as

$$
F(x) = x^{\alpha}\, u(x) \qquad \text{or} \qquad F(x) = x^{\alpha} \log x \; u(x), \qquad \alpha > -1,
$$

with $u$ smooth. A regular end has $\alpha = 0$, and the Abel kernels have $\alpha = -\tfrac12$ at $r = y$. The nodes
near the end are $x_j = (j + \theta) h$ with $0 \le \theta < 1$: $\theta = 0$ puts the end on a node, and
$\theta = \tfrac12$ half a step from it, as `output_shift=0.5` does with the points $r = y$ of the kernel.

The plain sum takes the nodes inside the range and leaves out a node on the end:

$$
T_h = h \sum_{x_j > 0} F(x_j) .
$$

Navot (1961) extended the Euler-Maclaurin formula to $F = x^{\alpha} u$. With the offset $\theta$, the Hurwitz zeta
function $\zeta(s, a)$ takes the place of $\zeta(s)$, and the error of the plain sum has the asymptotic expansion

$$
T_h - \int_0^{\infty} F(x)\, \mathrm{d}x \;\sim\; \sum_{\ell = 0}^{\infty} \frac{\zeta(-\alpha - \ell, a)}{\ell!}\, u^{(\ell)}(0)\, h^{\ell + \alpha + 1},
$$

with $a = 1$ for $\theta = 0$ and $a = \theta$ otherwise, the position of the first node inside in steps. The far end
adds terms of its own, which its own corrections remove.

**Weights.** A stencil $S$ of $k$ nodes near the end adds

$$
Q_h = T_h + h^{1 + \alpha} \sum_{j \in S} d_j\, u(x_j) .
$$

$Q_h$ is exact for $u(x) = x^m$, $m = 0, \dots, k - 1$, which removes the first $k$ terms of the expansion. That is a
$k \times k$ system:

$$
\sum_{j \in S} d_j\, (j + \theta)^m = -\zeta(-\alpha - m, a), \qquad m = 0, \dots, k - 1 .
$$

The weights depend only on $\alpha$, $\theta$ and $S$, and not on $h$, the kernel or the data. The error of $Q_h$ is
$O(h^{k + 1 + \alpha})$, and `order` sets $k$. The stencil is
$S_+ = \{-\lfloor (k - 1)/2 \rfloor, \dots, \lfloor k/2 \rfloor\}$ around the site, moved to stay inside the grid, so
that it is one-sided at a grid end. Kapur and Rokhlin (1997) tabulate such weights for $\lvert x \rvert^{\lambda}$ and
$\log \lvert x \rvert$, and Wu and Martinsson (2021) build them from zeta values, as here.

**Logs.** For $F = x^{\alpha} \log x \; u$, the derivative of the expansion in $\alpha$ gives

$$
Q_h = T_h + h^{1 + \alpha} \sum_{j \in S} \bigl( d_j \log h + e_j \bigr)\, u(x_j), \qquad \sum_{j \in S} e_j\, (j + \theta)^m = \zeta'(-\alpha - m, a),
$$

with $\zeta'$ the derivative in $s$ and $d_j$ the weights above. The error gains a factor $\log h$.

**Two known cases.** For $\alpha = 0$ and $m \ge 1$, $\zeta(-m) = -B_{m+1}/(m + 1)$ with the Bernoulli numbers $B$: the
end corrections of the 2020 openConv. For $\alpha = -\tfrac12$ the right side is $-\zeta(\tfrac12 - m)$: the corrections
of openAbel at $r = y$.

**Points inside the range.** A point such as $\lvert r - y \rvert^{\alpha}$ with data on both sides takes the rule on
each side, with the offset of that side and one stencil for both, and reaches the order $k + 1 + \alpha$.

## Sites with several points

The integral

$$
\int_y^{\infty} f(r)\, \frac{r}{\sqrt{r^2 - y^2}}\, \mathrm{d}r ,
$$

half of what `abel()` computes, has a kernel that is singular at $r = y$, the end of the range, and nearly singular from
the point $r = -y$ outside the range, $2y$ away. As $y \to 0$ the two points merge, and at $y = 0$ the kernel is 1. The
weights of $x^{-1/2}$ alone lose digits there, as the table below shows. The rule needs no split of the kernel into a
singular part and a nearly singular part: it keeps both in a weight $W$ and expands only the rest in the polynomial
basis. With $x = r - y$ the integral is

$$
\int_0^{\infty} W(x)\, u(x)\, \mathrm{d}x, \qquad W(x) = \frac{y + x}{\sqrt{x (x + 2y)}}, \qquad u(x) = f(y + x) .
$$

**The general rule.** A site is a declared point, a support boundary or a grid end. At a site, measure $t$ in steps,
$\xi = (t - t_*)/h$, with the nodes at $\xi_j = j + \theta$. $W$ is the product of the declared factors that the site
holds: its own, and those of the other sites and outside points within reach (below). $u$ is all the rest: the
coefficient, the far factors, the distortion of the grid, $\varphi'$ and the data. If the exponents in $W$ add up to
$p$, then $W = h^p\, w(\xi)$, and

$$
\int W u\, \mathrm{d}t \approx h \sum_{\xi_j \ne 0} W(\xi_j)\, u(\xi_j) + h^{1 + p} \sum_{j \in S} d_j\, u(\xi_j), \qquad \sum_{j \in S} d_j\, (j + \theta)^m = -Z_m ,
$$

with the regularized moments of $w$ over the sides of the site,

$$
Z_m = \operatorname{reg} \Bigl[ \sum_{\xi_j \ne 0} w(\xi_j)\, \xi_j^{\,m} - \int w(\xi)\, \xi^m\, \mathrm{d}\xi \Bigr] .
$$

"reg" leaves out the far ends, which have corrections of their own, and keeps the constant that belongs to the site. For
$w = \xi^{\alpha}$ on one unbounded side, $Z_m = \zeta(-\alpha - m, a)$, the rule of the last section. The weights
depend on $w$, the sides, $\theta$, $S$ and $k$, and not on $h$, the coefficient or the data.

For the Abel kernel, $w_n(\xi) = (n + \xi)/\sqrt{\xi (\xi + 2n)}$ with $n = y/h$, and $p = 0$. The weights depend on $n$
alone, so on a Uniform grid they form a table in $n$, as in openAbel. For $f = e^{-r^2}$, whose integral is
$\tfrac{\sqrt{\pi}}{2} e^{-y^2}$, at order 6 and $h = 1/64$ the errors at $y = n h$ are:

| $n$ | weights of $x^{-1/2}$ | weights of $Z_m(n)$ |
|---|---|---|
| 0 | not used: the kernel is 1 | $4.9 \times 10^{-14}$ |
| 1 | none: a node of the stencil lies on $r = -y$ | $8.6 \times 10^{-14}$ |
| 2 | $2.2 \times 10^{-6}$ | $1.1 \times 10^{-13}$ |
| 3 | $2.3 \times 10^{-7}$ | $1.3 \times 10^{-13}$ |
| 4 | $5.0 \times 10^{-8}$ | $1.5 \times 10^{-13}$ |
| 8 | $1.2 \times 10^{-9}$ | $1.9 \times 10^{-13}$ |
| 16 | $2.9 \times 10^{-11}$ | $1.9 \times 10^{-13}$ |
| 64 | $1.6 \times 10^{-12}$ | $9.1 \times 10^{-13}$ |

With the weights of $x^{-1/2}$, $u$ holds the factor $r / \sqrt{r + y}$, which is not smooth on the scale of the steps
where $r = -y$ is near.

**Ordered sites.** Sites within reach of each other are corrected in order: kernel points first, then data points, then
kinks, then grid ends and support boundaries. A later site holds the factors of the earlier ones in its $w$, and its
moments are what their corrections leave over, so the corrections of all sites add. Where an earlier site with an
exponent $\alpha > 1$ lies within $(\alpha + k)/(\pi e)$ steps of a range end, the two corrections grow far past their
sum, as the moments of $s^{\alpha}$ grow like $\Gamma(\alpha + m + 1)/(2\pi)^{\alpha + m + 1}$, and they would cancel in
double. There the range end takes the earlier site into its own weights, as one rule on its stencil, unless another site
holds one of the two.

**Reach.** A site leaves the points beyond its reach in $u$ and takes the weights of the factors it holds. A pair of
complex points $\lambda$ steps from the axis changes the result by about $2 e^{-2\pi\lambda}$ in $u$, so on mapped
grids, where the pairs move with the output, a site leaves the pairs farther than $\ln(2/\varepsilon)/(2\pi)$ steps in
$u$, 5.5 at the default `eps`, and a range end holds more. Steeper points, of exponent $-s$ with $s > 1$ at each point
of the pair, alias about $4 (\pi\lambda)^{\nu} K_{\nu}(2\pi\lambda)/\Gamma(\nu)$ with $\nu = s - \tfrac12$, so the
sites hold them farther: 8.6 steps for $s = 10$. A real point $\rho$ steps from a range end changes the result
in $u$ by at most $C_k (\rho - (k - 1)/2)^{-(k + 1)}$ of the sum of the magnitudes of the terms, the order of a regular
end, so a range end holds the points of its range within 163 steps at the default order and `eps`, and within 55 at
order 10. It holds the points beyond the other end of the range, such as $-y$ of Abel's kernel at the far end, within
its stencil, as openAbel does, since their moments would depend on two gaps. In $u$ they cost order $k + 1$ there:
$\lvert r + 0.3 \rvert^{-1}$ with data of degree 5 on Uniform grids from $r = 0$ with $h = 0.025$, at order 6, misses
by $1.7 \times 10^{-11}$ of the largest output on 41 nodes, where the far end lies 52 steps from the point, and by
$1.3 \times 10^{-15}$ on 161 nodes. A steep factor costs more: in $u$ the derivative of order $k + 1$ of
$\lvert r - c \rvert^{\alpha}$ grows like $\binom{\alpha}{k + 1}$, so where that passes 1 in magnitude, as for
$\alpha < -1$, the end holds the point within the reach for $\varepsilon / \lvert\binom{\alpha}{k + 1}\rvert$, and
each point of a complex pair with half its exponent. There $\lvert r + 0.3 \rvert^{-2}$ misses by
$1.8 \times 10^{-16}$ on 41 nodes, where leaving it in $u$ would cost $4.9 \times 10^{-11}$.

## Computing the moments

The moments run at 40 digits, the precision at which the rule gives the tables of openAbel to the bit up to order 19,
with more digits where sums over many steps cancel. The compiled core computes them on FLINT's Arb, the Python planner
in mpmath. The weights are rounded to double at the end. Five routes compute $Z_m$.

**Closed forms.** The Hurwitz $\zeta$, $\zeta'$ and, for principal values, the digamma function give the moments of a
single factor with unbounded sides: the universal weights.

**Finite sums and integrals** over the nodes between a later site and the earlier sites, less the Beta integrals of the
factors.

**The large-$n$ series**, where every other point lies at least 30 steps away. For the Abel kernel, the Taylor series of
the factor that is smooth at $\xi = 0$, $(n + \xi)/\sqrt{\xi + 2n} = \sum_q c_q(n)\, \xi^q$, and the rule term by term
give

$$
Z_m(n) \sim \sum_{q = 0}^{\infty} c_q(n)\, \zeta\bigl(\tfrac12 - m - q\bigr) .
$$

The series is asymptotic. Cut at its smallest term, it misses by about $e^{-4\pi n} = e^{-2\pi d/h}$, with $d = 2y$ the
distance to the other point. The trapezoidal rule converges with the same factor for an integrand with a pole at the
distance $d$ from the real axis.

**The Euler-Maclaurin formula**, for unbounded sides with complex points: a direct sum up to a few steps past the
points, and the Euler-Maclaurin series of the Taylor expansion of $w$ beyond.

**The Abel-Plana formula**, for each unbounded side where $w$ is analytic for $\operatorname{Re} \xi \ge a$:

$$
Z_m = \tfrac12 F(a) - 2 \int_0^{\infty} \frac{\operatorname{Im} F(a + \mathrm{i} t)}{e^{2\pi t} - 1}\, \mathrm{d}t - \int_0^a F(\xi)\, \mathrm{d}\xi, \qquad F(\xi) = w(\xi)\, \xi^m .
$$

It needs $w$ only on $[0, a]$ and on the line $\operatorname{Re} \xi = a$, so it computes the moments of any analytic
$w$, merging points included, with no series to derive. The integral over $[0, a]$ holds the singular point at
$\xi = 0$, which a substitution such as $\xi = s^2$ makes smooth. At 40 digits it agrees with the large-$n$ series to
$10^{-39}$ at $n = 20$, 64 and 128, and it takes about 0.1 s per moment.

The moments depend only on the local problem in steps. So the package ships the moments of the built-in kernels that
depend on no parameter, for their natural grids, and keeps the others in [the
cache](backends-and-accuracy.md#the-cache).

## Grids

A grid has the nodes $r_j = \varphi(t_j)$ with uniform $t_j$, and the plan integrates in $t$:

$$
g(y) = \int K\bigl(y, \varphi(t)\bigr)\, f\bigl(\varphi(t)\bigr)\, \varphi'(t)\, \mathrm{d}t .
$$

**The type of a point survives the map.** A factor $\lvert r - \rho \rvert^{\alpha}$ with $\rho = \varphi(\sigma)$
becomes

$$
\lvert \varphi(t) - \varphi(\sigma) \rvert^{\alpha} = \lvert t - \sigma \rvert^{\alpha} \left\lvert \frac{\varphi(t) - \varphi(\sigma)}{t - \sigma} \right\rvert^{\alpha} .
$$

The second factor is smooth and goes into $u$ with $\varphi'$, so the weights above apply in $t$. A log factor
$\log \lvert r - \rho \rvert$ becomes $\log \lvert t - \sigma \rvert$ plus the log of the same smooth ratio.

**The location of a point does not.** Take the Abel kernel with $y = \varphi(s)$. The point $r = y$ stays at $t = s$,
but the point $r = -y$ moves with the map:

| grid | map | $r = -y$ lies at | weights |
|---|---|---|---|
| Uniform | $r = t$ | $t = -s$, $2n$ steps away | tables in $n$ |
| Sinh | $r = r_0 \sinh t$ | $t = -s$ | the same tables in $n$, with smooth factors in $u$ |
| Log | $r = r_0 e^t$ | $t = s + \mathrm{i}\pi$, $\pi/h$ steps off the axis | universal weights at every $y$ where $\pi/h$ lies past end reach, 172 steps at the default order and `eps`; nearer, by Euler-Maclaurin at $y$ and folded at the far end, with weights that all outputs share, since $\varphi(t) + y = y\,(e^{t - s} + 1)$. From $h = 0.0365$ the point $r = y$ takes an axis shape, and the weights at $y$ and at the far end come from Euler-Maclaurin per output |
| Atomic | $r = r_0 (e^t - 1)$ | $t = \ln(1 - y/r_0)$: between nodes for $y < r_0$, off the axis for $y > r_0$ | per output for $y < r_0$; for $y > r_0$ with the reaches of the Log row, per output |

On a Sinh grid $\sinh^2 t - \sinh^2 s = \sinh(t - s) \sinh(t + s)$, so with $t = h (n + \xi)$ and $s = h n$ the kernel
is $w_n(\xi)$ times a smooth factor:

$$
\frac{r}{\sqrt{r^2 - y^2}} = \frac{n + \xi}{\sqrt{\xi (\xi + 2n)}} \cdot \frac{\operatorname{sinhc}(t)}{\sqrt{\operatorname{sinhc}(h \xi)\, \operatorname{sinhc}\bigl(h (\xi + 2n)\bigr)}}, \qquad \operatorname{sinhc}(x) = \frac{\sinh x}{x} .
$$

On a Log grid the kernel is $(1 - e^{-2\tau})^{-1/2}$ with $\tau = t - s$, a function of $t - s$ alone. A real point
$\sigma$ that a map sends off the axis has its exponent $\alpha$ at $\tau$ and at $\bar\tau$, since
$\varphi(\bar\tau) = \varphi(\tau)$. Beyond reach it stays in $u$. Within reach $W$ holds it as a pair factor
$\lvert t - \tau \rvert^{2\alpha}$, and $u$ takes the smooth factor
$\bigl(\lvert \varphi(t) - \sigma \rvert / \lvert t - \tau \rvert^2\bigr)^{\alpha}$. A map can send $\sigma$ to more
points than $\tau$ and $\bar\tau$: on Log and Atomic grids to $\tau + 2\pi\mathrm{i}m$, on DoubleExp grids to the
other branches of the Lambert W, which near the first node lie about three times as far off the axis. For
$-1 \le \alpha < 0$ without logs or an odd sign, on these grids $W$ holds the whole factor, every such point at once.
Below $-1$, $u\,\varphi'$ would grow like $\varphi^{\alpha + 1}$ towards the start, faster than the corrections follow,
and $W$ holds the pair alone. With
$\varphi(t) - \sigma = c\,(e^{g} + 1)$ and $g$ real on the axis, $W$ holds $(1 + e^{-g})^{\alpha}$ and $u$ takes
$(c\,e^{g})^{\alpha}$. On Log and Atomic grids $g = t - \operatorname{Re}\tau$, a function of the distance in steps,
and on Log grids, where $\operatorname{Re}\tau = s$, all outputs share the weights. On DoubleExp grids
$g = t - e^{-t} - \log(\lvert\sigma\rvert / r_0)$.

The point $r = y$ that stays at $t = s$ has further preimages off the axis: $\varphi(t) = y$ at $t = s + 2\pi\mathrm{i}m$
on Log and Atomic grids, $2\pi/h$ steps apart, and on DoubleExp grids at roots that near the first node come as close
to the axis as a few steps. Where one lies within end reach, a kernel point with $-1 \le \alpha < 0$ and no logs, odd
or not, takes an axis shape: with $\varphi(t) - y = c\,(e^{g} - 1)$, $g = t - s$ on Log and Atomic grids and
$g = t - e^{-t} - (s - e^{-s})$ on DoubleExp grids, $W$ holds $\lvert\varphi(t) - y\rvert^{\alpha}\varphi'(t)/\varphi'(s)$
up to a constant, every root at once, and $u$ takes the rest of the kernel times the data.

**Toeplitz forms.** Where $K\bigl(\varphi(s), \varphi(t)\bigr)\, \varphi'(t)$ is a function of $t - s$ times factors of
each output and each node, the matrix of $T$ is Toeplitz. That holds for difference kernels, functions of $y - r$, on
Uniform grids, and for homogeneous kernels of degree $q$, with $K(c y, c r) = c^q K(y, r)$, on Log grids, with the
factor $y^{q + 1}$ of each output. The FMM then shares its operators between boxes, and the FFT applies.

## The fast multipole method

$T$ is a dense matrix of $n^2$ entries. The FMM builds a binary tree of boxes in $t$, with the depth
$\lfloor \log_2 (n/p) \rfloor$. For a pair of boxes far enough apart, it interpolates the kernel in both variables on
$p$ Chebyshev nodes per box, after Fong and Darve (2009) and Tausch (2012), so that the block of the pair becomes a
product of rank $p$. The other pairs split down to the leaves and are summed directly. The order is
$p = \max(4, \lfloor 1 - 0.55 \ln(2\varepsilon) \rfloor)$, 19 at the default `eps`.

- **Exponential shift.** The FMM interpolates $\tilde K(s, t)\, e^{\lambda (t - s)}$, with one rate $\lambda$ per side,
  fitted to the samples of the kernel at plan time, and moves the factor $e^{-\lambda (t - s)}$ into the expansions. So
  kernels that decay or grow exponentially keep their accuracy relative to each output far out.
- **Far pairs.** A pair is far only where no declared point of the kernel, real or complex, comes near the source box,
  and where the shifted kernel at the $p \times p$ nodes is resolved: its last two Chebyshev coefficients in each
  variable lie below the floor times its least sample. Where the samples change sign, the coefficients lie below the
  floor times the largest sample, and below the floor times the smallest row or, at every node, about a tenth of the
  error that the accuracy goal allows: the floor times the sample plus
  $u (\lvert s\, \partial_s K \rvert + \lvert t\, \partial_t K \rvert)$, or $u \lvert (t - s)\, \partial_t K \rvert$ on
  a Toeplitz form; a pair under that last bar also needs its interpolant within half the allowed error at the $p + 1$
  Chebyshev extrema in each variable. The floor is the largest of $\varepsilon$, four times the unit roundoff $u$ and
  the rounding noise of the samples.
- **Shared operators.** On a Toeplitz form one operator serves every far pair of a level with the same offset and rate.
  Other kernels store an operator per pair, 15 to 30 times $n p$ bytes, plus 0.5 to 2 kB per node for the pairs
  near the diagonal, which it sums directly. At the default `eps` a narrow Gaussian on a grid that does not share
  operators takes the most, up to about 10 kB per node.
- **Large `eps`.** For `eps` above $3.5 \times 10^{-4}$, $p = 4$, and the FMM can keep far more near the diagonal: a
  Gaussian with $\sigma = 0.05$ on a Sinh grid of 20000 nodes keeps 56 kB per node, 14 times as much as at the
  default `eps`, and other widths up to about 130 kB per node.
- **Underflow.** A pair whose terms all lie below the smallest normal float drops out, which adds at most that float
  times $\sum_j \lvert f_j \rvert$ to an output.

## The H² matrix

The H² backend builds the far field of $T$ from samples of the kernel alone, on the tree of boxes of the FMM. Each
box takes a basis from interpolative decompositions of sampled rows, nested from the leaves up, so that the block of
a far pair becomes a product through the two bases. On a Toeplitz form the boxes share their bases.

- **Checks.** As in adaptive quadrature, it checks every far pair against exact terms at rows that it draws, splits
  the pairs that fail, and sums them exactly at the leaves.
- **Rounding.** Below the default `eps`, and where its ranks pass 50, its checks stop at the rounding of the products
  of its bases, $2 (m + 1)$ times the machine epsilon at rank $m$: on an oscillating kernel at rank 236 single
  sources reach 120 times the machine epsilon. On a Toeplitz form whose kernel takes both signs, they also stop at
  the rounding of the samples in rows of both signs, which grows with the spread of the values in a row.
- **Measured.** At the default `eps` on 2048 nodes, `Sampled` values of $\cos(kx) / (1 + x^2 / 25)$ at $k = 10$
  and 40 and a `Fitted` Airy function keep the outputs of random data, blocks, spikes and a cosine within 92 to 500
  times the machine epsilon of the largest $\sum_j \lvert K_{ij} f_j \rvert$ of the result, about
  $2 \times 10^{-14}$ to $1.1 \times 10^{-13}$.

## Singular data and results

A form writes a function as

$$
f(r) = S(r) \Big[ f_0(r) + \sum_e R_e(r)\, f_e(r) \Big],
$$

with declared factors $S$ and $R_e$ and smooth $f_0$ and $f_e$ ([forms and chains](forms-and-chains.md)).

- A factor $S$ of the data is one more declared factor in every term. It needs no new kind of weights, only new sites
  where its points meet the points of the kernel and the grid ends. A data point is a later site than the kernel points,
  so its moments hold their factors after their corrections, and where it lies on one of them the two are one site.
- A factor $R$ of the result makes the plan return $g/R$, so the coefficient of each term gains $1/R(y)$. At an output
  where $R$ is infinite, the row is the limit of the local problem as the output approaches the point: a limit row.
  Where $R$ is zero at an output, the plan raises.
- The extra families $R_e$ are corrected on the samples themselves.

**Extra families on samples.** Let the integrand near an end at $x = 0$ be $\Phi(x) = \sum_c x^{\gamma_c} u_c(x)$, known
only as samples $\Phi_j$, with $\gamma_0 = 0$ for the smooth part. The correction $h \sum_{j \in S} e_j \Phi_j$ corrects
every family at the same time if

$$
\sum_{j \in S} e_j\, (j + \theta)^{\gamma_c + m} = -\zeta(-\gamma_c - m, a), \qquad m < k - \gamma_c ,
$$

for every $c$, which corrects each family to the order $k + 1$ of the smooth part. Logs follow from the derivative in
$\gamma$, and near the points of the kernel the right side becomes $-Z^{(c)}_m$, the moments of $w$ times the factor of
the family. Families with $\gamma_c \ge k$ need no correction. The system has more conditions than the $k$ of the smooth
part, so it takes wider stencils and the weights of minimum norm, solved at 80 digits from moments of 40. The weights
grow past the 7 of smooth data: at order 10 on 160 nodes, with noise of $10^{-16}$ on the samples, the
weights at a grid end reach $4 \times 10^2$ for $x^{1/2}$, $x^{3/2}$ and $x^2 \log x$, with errors up to
$1.2 \times 10^{-13}$, $6 \times 10^4$ for $x^{-1/2}$, with $2.0 \times 10^{-12}$, and about $10^9$ for
$x^{1/2} \log x$, with $7.6 \times 10^{-10}$. Where a weight passes $10^9$, which leaves fewer than 7 digits, the plan
warns, since a lower order is then more accurate. Near a grid end the weights of $x^{1/2} \log x$ grow further: at order
6 on 41 nodes to $5 \times 10^8$ on the end node, with an error of $4 \times 10^{-9}$, and to $10^{14}$ half a step from
it, where the plan warns.

**Meeting points.** Near a value $y_*$ where declared points meet as $y$ varies,

$$
g(y) = g_0(y) + \lvert y - y_* \rvert^{\gamma} \bigl( \log \lvert y - y_* \rvert \bigr)^{p} g_1(y), \qquad \gamma = 1 + \sum_i \alpha_i ,
$$

with the sum over the exponents of the factors that meet, smooth $g_0$ and $g_1$, and $p$ the number of logs of the
factors that meet. A complex point counts $\alpha/2$, since its declaration stands for the conjugate pair. For the
samples $g/R$ the order $s$ of $1/R$ at $y_*$ adds to $\gamma$, and where $s$ is not whole, $g_0/R$ adds the terms
$\lvert y - y_* \rvert^{s + m}$. A log more appears where $\gamma + m$, for $m = 0, 1, \dots$, equals a power in the
series of $g_0$. A complex meeting point $y_*$ stands for the conjugate pair, and its family is declared like a data
factor there, with the exponent $2\gamma$.
The rule gives the lowest exponent that can occur and a superset of the terms, and cancellations can remove some, as the
zeros of the Beta function below show:

| transform | data | result near the point |
|---|---|---|
| Abel, `abel()` | $e^{-r}$ | $2 y K_1(y) = 2 + y^2 \log(y/2) + O(y^2)$ |
| Abel | $r^{\beta + m}$ | $B\bigl(-\tfrac{\beta + 1 + m}{2}, \tfrac12\bigr)\, y^{\beta + 1 + m}$ plus the regular series; poles give logs, and the term is zero where $\beta + m$ is an even integer $\ge 0$ |
| openAbel's mode $-2$ | $h = r^m$ | $H = B\bigl(\tfrac{2 - m}{2}, \tfrac12\bigr)\, y^m$: $y^m \log y$ for even $m \ge 2$, zero for odd $m \ge 3$ |
| Abel | $1/(r^2 + c^2)$ | $\pi/\sqrt{y^2 + c^2} = \pi \lvert y - \mathrm{i} c \rvert^{-1}$ on real $y$, the family `power(-1, at=1j * c)` |
| Hilbert | a jump at $a$ | $\log \lvert y - a \rvert$ |

**Why a result is not split.** The split $g = g_0 + \lvert y - y_* \rvert^{\gamma} g_1$ is fixed only asymptotically at
$y_*$: the Taylor coefficients of $g_1$ are defined there, and $g_1$ away from $y_*$ is not. A local polynomial for
$g_1$ from $k$ nodes, extended over $L$ nodes, multiplies the rounding errors by about $(2L)^k$. So a plan returns the
samples of $g$, or of $g/R$, and passes the families on as declarations, and the next plan corrects them on the samples.

## The stored tables

The tests compute the stored tables of openAbel 0.7.0 and the 2020 openConv for the orders 1 to 19 again from the system
above, at 40 digits:

| table | $\alpha$ | $\theta$ | stencil | largest difference |
|---|---|---|---|---|
| openConv `coeffs_smooth_XX` | $0$ | $0$ | $S_+$, stored mirrored | $2 \times 10^{-17}$, absolute |
| openAbel `coeffs_inv_sqrt_sing_XX` | $-\tfrac12$ | $0$ | $S_-$, the mirror image of $S_+$ | $0$ |
| openAbel `coeffs_inv_sqrt_diff_sq*_sing_large_XX`, row 0 | $-\tfrac12$ | $0$ | $S_+$ | $0$ |

The tables of openAbel near $y = 0$ are the weights of $Z_m(n)$: for the kernel $r/\sqrt{r^2 - y^2}$ the rule gives
every row of `coeffs_inv_sqrt_diff_sq_lin_sing_small_XX`, from $n = 0$ to 128, to the bit. The 2020 openConv tables
store $c_j = d_{-j} - \tfrac12 \delta_{j0}$: the term $-\tfrac12 \delta_{j0}$ removes the end weight that the
trapezoidal rule carries, and the mirror image fits their use at the right end. So the large-$y$ weights of openAbel and
the smooth corrections of the 2020 openConv are one Vandermonde system with a zeta right side, for two values of
$\alpha$.

## References

- I. Navot, *An extension of the Euler-Maclaurin summation formula to functions with a branch singularity*, J. Math. and
  Phys. 40 (1961) 271-276. [doi:10.1002/sapm1961401271](https://onlinelibrary.wiley.com/doi/abs/10.1002/sapm1961401271).
  The expansion of the first section.
- S. Kapur, V. Rokhlin, *High-order corrected trapezoidal quadrature rules for singular functions*, SIAM J. Numer. Anal.
  34 (1997) 1331-1356. [doi:10.1137/S0036142995287847](https://dx.doi.org/10.1137/S0036142995287847). Weight tables for
  $\lvert x \rvert^{\lambda}$ and $\log \lvert x \rvert$.
- B. Wu, P.-G. Martinsson, *Zeta correction: a new approach to constructing corrected trapezoidal quadrature rules for
  singular integral operators*, Adv. Comput. Math. (2021).
  [doi:10.1007/s10444-021-09872-9](https://doi.org/10.1007/s10444-021-09872-9).
- B. Wu, *An extension of the Euler-Maclaurin summation formula to nearly singular functions*,
  [arXiv:2409.19192](https://arxiv.org/abs/2409.19192). Nearly singular factors kept exact, as $w_n$ is here, for poles
  near an interior point.
- W. Fong, E. Darve, *The black-box fast multipole method*, J. Comput. Phys. 228 (2009) 8712-8725. Chebyshev
  interpolation for any smooth kernel.
- J. Tausch, *Fast Nyström methods for parabolic boundary integral equations*, in: Fast Boundary Element Methods in
  Engineering and Industrial Applications, Lecture Notes in Applied and Computational Mechanics 63, Springer (2012)
  185-219. [doi:10.1007/978-3-642-25670-7_6](https://doi.org/10.1007/978-3-642-25670-7_6). The Chebyshev interpolation
  FMM that openAbel and the 2020 openConv adapted.
