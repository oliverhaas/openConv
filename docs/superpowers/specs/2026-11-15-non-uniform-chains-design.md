# Non-uniform chains: design for M8

Date: 2026-11-15. Extends `2026-09-28-openconv-core-design.md` (the core spec), Sections 6.4, 7, 8 and 19. Status: approved on 2026-11-15.

## 1. Intent

The author's chain: the Abel transform of $f$ gives $f_a$, the Abel transform of $g$ gives $g_a$, and the result is the convolution $f_a * g_a$ of the two radial functions. In the author's words: "If we can make non uniform chains happen, we can always use sinh tanh grids and similar, don't need end corrections, and singularities are also no real worry anymore." And on how: "When convolving we should be able to split the integral at 0 for both the integration kernel and the function being convolved, no? ... for a numerically calculated kernel this implies interpolation I guess since during convolution the grids don't align anymore if it's not a uniform grid."

On master (`bb211ce`) the first two steps work on every grid: the Abel transform of $e^{-r}$ on a mapped grid with a double exponential map at $r = 0$ has an error of $8.0 \times 10^{-13}$ with no family declared. The third step does not:

- `Sampled` takes samples at the offsets of the plan, so only on Uniform grids for difference kernels (core spec 6.4).
- `Fitted` holds only a smooth function times declared factors. It refuses $g_a(x) = 2 \lvert x \rvert K_1(\lvert x \rvert)$, which carries $x^2 \log \lvert x \rvert$ at $x = 0$.
- A declared kernel needs a closed form, which a computed $g_a$ does not have.

M8 adds kernels from samples on their own grid, on every grid, by local product integration (core spec 19), and a built-in double exponential grid.

## 2. What the probes showed

The $e^{-r}$ chain: $f = g = e^{-r}$, $f_a = g_a = 2 r K_1(r)$, and the even convolution $\int_{-\infty}^{\infty} f_a(r)\, g_a(y - r)\, \mathrm{d}r = \tfrac{\pi^2}{4} e^{-y} (3 + 3y + y^2)$. The Abel steps are openConv plans; the convolution is a probe in Python. Data grids reach $r = 36$, kernel grids $r = 73$; outputs are the nodes below $r = 30$. The DE map is $r = r_0 \exp(t - e^{-t})$ with $r_0 = 1/2$, from $r = 10^{-15}$. Scripts: `split_any2.py`, `window.py`, `window2.py` and `window3.py` in the session scratchpad, folder `pipeline`.

Two routes, both in $t$ of each grid with $f_a$ and $g_a$ interpolated by Lagrange polynomials of degree 9:

- **Route A, split per output.** Each output $y$ splits the integral at $r = 0$ and $r = y$: $\int_0^y f_a(r) g_a(y - r)\,\mathrm{d}r + \int_0^\infty f_a(y + x) g_a(x)\,\mathrm{d}x + \int_0^\infty f_a(r) g_a(y + r)\,\mathrm{d}r$, by tanh-sinh and exp-sinh rules. It needs about 435 quadrature nodes per output for $4 \times 10^{-14}$ and 219 for $3 \times 10^{-10}$, and each output reads every node of $f_a$.
- **Route B, trapezoid and windows.** $T$ is the trapezoid in $t$ on the data grid with the folded kernel $g_a(\lvert y - r \rvert) + g_a(y + r)$ interpolated from its grid. A window of 10 nodes on each side of $r = y$, and on grids through $r = 0$ a window at $r = 0$, adds the window's integral by tanh-sinh pieces split at $r = y$ (129 nodes per piece) minus $T$ on the window and Euler-Maclaurin terms ($B_2$ to $B_{12}$) at the window's inner ends. Overlapping windows merge.

Largest error over the outputs:

| grid | $f_a$ (Abel plan) | route A | route B | route B, exact $f_a$, $g_a$ |
|---|---|---|---|---|
| Uniform, step 1/4 | $8.1 \times 10^{-7}$ | $2.1 \times 10^{-6}$ | $2.1 \times 10^{-6}$ | $4.1 \times 10^{-7}$ |
| Uniform, step 1/8 | $8.3 \times 10^{-9}$ | $7.4 \times 10^{-9}$ | $7.2 \times 10^{-9}$ | $8.4 \times 10^{-9}$ |
| Sinh, $r_0 = 1/2$, $h = 1/64$ | $4.4 \times 10^{-13}$ | $2.2 \times 10^{-12}$ | $2.2 \times 10^{-12}$ | $1.3 \times 10^{-13}$ |
| Atomic, $r_0 = 1/2$, $h = 1/64$ | $7.1 \times 10^{-13}$ | $3.6 \times 10^{-12}$ | $3.5 \times 10^{-12}$ | $1.4 \times 10^{-13}$ |
| Log, $r_0 = 10^{-13}$, $h = 1/64$ | $4.7 \times 10^{-13}$ | $2.4 \times 10^{-12}$ | $2.3 \times 10^{-12}$ | $8.0 \times 10^{-13}$ |
| DE map, $h = 1/64$ | $8.0 \times 10^{-13}$ | $4.0 \times 10^{-12}$ | $4.0 \times 10^{-12}$ | $8.6 \times 10^{-14}$ |
| DE map, $h = 1/128$ | $9.3 \times 10^{-15}$ | $4.2 \times 10^{-14}$ | $3.5 \times 10^{-14}$ | $1.2 \times 10^{-14}$ |

- On Uniform, Sinh and Atomic grids both routes fit the family $r^2 \log r$ near $r = 0$ (Section 6.2). Without the fit, route A has errors of $2.0 \times 10^{-4}$ (Uniform, step 1/8), $4.9 \times 10^{-8}$ (Sinh) and $4.8 \times 10^{-8}$ (Atomic). Log and DE grids need no family.
- With the Abel steps of openConv, the chain error is 1 to 5 times the error of $f_a$: the convolution carries the errors of $f_a$ and $g_a$, and $\int \lvert g_a \rvert = 2\pi$.
- On the Log grid the error with exact samples, $8.0 \times 10^{-13}$ at every step, lies at $y \approx 10^{-12}$: the probe leaves out $[0, r_0]$, where the even integrand is about $4 \cdot 2 \cdot 10^{-13}$. Section 6.3 adds that piece.
- Route B has the accuracy of route A at a fraction of its cost: $T$ is a sum on the shared grid, which the FMM computes, and the windows are local. M8 takes route B. Route A stays in the tests as a reference for kernels with no closed form.

## 3. Which grids need what at their ends

The author asked whether only Uniform grids need end corrections. At $r = 0$ the answer depends on the map, not on the name:

| grid | map near $r = 0$ | singular data at $r = 0$ ($r^2 \log r$, $r^\alpha$) | top end, decaying data | top end, data that stop at a finite value |
|---|---|---|---|---|
| Uniform | linear | needs a form | nothing | end window |
| Sinh, Atomic | linear: $r = r_0 \sinh t$, $r_0 (e^t - 1)$ | needs a form | nothing | end window |
| Log | $r = r_0 e^t$: $r = 0$ at $t = -\infty$ | nothing for $r^2 \log r$; a data factor for $r^\alpha$, $\alpha < 0$ | nothing | end window |
| DoubleExp (Section 6.8) | $r = r_0 \exp(t - e^{-t})$ | nothing for $r^2 \log r$; a data factor for $r^\alpha$, $\alpha < 0$ | nothing | end window |

openConv's Sinh grid is not a sinh-tanh grid: it passes through $r = 0$ with a finite slope, as Uniform does, and grades the steps only far from 0. The DE map of the probes is the sinh-tanh type, and Section 6.8 makes it a built-in grid. A finite top end with a nonzero value needs a correction on every grid; a grid that runs out where the data have decayed needs none.

Data $r^\alpha$ with $\alpha < 0$ at $r = 0$ take `oc.power(alpha, at=0)` as a data factor on every grid (M8d): without it the plan loses about $r_1^{\alpha + 1}/(\alpha + 1)$ below the first node $r_1$, $4.7 \times 10^{-7}$ for $r^{-1/2}$ at $r_0 = 10^{-13}$ and $1.5 \times 10^{-3}$ at $10^{-6}$.

The kernel's point $r = y$ moves with the output, so no grid places it at $t = \pm\infty$. Every grid needs the window at $r = y$ (Section 6.3).

## 4. Goals

1. **Kernels from samples on their own grid.** `oc.kernels.Sampled(values, grid=W, difference=True, parity=..., form=...)` takes the samples of $\kappa$ at the nodes of `W`, any grid of `openconv.grids`, and plans on any data grid by the product route (Section 6). Without `grid`, `Sampled` keeps its current meaning.
2. **Accuracy of the convolution.** With exact samples of $f_a$ and $g_a$, the $e^{-r}$ chain at the steps of Section 2 has errors of at most $2 \times 10^{-8}$ on Uniform (step 1/8), $10^{-12}$ on Sinh, Atomic and Log ($h = 1/64$) and $10^{-13}$ on DoubleExp ($h = 1/128$).
3. **Accuracy of the chain.** With the Abel steps of openConv, the chain error is at most 10 times the largest error of $f_a$, on the grids and steps of goal 2, and for the Gaussian chain on the same grids.
4. **A double exponential grid.** `oc.grids.DoubleExp(r0, h, n, t0)` (Section 6.8), with parity, tested with every built-in whose tests cover Log grids.
5. **Interpolation for chains.** `oc.interpolate(values, grid, r, form=None)` returns the interpolant of Section 6.2 at the points `r`, so a result moves to another grid.
6. **Speed.** M8c moves the product route into the core (Section 8) with gates set from the M8a measurement.

## 5. Non-goals and anti-goals

Non-goals:

- Homogeneous kernels on their own grid. Homogeneous `Sampled` kernels keep the Log route of core spec 6.4.
- Data families at points other than $r = 0$. A data form with a factor or family elsewhere raises `NotImplementedError` on the product route, naming M8.
- Kernels that are singular away from $x = 0$, such as the Abel transform of data with a jump. The check of Section 6.2 finds them and warns; the plan does not correct them.
- The product route for declared kernels. They keep the moment route of core spec 9.

Anti-goals:

- An FFT path. The product route has none.
- Silent truncation. Where the plan needs $\kappa$ past the last node of `W`, the plan raises, unless the last samples are below `eps` times the largest (Section 6.2).
- A count, size or degree with no `MAX_` limit and a clear `ValueError`.

## 6. Design

### 6.1 The product route

The plan stays $T + C$ (core spec 5). For a data grid with nodes $t_j = t_0 + jh$, $r_j = \varphi(t_j)$, outputs $y_i$ and the kernel $K(y, r) = \kappa(y - r)$, folded under parity to $\kappa(y - r) \pm \kappa(y + r)$ (core spec 7):

- $T_{ij} = h_j\, K(y_i, r_j)\, \varphi'(t_j)$ with the trapezoid weights $h_j$, and $K$ from the interpolant of $\kappa$ on `W`. A node on $r = y_i$ where $\kappa(0)$ is not finite is left out, as in core spec 4.1.
- $C$ holds, per output, the windows of Section 6.3. Each window adds its integral minus $T$ on its nodes minus Euler-Maclaurin terms at its inner ends. All three are linear in the data, so $C$ is a sparse matrix, built at plan time. `execute` is unchanged.

### 6.2 The interpolant

`oc.interpolate`, the kernel's $\kappa$ and the windows' data use one interpolant of samples on a grid:

- Local Lagrange polynomials of degree $p$ in $t$ on the $p + 1$ nearest nodes, centered on the point and shifted to stay inside the grid. At the default order 6, $p = 9$. The nodes are equispaced in $t$, and the Lebesgue constant of a centered stencil of 10 nodes is 1.56; a one-sided stencil at a grid end has 17.9.
- **Logs for the kernel.** Where the samples of $\kappa$ in a stencil have one sign, the polynomial takes $\log \lvert \kappa \rvert$, as `Sampled` does on Uniform grids (core spec 6.4). Interpolation of values loses the relative accuracy of a tail that falls by orders of magnitude within a stencil: for $e^{-r^2}$ on a Log grid with $h = 1/64$, the relative error at a midpoint is $2 \times 10^{-9}$ at $r = 4$ and $2 \times 10^{-4}$ at $r = 6$ by values, and below $2 \times 10^{-15}$ by logs. The data in the windows take values, since $C$ must be linear in them; their error counts against $\sum_j \lvert K_{ij} f_j \rvert$, as for every plan (core spec 11).
- **Families at $r = 0$.** Where the grid holds $r = 0$ and the form declares families there, the interpolant near $r = 0$ (up to $p + 1$ steps from it) is a least-squares fit on the first 16 nodes: a polynomial of degree $p$ in $t$ plus each family times a polynomial of degree 3 in $t$. These are the probe's values.
- **Below the first node**, on grids that start at $r_0 > 0$: least-squares fits as functions of $r$, with the families of the form, each on $m = \max(16, \text{unknowns} + 2)$ nodes by strides 1, 2, 4, ... up to the widest, $\lfloor k / (m - 1) \rfloor$ for the first $r_k$ past node $m - 1$ whose Chebyshev ratio to $r = 0$ is at most 2 ($r_k \ge 3 r_0$ under parity, $9 r_0$ without). Each takes the largest degree $q \le p$ whose Chebyshev growth at $r = 0$ stays within $10^3$; a fit other than the widest needs $q \ge 2$. Under parity the polynomial takes the parity, and each family's polynomial the parity that makes its product with the family have it. Without a form, the fits are polynomials in $r$. A kernel from samples, and each column of `oc.interpolate`, take the fit whose error estimate of the check below plus its rounding is least, so that variation past the first nodes stays out of it, and `oc.interpolate` warns where that estimate passes `eps` times the column's largest sample. A kernel whose first 16 samples lie below `eps` times the largest is 0 below `W`, as past its last node. The data take the widest fit, since $C$ must be linear in them, and `estimate_error` adds its error (Section 6.7). Spec change of M9a: the fit took the first 16 nodes, whose reach shrinks with $h$, so that its error on $e^{-r}$ grew from $1.7 \times 10^{-4}$ at $h = 1/32$ to $5.5 \times 10^{-3}$ at $h = 1/128$; a family's polynomial without the parity spent half its columns on terms that an even $r^a B(r)$ does not hold. The review of M9a found that one reach for all lost up to 12 orders where the samples vary within it: `oc.interpolate` of a peak at $r = 1$ from $r_0 = 0.3$ erred by 30 instead of $2.5 \times 10^{-14}$. The data keep that risk, $5.7 \times 10^{-3}$ for such a peak at $h = 1/128$, which `estimate_error` shows; a choice per column at execute would remove it and make $C$ depend on the data. Where the form declares families and the grid starts less than $p + 1$ steps past $r = 0$, at a real $t(0)$, the points from the first node up to $p + 1$ steps from $r = 0$ take the fit in $t$ of the previous bullet on the first 16 nodes, as on grids through 0. The fit in $r$ does not serve there: it lowers its degree to bound its growth at $r = 0$. Spec change of M8f: this text left the nodes above the gap to the stencil, which loses about 5 digits on $r^2 \log r$.
- **Past the last node**: zero, where the last 16 samples are below `eps` times the largest. Elsewhere the plan raises `ValueError` and gives the largest offset it needs and where `W` ends.
- **Check.** The plan compares the interpolant of degree $p$ with that of degree $p + 2$ at the midpoints of `W`. Where they differ by more than `eps` times the largest sample, it warns and gives the $x$ where they differ: a kink, a jump or a family that the form does not declare. Spec change of M9a: below the first node $x_1$ of a `W` that starts past $x = 0$, the plan compares the fit there with the fits on the same nodes two and four degrees lower (one and two lower in each family's polynomial) at $x = x_1 (k + 1/2) / 32$, $k < 32$. With $d_1$ and $d_2$ the largest differences of the first to the second and of the second to the third, it takes the error of the fit as the geometric tail $d_1 \theta / (1 - \theta)$, $\theta = \min(d_1 / d_2, 1/2)$, and warns where that passes `eps` times the largest sample plus $16 \epsilon_{\text{mach}} (L + L')$ times the largest sample on the fit's nodes, with $L$ and $L'$ the largest row sums of the two fits. $d_1$ alone overstated the error 50 to 700 times on smooth kernels and warned at eps = $10^{-10}$ for a Gaussian from $x_1 = 0.3$; the tail is within 0.2 to 1 times the error on smooth kernels and 2.4 to 11 times low on kinks and undeclared families, whose errors lie far above `eps`. The same estimate chooses among the fits of the previous bullet.
- Parity: $\kappa$ of `parity="even"` or `"odd"` takes $\kappa(\lvert x \rvert)$ or $\operatorname{sign}(x)\,\kappa(\lvert x \rvert)$, so `W` needs only $x \ge 0$. Without parity, `W` must reach every offset of the plan, $x < 0$ included, or the plan raises.

### 6.3 Windows

Windows lie where the integrand is not smooth in $t$:

- at $r = y_i$, for every output;
- at $r = 0$, on grids that hold $r = 0$, and on every grid under parity, where the window integrates from $r = 0$ (the probe's Log error of Section 2);
- at each finite end of the data grid where the integrand has not decayed below `eps` times its largest value.

A window around a point spans $d$ nodes on each side, $d = 10$ at the default order. A window that ends within $s$ nodes of a grid end runs to that end, where $s$ is the half-width of the Euler-Maclaurin stencil, $s = 6$ at the default order (terms $B_2$ to $B_{12}$). Windows less than $2s + 1$ nodes apart merge.

A window's integral splits at $r = y_i$ and at $r = 0$ where they lie inside, and takes a tanh-sinh rule on each piece: step $1/16$ on $u \in [-4, 4]$, 129 nodes, at the default `eps`. The distance to $r = y_i$ comes from the piece's end, not from $y_i - x$, so that $\kappa$ near $x = 0$ keeps its digits. The integrand is $S(x)\, F(x)\, K(y_i, x)$, with the data factors $S$ of the form, the interpolant $F$ of the data and the interpolant of $\kappa$.

The builder ties $p$, $d$, $s$ and the tanh-sinh step to `order` and `eps`, records the rule in the code, and checks it with the tests of Section 9.

### 6.4 Forms

- **Data forms.** Factors and families at $r = 0$: the factors enter $S$ in the windows and in $T$, and the families enter the fit of Section 6.2. Factors or families at other points raise `NotImplementedError` (Section 5).
- **Kernel forms.** `form=` of `Sampled` declares the families of $\kappa$ at $x = 0$ (core spec 6.4). They enter the interpolant of $\kappa$ near $x = 0$ on grids `W` that hold $x = 0$, and below the first node elsewhere.
- **Result forms.** The result factors divide each output, as in core spec 8. An output where a result factor is infinite raises `NotImplementedError`: the product route has no limit rows. Extra families of a result form are listed by `summary`, as for every plan.

### 6.5 Parity

`Conv(parity="even")` or `"odd"` declares the parity of the data and folds the plan (core spec 7). On the product route the fold holds on every grid, Uniform, Sinh, Atomic, Log, DoubleExp and Mapped, since the windows integrate from $r = 0$. A kernel without parity under a folded plan needs `W` to reach $x < 0$ (Section 6.2).

### 6.6 Backends

- **Dense:** $T$ as a matrix, with $K$ at every pair from the interpolant.
- **FMM:** the far field takes $K$ from the interpolant at its Chebyshev points. $\kappa$ is smooth away from $x = 0$ (Section 5), which the FMM needs. The near field takes the pairs as the dense backend does.
- `backend="auto"` chooses as for other kernels (core spec 11).

### 6.7 Diagnostics

- `estimate_error` plans on every second and every fourth node, as for every plan. The kernel keeps its own grid `W`.
- `summary` names the route ("product"), the windows per output, the interpolation degree and the result of the check of Section 6.2.
- Spec change of M9a: under parity, on a data grid that starts at $r_0 > 0$, the plans on every second and every fourth node fit the data below their first node alike, so their differences miss the error of that fit. `estimate_error` takes the larger of the Richardson estimate and the gap part of $C$ applied to the difference of the fit and the fit two degrees lower, times the tail factor $\theta / (1 - \theta)$ of the check of Section 6.2, with $\theta$ per column of the data. `summary` names the fit of the data and the fit of the kernel below a first node, with the result of the check.

### 6.8 The DoubleExp grid

`oc.grids.DoubleExp(r0, h, n, t0)`: $r = r_0 \exp(t - e^{-t})$, $t_j = t_0 + jh$. It is the double exponential map for integrands that decay like $e^{-r}$ (Mori and Sugihara 2001). $r = 0$ lies at $t = -\infty$, where $r$ falls double exponentially; at the top end $r$ grows like $r_0 e^t$, as on a Log grid.

- **Inverse.** $t = s + W_0(e^{-s})$ with $s = \log(r / r_0)$, complex and analytic for complex $r$, with $r = 0$ at $t = -\infty$, as core spec 7 needs for points off the axis.
- **Parity.** The fold of a Log grid (core spec 7) holds on DoubleExp grids, for every kernel.
- **Built-ins.** Every built-in whose accuracy tests cover Log grids runs the same tests on DoubleExp grids. Where they pass, DoubleExp joins the grids of that built-in and the warning of core spec 6.5 goes away. Where they fail, the test records the error and the warning stays.
- **Abel's point $r = -y$** maps off the axis, and on this map it comes within reach of the nodes for $h$ above about $0.018$ (the probe at $r_0 = 1/2$). M8b raised `NotImplementedError` there with the bound for the grid's $r_0$. M8e holds the point within reach (Section 8); only a point with log factors, an odd sign or an extra family still raises with the bound. Near the first node the map has a second preimage of $-y$ at about three times the lift, which comes within reach from $h = 0.077$ at $t_0 = -3$: it stays in $u$, and the plan warns with the step that moves it beyond reach. Stieltjes with $e^{-r^2}$ at order 6 from $r_0 = 1/2$ then errs by up to $1.3 \times 10^{-4}$ at $h = 1/8$ (against $2.2 \times 10^{-3}$ with both in $u$), $2.4 \times 10^{-4}$ at $h = 1/16$ from $t_0 = -4$ and $2.2 \times 10^{-3}$ from $t_0 = -5$ (M8e final review).

New `MAX_` limits, each with a `ValueError` that names it: the interpolation degree, the nodes of the fit at $r = 0$, the window half-width, the tanh-sinh nodes per piece, the windows per output, and the nodes of `W` (the `MAX_NODES` of the grids).

## 7. Tests

- The $e^{-r}$ chain and the Gaussian chain on every grid of Section 2 at the bounds of goals 2 and 3, with exact samples and with the Abel plans of openConv.
- A `Sampled` kernel on its own grid, sampled from a built-in difference kernel (the Gaussian, the exponential), agrees with that built-in's plan on the same data grid to 10 times the larger of their error estimates.
- Route A as a reference for a kernel with no closed form: $g_a$ of $g = 1/(1 + r^2)^2$.
- Each error: `W` too short with samples that do not decay, `W` without $x < 0$ for a kernel without parity, data forms with points other than $r = 0$, result factors that are infinite at an output, each `MAX_` limit.
- The check of Section 6.2 warns for a kernel with a kink at $x = 1$ and stays silent for $g_a$ with its declared family.
- `oc.interpolate` on each grid: the values at nodes, the error at midpoints for a smooth function and for $r^2 \log r$ with its form.
- `DoubleExp`: the inverse at real and complex points, parity, the bound in the message of Section 6.8, the built-in tests of Section 6.8.

## 8. Milestones

- **M8a. The product route.** `Sampled(grid=)`, the interpolant, the windows, forms, parity, the dense and FMM backends, `oc.interpolate`, and the tests of goals 1, 2, 3 and 5 on Uniform, Sinh, Atomic, Log and the probe's DE map as a `Mapped` grid. In Python. It measures plan and execute times at $n = 2000$ and $10^4$.
- **M8b. The DoubleExp grid.** Goal 4.
- **M8c. The product route in the core.** The interpolant, the windows and $T$ in C, as M7 did for the moment route. The gates come from M8a: the core's plan at least 10 times faster than the Python plan at $n = 2000$, and `execute` within 2 times of a declared kernel's plan on the same backend.
- **M8d. Docs and examples.** A chain example on every grid, the table of Section 3 in the docs, and the how-to for a kernel from samples.
- **M8e. Real points off the axis within reach** (on the author's go). A real point $\sigma$ that the map sends off the axis within reach has the exponent $\alpha$ at $\tau$ and at $\bar\tau$ (core spec 4.2). $W$ holds it as one pair factor of exponent $2\alpha$, $\lvert t - \tau \rvert^{2\alpha}$, on the Euler-Maclaurin route, the coefficients take $\bigl(\lvert \varphi(t) - \sigma \rvert / \lvert t - \tau \rvert^2\bigr)^{\alpha}$, and $u$ takes $\alpha$ at $\sigma$ beyond reach. That removes the step bound of Section 6.8, except for log factors ($\log\lvert\varphi - \sigma\rvert$ is twice a log in $t$ plus a smooth part), an odd sign and extra families, which still raise, and a second preimage of $\sigma$ within reach stays in $u$ with a warning (Section 6.8). Spec change of M8e: this text said $\alpha/2$ each. Relative errors against mpmath, with "$u$" the point left in $u$:

  | case | $W$ | $u$ |
  |---|---|---|
  | Stieltjes on DoubleExp($r_0 = 1/2$, $h = 1/16$, $n = 90$), $e^{-r^2}$, first 12 outputs, $\theta = 0$ / $\tfrac12$ | 3.1e-6 / 3.0e-6 | 1.7e-4 / 2.6e-4 |
  | $\lvert r - y \rvert^{-1/2}$, data `Form(power(-0.5, at=-0.05))`, $f = 1$, Log($r_0 = 0.1$, $h = 1$, $n = 9$) | 1.13e-5 | 3.9e-5 |

  Range ends left the point in $u$ until M9d2 (core spec 9.1). On DoubleExp at $h = 1/64$ the first Stieltjes outputs stalled near $7 \times 10^{-8}$ (`estimate_error` reported $2.9 \times 10^{-7}$); since M9d2 range ends hold it within end reach, and they err by $4.2 \times 10^{-10}$.

- **M8f. Families above the gap.** On grids that start less than $p + 1$ steps past $r = 0$ (Uniform with `start=h/2`, Sinh and Atomic with `t0=h/2`), the families of a form hold on the nodes up to $p + 1$ steps from $r = 0$ (Section 6.2), in Python and in the core. Errors with the family $r^2 \log r$ declared:

  | case | before | M8f |
  |---|---|---|
  | `oc.interpolate` of $e^{-r} + r^2 \log r \cos r$ at the first 16 midpoints, Sinh / Atomic ($h = 1/32$, `t0=h/2`) | 5.8e-7 / 5.6e-7 | 3.4e-12 / 2.9e-12 |
  | the same, Uniform ($h = 1/16$) from `start=h/2` / from 9 steps | 9.3e-6 / 4.4e-10 | 9.9e-11 / 7.2e-11 |
  | convolution of $2 r K_1(r)$ with itself, kernel and data from half a step, Sinh / Atomic ($h = 1/64$) | 6.6e-9 / 6.5e-9, warns | 1.6e-13 / 1.7e-13 |

  The final review found that the fit in $r$ of the gap, first used above the first node, lost up to 640 times on gaps of 4 to 9 steps: it lowers its degree for $r = 0$. The fit in $t$ replaced it there, and a map with no real $t(0)$ takes no zone.

- **M9a. The gap below the first node.** The fit below the first node keeps its reach as $h$ falls (Section 6.2), in Python and in the core; the check of Section 6.2 covers the kernel below the first node of `W`, and `estimate_error` adds the error of the data's fit there (Section 6.7). Uniform grids from $r_0 = 0.3$:

  | case | before | M9a |
  |---|---|---|
  | `oc.interpolate` of $e^{-r}$ below the first node, $h = 1/32$ / $1/64$ / $1/128$ | 1.7e-4 / 8.0e-4 / 5.5e-3 | 4.1e-7 / 4.1e-7 / 4.1e-7, warns |
  | `oc.interpolate` of a peak $e^{-(r - 1)^2 / 0.01}$ below the first node, $h = 1/128$ | 2.5e-14 | 2.5e-14 |
  | Gaussian kernel ($W$: $h = 1/128$ from 0) with data $e^{-r^2}$, even, $r < 4$, $h = 1/32$ / $1/64$ / $1/128$ | 5.0e-12 / 7.8e-9 / 2.6e-6 | 5.0e-12 / 5.0e-12 / 9.2e-13 |
  | the same at $h = 1/32$, $n = 201$, first output: error / estimate, from 0.3 | 5.0e-12 / 3.7e-13 | 5.0e-12 / 1.0e-11 |
  | the same from 0.6 | 3.0e-5 / 2.9e-5 | 8.2e-7 / 1.6e-6 |
  | data $\sqrt r\, e^{-r^2}$ with `power(0.5, at=0)` in the data form, first output: error / estimate | 9.0e-6 / 1.8e-6 | 5.5e-8 / 1.0e-7 |
  | data $e^{-(r - 1)^2 / 0.01}$, even, $h = 1/128$: error / estimate | 6.3e-13 / 5.2e-12 | 5.7e-3 / 5.3e-3 |
  | kernel $e^{-\lvert x \rvert}$ from samples on `W` from 0.3, even | silent | warns |
  | kernel $e^{-x^2} + e^{-((\lvert x \rvert - 1) / 0.1)^2}$ from samples on `W` ($h = 1/128$ from 0.3), even, $\lvert x \rvert < 0.3$ | 1.0e-5, silent | 3.6e-8, warns |
  | kernel $e^{-(\lvert x \rvert - 1)^2 / 0.01}$, the same | 2.4e-14 | 0, as its first samples decayed |

  With a family the remaining error, about $10^{-6}$ for $\sqrt r\, e^{-r^2}$ and $7 \times 10^{-6}$ for $r^{-1/3}$ pointwise below the first node, is the conditioning of telling $A(r) + r^a B(r)$ apart on samples away from $r = 0$; `estimate_error` reports it.

- **M9b. Windows where a rule is spoiled** (not merged: the builder's ruling on the author's request of 2026-11-17 in Section 9; branch `m9b-windows`). The branch chose at `execute`, per output and column, between the moment rule and a window of degree 9 on the data. It gained 10 to 100 times at order 6 on mapped grids, but the choice made `execute` nonlinear in the data, no choice at plan time is right for all data, and plans took up to 160 times longer. On Log, Sinh and Atomic grids the errors it removed are the truncation of order 6, not a spoiled rule: holding the point $r = -y$ moved the error of the Abel transform of $e^{-r^2}$ on Log at $h = 1/16$ from 5.9e-8 to 5.7e-8, and order 10 gives 4.4e-10, 2.5e-9 and 7.2e-10 on Log, Atomic and Sinh. The one spoiled case is Stieltjes at the DoubleExp start. On DoubleExp($r_0 = 1/2$) with $e^{-r^2}$, its first 12 outputs err by 3.1e-6, 1.1e-6 and 7.3e-8 at order 6 and $h = 1/16$, $1/32$ and $1/64$ (Abel: 1.0e-9, 7.0e-13, 1.6e-15), and by 2.7e-6 at order 10 and $h = 1/32$. The probe of 2026-11-17 puts the cause at the range end of the grid start, not at a second preimage alone. That range end leaves the preimages of $-y$ in $u$: the main one where it lies beyond alias reach (5.5 steps; it lies 4.7 to 6.5 steps off the axis at $h = 1/32$ and 9.5 to 11 at $1/64$), and the second one (6.8 to 12 steps at $h = 1/16$). Its corrections lose digits like $\rho^{-(k+1)}$ out to end reach, 172 steps at order 6. With the support $r > y$ the errors stay (9.9e-7, 4.8e-7, 6.5e-8). Abel is not spoiled because its range starts at the site $y$, which holds $-y$. M9d2 holds the main preimage at range ends within end reach, and M9d3 is to hold the others (M9d).
- **M9c. Benchmarks.** `benchmarks/tables.py` and a docs page: plan and execute times and errors of the Abel transform of $e^{-r^2}$ on each built-in grid, by $n$ up to $10^4$ and by accuracy target.
- **M9d. Every preimage within reach.** M9d1: far factors off the axis take the large-gap series where they lie far enough behind the site, and the Taylor products and Bernoulli tail of Euler-Maclaurin in C, so that holding more preimages costs little (Section 8.38 of the compiled-core spec; DoubleExp $n = 91$ from 1.12 to 0.12 s cold). M9d2 (2026-11-18): range ends and one-sided sites hold the far preimage of $-y$ within end reach where $W$ can pair it (Section 8.39 of the compiled-core spec): `stieltjes()` near the DoubleExp start from 7.3e-8 to 4.2e-10. On Log grids the preimages form a chain $t_y + i\pi(2m + 1)$, and one pair of it changes the error by a constant factor of 0.4 to 1.5 either way. M9d3 (2026-11-20): $W$ holds the whole factor $\lvert\varphi(t) - \sigma\rvert^{\alpha}$ of a real point $\sigma$ that the map sends off the axis, every preimage at once, at sites and range ends (Section 8.40 of the compiled-core spec). With $\varphi(t) - \sigma = c\,(e^{g} + 1)$ and $g$ real on the axis, $W$ holds the shape $(1 + e^{-g})^{\alpha}$, and $u$ keeps $(c\,e^{g})^{\alpha}$ with the data: $\varphi^{\alpha}$ on Log and DoubleExp grids, $(\varphi + r_0)^{\alpha}$ on Atomic grids. On Log and Atomic grids $g = t - \operatorname{Re}\tau$, a function of the distance in steps whose singular points are $\tau + 2\pi\mathrm{i}m$, and on Log grids, where $\operatorname{Re}\tau = s$, all outputs share its weights. On DoubleExp grids $g = t - e^{-t} - \log(\lvert\sigma\rvert / r_0)$, whose singular points are the branches of the Lambert W. Only $-1 \le \alpha < 0$ without logs or an odd sign takes a shape; Sinh and Mapped grids, $\alpha > 0$, $\alpha < -1$ and logs keep the pair of M8e and its warning of a second preimage. Below $-1$, $u\,\varphi' \propto \varphi^{\alpha + 1}(\log\varphi)'$ grows towards the start, where $W$ decays, and order 6 loses digits there: `power(-3, at=-y)` against $e^{-r}$ on DoubleExp($r_0 = 1/2$, $h = 1/16$) errs by 9.0e-2 at the first output with a shape and by 1.1e-3 without. A split of the factor that keeps $u\,\varphi'$ flat for these powers is open. Errors with the data $e^{-r^2}$, relative, of the first 12 outputs, master (`540b5c8`) against M9d3:

  | case | master | M9d3 |
  |---|---|---|
  | `stieltjes()` on DoubleExp($r_0 = 1/2$), $h = 1/16$ / $1/32$ / $1/64$ | 3.0e-6 / 4.3e-8 / 4.2e-10 | 1.9e-11 / 1.5e-13 / 1.2e-15 |
  | `kramers_kronig()` on DoubleExp($r_0 = 1/2$), `output_shift=0.5`, outputs 2 to 12, $h = 1/16$ / $1/32$ | 1.2e-5 / 4.5e-7 | 4.7e-7 / 4.2e-8 |
  | the same, first output | 9.1e-5 / 3.8e-7 | 1.7e-5 / 2.4e-7 |
  | `abel()` on DoubleExp($r_0 = 1/2$), $h = 1/16$ / $1/32$ | 1.0e-9 / 1.6e-12 | 1.7e-10 / 3.4e-13 |
  | `stieltjes()` on Log($r_0 = 10^{-4}$, $h = 1/16$) | 3.6e-15 | 2.2e-16 |
  | `abel()` on Log($r_0 = 0.01$, 8 in $t$), $k = 6$ and $h = 1/16$ / $k = 2$ and $h = 1/32$ | 2.2e-11 / 3.9e-7 | 7.4e-12 / 2.7e-7 |
  | `stieltjes()` on Atomic($r_0 = 0.01$, $h = 1/8$), `output_shift=0.5` | 1.1e-10 | 1.1e-10 |

  Elsewhere on these grids the errors fall by up to 50 times, in the middle third of `stieltjes()` on DoubleExp at $h = 1/16$, or rise by at most 1.2 times, in the last third of `kramers_kronig()` there. Data that decay slowly towards the last node can lose more: `stieltjes()` against $e^{-r/50}$ on Log($r_0 = 0.1$, $h = 1/16$, $n = 129$) errs by 1.2e-9 at the last output with a shape and by 1.6e-10 without, while against $e^{-r}$ there and at $h = 1/8$ the shape does better. The first output of `kramers_kronig()` keeps most of its error: there the principal value at $+y$ lies next to the grid start, and the map sends that point to complex preimages within reach too, which M9e holds. Cold first plans on DoubleExp grids take 2 to 5.4 times longer (Section 8.40 of the compiled-core spec).
- **M9e. Axis shapes.** A kernel point $y$ on the axis has further roots of $\varphi(t) = y$ off it, $2\pi/h$ steps off on Log and Atomic grids and a few steps off near the DoubleExp start. Where one lies within end reach, $W$ holds the whole factor $\lvert\varphi(t) - y\rvert^{\alpha}$ for $-1 \le \alpha < 0$ without logs, odd or even, and $u$ the rest of the kernel times the data (Section 8.42 of the compiled-core spec). The first output of `kramers_kronig()` on DoubleExp($r_0 = 1/2$, $h = 1/16$) against $(1 + r^2)^{-2}$ errs by 1.2e-11 instead of 1.7e-5, its first output on Log($h = 1/4$) by 1.6e-10 instead of 8.1e-9, and the first 5 outputs of `abel()` on DoubleExp by 8.4e-15 instead of 4.3e-11. Against power-law data the last third of DoubleExp grids loses up to 4 times.

## 9. Who decided what

- 2026-11-14, the author: non-uniform chains "definitely matter"; double exponential grids, so that ends need no families or corrections.
- 2026-11-15, the author: split the convolution at $r = 0$ for the kernel and the data, as openAbel does, with interpolation for kernels from samples. Section 2 tests that idea (route A), and route B keeps it inside windows.
- 2026-11-15, the author: the details are left to the builder ("Not sure about the details though"), and the design must hold for every grid, not only DE grids.
- 2026-11-17, the author: robust algorithms, not workarounds ("We don't want workarounds, we want actually robust algorithms"); and benchmark tables "to understand how fast everything is for differently sized problems", one by number of points up to about $10^4$ and one by accuracy.
- 2026-11-17, the author: the point $r = -y$ of the Abel transform is a near singularity like that of Stieltjes, and "There has to be a way to deal with the "near singularity" similar to actual singularities" (M9d).
- 2026-11-19, the author: M9d3 first, then the head series with lifted factors for cold plans on DoubleExp grids, then the docs and the benchmarks rerun ("Continue, yes...").
- 2026-11-20, the author: continue with the leads ("Continue"); the builder took the first output of `kramers_kronig()` (M9e).

## 10. Left to the builder

- The rule that ties $p$, $d$, $s$ and the tanh-sinh step to `order` and `eps` (Section 6.3).
- The names of the internal modules and the place of the product route in the planner.
- The `MAX_` values (end of Section 6).
- Which tests run in the default suite and which run only as `slow`.
- The shapes of M9d3: their kinds, the grids and exponents that take them, and the rule for a side whose shape decays (Section 8.40 of the compiled-core spec).
- The axis shapes of M9e: their kinds, the tilt between $W$ and $u$, the gate by end reach and the rule for decaying sides (Section 8.42 of the compiled-core spec).
