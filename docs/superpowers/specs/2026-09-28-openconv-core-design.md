# openConv core: design

- **Date:** 2026-09-28.
- **Status:** approved on 2026-09-28. The design was approved section by section on 2026-09-27 (architecture, kernels, grids, weight engine, planner and backends, errors and tests, and the revised backends after the FFT correction) and on 2026-09-28 (singular data and results; the v2 direction of Section 19 and the interfaces v1 keeps open for it). Milestone M0 checked the math items and updated this spec where the checks required it; the verdicts are in Section 18.
- **Background:** the math, with every check and its numbers, is in `notes/end-corrections.md` (Sections 1 to 12), `notes/checks.py` (checks A to I) and `notes/check_j.py` to `notes/check_s.py` (checks J to S). All are local working notes and are not tracked in git. Section 16 says where their content goes.

## 1. Purpose

openConv v1 is a toolkit for one-dimensional integral transforms

$$
g(y) = \int K(y, r)\, f(r)\, \mathrm{d}r
$$

of smooth data $f$ sampled on a grid, with kernels that are singular or nearly singular at points the user declares. Every transform is a plain trapezoidal sum plus a sparse correction,

$$
g = T f + C f ,
$$

where $C$ holds end corrections of arbitrary order at every declared point, support boundary and grid end, and $T$ runs on a dense or fast multipole (FMM) backend.

The goals, as set on 2026-09-27:

- arbitrary kernels, with singularities treated directly or moved by a change of grid;
- automatic end corrections;
- log grids and mixed grids as used in atomic structure codes;
- Chebyshev approximations, in the FMM far field and for kernels of the form "singular factor times Chebyshev fit, possibly times an exponential tail";
- one rule for all singularity types (notes Sections 2 and 6).

A plan also takes the singular structure of its data and of its result (Section 8), so that chains such as Abel transform, convolution, inverse Abel transform stay accurate.

Section 19 sketches the planned next step, quadrature on panels for data given as functions, and lists the interfaces v1 keeps open for it.

openAbel stays a separate, closed package. openConv does not depend on it; its Abel kernels are tested against it.

**Accuracy is per output.** The error of each output is about $\varepsilon \sum_j \lvert K_{ij} f_j \rvert$, relative to what contributes to that output and not to the largest output. An output many decades below the peak keeps its relative accuracy unless its integrand cancels. This is why no default path uses the FFT, whose error scales with the largest output (Section 11).

## 2. Scope

**In v1:**

- Kernels declared as sums of terms: a smooth coefficient times power, odd power and log factors at real or complex points that may depend on $y$ (Section 6). 20 built-in kernels, `Fitted` kernels and `Sampled` kernels.
- Grids uniform in a variable $t$ with a map $r = \varphi(t)$: `Uniform`, `Log`, `Sinh`, `Atomic` and user maps (Section 7). Data that is even or odd about $r = 0$.
- Outputs on the input grid, or on it shifted by a fixed fraction $\theta$ of a step.
- End corrections of order $k$ up to 19 at every declared point, support boundary and grid end. Order 0 is the plain sum, for comparisons.
- Singular data and singular results: data factors, result factors, and extra families corrected on samples (Section 8).
- Backends: dense and FMM. The FFT only as an opt-in comparison.
- Data of shape `(n,)` or `(n, m)`, real or complex. Kernels are real.
- Diagnostics, tests, one example per built-in kernel, how-to and chain examples, and docs.

**Not in v1:**

- Oscillatory kernels (Hankel, Fourier, Airy). They need the oscillation resolved and a high-frequency FMM.
- The inverse Abel transform as a whole, which needs $f'$. Kernel 13 is its kernel, and the user supplies the derivative.
- Kinks and cusps that are not declared, in the data or hidden in a kernel.
- Grids glued from pieces, arbitrary node arrays, separate input and output grids, and arbitrary output points, in the API. The backends take arbitrary points already (Section 19).
- Complex kernels.
- Recomputing the FMM operators at each execute, for $N$ beyond what memory allows.
- Exact chaining, where a plan hands the Taylor coefficients of its result's singular part to the next plan (Section 8).
- Data given as a function or as Chebyshev panels, with quadrature on panels. This is the planned v2 direction, and v1 keeps its interfaces open for it (Section 19).
- `Fitted` kernels in two variables (Section 6.3).
- The FFT as a default or automatic path.

## 3. Success criteria

1. **Tables.** The weight engine regenerates every stored table for $k = 1$ to $19$ (checks A, E and J), apart from two parts that the notebook built otherwise and the tests rebuild as they are (Section 9.6). The rounded weights equal the stored doubles, with three exceptions:
   - openConv `coeffs_smooth`, and its copy `coeffs_smooth_halfShift`, within $2 \times 10^{-17}$ (absolute);
   - the minimum-norm rows of openAbel's `coeffs_inv_sqrt_diff_sq_sing_small`, within $3 \times 10^{-16}$ of the row's largest entry;
   - entries that are zero in exact arithmetic, which the tables store as $0$ or below $10^{-150}$ and the weights give below $10^{-40}$.

   openAbel's tables are named as in 0.7.0. That release dropped `coeffs_inv_sqrt_sing` as unused; it remains in openAbel's history.
2. **Order.** For every built-in kernel on every grid it supports, with smooth reference data, the observed order between $h$ and $h/2$, at the outputs a fixed distance from every meeting point (Section 8), is at most $0.3$ below the order the rule predicts for the least regular site ($k + 1 + \alpha$, with the error divided by $\lvert \log h \rvert^{p}$ at sites with $p$ log factors), until the data resolution or rounding limits it. It can be higher: for kernel 8 with $\nu = \tfrac12$, $\theta = 0$ and $k = 10$ it is $11.55$ at the distance $0.5$ from the grid start, where the rule predicts $k + \tfrac12$ (check M). It can also approach the prediction slowly. For kernel 7 with $\alpha = \tfrac12$, $\theta = \tfrac12$ and $k = 6$ the rule predicts $6.5$. At the distance $0.5$ from the grid end, the end's error term, of order $k + 1$, is not yet small against the power's and partly cancels it, so the order there is $6.07$ between $h = 1/16$ and $1/32$ and $6.20$ between $1/32$ and $1/64$. On a line with no grid end near, it is $6.50$ at every step. The tests take $h = 1/8$, where the far order is $6.99$ (Section 14). Near meeting points criterion 3 applies, and its exception for the Lorentzian holds here too.
3. **Uniform accuracy.** Near merging points, grid ends and declared points the accuracy is uniform in the number of steps $n$ to the meeting: the largest error over the outputs within a fixed distance of it has an observed order of at least $k - 0.3$ between $h$ and $h/2$ (check M), until the data resolution or rounding limits it. It can exceed the error far away, where the order is higher, by a factor that grows as $h \to 0$: for kernel 8 with $\nu = \tfrac12$, $\theta = 0$, $k = 10$ and $h = 1/64$ it is $4 \times 10^{-21}$ at $n = 1$ and $8 \times 10^{-24}$ at $n = 64$. For the Abel kernel with $k = 6$ and $h = 1/64$ it is $10^{-13}$ at every $n$ (check F). The Lorentzian is the exception: with the output on a node and a fixed $a < h$, its error is proportional to $a/h$, so its observed order is $k - 1$ (checks L and P). At $k = 10$ on Log and Atomic grids, on Sinh grids that start at $r = 0$ or half a step from it, and for kernels 12 to 20 on Uniform grids, the errors near the ends approach their order so slowly that rounding sets in first, so there they are held to tolerances (Section 14).
4. **Per-output FMM accuracy.** Every FMM output is within $10\, \varepsilon \sum_j \lvert K_{ij} f_j \rvert + 10\, u \sum_j \kappa_{ij} \lvert K_{ij} f_j \rvert$ of the exact sum of the float64 terms that the backend keeps, including the tails of exponentially decaying kernels. This holds on non-uniform source and target points too (Section 19).
   - $u$ is the machine epsilon, and $\kappa_{ij} \lvert K_{ij} \rvert = \lvert K_{ij} \rvert + \lvert s\, \partial_s K \rvert + \lvert t\, \partial_t K \rvert$ at $(s_i, t_j)$: rounding the points changes each term by that much, so no backend beats the second term.
   - Pairs of boxes whose entries $K_{ij}$ lie below the smallest normal float drop out (Section 11), which adds at most that float times $\sum_j \lvert f_j \rvert$. Where the bound underflows, the error is below the smallest normal float.
   - The dense result is no reference at $\varepsilon = u$, since its own error reaches $10.9\, u \sum_j \lvert K_{ij} f_j \rvert$ (check T).
   - At an output whose kept terms are all zero, such as $y = 0$ on an Atomic grid for kernels 18 and 19 with $l \ge 1$, the bound is 0, and the far field gives the rounding of its interpolation over the box: up to $1.4 \times 10^{-17}$ at $\varepsilon$ from $10^{-12}$ to $10^{-6}$, for data near 1, and 0 at $\varepsilon = u$ (v1 fix pass).
5. **Scaling.** FMM execute time and memory grow linearly in $N$ from $10^4$ to $10^6$: at $10^6$ they are at most $300$ and $200$ times what they are at $10^4$, where the caches still hold the near field. Per-pair operators take at most twice $70\, N p$ bytes, and those of the Gaussian, whose pairs take rates of their own, at most $3.5$ times at $\varepsilon = u$ and $4$ times at the default `eps`, at any width, and more at larger `eps` (Section 11).
6. **Chains.** The chain examples (Section 15) reach the accuracy of their single plans when the forms are declared. When a declared family of a data form or a kernel is removed, `estimate_error` shows the lower order. A family of a result form changes no number of its own plan (Section 8), so removing it shows nothing there (v1 fix pass).
7. **Cross-check.** The Abel built-ins agree with openAbel within the tolerances of both.
8. **Engineering.** CI passes on the matrix of Section 14, `mkdocs build --strict` passes, and a test runs every example.

## 4. Method in brief

### 4.1 The rule

This summarizes notes Sections 2, 3 and 6.

At a site (a declared point, a support boundary or a grid end), measure $t$ in grid units, $\xi = (t - t_*)/h$. The nodes sit at $\xi_j = j + \theta$ with $0 \le \theta < 1$.

Split the integrand into two parts:

- $W$, the product of the declared factors that the site's local problem holds (Section 9.1): its own, and those of earlier sites and of points outside the summed range within reach;
- $u$, everything else: the coefficient, the far factors, the grid distortion, $\varphi'$ and the data.

If the exponents in $W$ add up to $p$, then $W = h^p\, w(\xi)$ and

$$
\int W u \,\mathrm{d}t \approx h \sum_{\xi_j \ne 0} W(\xi_j)\, u(\xi_j) + h^{1 + p} \sum_{j \in S} d_j\, u(\xi_j) .
$$

The first sum leaves out a node on the site. The weights solve

$$
\sum_{j \in S} d_j\, (j + \theta)^m = -Z_m, \qquad m = 0, \dots, k - 1,
$$

with the regularized moments of $w$ over the sides of the site (Section 9):

$$
Z_m = \operatorname{reg} \Bigl[ \sum_{\xi_j \ne 0} w(\xi_j)\, \xi_j^{\,m} - \int w(\xi)\, \xi^m \,\mathrm{d}\xi \Bigr] .
$$

Two cases:

- **One factor.** For $w = \xi^{\alpha}$ on one unbounded side, $Z_m = \zeta(-\alpha - m, a)$, with $a = 1$ for $\theta = 0$ and $a = \theta$ otherwise (Navot 1961). The error is $O(h^{k + 1 + \alpha})$.
- **Log factors.** They make $h^p$ a polynomial in $\log h$, and the weights come as one set per power of $\log h$, or per tuple of powers where logs sit at several points. For a single log this is $d_j \log h + e_j$ with $\sum_j e_j (j + \theta)^m = \zeta'(-\alpha - m, a)$. On a mapped grid the log of a point $\tau$ scales $h$ at each node $t$ by the slope $\lvert \varphi(t) - \varphi(\tau) \rvert / \lvert t - \tau \rvert$, which is smooth (Section 10, step 6).

The weights depend only on $w$, the sides, $\theta$, the stencil $S$ and $k$, and at a later site (Section 9.1) on the offsets and stencils of the earlier ones. They do not depend on $h$, the coefficient or the data.

This one rule does three things:

- It reproduces every stored openConv and openAbel table (checks A, E and J).
- It handles merging points. For the Abel kernel at small $y$, $w_n(\xi) = (n + \xi)/\sqrt{\xi(\xi + 2n)}$ with $n = y/h$, and the error is about $10^{-13}$ uniformly in $y$ (check F).
- It applies unchanged on mapped grids (check C).

**Moments.** Five routes compute $Z_m$ (notes Section 6):

- closed forms (Hurwitz $\zeta$, $\zeta'$, digamma) for a single factor with unbounded sides;
- finite sums and integrals between a site and the earlier sites within reach (Section 9.1);
- the large-$n$ series, when the other points lie tens of steps away (checks J and O);
- the Euler-Maclaurin formula, for unbounded sides with complex points (Section 9.2);
- otherwise, for each unbounded side, the Abel-Plana formula

$$
Z_m = \tfrac12 F(a) - 2 \int_0^\infty \frac{\operatorname{Im} F(a + \mathrm{i} t)}{e^{2\pi t} - 1}\, \mathrm{d}t - \int_0^a F(\xi)\, \mathrm{d}\xi,
\qquad F(\xi) = w(\xi)\, \xi^m ,
$$

  which needs $w$ analytic for $\operatorname{Re} \xi \ge a$. At 40 digits it matches the large-$n$ series to $10^{-39}$ up to $n = 128$ and at $\theta = \tfrac12$ (check H). It costs about $0.1$ s per moment. Near a complex point $\xi_*$ of $w$ both integrals need breakpoints, the one over $[0, a]$ near $\operatorname{Re} \xi_*$ and the one over $t$ near $t = \lvert \operatorname{Im} \xi_* \rvert$. Without them the moments keep no digits at $\lvert \operatorname{Im} \xi_* \rvert = 10^{-4}$ and about 19 of 40 at $\lvert \operatorname{Im} \xi_* \rvert = 6$ (checks O and P). With them a complex site costs 5 to 9 s (check P), so complex points take the Euler-Maclaurin route instead.

### 4.2 Grids

This summarizes notes Section 7.

The toolkit integrates in $t$:

$$
g(y) = \int K\bigl(y, \varphi(t)\bigr)\, f\bigl(\varphi(t)\bigr)\, \varphi'(t)\, \mathrm{d}t .
$$

A map keeps the type of each singular point and moves its location. The factor $\lvert \varphi(t) - \varphi(\tau) \rvert^{\alpha}$ is $\lvert t - \tau \rvert^{\alpha}$ times a smooth factor, so the same weights apply in $t$ and the distortion goes into $u$ (check C). A real point that the map sends off the axis, such as Abel's $-y$ on a Log grid, is the exception: since $\varphi(\bar\tau) = \varphi(\tau)$, its factor has the exponent $\alpha$ at $\tau$ and at $\bar\tau$, where $\lvert t - \tau \rvert^{\alpha}$ has $\alpha/2$ at each, so beyond reach it stays in $u$ (Section 10, step 5). Within reach (M8e) $W$ holds it as one pair factor of exponent $2\alpha$, $\lvert t - \tau \rvert^{2\alpha}$, and $u$ takes $\bigl(\lvert \varphi(t) - \sigma \rvert / \lvert t - \tau \rvert^2\bigr)^{\alpha}$. Range ends and one-sided sites hold it within end reach (M9d2, Section 9.1). A point with log factors, an odd sign or an extra family that mixes there is the exception: range ends leave it in $u$, and sites within alias reach raise `NotImplementedError` with the step below which the point lies beyond reach. Another zero of $\varphi(t) - \sigma$ within reach, which Newton's method seeks from $\tau \pm 2\pi\mathrm{i}\,\sigma/\varphi'(\tau)$, where $\log\varphi$ has grown by $2\pi\mathrm{i}$, stays in $u$, and the plan warns with the step that moves it beyond reach: on a DoubleExp grid near its first node, where the preimages of $-y$ lie about $2\pi/(1 + e^{-t})$ apart.

Where a declared point lands decides the weight class. Take Abel's $r = -y$:

- on Uniform and Sinh grids it lies at $t = -s$, so the weights form tables in $n$;
- on a Log grid it lies at $t = s + \mathrm{i}\pi$, and universal weights serve every $y$ (check G);
- on an Atomic grid it lies at $t = \ln(1 - y/r_0)$: between nodes for $y < r_0$, where the weights are computed per site, and $\pi/h$ steps off the axis for $y > r_0$, where universal weights serve (check N).

The complex points $y \pm \mathrm{i} a$ of kernels 2 and 3 ($a = \varepsilon$ for kernel 3) land at $\tau = \varphi^{-1}(y + \mathrm{i} a)$, $\lambda = \lvert \operatorname{Im} \tau \rvert / h$ steps from the axis. On Log and Atomic grids $\lambda = \arctan(a/Y)/h$, with $Y = y$ or $r_0 + y$, and $\operatorname{Re} \tau$ lies about $h \lambda^2 / 2$ steps past the output. So their offset from the nodes changes from output to output, and their weights are computed per site (check P). Sinh grids behave the same way for $y \gg r_0$. Within $R$ steps of the axis they take sites as on Uniform grids, and farther out $u$ takes them, except near range ends (Section 9.1).

### 4.3 Singular data and singular results

This summarizes notes Section 10.

Results turn singular where declared points meet as $y$ varies. Near such a $y_*$,

$$
g(y) = g_0(y) + \lvert y - y_* \rvert^{\gamma} \bigl( \log \lvert y - y_* \rvert \bigr)^{p}\, g_1(y), \qquad \gamma = 1 + \sum_i \alpha_i ,
$$

where the sum runs over the factors that meet, and $g_0$ and $g_1$ are smooth. A complex point counts $\alpha/2$, since its declaration stands for the conjugate pair. For the samples $g/R$ that a plan returns (Section 8), the order of $1/R$ at $y_*$ adds to $\gamma$. Cancellations can remove the first terms, so $\gamma$ is the lowest exponent that can occur (check S). The next plan in a chain then sees data with extra families.

Let the integrand near an end at $x = 0$ be $\Phi(x) = \sum_c x^{\gamma_c}\, u_c(x)$, known only as samples $\Phi_j$, with $\gamma_0 = 0$ for the smooth part. The correction $h \sum_{j \in S} e_j \Phi_j$ corrects every family at once if

$$
\sum_{j \in S} e_j\, (j + \theta)^{\gamma_c + m} = -\zeta(-\gamma_c - m, a), \qquad m < k - \gamma_c ,
$$

for every $c$. That is $\lceil k - \gamma_c \rceil$ conditions for family $c$, which correct it to order $k + 1$ like the smooth part; one fewer, $k - \lceil \gamma_c \rceil$, gives only $k + \tfrac12$ for $\gamma_c = \tfrac12$ and $\tfrac32$ (check R). Logs follow from the derivative in $\gamma$, and near kernel points the right side becomes $-Z^{(c)}_m$.

Checks I, R and U show that this works, at a cost:

- The weights grow, up to $4 \times 10^4$ at $k = 10$ with the stencil widths of Section 9.4. For smooth data at $k = 10$ they are $7$. At the ends that check U ran, up to $k = 19$, they pass $10^9$ only for $x^{1/2} \log x$ from $k = 9$, where a lower order is more accurate (check U). Near an end they pass it in more cases, where the plan warns (Section 13): $x^{\pm 1/2} \log x$ within 5 steps of the grid start at $k = 5$ and $6$, up to $10^{14}$ half a step in, $x^{1/2} \log x$ on the start node from $k = 8$, and $x^{\pm 1/2}$ at an end from $k = 12$ (v1 fix pass).
- The accuracy stays high. At $k = 10$, $N = 160$ and noise of $10^{-16}$, the error is $1.0 \times 10^{-14}$ for the family $x^{1/2}$ and $1.7 \times 10^{-15}$ for $x^2 \log x$. From weights of $10^7$ on, the error is $0.37$ to $0.93$ times $h \varepsilon \max \lvert e_j \rvert$ (check U).
- The solve takes twice the digits of the moments. At 80 digits from moments of 40 the weights stay within $1.06$ times of a reference at 300 digits, where a solve at 40 loses up to $48.5$ times (check U).

## 5. Architecture

### 5.1 Layers

```
plan (once, in Python; the only place kernels are evaluated)

  Kernel ----+
  Grid ------+
  Forms -----+--> Planner --> local problems --> Weight engine --> weights
  k, theta --+       |                           (mpmath, .npy cache)
                     +--> C: scipy.sparse; weights times the smooth part at stencil nodes
                     +--> T: points and quadrature weights (trapezoidal in v1), on a backend:
                             dense | FMM   (FFT: opt-in comparison only)

execute (many times; no kernel calls)

  g = T f + C f
```

Each unit has one job, a small interface and few dependencies:

| unit | does | depends on |
|---|---|---|
| `grids` | maps $\varphi$, $\varphi'$, $\varphi^{-1}$ (complex-capable), nodes, output points | NumPy |
| `kernels` | declarations (terms, factors, `value`, support, flags), the catalogue, `Fitted`, `Sampled` | NumPy, SciPy special functions |
| `forms` | data and result factors, extra families | the factor types of `kernels` |
| `weights` | pure function from a local problem in grid units to weights; moment cache | mpmath, NumPy |
| `trapezoid` | the v1 rule: lists sites, builds $C$, gives the points and quadrature weights of $T$ | `grids`, `kernels`, `forms`, `weights`, `limits` |
| `limits` | the limit rows of Section 8, at outputs where the result form is infinite, which $C$ holds | `forms`, `weights` |
| `meetings` | the meeting points of Section 8, which `summary` lists | NumPy |
| `parity` | data even or odd about $r = 0$: the full line where the map is odd, else the kernel folded onto the grid (Section 7) | `grids`, `kernels`, `forms`, `trapezoid` |
| `plan` | `Conv`: checks, takes parity, applies forms, maps points to $t$, calls the rule, the backend and the diagnostics | the other units |
| `backends` | apply $T$ from kernel values in $t$ at given points with quadrature weights: dense, FMM, FFT (comparison) | NumPy, SciPy |
| `diagnostics` | the warnings of Section 13, the text of `summary` and the estimate of `estimate_error`, which `Conv` calls | `grids`, `kernels`, `parity`, `trapezoid`, `meetings`, `weights`, `backends` |

The weight engine knows nothing of grids, kernels or data. The backends know nothing of grids or correction weights: they take points and quadrature weights. Both can be tested alone.

### 5.2 Module layout

```
src/openconv/
  __init__.py      Conv, Kernel, Term, power, log, Form, grids, kernels
  checks.py        input checks shared by grids, kernels and plans
  grids.py         maps and grids
  kernels/         Kernel, Term and factors; built-in catalogue; Fitted; Sampled
  forms.py
  weights/         local problems (problem.py, compiled in _problem.pyx), linear solves, moments (routes),
                   mixed families, cache, shipped tables
  _core/           the compiled core (M7b on): keys and their hash, the store of solved weights
    sites          the sites of the slice in C
    assemble       the weights and C of the slice in C
    kernel         the one term of a slice kernel as a C struct, evaluated on blocks of pairs
    dense          the dense matrix of a core plan, and T f + C f
    fmm            the FMM of a core plan: its tree, pairs and operators, and T f + C f with BLAS
  core.py          which plans the core takes, and the sites and T of a core plan
  trapezoid.py     the v1 rule: sites, stencils, C, the points of T
  limits.py        the limit rows of result forms
  meetings.py      the meeting points that summary lists
  parity.py        data even or odd about r = 0: the full line or the folded kernel
  plan.py          Conv: checks, parity, forms, points in t
  diagnostics.py
  backends/        dense.py, fmm.py, fft.py (comparison only)
tests/  examples/  docs/
```

Planning was Python up to M6. Kernels are vectorized callables evaluated on whole arrays, and only at plan time, so a NumPy kernel stays within a small factor of a Cython one. The analysis of the sites, which turns the factors of a grid into the local problems of its sites (Section 9.1), is 95 % of a plan whose moments are cached: 0.58 s at $n = 2000$ and 2.96 s at $n = 10^4$ for the Abel transform of order 6 on a Uniform grid, at `bafd0d4`. M7 moves it to Cython on C data: exact numbers as int64 ratios with 128-bit sums, and the Fraction where a ratio leaves int64. M7a compiles the local problems in `weights/_problem.pyx` with the API, hashes and cache keys of M6; `problem.py` stays as the reference, which `OPENCONV_PURE=1` selects, and the digests of eight plans in `tests/data/plan_digests.npz` gate each part of M7. With M7a a warm plan takes 0.76 s at $n = 2000$ and 2.65 s at $n = 10^4$, against 0.85 and 3.10 s in pure mode on the same tree. With M7b1 the first plan of a fresh process reads the shipped solved weights: 0.068 s at $n = 200$ and 0.72 s at $n = 2000$, against 0.35 and 0.99 s on master, and later plans take 0.063 and 0.70 s. With M7b2 the plans of the core's slice find their sites and build $C$ in compiled code: a warm plan of the Abel transform of order 6 takes 11.2 ms at $n = 2000$ and 51 ms at $n = 10^4$ (the laps "sites" and "weights and C", best of 3), against 495 and 2481 ms on master; outputs at half a step take 12.0 and 55 ms, and kernel 13 there 9.9 and 46 ms. Of a plan at $n = 2000$ and $10^4$, the analysis takes 8.4 and 42 ms and the assembly 1.5 and 7.1 ms. With M7b3 the core builds $T$ too, by the FMM of Section 11 in C past `CORE_DENSE_LIMIT` = 400 sources, and runs `execute` in C: $T$ of the Abel transform takes 7.7 ms at $n = 2000$ and 33 ms at $10^4$ (warm, best of 3), against 190 to 240 ms and 82 to 91 ms in NumPy; outputs at half a step take 7.6 and 29 ms, and kernel 13 there 5.7 and 23 ms. A whole warm plan takes 19 and 87 ms, and `execute` of one column 0.14 and 0.55 ms. The aims of M7b3 for $T$, 4.5 and 27 ms, are met only by kernel 13 at $10^4$, and left to M7b4; those of `execute`, 0.27 and 0.9 ms, are met. With M7b4, which trims the keys, the ratios, the sites and the kernel, a later plan of the Abel transform of order 6 at shift 1/2 takes 11.5 ms at $n = 2000$ and 47 ms at $10^4$, against 18.5 and 81 ms at M7b3, and the first plan of a fresh process 16 and 65 ms, against 23 and 100 ms; kernel 13 there takes 10.3 and 41 ms, against 15.9 and 68 ms. $T$ takes 5.6 and 23 ms, so the aim of M7b3 for $T$ at $10^4$, 27 ms, is met, and the one at 2000, 4.5 ms, is not. `execute` stays at 0.13 and 0.55 ms. The script `benchmarks/vs_openabel.py` measures these times against openAbel, and design Section 8.1 holds its table.

### 5.3 Public API

```python
conv = oc.Conv(kernel, grid, order=6, output_shift=0.0, eps=1e1 * machine_epsilon,
               parity=None, backend="auto", data=None, result=None)
g = conv.execute(f)
```

| argument | default | meaning |
|---|---|---|
| `kernel` | | a `Kernel`: user-declared, built-in, `Fitted` or `Sampled` |
| `grid` | | a grid from `oc.grids` |
| `order` | `6` | $k$, from 0 to 19. Order 0 gives the plain sum without corrections, for comparisons |
| `output_shift` | `0.0` | $\theta$: outputs sit at $\varphi(t_0 + (i + \theta) h)$, with $0 \le \theta < 1$ |
| `eps` | $10 \times$ machine epsilon | FMM accuracy per output, as in openAbel |
| `parity` | `None` | `"even"` or `"odd"`: the data is even or odd about $r = 0$ |
| `backend` | `"auto"` | `"auto"` (dense up to $n = 2000$, FMM above), `"dense"`, `"fmm"`, `"fft"` (comparison only) |
| `data` | `None` | a `Form`: `execute` takes samples of $f/S$ |
| `result` | `None` | a `Form`: `execute` returns samples of $g/R$ |

Choices behind the defaults:

- **Order 6.** The notes' checks run at $k = 6$. For smooth data the weights stay below 1 at $k = 6$, so noise is not amplified. openAbel defaults to 2 and the 2020 openConv to 1.
- **The name `output_shift`.** openAbel's `shift` means something else: the offset of the grid from $r = 0$. Here that offset is the grid's `start` (Section 7).

`conv` also has these members:

- `conv.y`: the output points in $r$.
- `conv.output_grid`: the grid of the outputs, to use as the next plan's grid in a chain.
- `conv.summary()` and `conv.estimate_error(f)`: see Section 13.

Examples:

```python
import numpy as np
import openconv as oc

grid = oc.grids.Log(r0=1e-6, h=0.02, n=1500)
abel = oc.Conv(oc.kernels.abel(), grid)
g = abel.execute(np.exp(-grid.r**2))
```

The same kernel declared by hand:

```python
abel = oc.Kernel(
    oc.Term(lambda y, r: 2.0,
            oc.power(1, at=0),                 # the zero of 2r meets the merged pole at y = 0
            oc.power(-0.5, at=lambda y: y),
            oc.power(-0.5, at=lambda y: -y)),  # outside the domain, but close at small y
    support="r > y",
    homogeneous=0,                             # shares weights and FMM operators on Log grids
)
```

A Lorentzian, whose poles at $y \pm \mathrm{i} a$ are one declaration:

```python
a = 0.05
lorentzian = oc.Kernel(
    oc.Term(lambda y, r: a / np.pi, oc.power(-2, at=lambda y: y + 1j * a)),
    difference=True,
)
```

## 6. Kernels

Kernel objects hold no grid, and planning does not change them: a plan keeps its own fits, samples and flag checks. So one kernel serves plans on several grids, and later on panels (Section 19). `Sampled` kernels are the exception, because their values belong to one grid.

### 6.1 Declaring a kernel

```python
oc.Kernel(*terms, value=None, support="all", difference=False, homogeneous=None)
oc.Term(coefficient, *factors, support=None)
oc.power(alpha, at, odd=False, logs=0)   # |r - s|^alpha (log|r - s|)^logs; odd: sign(r - s)|r - s|^alpha
oc.log(at)                               # log|r - s|, the same as power(0, at, logs=1)
```

**Terms and coefficients.** A kernel is a sum of terms. Each term is a coefficient $c(y, r)$ times factors.

- The coefficient is a number or a vectorized callable $c(y, r)$. A callable takes arrays `y` and `r` that broadcast against each other and returns an array of the broadcast shape, or a scalar.
- It must be smooth wherever the term is corrected (rule 4 below).

**Factors.** A factor sits at a point $\sigma$, given in $r$ as a number or as a vectorized callable $\sigma(y)$. It has one of three forms:

- `power(alpha, at=s)`: $\lvert r - \sigma \rvert^{\alpha}$, optionally with $(\log \lvert r - \sigma \rvert)^{\text{logs}}$;
- the odd version, `odd=True`: $\operatorname{sign}(r - \sigma)\, \lvert r - \sigma \rvert^{\alpha}$. Here $\alpha = -1$ gives a principal value and $\alpha = 0$ a jump;
- `log(at=s)`: $\log \lvert r - \sigma \rvert$.

**Complex points.** A point may be complex. On real $r$:

- $\lvert r - \sigma \rvert^{\alpha}$ means $\bigl((r - \sigma)(r - \bar\sigma)\bigr)^{\alpha/2}$, so one declaration covers the conjugate pair;
- $\log \lvert r - \sigma \rvert$ means $\tfrac12 \log\bigl((r - \sigma)(r - \bar\sigma)\bigr)$;
- the odd version needs a real point.

Examples:

- the Lorentzian is $(a/\pi)$ `power(-2, at=y + 1j*a)`;
- the soft Coulomb kernel is `power(-1, at=y + 1j*eps)`;
- $1/(r^2 + c^2)$ is `power(-2, at=1j*c)`.

**`value`.** An optional vectorized callable that gives the full kernel, as a real array or a scalar. $T$ sums `value` within the kernel's support when it is given, and the terms otherwise. The corrections take the terms one by one at the sites that hold a point of the kernel, and the kernel as a whole elsewhere: at data points and grid ends where the sites of all terms agree, and at nodes that every term leaves to the plain rule (Section 10). So parts that cancel, such as the $\cosh$ and $\sinh$ of kernel 4, reach the rule only near their points.

**Support.** `support` is `"all"`, `"r > y"` or `"r < y"`. The correction at a support boundary is one-sided. A term's own `support` overrides the kernel's, for kernels made of pieces.

**Flags.** They are checked on sample points at plan time.

- `difference=True` states $K(y, r) = \kappa(y - r)$.
- `homogeneous=q` states $K(\lambda y, \lambda r) = \lambda^q K(y, r)$ for $\lambda > 0$.

They let the planner share weights between sites and the FMM share operators between boxes.

### 6.2 Rules for declarations

1. **Every nearby point.** Declare every point where the kernel is singular or has a kink and that can come within reach of the grid. This includes points outside the domain, such as Abel's $r = -y$. A point that is not declared cannot be corrected.
2. **Zeros.** Declare zeros that meet a singular point. Abel's $2r$ is `power(1, at=0)`, because at $y = 0$ it cancels the merged pole $\lvert r \rvert^{-1}$.
3. **Terms near the points.** The terms add up to the kernel near every declared point. When they hold only near the points, pass `value`. An example is $A \log \lvert r - y \rvert + B$ with $A$ and $B$ from series that converge only near $y$. The rule takes the terms one by one wherever a site holds a point of the kernel, and the planner checks there that they add up to `value` (Section 13). Range ends leave the kernel's real points in $u$ past real reach, 163 steps at the default order and `eps`, where the sites of all terms agree and $u$ takes the kernel from `value` (Section 9.1, M5d). Nearer, at data points, and for the points that Section 9.1 keeps at every distance, the terms must also add up to `value` on their stencils.
4. **Smooth coefficients.** A term's coefficient must be smooth over the stencil at every site where the term is corrected. This includes a few nodes past its support boundary, because stencils use nodes on both sides of a site where data exists there. A coefficient with singular points of its own declares them as factors.
5. **Kinks.** A declared kink is a factor with $\alpha = 1$, when the kernel splits into smooth parts: $e^{-\kappa \lvert x \rvert} = \cosh(\kappa x) - \lvert x \rvert \sinh(\kappa x)/x$. When such a split puts singularities into the parts, declare the pieces as terms with their own support instead. For $r_<^l / r_>^{l+1}$ both parts of the split have a pole at $r = 0$, which the kernel itself does not have. The planner treats every factor $\lvert r - \sigma \rvert^{\alpha}$ with a positive integer $\alpha$ and no log as a kink: a polynomial on each side of its point. Kinks are corrected after data points. On Uniform grids, grid ends leave the kinks of degree 1 outside their stencils in $u$. A higher power varies faster than the steps resolve within a few times $\alpha$ steps of its point, so grid ends treat it as any other point. On mapped grids, where a kink is no polynomial in $t$, they keep the kinks of earlier sites and hold those beyond their summed range within 1 in $t$ (Section 9.1). When the parts grow apart from the kink and cancel, as $\cosh$ and $\sinh$ do for large $\kappa$, pass `value` too (Section 6.1).

### 6.3 Fitted kernels

```python
oc.kernels.Fitted(smooth, *factors, difference=False, homogeneous=None,
                  support="all", tail=None, tol=1e-14)
```

A black-box smooth part times declared factors, for the case "singular factor times Chebyshev fit, possibly times an exponential tail". In v1 the smooth part is a function of one variable:

- **Difference kernels:** $K(y, r) = s(y - r) \prod_c F_c(y, r)$.
- **Homogeneous kernels:** $K(y, r) = y^{\,q - \sum_c \alpha_c}\, s\bigl(\log(r/y)\bigr) \prod_c F_c(y, r)$, where $\log(r/y)$ is the offset in $t$ on a Log grid.

Here $F_c$ are the declared factors, with their points in $r$ as for `Kernel`.

- **The fit.** At plan time, before it checks the declarations (Section 10, step 1), the plan fits $s$ with piecewise Chebyshev series on the offsets between points of the FMM's root box, which holds every point where the plan takes the kernel (Section 11), to relative accuracy `tol`, and keeps the fit. Each panel keeps 24 coefficients of the series through 48 samples at the Chebyshev points of the first kind. It is resolved when the other 24 fall below `tol` times its smallest sample, or its largest where the samples change sign, or below the rounding of the samples. The panels start $32 \sqrt{2}$ grid steps wide at $0$ and double outward, and the plan halves them until they are resolved. It fits each side of $0$ separately. The stencils at $r = y$ take each side's fit past $0$ (rule 4 of Section 6.2), so $s$ must be smooth across $0$ on the scale of the grid steps. After the fit, the black box is not called again. Under parity the root box is that of the full line, and where parity folds a difference kernel, the fit also covers the offsets $y + r$ of its images, up to twice the far end (Section 7).
- **What the fit raises for** (Section 13). A panel that is not resolved at $1/1024$ of the smallest grid step raises, naming the point. Such a jump or kink of $s$ is a point the rule does not correct (rule 1 of Section 6.2), so it is declared as a factor, or the kernel with `Kernel` and `Term`. Features narrower than a step that the panels resolve pass, with a warning where the grid does not resolve $s$ (Section 13). The panels halve down to $1/1024$ of the smallest step and the check across $0$ to the smallest step, so a kink that they resolve there passes, and so does `tail` on a smooth $s$: on graded grids, whose smallest step lies far below the others, and at a `tol` of $10^{-8}$ and above, such an $s$ gives errors up to $3 \times 10^{-4}$, without an error or a warning (M4e review). The fit also raises where $s$ is not smooth across $0$, where the black box is not finite or returns complex values or another shape, past $10^6$ panels, and where steps of the grid round to $0$ in float64, since the panels take their scale from the smallest step.
- **`smooth`.** Any vectorized callable, including a `numpy.polynomial.Chebyshev` series. It takes an array of offsets and returns real values of its shape, or a scalar. With a support on one side of $0$, $s$ comes with its smooth continuation past $0$, which the stencils at $r = y$ take.
- **`tail=kappa`.** Declares a kink at $0$: $s(x) = G(x)\, e^{-\kappa \lvert x \rvert}$ with $G$ smooth across $0$, as for $e^{-\kappa \lvert x \rvert}$ and for $r_<^l / r_>^{l+1}$. The fit is of $G = s(x)\, e^{\kappa \lvert x \rvert}$, and each side of $0$ becomes a term with its own support (rule 5 of Section 6.2), whose coefficient continues past $0$ as $G(x)\, e^{\mp \kappa x}$. With a support on one side, $G$ continues past $0$ in the same way. A smooth $s$ with `tail` raises, since $G$ then has the kink, and so does a factor at $r = y$ with $\alpha \le -1$, which diverges on each side alone. The panels hold $s$ to `tol` relative to their smallest sample, so a smooth $s$ keeps its relative accuracy in the tail without `tail`. The FMM estimates its rates from samples, as for every kernel (Section 11).
- **Grids.** Difference kernels plan on every grid. Homogeneous kernels plan on Log grids only, since $s\bigl(\log(r/y)\bigr)$ hides the behavior of the kernel at $r = 0$ from the corrections, and the other grids can come near it. From $r = 0$ the root box reaches $r \le 0$, where $\log(r/y)$ is not defined. Parity takes the kernel at $r < 0$ too, so a homogeneous `Fitted` kernel raises under parity, unless all of it lies on $r > y$, which parity leaves as it is (Section 7). With the fit on the offsets between grid points alone, `multipole(2)` declared as a `Fitted` kernel with `tail` on an Atomic grid from half a step has errors near the start of $1.2 \times 10^{-5}$ and $6.7 \times 10^{-5}$ at $k = 10$ and $h = 1/16$ ($\theta = 0$ and $\tfrac12$), and $5.7 \times 10^{-8}$ and $3.1 \times 10^{-7}$ at $h = 1/32$, against $1.4 \times 10^{-8}$, $6.1 \times 10^{-8}$, $2.3 \times 10^{-11}$ and $9.2 \times 10^{-11}$ for the built-in, which declares the zero $r^l$ at $r = 0$.
- **Measured** (M4e, $k = 10$). Declared as `Fitted` kernels, the Gaussian on a Uniform and a Sinh grid, the causal exponential with and without `tail` and the Hilbert kernel on a Uniform grid, and kernel 18 with `tail` and the Abel kernel on a Log grid give the outputs of the built-ins to $1.5 \times 10^{-15}$. The exponential with `tail` meets an erfc reference to $1.3 \times 10^{-15}$, and the built-in to $1.0 \times 10^{-15}$. A `numpy.polynomial.Chebyshev` series gives the outputs of the kernel it stands for to $7.7 \times 10^{-16}$, and the FMM those of the dense sum to $1.9 \times 10^{-15}$ at $n = 1000$. The fits take 4 to 64 panels and at most 1.1 ms on the grids of the tests, and the Gaussian matches its built-in to $5.6 \times 10^{-16}$ on Sinh, Atomic and Log grids too.

### 6.4 Sampled kernels

```python
oc.kernels.Sampled(values, difference=None, parity=None, support="all", form=None)
oc.kernels.Sampled(values, homogeneous=q, support="all", form=None)
```

The middle step of a chain convolves two computed functions, for example the Abel transforms of both inputs. For a difference kernel on a Uniform grid, and for a homogeneous kernel on a Log grid, the plan needs the kernel only at grid offsets in $t$. So the samples serve directly, as the 2020 `kernelIn` did. A `Sampled` kernel is a difference kernel unless `homogeneous` is given. The plan binds the samples to its grid and its output shift, and the plans of `estimate_error` take the bound samples, every second and fourth of them.

**The samples.** `values` holds the kernel at the offsets of the plan, in increasing order:

- **Difference kernel on a Uniform grid:** `values[m]` $= \kappa\bigl((m - (n - 1) + \theta)\, h\bigr)$ for $m = 0, \dots, 2n - 2$, the offsets $y_i - r_j$. Under parity of the data (Section 7) the sum runs on the full line, so $m$ runs on to $3n - 3$, or to $3n - 2$ where the grid starts half a step from $r = 0$.
- **Even or odd difference kernel** (`parity="even"` or `"odd"`, the parity of $\kappa$): `values[m]` $= \kappa\bigl((m + \theta) h\bigr)$ for $m = 0, \dots, n - 1$ only, with $n$ the nodes of the line that the sum runs on, $2n - 1$ or $2n$ under parity of the data. The negative offsets follow from the parity, which needs $\theta = 0$ or $\tfrac12$. The samples hold $\kappa / S$ (below), so those at negative offsets take the parity times $-1$ for each odd factor of the form: the Hilbert kernel $1/(\pi x)$ takes `parity="odd"`, the odd factor $1/x$ and the samples $1/\pi$.
- **Homogeneous kernel on a Log grid:** `values[m]` $= K\bigl(1, e^{(m - (n - 1) - \theta) h}\bigr)$ for $m = 0, \dots, 2n - 2$, the ratios $r_j / y_i$, and $K(y, r) = y^q K(1, r/y)$. Parity of the data folds $K(y, -r)$ into the kernel (Section 7), where $r / y < 0$ has no sample, so it raises.

With `support="r < y"` or `"r > y"` the values hold $\kappa$ on both sides of its point, past it the smooth continuation, as for `Fitted` (Section 6.3): the stencils of the outputs near the point read the samples on both sides.

**`form`.** A `Form` (Section 8) for the kernel's own singular structure, in the kernel's own variable: $x = y - r$ for a difference kernel, with its point at $x = 0$, and $\rho = r/y$ for a homogeneous kernel, with its point at $\rho = 1$. Its factors $S$ mean that `values` holds samples of $\kappa / S$, or of $K(1, \rho) / S$, which the factors keep finite. In $r$ a factor $\lvert \rho - 1 \rvert^\alpha \log^l \lvert \rho - 1 \rvert$ is $y^{-\alpha} \lvert r - y \rvert^\alpha (\log \lvert r - y \rvert - \log y)^l$: $l + 1$ terms with log factors at $r = y$, whose coefficients take the binomial coefficients and powers of $-\log y$.

**Extra families.** The form's extra families, $\kappa = g_0 + \sum \lvert x \rvert^\gamma \log^m \lvert x \rvert\, b$ with smooth $g_0$ and $b$, lie at $x = 0$, so at $r = y$ for the output $y$. The plan corrects them in one of two ways:

- **The split** (M5e). A difference kernel with the support `"all"` and no factors in its form splits into $\kappa = g + \sum_i c_i F_i$ when the plan binds it, with smooth $g$ and $c_i$, where the form of the data has no factors and the samples hold the fit at the order of the plan (below). The members $F_i$ are $\lvert x \rvert^\gamma \log^j \lvert x \rvert$ for $j = 0, \dots, m$ of each family, without $j = 0$ where $\gamma \ge 0$ is an even integer, since $g$ holds $x^\gamma$. The plan fits $g$ and the $c_i$ to the $M = \min(16, n_s)$ samples nearest $x = 0$ on each side, with $n_s$ the samples on the shorter side, and without the sample at $x = 0$. The fit is least squares in the Legendre polynomials of $x/(Mh)$, 8 for each of the $f$ members and $2M - 2 - 8f$ for $g$, with each column scaled to 1. A second fit with 10 polynomials for each member shows where the first holds. The reach of the split is the distance from $x = 0$, up to $M$ steps, within which the two fits give each $c_i$ to $10^{-2}$, relative to the largest $\lvert c_i \rvert$ up to there, or to the largest sample over the largest $\lvert F_i \rvert$ where that is larger. Each plan takes the reach in its own steps, at least $k + 2$. The plans of `estimate_error` do so too, so they take the $c_i$ up to 4 times past the reach.
  - The fit needs $2 + 5f$ samples on each side, and the reach, at most $M$ steps, needs $k + 2$. So the plan splits the kernel only for at most 2 members, such as the family $x^2 \log \lvert x \rvert$, at orders up to 14, and where each side holds $\max(2 + 5f, k + 2)$ samples or more. Data factors, such as a data point, a kink or a complex pair, keep the members at every distance (Section 9.1), where the fitted $c_i$ grow like the polynomials they are: next to the data $r^{1/2} e^{-r} \cos r$ the terms of the kernel below reach $1.9 \times 10^4$ times `value`, past the limit of 100 of Section 13. In these cases the kernel keeps the absorbers (below). Where the fit holds the samples but its reach is below $k + 2$ steps, the plan raises (Section 13).
  - $g$ and the $c_i F_i$ are the terms of the kernel, with the members as factors at $r = y$, so the usual sites of Section 9.1 correct them, and the absorbers do not take them. `value` is the samples, with $g(0)$ at $x = 0$, where a member is infinite or $0 \cdot \log 0$. Range ends leave the members in $u$ past the reach, and so do absorbers whose stencils stay $k + 2$ steps from $y$ (Sections 9.1 and 9.4): there $u$ takes the kernel from the samples. This is the kernel of two terms that M5c left for later, and the outputs of a Uniform grid share its weights.
  - For $\kappa = e^{-2x^2} (1 + x^2 \log \lvert x \rvert)$ and the data $e^{-r} \cos r$ on $[0, 3]$ at $k = 6$, the largest error is $1.2 \times 10^{-8}$ on $n = 61$ at $\theta = 0$ and $\tfrac12$, and $1.0 \times 10^{-10}$ on $n = 121$, against $3.0 \times 10^{-5}$ and $1.6 \times 10^{-5}$ with the samples alone. On $n = 31$ the reach is 4 steps at $\theta = 0$ and 3 at $\theta = \tfrac12$, below $k + 2 = 8$, and the plan raises. With the family $\log \lvert x \rvert$ or $\lvert x \rvert^{1/2}$ in place of $x^2 \log \lvert x \rvert$ the errors are $1.7 \times 10^{-7}$ and $3.0 \times 10^{-8}$ on $n = 61$, and $3.0 \times 10^{-9}$ and $3.7 \times 10^{-10}$ on $n = 121$, against $0.29$ and $7.6 \times 10^{-3}$ with the samples alone. In chain example 1 `estimate_error` shows the median order $6.6$ with the family of the kernel and $2.0$ without it (criterion 6, Section 18).
- **Absorbers** (M5c). Homogeneous kernels, kernels with factors in their form or a support on one side, and the difference kernels that do not split (above) take the families as families of the data at $r = y$, which the absorbers of Section 9.4 correct. Since their point moves with $y$, each output solves mixed weights of its own: at $k = 6$ a plan with a fresh cache takes 8 to 14 s on $n = 31$ and 16 to 26 s on $n = 61$. The absorbers span 18 to 40 nodes, so a family helps only where $g_0$, $b$ and the data are smooth on that scale. For the kernel above, the absorbers brought the largest error on $n = 61$ from $3.0 \times 10^{-5}$ to $8.8 \times 10^{-6}$ at $\theta = 0$, and from $1.6 \times 10^{-5}$ to $1.6 \times 10^{-6}$ at $\theta = \tfrac12$, but on $n = 31$ they raised it from $2.4 \times 10^{-4}$ to $3.8 \times 10^{-3}$. Where a difference kernel does not split (above), they give $1.95 \times 10^{-7}$ next to the data $r^{1/2} e^{-r} \cos r$, $1.6 \times 10^{-6}$ with the three families $x^2 \log \lvert x \rvert$, $x^4 \log \lvert x \rvert$ and $x^6 \log \lvert x \rvert$, and $1.6 \times 10^{-6}$ at $k = 4$ on $n = 7$, against $3.0 \times 10^{-6}$, $1.6 \times 10^{-5}$ and $9.3 \times 10^{-6}$ with the samples alone, at $\theta = \tfrac12$. At $k = 15$ for $e^{-x^2/2} (1 + x^2 \log \lvert x \rvert)$ they give $1.3 \times 10^{-5}$ on $n = 61$ and $4.2 \times 10^{-8}$ with $h = 1/40$ on $n = 121$, against $3.3 \times 10^{-4}$ and $5.1 \times 10^{-5}$. A family that is infinite at $x = 0$ leaves the sample there unread: the trapezoid sum skips the node at $r = y$ for that output, and the absorbers do not use it.

**Interpolation.** $T$ and the corrections use the samples as they are. The FMM far field needs kernel values between samples. It interpolates them with barycentric polynomials of degree 16 through the 17 samples around the nearest one, in log scale where these samples have one sign and the log polynomial holds them, since near a zero of the samples the linear one holds them better. Each polynomial is checked against the one of degree 14 half a step to each side of its sample: where the two differ by more than $\varepsilon$, relative to the largest sample of the polynomial or in log scale, above the rounding of the samples times the Lebesgue constant, the sample is not held. The kernel is NaN between samples that are not held and beyond the samples, so admissibility leaves those pairs to the near field (Section 11), which sums them directly, and the plan warns (Section 13). A limit row that reads the kernel there raises `ValueError`, with the hint to the other output shift (Section 8, M5d). Item 7 of Section 18 measures the error.

**Measured** (M5c). The Gaussian, the causal exponential and the Hilbert kernel on a Uniform grid, and the Abel kernel on a Log grid, give the outputs of the built-ins to $10^{-14}$ relatively at $k = 10$, under parity of the kernel and of the data too. Between samples $1/16$ apart, $\cos(3x) e^{-x^2/4}$ misses by $3.1 \times 10^{-14}$ relatively at degree 16 and by $3.7 \times 10^{-11}$ at degree 12, the degree of the 2020 FMM at $k = 10$, and a Gaussian misses its tail by $10^{-4}$ relatively in linear scale and by $4.3 \times 10^{-14}$ in log scale.

**Later.**

- The split for homogeneous kernels, kernels with factors in their form and supports on one side, which keep the absorbers.
- The split next to data factors, at orders above 14 and for more than 2 members, which keep the absorbers too. Next to data factors it needs $c_i$ that hold far from $x = 0$, or data factors that leave the members in $u$ past the reach, and at the higher orders and for more members a fit on more samples.
- A family of the data at a range end next to a split kernel, such as $\log r$ at $r = 0$ for $F' = P' * P$ of chain example 1 on $[0, 4]$ without parity, at $k = 6$. The largest errors are $1.7 \times 10^{-4}$ and $2.8 \times 10^{-5}$ at $h = 1/16$ and $1/32$, against $3.0 \times 10^{-6}$ and $1.7 \times 10^{-8}$ on the full line, where $r = 0$ is no range end. The absorbers at range ends set this limit for other kernels too: the Gaussian $e^{-(y - r)^2}$ with the same data gives $7.4 \times 10^{-4}$ and $3.0 \times 10^{-6}$.
- A check for points left in $u$ within the stencils of absorbers, as Section 9.1 has for the usual sites. Without the bound of Section 9.4 on the stencils near $y$, the absorbers of the case above gave errors of $9.6$, $6.7$ and $4.7$ at $h = 1/8$, $1/10$ and $1/12$, without an error or a warning.
- Moments by the Euler-Maclaurin route for the absorbers next to a split kernel. The tail integrals of Abel-Plana take most of a first plan: plan 3 of chain example 1 on 65 nodes takes 53.5 s, and 23.9 s with the Euler-Maclaurin route, at the same accuracy.

### 6.5 Built-in catalogue

| # | constructor | $K(y, r)$ | singular points | structure | natural grid | reference |
|---|---|---|---|---|---|---|
| 1 | `gaussian(sigma)` | $e^{-(y - r)^2 / (2\sigma^2)}$ | none | difference | `Uniform` | Gaussian |
| 2 | `lorentzian(a)` | $\frac{a}{\pi ((y - r)^2 + a^2)}$ | poles at $y \pm \mathrm{i} a$ | difference | `Uniform` | Voigt |
| 3 | `soft_coulomb(eps)` | $((y - r)^2 + \varepsilon^2)^{-1/2}$ | branch points at $y \pm \mathrm{i} \varepsilon$ | difference | `Uniform` | mpmath |
| 4 | `exponential(kappa)` | $e^{-\kappa \lvert y - r \rvert}$ | kink at $y$ | difference | `Uniform` | erfc |
| 5 | `causal_exponential(tau)` | $e^{-(y - r)/\tau}$, $r < y$ | jump at $y$ | difference | `Uniform` | erfc |
| 6 | `running_integral()` | $1$, $r < y$ | jump at $y$ | difference | `Uniform` | erf |
| 7 | `riesz(alpha)` | $\lvert y - r \rvert^{-\alpha}$, $0 < \alpha < 1$ | power at $y$ | difference | `Uniform` | ${}_1F_1$ |
| 8 | `riemann_liouville(nu)` | $(y - r)^{\nu - 1} / \Gamma(\nu)$, $r < y$ | one-sided power at $y$, meets the grid start | difference | `Uniform` | incomplete $\Gamma$ |
| 9 | `logarithmic()` | $\log \lvert y - r \rvert$ | log at $y$ | difference | `Uniform` | Ei |
| 10 | `hilbert()` | $\frac{1}{\pi (y - r)}$ | principal value at $y$ | difference | `Uniform` | Ei |
| 11 | `finite_hilbert()` | $\frac{1}{\pi (y - r)}$ on $[-1, 1]$ | principal value at $y$, meets the ends | difference | `Uniform` | Ei |
| 12 | `abel()` | $\frac{2r}{\sqrt{r^2 - y^2}}$, $r > y$ | power at $y$, meets $-y$ | homogeneous, $q = 0$ | `Log` | Gaussian |
| 13 | `abel_inverse_kernel()` | $\frac{1}{\sqrt{r^2 - y^2}}$, $r > y$ | as 12 | homogeneous, $q = -1$ | `Log` | $K_0$ |
| 14 | `cormack(n)` | $\frac{2r\, T_n(y/r)}{\sqrt{r^2 - y^2}}$, $r > y$ | as 12, and a pole of order $n - 1$ at $r = 0$ for $n \ge 2$ | homogeneous, $q = 0$ | `Log` | Hermite times Gaussian |
| 15 | `erdelyi_kober(nu)` | $\frac{2r\, (r^2 - y^2)^{\nu - 1}}{\Gamma(\nu)}$, $r > y$ | power at $y$, meets $-y$ | homogeneous, $q = 2\nu - 1$ | `Log` | Gaussian |
| 16 | `stieltjes()` | $\frac{1}{y + r}$ | pole at $-y$, meets the end $r = 0$ | homogeneous, $q = -1$ | `Log` | $E_1$ |
| 17 | `kramers_kronig()` | $\frac{2}{\pi} \frac{r}{r^2 - y^2}$ | principal value at $y$, pole at $-y$ | homogeneous, $q = -1$ | `Log` | Ei and $E_1$ |
| 18 | `multipole(l)` | $r_<^l / r_>^{l + 1}$ | kink at $y$ | homogeneous, $q = -1$ | `Log` | incomplete $\Gamma$ |
| 19 | `screened_multipole(l, kappa)` | $(2l + 1)\, \kappa\, i_l(\kappa r_<)\, k_l(\kappa r_>)$ | kink at $y$ | none | `Atomic` | erf |
| 20 | `thin_disc()` | $\frac{4r}{r + y}\, K\bigl(\frac{4ry}{(r + y)^2}\bigr)$ | log at $y$, meets $-y$ | homogeneous, $q = 0$ | `Log` | uniform disc |

Conventions and notes:

- **Special functions.** $r_< = \min(r, y)$ and $r_> = \max(r, y)$. The modified spherical Bessel functions are $i_l(x) = \sqrt{\pi/(2x)}\, I_{l + 1/2}(x)$ and $k_l(x) = \sqrt{2/(\pi x)}\, K_{l + 1/2}(x)$, so kernel 19 tends to kernel 18 as $\kappa \to 0$. In kernel 20, $K(m)$ is the complete elliptic integral of the first kind with parameter $m$, as in `scipy.special.ellipk`.
- **References.** Every closed-form reference agrees with mpmath quadrature at $y = 0.3$ and $1.7$.
- **Grids.** Each built-in lists the grids it supports, and the accuracy tests cover exactly those. On another grid it plans, and warns that its accuracy there is not known (Section 13). The natural grid is the grid of its default test and its example. Kernels 1 and 4 to 11 support Uniform grids. Kernels 2 and 3 support Uniform and Sinh grids from any start, such as lines with $r = 0$ in their middle, Log grids, and Atomic grids from $r = 0$ and from half a step (Section 7). Kernels 12 to 15 support Log grids, and Atomic and Uniform grids from $r = 0$ and from half a step (check N). They do not support Sinh grids in v1: near the far end of a Sinh grid their orders at $k = 6$ scatter below $k$, also where $-y$ is left in the coefficient, and the cause is open (Section 18). Kernels 16, 18 and 19 support Log grids, and Atomic grids from $r = 0$ and from half a step. Kernel 17 supports Log grids, Uniform grids from $r = 0$, and Sinh grids from $r = 0$ and from half a step, all with $\theta = \tfrac12$ (Section 13). Kernel 20 supports Log grids only: its coefficient behaves like $r \log r$ at $r = 0$, so it is not smooth at the start of the other grids (rule 4 of Section 6.2). Kernels 17 and 20 do not support Atomic grids in v1 (math item 4). Kernels 5 and 10 support further grids under parity, which their parity tests cover (Section 14): the fold on Log grids and on Atomic grids from $r = 0$ and from half a step, and for kernel 10 also the full line on Sinh grids from $r = 0$ and from half a step. No built-in supports Mapped grids. Under parity (Section 7) each built-in plans on the grids it supports that parity allows, with these exceptions. Kernels 16 and 17 raise: the full line holds their point $-y$, and the fold mirrors it onto $y$, where the integral diverges. Kernel 20 raises, since its coefficient has no value at $r < 0$. Kernels 12 to 15 lie on $r > y$, and parity leaves them as they are. Kernels 18 and 19 take their formulas at $r < 0$ with $r_< = r$, so at $y = 0$ the inner piece at $r < 0$, $r^l / 0^{l + 1}$, has no value, and the planner suggests an output shift. Under the fold the inner piece and its image cancel for odd $l$ with even data and for even $l$ with odd data, and the planner raises (Section 13). So does kernel 4 with odd data where the outputs come near $r = 0$, since its image cancels it there (Section 7).
- **Declarations.** Check K (math item 1) fixed them. Kernel 4 is declared as a kink (rule 5): the terms $\cosh(\kappa (r - y))$ and $-\sinh(\kappa (r - y))/(r - y)$ times `power(1, at=y)`, and `value` for the kernel. The kink gives order $k + 2$ away from grid ends, where two pieces would give $k + 1$; grid ends give $k + 1$ at every output. The terms grow like $e^{\kappa \lvert r - y \rvert}$ and cancel, so the rule takes them only near the kink: at $\kappa = 10$ on $[0, 3]$ with $h = 1/64$ the largest error is $1.4 \times 10^{-7}$, against $0.31$ from the terms alone. Near grid ends the terms grow to about $e^{(k - 1) \kappa h}$ times the kernel on the stencils. At $k = 6$ and $h = 1/64$ the end outputs have errors of $3.1 \times 10^{-4}$ at $\kappa h = 1/2$ and $7.7 \times 10^{-2}$ at $\kappa h = 1$, against $1.3 \times 10^{-5}$ and $1.6 \times 10^{-4}$ inside. Past a growth of about 150 the ends lose to order 0, so the planner raises past 100 (Section 13). Kernel 11 is kernel 10 on a grid from $-1$ to $1$. With a data point other than at the right grid end and $\theta > 0$, the point of the last output of kernels 10 and 11 lies past the grid end, on a side that the data point sums over, so the right grid end guards it (Section 9.1). With $\theta = 0$ that output lies on the grid end and diverges (Section 13). Kernels 18 and 19 are declared as two pieces with their own support: the piece for $r < y$ declares the zero $r^l$ at $r = 0$ for $l \ge 1$, odd for odd $l$, since parity takes the formulas at $r < 0$, where $r_< = r$ (Section 7), and the piece for $r > y$ the pole $r^{-(l + 1)}$ there. Left in $u$, the zero drops kernel 18's order near the start of an Atomic grid at $k = 6$ to $4.64$ at $l = 4$ and $3.52$ to $3.58$ at $l = 6$ (M4d). Kernels 7, 9 and 10 are declared by their factor at $y$. Kernel 16 declares its pole at $-y$, and kernel 17 its principal value at $y$, its pole at $-y$ and the zero of $r$ at $r = 0$. Kernel 20 is two terms in closed form: $\log \lvert r - y \rvert$ times $-8r K(m_1)/(\pi (r + y))$ with $m_1 = ((r - y)/(r + y))^2$, and a rest that is smooth at $y$, with `value` for the kernel. Its terms grow with $\lvert \log r \rvert$ and cancel, so units in which the grid ends near $r = 1$ keep them small: on a Log grid from $10^{-6}$ to $10^6$ with $h = 1/4$, $1/8$ and $1/16$, sites that hold $y$ at every distance take terms of up to 133, 116 and 103 times `value`, past the limit of Section 13, and from $10^{-12}$ to $1$ at most 16 times with $h = 1/8$. Range ends past real reach leave $y$ in $u$ and take `value` (Section 9.1), and the terms reach 133, 87 and 41 times `value`. The grid of $h = 1/4$ spans 111 steps, all within real reach, and the planner raises there. With $h = 1/8$ and $1/16$ the plans miss the potential of the disc by $5.3 \times 10^{-8}$ and $5.5 \times 10^{-10}$ relatively, as they do with $y$ held at every distance and no limit (M5d). On a Log grid the point $-y$ lies at $t = s + \mathrm{i}\pi$, far from the axis: kernel 17 declares it, and kernel 20, which supports Log grids only, does not. Kernels 12 and 15 declare the zero of $2r$ at $r = 0$, as the hand-made Abel kernel of Section 5.3 does, and kernel 14 declares its pole there for $n \ge 2$. Left in $u$, the zero costs kernel 12 up to half an order near the axis of an Atomic grid, and the pole drops kernel 14's order there to about 1 (check N). At $y = 0$ the kernel is $2 T_n(0)$, yet the exponents at $r = 0$ add up to $-n$. For odd $n$ the coefficient is zero there. For even $n \ge 2$ the term $2 T_n(0)\, r/\sqrt{r^2 - y^2}$ (kernel 12 times $T_n(0)$) splits off, so the rest is zero there too. The planner leaves out a term whose coefficient is zero on its range (Section 10). On grids that start at $r = 0$ or half a step from it, a zero of the data at $r = 0$ is declared as a data form, such as `power(3, at=0)` for `cormack(3)` and `power(1, at=0)` for kernel 16 with the data $r e^{-r}$ (Section 8). Undeclared, kernel 13 diverges at $y = 0$ with $\theta = 0$, and near the grid start at $k = 6$ `cormack(3)` drops from order $6.65$ to $4.24$ at $\theta = \tfrac12$ and to $5.33$ at $\theta = 0$ (M4c). On the Atomic and Uniform grids from half a step it drops to $4.29$ and $3.99$, and kernel 16 at $k = 2$ to $1.66$ to $1.90$ on the Atomic grid from half a step (M4d).
- **Shipped tables.** Built-ins ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ at the default order $k = 6$ (Section 9.5): those of every row and of every other problem of kernels 1, 4 to 6, 9 to 13, 16, 17 and 20 whose points all lie on the axis within 64 steps of its site, 998 problems. They serve every step, and every grid from 65 nodes on: on smaller grids the sites of kernel 17 at its far end hold its point $-y$ within 64 steps, so their problems change with $n$ and are computed at first use (M4i). Grids of 65 to 164 nodes need 964 of them. The other 34 are rows in $1/n$ of kernel 17's far end on Sinh grids from $r = 0$, which leaves $y$ and $-y$ past real reach and keeps the zero of $r$ at $r = 0$ (M5d). At other orders a first plan computes the problems of sites after earlier sites, whose stencils are part of the problem (Section 9.1): 63 of kernel 17 at every order, and $4 (k - 6)$ of kernel 4 from $k = 7$ on. A problem whose points lie farther away, rows aside, belongs to one output and is computed at first use: on Uniform and Sinh grids kernel 17 keeps up to two per output, at its grid ends and where a site holds both $y$ and $-y$, so that a first plan on a Sinh grid of 161 nodes computes 289 problems in 75 s (M4h). On 401 nodes the far end leaves $y$ and $-y$ past real reach at 237 outputs, and a first plan takes 134 problems from the package and computes 532 in 160 s, against 99 and 769 in 166 s with them held at every distance (M5d). Moments that depend on a parameter are computed at first use: those of the free exponents (7, 8, 15), those of the powers at $r = 0$ whose exponents depend on $n$ or $l$ (14, 18, 19), and those of the complex points (2, 3). On Uniform grids these are one set per $\lambda = a/h$ or $\varepsilon/h$ and $\theta$ at the complex site, and one set per gap at the grid ends less than 12 steps from the pair. Grid ends farther away fold the series of the pair and need no moments (Section 9.3). On mapped grids the pair moves with the output, so there they are one set per output at the complex site and at each range end that holds the pair without folding it (Sections 9.3 and 9.5).

## 7. Grids

```python
oc.grids.Uniform(h=0.01, n=1000, start=0.0)       # r_j = start + jh
oc.grids.Log(r0=1e-6, h=0.02, n=1500)             # r_j = r0 e^(jh)
oc.grids.Sinh(r0=0.01, h=0.02, n=800, t0=0.0)     # r_j = r0 sinh(t0 + jh)
oc.grids.Atomic(r0=0.01, h=0.02, n=800, t0=0.0)   # r_j = r0 (e^(t0 + jh) - 1)
oc.grids.Mapped(phi, dphi, inverse, h=0.01, n=1000, t0=0.0)
```

**Nodes and maps.**

- Every grid has nodes $t_j = t_0 + jh$ for $j = 0, \dots, n - 1$ and a map $r = \varphi(t)$.
- A plan raises `ValueError` where a node is not finite in float64, as where the exponential of Log, Sinh or Atomic overflows although $r_0 e^t$ is finite, and where two nodes are the same float, since $h$ lies below the spacing of the floats there: the plan would take them as $h$ apart. `Mapped` checks its nodes when it is made, the other grids when a plan computes them, since $n$ goes up to $10^{11}$.
- `Sinh` and `Atomic` take `t0 = h/2` for grids that start half a step from $r = 0$ in $t$. For `Uniform`, `start` is $t_0$.
- A grid exposes `t`, `r`, `h`, `n` and its map as `grid.map`, an object with $\varphi$, $\varphi'$ and $\varphi^{-1}$ that other node layouts can reuse (Section 19). `grid.shifted(theta)` gives the grid of the outputs.
- A user map gives $\varphi$, $\varphi'$ and $\varphi^{-1}$. All three are vectorized and analytic and accept complex arguments, and $\varphi$ is increasing on the real axis. Complex arguments are needed because declared points can be complex or map to complex $t$.
- The distortion of a factor at $\tau$ is a power of the difference quotient $Q(t, \tau) = (\varphi(t) - \varphi(\tau))/(t - \tau)$, at real $t$ and real or complex $\tau$, with $Q = \varphi'(\tau)$ where they meet (Section 4.2). The built-in maps give $Q$ in closed form. A user map takes, within one unit of $\tau$, where the difference cancels below half of $\max(|\varphi(t)|, |\varphi(\tau)|)$, the mean of $\varphi'$ over the segment by 20-point Gauss-Legendre. Elsewhere it divides the difference, which keeps full precision next to a pole of $\varphi$.

**Outputs.** They sit at $\varphi(t_0 + (i + \theta) h)$ for $i = 0, \dots, n - 1$. On a Log grid the shift is a fixed ratio.

**Ends.** The integral runs over the range of the grid, from $\varphi(t_0)$ to $\varphi(t_{n-1})$. Data outside it counts as zero, except for its mirror image under parity. Both ends of every grid get end corrections automatically. An end within reach of a point is a later site, whose moments hold the point's factor after its correction (Section 9.1). A Log grid has no $r = 0$, so an integral that starts at $0$ misses $[0, r_0]$. The user chooses $r_0$; each decade of $r$ costs about $2.3/h$ nodes.

**Parity.** `parity="even"` or `"odd"` declares the data even or odd about $r = 0$, $F(-r) = \pm F(r)$. The plan then computes $g(y) = \int_{-R}^{R} K(y, r) F(r) \,\mathrm{d}r$ at the outputs of the grid, with $R$ its far end.

- **The full line.** Where the map is odd about $r = 0$, on Uniform grids with `start` $0$ or $h/2$ and Sinh grids with `t0` $0$ or $h/2$, the plan sums over the grid mirrored about $r = 0$: $2n - 1$ nodes from $r = 0$, and $2n$ from half a step. The samples on it are $P f$, where the sparse matrix $P$ puts $f_j$ on node $j$ and $\pm f_j$ on its mirror image. A node at $r = 0$ counts once, and odd samples are zero there. The outputs start at the grid's own first node, so they lie where they lie without parity, and `execute` computes $T (P f) + (C P) f$. The mirrored nodes are data like any other (Section 9.1). The full line of a Uniform grid is a Uniform grid, so its Toeplitz form holds (Section 11).
- **The fold.** On Log, Atomic and user-mapped grids the planner folds the kernel into $K(y, r) \pm K(y, -r)$ on the grid, as `symData` did in 2020. Each term gets its image, the term at $-r$: its points move to $-\sigma$, its sign changes once per odd factor, and its support is the whole grid, since $-r < y$ holds there. A term on $r > y$ gets no image, since $-r > y \ge 0$ holds nowhere. So the mirrored points are declared automatically, and the Hilbert kernel with odd data becomes the Kramers-Kronig kernel, up to sign. The stencils stay inside the grid. A Log grid leaves out $[-r_0, r_0]$.
- **Grids and kernels.** Parity needs a grid that starts at $r = 0$ or half a step past it, or a Log grid. A kernel whose terms all lie on $r > y$ never reaches $r < 0$ from the outputs, so parity leaves it as it is. openAbel's `shift=0.5` is `Uniform(h, n, start=h/2)` with `output_shift=0`, with or without `parity="even"`.
- **Data forms.** On the full line the data form must be even or odd too: a factor at $\sigma \ne 0$ needs an equal factor at $-\sigma$, or the plan raises. Extra families need no such pair: the plan adds the mirror image at $-a$ of each family at $a$. It compares each family with the $r$ of the sample that a node takes, $r_j$ or $-r_j$ of the half line, not with the node of the full line, whose floats can differ from $\pm r_j$ in the last bit. So both images of a sample are void or both are read, and `execute` zeroes the samples of the half line that feed void nodes (Section 9.4). With the nodes of the full line, a family at 0.35 on a grid with $h = 0.05$ voided one image and read the other, and the sums missed by $10^{-2}$ (final review of M5b). An odd factor at $r = 0$, such as `power(1, at=0, odd=True)`, flips the parity of the samples (Section 8). Under the fold the form acts on the grid only.
- **The kernel at $r < 0$.** The flags must hold there, and `value` and the coefficients must be finite there (Section 13). Kernels 18 and 19 take their formulas there with $r_< = r$ (Section 6.5). A homogeneous `Fitted` kernel raises, since $s(\log(r/y))$ has no value there, and the fit of a difference kernel covers the full line, or the offsets $y + r$ of the images (Section 6.3).
- **Where the image cancels the kernel.** Near $r = 0$ the image can cancel the kernel: the odd fold of `exponential(1)` is about $2 y e^{-r}$ at small $y$, and the even fold of `multipole(1)` is zero on $r < y$. Then the terms grow past 100 times `value`, and the planner raises and points to the full line (Section 13). It points there only where the terms of the kernel and those of its image each stay within 100 times their sum. Where the image grows by itself, as the even fold of `exponential(1)` does far out on a Log grid, it suggests a finer grid or a lower order.
- **Cost.** The full line doubles the nodes of $T$, within the node limit of Section 13, and `"auto"` counts its nodes, so it takes the FMM from $n > 1000$ (Section 11). The fold keeps the nodes of the grid.
- **Why the full line.** It has no end at $r = 0$, so where the fold converges at order $k$, its errors fall to rounding. At $h = 1/64$ the full line reaches $8.9 \times 10^{-10}$, $6.6 \times 10^{-14}$ and $2.7 \times 10^{-14}$ at $k = 2$, $6$ and $10$, and the fold on the same grids $3.4 \times 10^{-5}$ and $6.2 \times 10^{-11}$ at $k = 2$ and $6$ (Section 18). The Hilbert kernel at $y = 0$ takes its principal value with nodes on both sides, where the fold meets a grid end.

**Where Abel's $r = -y$ lands**, with $y = \varphi(s)$:

| grid | $r = -y$ lies at | weights needed |
|---|---|---|
| Uniform | $t = -s$ | table in $n = s/h$ |
| Log | $t = s + \mathrm{i} \pi$, far from the axis | one set for every $y$ |
| Sinh | $t = -s$ | the same table in $n$ |
| Atomic | $t = \ln(1 - y/r_0)$: between nodes for $y < r_0$, $\pi/h$ steps off the axis for $y > r_0$ | per site for $y < r_0$, one set for $y > r_0$ (check N) |

## 8. Forms: singular data and singular results

```python
oc.Form(*factors, extra=())
```

A form describes a function, independent of the grid, as

$$
f(r) = S(r) \Bigl[ f_0(r) + \sum_e R_e(r)\, f_e(r) \Bigr] ,
$$

where $f_0$ and $f_e$ are smooth and the declared parts are:

- the factors $S$: `power` and `log` factors at constant real or complex points;
- the extra families $R_e$: single factors, listed in `extra`.

**Data form (`data=`).** `execute` takes the samples of $f/S$.

- $S$ becomes one more factor of every term. It needs no new kind of weight, only new sites where its point meets kernel points and grid ends (math item 3). The data point is a later site than the kernel points (Section 9.1), and one site with a kernel point where they coincide (check M).
- The extra families are corrected on the samples with mixed weights (Section 9.4), at sites of their own, the absorbers. A limit row whose interpolation nodes hold an extra family raises `NotImplementedError`, with a hint to the output shift that moves the outputs off the points of $R$.

**Result form (`result=`).** `execute` returns the samples of $g/R$, where $R$ is the product of the factors.

- Each term's coefficient gains the factor $1/R(y)$.
- At an output on a real point $c$ of $R$, let $\rho$ be the sum of the exponents of $R$'s factors at $c$ and $C_R$ the product of its other factors there, so that $R = C_R \lvert y - c \rvert^{\rho}$ near $c$, with the signs of its odd factors at $c$ in $C_R$ on each side. With $\rho = 0$ the coefficients gain $1/C_R$ there.
- Where $R$ is infinite at an output ($\rho < 0$), the row is the limit as the output approaches $c$, a limit row (M5a). As $y$ nears $c$, each group of a term's points that meet at some $r_*$, the range ends and the support boundary $r = y$ among them, adds $\lvert y - c \rvert^{1 + \sum \alpha}$ times an integral to $g$. Its variable is $s = (r - r_*)/\lvert y - c \rvert$, where a point with slope $d$ at $c$ lies at $s = d$ above $c$ and at $s = -d$ below it. A group with $1 + \sum \alpha = \rho$ adds its coefficient times the term's other factors at $(c, r_*)$, times $1/C_R$ and the integral of $\prod_i \lvert s \mp d_i \rvert^{\alpha_i}$ over the range in $s$, to the weights that interpolate the data at $r_*$ from the $\max(k, 1)$ nearest nodes. A group with $1 + \sum \alpha > \rho$ adds nothing, and so does a group whose points move as one. $T$'s row is $0$ at a limit output and $C$ holds the limit row, so the plan takes no Toeplitz route.
- For mode $-2$ at $y = 0$ (the example below) the points $y$ and $-y$ and the data point meet at $r_* = 0$ with the start and the support boundary, and the integral is $\int_1^\infty s^{-2} (s^2 - 1)^{-1/2}\, \mathrm{d}s = 1$, so the row is the coefficient $2$ on the node at $r = 0$. It returns $H(0) = 2 h(0)$ exactly, and at a gap of $\varepsilon$ steps the weights differ from it by about $(\pi/2)\, \varepsilon$ (check Q, math item 8).
- The slopes $d_i$ come from central differences, rounded to fractions with denominators up to 1000. An inner output takes the limit from both sides, which agree to $10^{-12}$ relatively, or the planner raises with a hint to the other output shift. It raises `ValueError` where $R$ is zero at an output ($\rho > 0$), where the plan does not take the limit of $g/R$, with the same hint; where a group has $1 + \sum \alpha < \rho$, so that $g$ grows faster than $R$, with the hint to an $R$ whose exponents there add up to $1 + \sum \alpha$ and to the other output shift; where $R$ is zero or not finite at an output away from its points; where the slope in $y$ of a point is not finite at a limit row, with the same hint; and where a limit row reads a coefficient of the kernel that is not finite, with the message naming the cause and the hint to the other output shift (M5d, M5e): for a `Sampled` kernel the samples that its polynomials do not hold (Section 6.4), and for other kernels the coefficients, which must be finite where the rule takes them. Log factors of $R$ at an output, groups with log factors and integrals that are principal values raise `NotImplementedError`, with the hint to the other output shift.
- `extra` lists the families that $g/R$ still carries. In this plan it does not change the numbers: it is there for the next plan in a chain, which takes this form as its data form. `summary()` lists it next to the predicted meeting points, and flags each meeting point where no family is declared, in a line of text, not a `UserWarning` (Section 13). It does not flag single predicted terms, since the prediction is a superset: for the screened atom of the example below it contains $y^2 \log y$, which that data does not have.

**Chains.** The samples a plan returns are the samples the next plan takes, when:

- the next plan's data form is the previous plan's result form;
- its grid is the previous `output_grid`.

The next plan then transforms $g$. A plan that transforms the returned samples $g/R$ themselves takes the extra families of the previous result form without its factors as its data form. Plan 3 of chain example 1 convolves the samples $P' = y\,g$ that plan 2 returns, whose result form has the factor $1/y$ and the family $\log y$, so its data form declares the family alone (Section 15, M5e).

**Example: openAbel's modified forward transform** (`forward_backward=-2`). It is the kernel $2y/\sqrt{r^2 - y^2}$ with data factor $r^{-2}$ and result factor $y^{-1}$. The factor $y$ of the kernel goes into the result factor, where the meeting-point rule sees its zero (check S), so the plan has the kernel $2/\sqrt{r^2 - y^2}$ and the result factor $y^{-2}$:

```python
proj = oc.Conv(
    oc.Kernel(oc.Term(lambda y, r: 2.0,
                      oc.power(-0.5, at=lambda y: y),
                      oc.power(-0.5, at=lambda y: -y)),
              support="r > y"),
    grid,
    data=oc.Form(oc.power(-2, at=0)),                  # execute takes h, where E = h / r^2
    result=oc.Form(oc.power(-2, at=0),                 # returns H = y^2 g, which is finite at y = 0
                   extra=[oc.power(4, at=0, logs=1)]), # a screened atom's H has y^4 log y
)
H = proj.execute(h)
```

**Where results become singular.** At every $y_*$ where declared points meet, `summary()` lists the meeting, the lowest exponent $\gamma = 1 + \sum \alpha$ (Section 4.3) and the possible terms $\lvert y - y_* \rvert^{\gamma + m}$, $m = 0, 1, \dots$, with a log where $\gamma + m$ hits a power of the regular series. For the samples $g/R$, the regular series is $1/R$ times the powers of $y - y_*$. Meetings are of four kinds:

- kernel points with data points;
- kernel points with each other;
- points with grid ends or support boundaries;
- complex points with the real axis.

A result family at a complex $y_*$ is declared like a data factor there, for the conjugate pair, so with the exponent $2\gamma$. For example, the Abel transform of $1/(1 + r^2)$ is $\pi/\sqrt{y^2 + 1} = \pi \lvert y - \mathrm{i} \rvert^{-1}$ on real $y$; it has $\gamma = -\tfrac12$ at $y_* = \mathrm{i}$ and is declared as `power(-1, at=1j)`.

The rule gives a superset of the terms, with the right logs (check S, math item 10). Cancellations remove some terms, the first one included. The Abel transform of smooth data has $\gamma = 1$ at $y = 0$, but its first term carries $B(-\tfrac12, \tfrac12) = 0$, so for data with $f'(0) \ne 0$ its singular part starts at $y^2 \log y$. The terms that drop out are those that are smooth in $r^2$ (notes Section 10).

**The listing** (M5a). `summary()` takes each declared point as $a y + b$ with real $a$, fitted at the outputs, and a complex point as two halves with $\alpha/2$ each, one on each side of the real axis. For a point of another form it prints a line that its meetings are not predicted. Two points with different slopes meet at one $y_*$. A real $y_*$ is listed where it lies within a step of the outputs, in $t$, and a complex one once, with $\operatorname{Im} y_* > 0$, where $\operatorname{Re} y_*$ lies within $\operatorname{Im} y_*$ of the outputs. Meetings that add nothing singular are left out:

- points that move as one, and groups of polynomials;
- poles and polynomials that meet on the real axis inside the summed range, since their meetings cancel;
- at a complex $y_*$, halves from one side of the axis, unless they meet a range end, the support boundary or a real point inside the summed range;
- at a real $y_*$, a range end or a support boundary that does not bound the summed range on a side with outputs. The start of a folded plan is no end, since its images go on below it (Section 7).

A line names the points that meet, the exponents $e = \gamma + m$ below $\gamma + \max(k, 1)$ for the lowest $\gamma$ there, as $2e$ for the pair at a complex $y_*$, and the families that the result form declares there, or `warning: no family declared`. An exponent takes the logs of the points that meet. It takes one more where $e$ minus the order of $1/R$ at $y_*$ is a whole number, if one of the points is not a polynomial times logs and they meet a range end or the support boundary, or are not all poles and polynomials (notes Section 12.10). So a pinch of poles off the axis gives no logs. Where the order $s$ of $1/R$ at $y_*$ is not whole, $g_0/R$ adds the exponents $s + m$, without logs, and $s$ counts as a $\gamma$. The listing stays a superset: a kink with an integer exponent at a range end, as in the exponential kernel, lists logs that do not occur.

**Results are not split into parts.** The split $g = g_0 + \lvert y - y_* \rvert^{\gamma} g_1$ is fixed only asymptotically at $y_*$. Taking a local polynomial for $g_1$ from $k$ nodes and extending it over $L$ nodes multiplies rounding errors by about $(2L)^k$. So a plan returns samples of $g$ or $g/R$, and passes the families on as declarations.

**Not in v1: exact chaining.** The earlier plan knows the smooth input near $y_*$, and the Taylor coefficients of $g_1$ follow from it with constants such as the Beta values in the notes. Handing them to the next plan would replace the fit from samples and keep the weights small, but it needs these constants for each kind of meeting.

## 9. Weight engine

### 9.1 Local problem

The planner hands the engine a local problem in grid units. It never sees the data, the coefficients or $h$. The problem names its rule, in v1 always the corrected trapezoidal rule, and has five parts:

- **$w$:** the site's own factor, the factors of the earlier sites within reach (see Ordered sites below) and the factors of points outside the summed range within reach, with their types, exponents, log powers and positions. Positions can be real or complex.
- **Earlier sites:** the offset $\theta$ and the stencil of each earlier site within reach, from which the engine recomputes its weights.
- **Sides:** left and right, each absent or unbounded. A grid end is a site of its own.
- **Rule inputs:** the offset $\theta$, the stencil $S$ and the order $k$.
- **Families:** for mixed weights only, the exponents and log powers of the extra families and their positions, and the families of earlier absorbers that the site keeps exact. The earlier sites of an absorber carry their own problems, since their weights are mixed too (Section 9.4).

The engine returns the weights: one set per power of $\log h$, or per tuple of powers where $w$ has logs at several points (Section 4.1), and for mixed weights the $e_j$ of Section 4.3.

**Stencils.** $S$ is $k$ consecutive nodes, $S_+ = \{-\lfloor (k - 1)/2 \rfloor, \dots, \lfloor k/2 \rfloor\}$ around the site. Where data does not exist on one side it is shifted to stay inside the grid, one-sided at a grid end. On the full line of parity the mirrored nodes are data like any other (Section 7). The tests also use $S_-$, to reproduce openAbel's `coeffs_inv_sqrt_sing`. Extra families use wider stencils (Section 9.4). Each site has its own stencil, and the weights of all sites add. A node of an earlier site's stencil that lies on a later site where the later factor is infinite gives way to the next node past the other end of the stencil.

**Ordered sites.** Sites within reach of each other are corrected in order: kernel points first, then data points, then kinks (rule 5 of Section 6.2), then grid ends and support boundaries, except that guards come first (below). Points that coincide are one site, with their exponents added. Exponents and their sums within $10^{-9}$ of each other count as equal. A data point on a kink ranks with the kink, also in the terms without the kink, so that all terms order their sites alike.

- The first site gets the weights of its own factor, joined by the factors of the points outside the summed range within reach; with none of those, they are its universal weights.
- A later site's moments are those of the product of its own factor and the earlier sites' factors, plus the earlier sites' weights applied to its factor times $\xi^m$, with $\xi$ measured from the later site. At a grid end, whose factor is $1$, that second part is minus the earlier sites' moments, moved to the end. With the sign of Section 4.1, all corrections together are then exact for polynomial $u$ of degree below $k$.
- Points outside the summed range, such as Abel's $-y$ and the pole of kernel 16, need no stencil. Their factors join $w$ at every site within reach.
- A point outside the range of the integral can lie on a side that a site sums over, such as the point of an output past the grid end, or a complex point whose real part lies there. A range end with such a point beyond it, other than a kink of degree 1 on a Uniform grid, is a guard. Its site comes first, before the kernel points, and holds the outside points beyond it. The sites after it take it as an earlier one-sided site, which cuts their summed range there. Kernel points, data points and kinks then hold the outside points beyond their summed range. Of two guards, the support boundary comes first, else the lower grid end, and the second holds the outside points beyond both.
- A range end other than a guard holds the factors of the earlier sites that Reach (below) keeps, and the outside points within its stencil or within steep reach (Reach, below), and puts the other outside points into $u$. That costs order $k + 1$, the order of a regular end (Reach, below). If it holds a point behind it after earlier sites, it also holds the points that they hold, since its problem is then a later one. Otherwise, on Uniform grids, it leaves the kinks of degree 1 outside its stencil in $u$, earlier sites among them, and keeps their data factors in $w$: such a kink is a line on the stencil. A higher power varies faster than the steps resolve within a few times $\alpha$ steps of its point, so the range end keeps it whole (Section 18). On mapped grids a kink is no polynomial in $t$, so there a range end keeps the kinks of earlier sites whole, and it also holds the kinks beyond its summed range within `KINK_REACH` $= 1$ in $t$. Nearer than that, a kink bends $u$ like $(t - t_q)^{\alpha}$; farther, the variation of the map dominates, and range ends that held the kinks at every distance lost order (M4d).
- **Carried sites.** A range end other than a guard takes an earlier site into its own weights, as one rule on its stencil, where their two corrections would cancel in double: an earlier site on the same nodes, and one within $(\alpha + k)/(\pi e)$ steps on other nodes, with $\alpha$ its exponent and $k$ the size of the stencil, where no other site of the term holds the earlier site or the end. It does so only where an exponent of the sites it takes passes 1 (`CARRY`). Apart, the correction of each site holds the moments of its factor on a half-line, which grow like $\zeta(-\alpha - m) \sim \Gamma(\alpha + m + 1)/(2\pi)^{\alpha + m + 1}$, and at $d$ steps the two outgrow their sum by about $\bigl((\alpha + k)/(2\pi e d)\bigr)^{\alpha + k}$, a factor on both the error of the rule and the rounding. Carried, the end's weights fit $u$ on its stencil and hold the product of the factors in $w$. That stays accurate while $d \le (k - 1)(\alpha + k)/(2k)$, which for $k \ge 2$ holds the threshold, twice the distance at which the two corrections reach their sum; at $k = 1$ the measured errors stay at those of the order. On the same nodes the carried rule is the rule of the two sites together. On other nodes it is another rule, and a site that holds the earlier site or the end rebuilds their corrections on their own nodes, hence the condition. A carried site can hold outside points that the end leaves in $u$, as the site of $y$ of `erdelyi_kober` holds $-y$ and 0, since no weights of its own apply them; the earlier sites that the end does not carry hold only points that it holds, as in every later problem. For `multipole(40)` on `Atomic(1, 0.075/40, 40)` with the data $e^{-r^2}$, rows 1 to 3 missed by a relative $6.3 \times 10^{14}$, $5.6 \times 10^2$ and $6.0 \times 10^{-5}$ at $k = 2$ and now miss by $1.7 \times 10^{-6}$, $5.1 \times 10^{-6}$ and $1.0 \times 10^{-5}$, the error of order 2 at the rows beyond; row 2 at $k = 4$ moved from 2.6 to $1.7 \times 10^{-9}$, row 3 at $k = 6$ from $4.7 \times 10^{-10}$ to $1.2 \times 10^{-12}$. For $(y - r)^{100}$ on $r < y$ on `Uniform(0.01, 41)` with the data 1, the largest relative error at $k = 1$, 2, 4, 6 and 10 moved from $2.3 \times 10^{35}$, 1.0, $1.7 \times 10^{37}$, $1.7 \times 10^{21}$ and 11 to $7.8 \times 10^{-15}$ or less, the rounding of $(y - r)^{100}$ itself, and for $(y - r)^{170}$ from up to $1.2 \times 10^{110}$ to $1.5 \times 10^{-14}$. `riemann_liouville(30.5)` on `Uniform(0.01, 201)` with the data $e^{-r^2}$ at $k = 1$ missed the first row by $9 \times 10^4$ and now by $2 \times 10^{-7}$, below the $5 \times 10^{-6}$ of the rows beyond; at $k = 6$ it and `riemann_liouville(60.5)` missed it by $7 \times 10^{-5}$ and 1.0 and now by $6 \times 10^{-13}$ and $3 \times 10^{-13}$. `erdelyi_kober(30.5)` there at $k = 6$ missed the row a step before the grid end by 40 and now by $10^{-12}$; `erdelyi_kober(60.5)` missed the rows 1 to 4 steps before it by $8 \times 10^{31}$, $4 \times 10^{13}$, 400 and $6 \times 10^{-6}$ and now by $2 \times 10^{-9}$ to $7 \times 10^{-9}$, below the $10^{-8}$ of the rows 6 to 8 steps before it.
- On Uniform grids a kink of degree 1 beyond a range end other than a guard goes into $u$, since it is a line on the range, unless it lies strictly within a stencil. Then that range end becomes a guard, and the sites of the output start over. On mapped grids, and for higher powers, a kink beyond a range end makes it a guard, as other outside points do.
- A point left in $u$ within a stencil, a kink only strictly within, raises `NotImplementedError`, since $u$ is not smooth there. With the guards, the support boundary first, this does not happen for the supports of Section 6.1.

openAbel's `coeffs_inv_sqrt_nonsing` tables are ordered sites: the point of $x^{-1/2}$ first, the grid end $N$ steps away second (checks J and M). One stencil for several sites is exact only while all of them fit in it. Beyond that its error grows like $(nh)^k$, and its largest error near the meeting converges at order $1.53$ or less (check M).

**Reach.** A site's local problem holds the earlier sites and the outside points within reach of it. Beyond reach, the site uses universal weights and the far points go into $u$. Check O sets the reach:

- **Complex points** on Uniform grids are within reach at every distance, as real points are. Check O found that a pair $\lambda$ steps from the axis left in $u$ costs about $2 e^{-2\pi\lambda}$ of the result, which set $R = \ln(2/\varepsilon)/(2\pi)$ steps with $\varepsilon$ = `eps`: $3.04$, $4.51$ and $5.97$ steps for $10^{-8}$, $10^{-12}$ and $10^{-16}$, for every $k$. That holds only on a line away from other sites. Next to a grid end that leaves the pair in $u$, the error falls only like $\lambda^{-(k + 1)}$ (M4b). For the Lorentzian with $a = \lambda h$ on $[0, 1]$, with $h = 1/200$, $\theta = 0$ and the data $1$ and $r$, the largest errors are $6.9 \times 10^{-6}$, $2.3 \times 10^{-7}$, $2.0 \times 10^{-9}$ and $3.3 \times 10^{-12}$ at $\lambda = 6$, $10$, $20$ and $50$ for $k = 6$, and $5.9 \times 10^{-6}$, $4.3 \times 10^{-8}$, $3.0 \times 10^{-11}$ and $1.4 \times 10^{-15}$ for $k = 10$, against $10^{-14}$ to $10^{-16}$ in the middle of the grid. On mapped grids the pairs move with the output. Sites hold those within $R$, and $u$ takes the others, except that the sites at range ends, plain ends, guards and kernel or data points alike, hold those within $R_{\mathrm{end}} = (10^{\max(0, k - 5)}/\varepsilon)^{1/(k + 1)}$ steps, in the range or past the end, since a pair $\rho$ steps away costs about $10^{\max(0, k - 5)} \rho^{-(k + 1)}$ there in $u$ (M4c). That holds for pairs of exponent $-2$, as the Lorentzian's. In $u$ the derivative of order $k + 1$ at each point of a pair of exponent $\alpha$ grows like $\binom{\alpha/2}{k + 1}$, so where that passes 1 in magnitude the range ends hold the pair within $R_{\mathrm{end}}$ for $\varepsilon / \lvert\binom{\alpha/2}{k + 1}\rvert$, the steep reach, also beyond the other end of the range. For $\lvert r - z \rvert^{-10}$ on $r > y$ on `Sinh(0.1, 0.02, 61)`, with $z$ 10 steps off the axis in $t$ and 34 or more behind the rows next to the grid end, those rows missed by $5.1 \times 10^{-6}$ at $k = 10$ and now by $6 \times 10^{-15}$; for $\lvert r - z \rvert^{-30}$ at $k = 6$ they missed by 0.1 and now by $7 \times 10^{-7}$, the error of order 6 of the steep factor that $u$ keeps. $R$ holds for points of exponent $-s$ with $s \le 1$, a pair's points with half its exponent and a real point that the map sends off the axis with the whole: they alias $2 e^{-2\pi\lambda}$ of the result. For $s > 1$ they alias about $4 (\pi\lambda)^{\nu} K_{\nu}(2\pi\lambda)/\Gamma(\nu)$ with $\nu = s - \tfrac12$, and $R$ grows to the $\lambda$ where that falls to $\varepsilon$: 6.1, 8.6 and 9.7 steps for $s = 2$, 10 and 15 at the default `eps`. For $\lvert r - z \rvert^{\alpha}$ on the whole of `Sinh(0.1, 0.02, 301)` with $z$ near 0.5, the data 1 and $k = 10$, $\alpha = -20$ missed by $1.2 \times 10^{-9}$ at 6 steps off the axis and $7.3 \times 10^{-12}$ at 7, and $\alpha = -30$ by $6.3 \times 10^{-8}$ and $6.0 \times 10^{-10}$; they now miss by $8.4 \times 10^{-14}$ or less, the error of order 10 of the held pair. A later site holds the pairs that its earlier sites hold, as its local problem needs. A real point that the map sends off the axis stays in $u$ beyond $R$, and within $R$ the sites hold it (Section 4.2, M8e). Range ends left it in $u$ at every distance until M9d2, and the first Stieltjes outputs on DoubleExp at $h = 1/64$ stalled near $7 \times 10^{-8}$. Since M9d2 range ends and one-sided sites hold it within $R_{\mathrm{end}}$ where $W$ can pair it, with no log, odd sign or extra family at the point, and those outputs err by $4.2 \times 10^{-10}$. On Log grids its preimages form a chain, and holding one pair of it changes the error by a constant factor of 0.4 to 1.5 either way, at a cost in plan time (Section 18; compiled-core spec Section 8.39).
- **Real points and grid ends** are within reach of kernel points and kinks at every distance, and the points outside the summed range are within reach of kernel points and data points at every distance. For Abel's kernels, leaving the point $-y$ in $u$ changes the result by 0.042 to 42 times the site's own error at $n = 64$, and by 0.042 to 9.7 times at $n = 512$. Their weights come from tables in $n$ below 32 and rows in $1/n$ beyond (Section 9.3), as openAbel's do from $n = 128$ on; data points have no rows in $1/n$ yet.
- **Real reach** (M5d). A range end other than a guard leaves an earlier site in $u$ that lies $\rho \ge R_{\mathrm{real}}$ steps away, with $R_{\mathrm{real}} = \max\bigl(k, (k - 1)/2 + (C_k/\varepsilon)^{1/(k + 1)}\bigr)$ and $\varepsilon$ = `eps`, since in $u$ such a point changes the result by at most $C_k (\rho - (k - 1)/2)^{-(k + 1)}$ of $h \sum \lvert K D f \rvert$. That is 163 steps at the default order and `eps`, 55 at $k = 10$, 40 at $k = 19$, $3.5 \times 10^4$ at $k = 2$, and 12 at $k = 6$ with `eps` $= 10^{-6}$; order 0 has no sites. $C_1$ to $C_{19}$ are 0.099, 0.098, 0.16, 0.39, 1.5, 6.2, 32, 190, 1400, $1.3 \times 10^4$, $1.5 \times 10^5$, $2 \times 10^6$, $2.8 \times 10^7$, $4.7 \times 10^8$, $7.6 \times 10^9$, $1.5 \times 10^{11}$, $2.9 \times 10^{12}$, $6.2 \times 10^{13}$ and $1.4 \times 10^{15}$. Each is twice the largest change, times $(\rho - (k - 1)/2)^{k + 1}$, where a range end leaves $y$ at $\rho \ge k$ steps, rounded up to two digits: at the far end of Uniform grids of 12 to 238 nodes with $n \ge 2k + 4$, and of Log grids from $r_0 = 1$ with $h = 1/20$ for $k = 2$, 6, 10, 14 and 19, with $\theta = \tfrac12$, the data $1/(1 + r)$ and the kernels $\lvert r - y \rvert^{\alpha}$ for $\alpha = -\tfrac{9}{10}$, $-\tfrac34$, $-\tfrac12$ and $\tfrac12$, $\log \lvert r - y \rvert$, $\log^2 \lvert r - y \rvert$, $\lvert r - y \rvert^{-1/2} \log \lvert r - y \rvert$ and $1/(r - y)$, less the changes below $2 \times 10^{-14}$, which rounding makes. So a range end leaves only kernel points and data points on the axis with $-1 \le \alpha \le \tfrac12$ and at most two log powers, and a site of complex points neither leaves points nor is left. Guards, kinks and the other points stay within reach at every distance. A data point keeps every point at every distance: where it leaves $y$ in $u$, its own error and that of the site of $y$, whose $W$ each take the other's factor as smooth, fall more slowly than the bound. With a data point at $r = \tfrac12$ on a Uniform grid of 161 nodes, at $k = 2$ and `eps` $= 10^{-2}$, where real reach is 2.6 steps, a version of the planner in which data points left $y$ changed the result by 0.73 times the bound at 2.6 to 4 steps and by 5.4 times at 32 to 64 steps for $\lvert r - y \rvert^{-1/2}$ with the data exponent $-\tfrac12$, and by 5.2 times at 32 to 64 steps with the data exponent $\tfrac12$. At $k = 1$ on 41 nodes, $\lvert r - y \rvert^{-1/2} \log^2 \lvert r - y \rvert$ with the data exponent $-\tfrac12$ missed the plan that holds every point by 6.6 `eps` of $h \sum \lvert K D f \rvert$. The members of a split `Sampled` kernel at $r = y$ (Section 6.4) leave nearer (M5e): a range end other than a guard leaves the place of $y$ in $u$ past the reach of the split, at least $k + 2$ steps, where the place holds kernel factors only, with no data factor and no complex pair, on the axis. There $u$ takes the kernel from the samples. Within the reach the range ends hold the members. Past it the fitted coefficients grow like the polynomials they are, and range ends that held the members at every distance took terms up to $2.1 \times 10^4$ times `value`, past the limit of Section 13.
- **Sites that agree** (M5d). A site that keeps an earlier site keeps all that the earlier site keeps, and the earlier site keeps all before it that the site keeps, so that the earlier site's problem is the part of the site's problem from which the engine recomputes the earlier weights (Earlier sites, above). A site keeps the left points within its stencil, and a range end that keeps a data point in one term keeps it in every term: else the sites of the output start over with those points kept. Where a kernel of two or more terms meets data factors, a pass over the places of each term finds those data points before the stencils (M5e), so the sites start over only for left points within stencils. With a data point on 10001 nodes the layout then takes 11.8 s, where it took 15.7 s, and in the five cases measured the rule is the same to the bit. Past real reach of the kernel's points the sites of all terms at a range end then agree and join, and $u$ takes `value` (Section 10). For $\lvert r - y \rvert^{-1/2}$ with the data $\lvert r - 0.3001 \rvert^{-1/2}$ at $k = 6$ on $[0, 1]$, the planner lists 638, 905 and 937 problems on 201, 401 and 801 nodes, and 638, 1238 and 2438 with every point held at every distance: on 801 nodes the data point lies past real reach of the grid start.
- **A range end other than a guard, with an earlier site and an outside point**, such as the far end of Abel's kernel on a Uniform grid, $N$ steps from $y$ and $N + 2n$ from $-y$, holds only the earlier site's factor, and the outside point goes into $u$, as in openAbel, unless it lies within the end's stencil or its factor is steep. Otherwise its moments would depend on two gaps. In $u$ the derivative of order $k + 1$ of a point of exponent $\alpha$ grows like $\binom{\alpha}{k + 1}$, which multiplies the bound of real reach, so where that passes 1 in magnitude the end holds the point within $R_{\mathrm{real}}$ for $\varepsilon / \lvert\binom{\alpha}{k + 1}\rvert$, and a complex pair as above. For $\lvert r - z \rvert^{-30}$ on $r > y$ on `Uniform(0.05, 21)`, with $z = -0.5$ or $-0.5 + 0.05i$, the rows before the far end missed by up to 0.04 at $k = 2$ and 13 at $k = 10$, and now by $10^{-14}$ or less. The piece $y^{40} r^{-41}$ on $r > y$ of `multipole(40)` on `Atomic(1, 0.075/40, 40)` with the data $e^{-r^2}$ at $k = 6$ missed the rows next to the grid end by up to 0.33 and now by $3 \times 10^{-11}$, and its plan takes 100 s instead of 85. The whole of `screened_multipole(40, 1)` and `screened_multipole(40, 5)` there missed by up to 0.13 and now by $3.4 \times 10^{-11}$. A polynomial coefficient can cancel the growth, and holding the point then moves the order's error onto the polynomial: `cormack(4)` and `cormack(10)` on `Uniform(0.01, 201)` at $k = 6$, data without the form, keep errors at the order's level, $2.2 \times 10^{-9}$ or less, but the rows next to the grid end of `cormack(10)` miss by up to $2.2 \times 10^{-9}$ instead of $7 \times 10^{-10}$, and the plans take 58 and 63 s instead of 28 and 34, on grids shorter than the steep reach. By check O, a factor left in $u$ at a grid end changes the error at order $k + 1$, the order of a regular end. M2 ran the case for Abel's kernel with $k = 6$ at $y = 0.25$, from $h = 1/32$ to $1/64$: the error falls at order $7.26$, and the change from leaving $-y$ in $u$, which makes up most of the error, at order $7.24$.

### 9.2 Routes

All routes run in mpmath at 40 digits, the precision at which the rule reproduced openAbel's tables bit for bit up to $k = 19$. Moments that hold a factor $n$ steps away are the exception: their finite sums and shifts cancel about $m \log_{10} n$ digits of $Z_m$, so they run at $20 \log_{10}(n + 1) + 20$ more digits, enough for every $m < 20$ (checks J and M). The weights are rounded to double at the end.

Every integral of a route takes tanh-sinh quadrature on nodes that all moments $m < 20$ share, and an interval stops where mpmath's error estimate falls below $\varepsilon$ of $\int \lvert f_m \rvert$ for every $m$. Moments far below 1 thus keep their digits: mpmath's own quadrature stops at an absolute error, which kept 35 digits of the moments behind a far factor $\lvert x + 5 \rvert^{-100.5}$ (v1 fix pass).

- **Closed forms:** Hurwitz $\zeta$, $\zeta'$ and digamma (for principal values), for a single factor with unbounded sides. These give the universal weights. Check P also found closed forms for the moments at the complex sites of kernels 2 and 3: for the Lorentzian the one-sided sums from digamma and Hurwitz $\zeta$, shifted by the point's offset $\delta$ from the site's node, and for the soft Coulomb kernel a Legendre series in $\rho = \lvert \delta + \mathrm{i} \lambda \rvert$ with Hurwitz constants. They serve only a site that holds one pair and nothing else, so the engine takes the Euler-Maclaurin route for complex points, and the tests take the Lorentzian's form as a reference (M4b).
- **Euler-Maclaurin:** for unbounded sides with complex points. The nodes up to $X$ are summed directly, with $X$ at least $N/(2\pi) + 2$ steps past every point at $D$ digits, where $N - A - A \ln(N/A) = D \ln 10$ and $A$ is the sum of $-\alpha$ over the factors of negative exponent ($N = D \ln 10$ for $A = 0$): the smallest term of the series, at $2k = N - A$, lies below $10^{-D}$ of $w$ at $X$ there. With $N = D \ln 10$ for every $A$, a pair of exponent $-100$ 33 steps behind the first node and a step off the axis missed Abel-Plana by a relative $7 \times 10^{14}$ (v1 fix pass). The Euler-Maclaurin series of the Taylor expansion of $w$ at $X$ gives the rest, less the integral of $w$ up to $X$. That integral has a closed form where $w$ is a single pair without logs whose point lies over $[0, X]$, and otherwise takes tanh-sinh quadrature, graded towards the pairs. For a pair behind the grid end the closed forms at $0$ and $X$ share their leading digits: with the exponent $-60$ and 40 steps behind, their difference keeps none. Its series stops at that smallest term, or where the terms fall below $\varepsilon$ of $w$ at $X$, so that a factor far below 1 keeps its digits. The route runs at $20 \log_{10}(n + 21) + 20$ more digits, with $n$ the steps to the farthest pair ahead on the summed side, $0$ for none. At the complex site it agrees with the Lorentzian's form to $10^{-34}$ from $10^{-4}$ to $3$ steps from the axis, and to $10^{-36}$ on one side. At the soft Coulomb kernel's branch points behind the first node it agrees with Abel-Plana to $10^{-36}$. It takes 30 to 150 ms per complex site, against 5 to 9 s by Abel-Plana (check P), and 33 to 37 ms per gap at a grid end.
- **Finite sums and integrals:** for a later site, over the nodes between it and the earlier sites, less the (finite-part) Beta integrals; at a grid end, less the earlier sites' moments moved to it as well (Section 9.1).
- **Abel-Plana:** for unbounded sides with other real points within reach, which covers merging pairs. It needs $w$ analytic from the first node of each side on. That holds when the other points lie outside the summed range, and the guards and cuts of Section 9.1 make sure of this. Its tail integral runs over the octaves of $t$ from $\tfrac14$ to 64 and over $t = 64/u$, $0 < u \le 1$, beyond: on $[0, \infty)$ at once it missed the tail by $2 \times 10^{-32}$ (v1 fix pass). A point inside the range, such as a data point, is a site of its own: a later site's moments then take Abel-Plana beyond the outermost site on each side, or the large-$n$ series where every other point is at least 30 steps away, and finite sums between the sites (check M).
- **Large-$n$ series:** the series in $1/n$ of check J, for the rows of tables in $n$ beyond $n = 31$ (Section 9.3). At 40 digits it agrees with Abel-Plana to $10^{-38}$ from $n = 12$ for kernels 12 and 13 and from $n = 24$ for the $y^2/r^2$ family, where the point $-y$ lies $2n$ steps from the site, and from $N = 23$ at a grid end $N$ steps from the point of $x^{-1/2}$ (check O). It takes under $0.1$ s per site, against about 2 s by Abel-Plana (check N). The engine takes it wherever every other point is at least 30 steps away, where all four cases agree to $10^{-37}$ or better. Each sum stops past the hump of its first terms, where the larger of two successive terms falls below $\varepsilon$ of the sum. A moment whose hump cancels more than 4 digits, or whose terms grow again first, takes Abel-Plana: this happens behind far factors with large exponents, such as $\lvert x + 30 \rvert^{100.5}$ (v1 fix pass).

The tests check the series, Abel-Plana and the Euler-Maclaurin route against each other and against the Lorentzian's closed form (checks O and P).

### 9.3 Weight classes and cost

| class | when | first use |
|---|---|---|
| universal | nothing else within reach | under $0.1$ s |
| table in $n$ | gaps that change by whole steps from output to output (Uniform, Sinh) | shipped for the built-ins at $k = 6$ (Section 9.5); otherwise about 1 min per $\theta$: Abel-Plana for $n < 32$, the series for 35 rows in $1/n$ (check O) |
| per site | non-integer gaps (Atomic, $y < r_0$); a family with rows of one site whose rows do not ship (M7e11) | about 2 s per site where the gap is below 22 steps, under 0.1 s beyond (check N) |
| per site, Euler-Maclaurin | complex points on Uniform grids: one problem per $\lambda$ and $\theta$ at the complex site, one per gap at a grid end that does not fold the pair, less than 12 steps from it for kernels 2 and 3, and one per output at a data point; on mapped grids, one per output at the complex site and at each site that holds the pair: range ends that do not fold it, kernel points, data points and guards at range ends, and the sites after these | 30 to 150 ms per complex site, 33 to 37 ms per gap, 0.8 to 2.7 s per output at a data point (M4b); on mapped grids 64 to 75 ms per output on average, up to 134 ms (M4c) |
| folded | range ends whose points, complex points and real points sent off the axis (M9d2) among them, all lie at least 12 steps away, in the range or straight above the end, where the majorant of their series falls by 25 digits to term 40 | 1 to 4 ms per output, without moments (M4b). For $k \le 3$ the end reach exceeds 4000 steps, so on mapped grids the range ends of every output hold its pairs, folded: $2.4$ to $2.5$ ms per output on a Log grid with $k = 2$, against $0.09$ to $0.6$ ms at $k = 6$ (M4d) |
| mixed | absorbers of extra families (Section 9.4) | 0.2 to 3.2 s per plan of the running integral, and 0.02 to 0.06 s from the cache; Abel at $k = 6$ 101, 233 and 320 s at $n = 21$, 101 and 201, and 0.10 to 1.76 s from the cache (check V) |

A first use of a few minutes is acceptable. Tables in $n$ run up to $n = 32c - 1$. Beyond, 35 rows of moments at $x = 1/n = i/(1024c)$, $i = 0, \dots, 34$, come from the large-$n$ series and are interpolated in $x$ with degree 5. Here $c \ge 1$ is the least integer with $c^6 \ge |a_6|$, where $a_6$ is the sixth Taylor coefficient in $\xi / n$ of the far factors over their value at the site, the largest over the tuples of log powers. The interpolation errs by about $1.6 \times 10^{-18} |a_6| / c^6$ of the largest weight, over every shape, $\theta$, $k$ and exponent measured, so $c$ holds it to $1.6 \times 10^{-18}$. Rows $1/1024$ apart miss by $3 \times 10^{-9}$ at gap 40 for a far factor $|\xi + n|^{250.5}$ (R1). The families of the built-ins that ship all have $|a_6| \le 1$ and $c = 1$. A far factor $|\xi + n|^{25.5}$ ($|a_6| = 2 \times 10^5$) takes $c = 8$, and the pieces of `multipole(100)` take $c = 33$ and 35 for their factors $r^{100}$ and $r^{-101}$ at $r = 0$, so that a Uniform grid solves their gaps below 1056 and 1120 one by one. They are scaled as in openAbel's large tables, so that the row $x = 0$ holds the moments of the universal weights. A log at a far point takes the point's distance as its unit in the rows, which keeps them smooth in $x$. The row $x = 0$ is then zero, and the interpolated weights go back to the unit $1$. The weights solved from them agree with the direct ones to $2 \times 10^{-18}$ or better in the four cases of check O, for $\theta = 0$ and $\tfrac12$, relative to the largest weight or to the far factors at the site, whichever is larger. The second measure serves where the weights vanish, as at a grid end with $\theta = \tfrac12$ and $k = 1$. The planner rounds the 35 rows of a family, the problems that differ only in the gap, to double once, and interpolates them in double for all its sites at once: the weights differ from those interpolated at 40 digits by at most $8.0 \times 10^{-16}$ in the same measure, over $k = 1$ to $19$, both $\theta$ and gaps from 32 to $10^5$ (M4h). A family of one site whose rows the package does not ship takes the weights of its own problem in place of its 35 rows, solved from its moments as a problem without rows (M7e11). Tables in $n$ for ordered sites (Section 9.1) cost, for $m < 20$ at 40 digits on one core, 0.1 to 0.3 s per $n$ at a grid end and 6 to 12 s per gap at a data point. That is up to about 6 min for $n < 32$ per pair of $\theta$ at a data point, so the engine computes those gaps in parallel (check M). Data points have no rows in $1/n$ yet. Beyond 31 steps the series of check O serves on their unbounded sides, with finite sums between the sites: at gaps 32 and 64 it agrees with Abel-Plana to 40 digits and takes under 0.5 s per gap, against 7 to 8 s. That is one gap per output on a Uniform grid. Per-site moments on Atomic grids are computed at first use. Abel-Plana is needed only where the gap $g$ from the output to $-y$ is below 22 steps, at no more than 11 outputs per grid and $\theta$. From $g = 22$ on the series in $1/g$ serves, and from $g = 64$ on the rows of kernel 13's table in $n$, interpolated in $2/g$, which do not depend on the grid. A free exponent (kernel 15) takes Abel-Plana at every site (check N). A range end whose points, complex points among them, all lie at least 12 steps away, in the range or straight above the end, folds their series: it expands their product at the end and sums the 40 terms beyond it as in the large-$n$ series, with the weights of each term from Hurwitz $\zeta$, cached per $\theta$, side and stencil. It folds where the majorant of that series falls by 25 digits from its first term to term 40: the product of $(1 - t/\rho)^{-\lvert\alpha\rvert} (\lvert \ln(\rho/u) \rvert - \ln(1 - t/\rho))^q$ over the factors, of exponent $\alpha$ and $q$ logs in the unit $u$ at the distance $\rho$, times the growth $r!/(2\pi)^r$ of the sums of $x^r$ beyond the end. Pairs of exponent $-1$ and $-2$, as in kernels 2 and 3, fold from 12 steps on, $-3$ from 13, $-10$ from 19 and $-30$ from 33, and the exponents $3$, $10$ and $100$ from 13, 19 and 80 steps. The folded weights agree with the solved ones to $10^{-20}$ relative to the largest weight for $k \le 19$ (M4b): along the axis they missed by $10^{4.6 - f}$ to $10^{4.8 - f}$ at $k = 19$ for a fall of $f$ digits, and by less above the end. With the 12 steps alone a pair of exponent $-10$ 12 steps away and $10^{-4}$ off the axis missed by $6 \times 10^{-14}$ at $k = 19$, one of exponent $-30$ 12 steps above the end by $4 \times 10^{-13}$, and one of exponent $-100$ 12 steps away and a step off the axis by up to $5 \times 10^{11}$ (v1 fix pass). Other range ends that hold complex points take the Euler-Maclaurin route. Complex points have no rows in $1/n$. Neither do a guard that holds points beyond both range ends, nor a range end with two or more earlier or outside factors. They take the large-$n$ series where every other point is at least 30 steps away, under 0.1 s per output, and otherwise 1 to 3 s per output.

### 9.4 Mixed weights for extra families

The weights of Section 4.3 treat all families at once, on the samples, at sites of their own: the absorbers. After a term's usual sites the planner adds one at each family point inside the summed range, in order of position, and one at each range end for the families beyond it. An absorber has the factor $1$, holds every point the usual sites hold, and takes the usual sites and the earlier absorbers as earlier sites, with their own problems (Section 9.1), so that its moments are what they leave over. Its rows are $\xi^m$ for $m < k$ and each family, with each of its log powers, times $\xi^m$ for $m < \lceil k - \gamma_c \rceil$, less the rows that the others imply. It keeps the families of the earlier absorbers exact with zero right-hand sides, except on a node inside the summed range: the trapezoid sum leaves that node out, and with it their samples there, so the absorber takes those families as its own. With zero right-hand sides there, two families on nodes reach weights of $10^{13}$ and errors of $10^{-2}$ (check V).

**Widths.** Check U chose the stencil width for each order, in multiples of the number of conditions: the narrowest whose error under noise of $10^{-16}$ at $N = 160$ and $320$ stays within about 10 times the best, for the families $x^{1/2}$, $x^{3/2}$, $x^2 \log x$, $x^{1/2} \log x$ and $x^{-1/2}$.

| sites | $k \le 5$ | 6 | 7 | 8 | 9 | 10 | 11 | 12 to 14 | 15 to 19 |
|---|---|---|---|---|---|---|---|---|---|
| at an end | 1 | 1.5 | 2 | 3 | 4 | 6 | 6 | 8 | 12 |
| on the line | 1 | 1 | 1 | 1.5 | 2 | 2 | 3 | 3 | 6 |

Absorbers take the nearest free nodes on both sides, the right one on a tie, at range ends too. An absorber whose own families all lie within one step of it, inside the hull of its stencil, also takes the rows $\xi^k$ and $\xi^{k + 1}$ with zero right-hand sides, as a pair, since one alone is singular around a void node. For $\gamma = -\tfrac12$ on a node at $k = 2$ to 5 they bring the error from 3.8 to 2500 times the plain error down to 0.55 to 150 times (check V). Sites keep off the far side of family points outside the summed range that they do not hold, unless the grid then has too few nodes. Where a stencil finds no room, the extra rows go first, then the far-side rule, then the width, down to the narrower widths.

**The solve.** The weights are the minimum-norm solution through $A A^{\mathsf T}$, with its rows scaled to their largest entry, at 80 digits from moments of 40 (Section 4.3). A square system is singular where its determinant moves by more than $10^{-3}$ of itself when the solve takes 133 more bits, and then a wider stencil takes it. Large moments scale the weights with them and cost no digits, so the plan measures the amplification of the weights: their largest over the larger of 1 and the largest entry of the scaled right side. An amplification above $10^9$ marks orders that a lower one beats (check U), and the plan warns (Section 13); above $10^{30}$ the system counts as singular. Where the system of the chosen stencil passes the test of the determinant but counts as singular so, as for $x^{1/2} \log x$ at the grid start at orders 18 and 19 on 81 nodes, the planner raises `ValueError` naming the absorber, with a lower order, fewer families and more nodes as remedies (v1 fix pass). A held far point $(r + 40)^{30}$ next to a family at 0 takes weights of $5 \times 10^{89}$ at an amplification of $3 \times 10^4$ and an error of $4 \times 10^{-15}$; riemann_liouville(10.5) with a family at 0 on Uniform(0.01, 201) takes $7 \times 10^{24}$ at $6 \times 10^4$ and $10^{-14}$. Where the scaled right side stays below 1, as for far factors with large negative exponents, the amplification is the largest weight itself and can read low.

**Void nodes.** On its own node a family is infinite, or $0 \cdot \log 0$, and a point that rounds onto a node leaves a value there that is neither. Of the families that the absorbers correct, the plan reads a family's sample on its node only where the family is 0 in floats: a positive exponent, no log, and the point equal to the $r$ of the sample to the last bit, which under parity is $\pm r_j$ of the half line (Section 7). Elsewhere the node is void: `execute` zeroes it in a copy of the samples, the trapezoid sum leaves it out, and the absorber on it carries its whole weight. A usual site on a void node takes its stencil off the node, with $\min(k + 2, 19)$ nodes in place of $k$.

**Which families.** Families with $\gamma_c \ge k$ need no correction, and order 0 corrects none, but a family that is infinite at its point keeps its check of convergence at every order (Section 10). Through `Conv` the running integral of $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, is exact at $k = 6$ to $2.3 \times 10^{-14}$ wherever one family lies, where the plain rule misses by up to $0.21$, and to $3.8 \times 10^{-13}$ with two families on $n = 41$ (M5b). The exception is $x^{1/2} \log x$ near a grid end: on the end node and 4.8 steps from it its weights of $5.4 \times 10^8$ and $5.6 \times 10^7$ cost $4.2 \times 10^{-9}$ and $2.8 \times 10^{-10}$ of rounding on $n = 41$, without a warning, and from half a step to about 4 steps from it they pass $10^9$ and the plan warns, with errors up to $5 \times 10^{-4}$ (v1 fix pass). A family that needs no correction has no absorber, so the plan reads its sample on its node, as for the smooth part: for a log family numpy gives $0 \cdot \log 0$ there as nan, and `execute` raises `ValueError` where such a sample is not finite, naming its $r$, its first value that is not finite, in any column of samples of shape $(n, m)$, and the order (M5c, M5d).

**Families of the kernel.** The extra families of a `Sampled` kernel that does not split (Section 6.4) lie at $r = y$, and the absorbers take them as families of the data, with the same widths. A split kernel has no families: its members are factors at $r = y$. The families of the data and of the kernel mix: each pair adds the term times both, with its own meetings. A family of the kernel that is infinite at $r = y$ blocks that node for its output only: the absorbers do not use it and the trapezoid sum skips it, where a void node is void for every output.

**Past the reach of a split** (M5e). Where all absorbers of an output lie at least the reach of a split kernel from $y$ (Section 6.4), they hold only the usual sites within that reach of an absorber, and the members that the other usual sites hold go into $u$, which takes the kernel from the samples there. The absorbers hold all usual sites where a site that they keep holds the members at $y$, and where one of their stencils comes within $k + 2$ steps of $y$, since $u$ is not smooth there. For $F' = P' * P$ of chain example 1 on $[0, 4]$, with the family $\log r$ of the data at $r = 0$, at $k = 6$, the largest errors are $2.2 \times 10^{-3}$, $1.7 \times 10^{-4}$, $2.8 \times 10^{-5}$ and $3.9 \times 10^{-6}$ at $h = 1/8$, $1/16$, $1/32$ and $1/64$. With the reach of the split as the bound in place of $k + 2$ steps they are $2.1 \times 10^{-2}$, $3.0 \times 10^{-4}$, $1.6 \times 10^{-6}$ and $2.7 \times 10^{-7}$, and chain example 1 holds all usual sites at 14 outputs and misses by $5.7 \times 10^{-9}$ in place of $4.6 \times 10^{-9}$. Within the reach of an absorber the absorbers hold the members at $y$, with mixed weights for each output: plan 3 of chain example 1 takes 70 s at first use on 1025 nodes, most of it in the tail integrals of Abel-Plana (Section 6.4, Later).

### 9.5 Cache and shipped tables

- **Moments, not weights.** The engine caches moments $Z_m$ for $m < 20$. One set serves every $k \le 19$ and every stencil. At a data point the set holds the earlier sites' weights, so their stencils are part of the local problem and of the key (Section 9.1). A solve takes about $0.014$ s. Moments of complex points go into the cache files like all others, on mapped grids too, where they are per output: a file of about 5 kB loads in about 0.06 ms, against 64 to 75 ms on average to compute it (M4c).
- **Location.** Moments go into `.npy` files in `$OPENCONV_CACHE_DIR` if it is set, and otherwise in `platformdirs.user_cache_dir("openconv")`.
- **Files.** Each file is keyed by a hash of the local problem in canonical form, including its rule and a format version, so that other rules (Section 19) and later formats get their own files. Files are written atomically (a temporary file, then a rename), so parallel processes can share the cache.
- **Shipped tables.** Built-in kernels ship the moments of their universal weights, of their tables in $n$ below 32 and of their rows in $1/n$, for $\theta = 0$ and $\tfrac12$ at $k = 6$, as package data (Section 6.5): `src/openconv/weights/shipped.npz`, 550 kB, under the keys of the files. `python -m openconv.weights.shipped` lists the problems on grids of 201 nodes, so that range ends lie past real reach (M5d), and computes their moments afresh, in 97 s on 16 processes, and the archive is committed with the code. The engine looks in memory, then in the package, then in the files, and computes last; shipped moments never go into the files. A test of the default run fails when the keys of the archive differ from those of the problems the built-ins need, and the slow job computes every shipped moment again (M4h).
- **Solved weights (M7b1).** The planner keeps the weights it solves from the moments, and the rows in $1/n$ of its families, as records of int64 and float64 values under the keys of `tables.weights_key` and `tables.rows_key`. A key is a tuple encoded by `_core/keys.pyx`. Its 128-bit MurmurHash3 finds the record, and the bytes of the key are compared on lookup. A rows key leaves out the gap and the spacing, so one record serves the members of a family at every $n$. The planner looks in the memory of the process, then in `solved.bin` in the package, then in `core-1.bin` in the cache folder, and solves last. Processes append to `core-1.bin` under `flock`, with a checksum per record, and read it with `pread`, up to `MAX_CORE_CACHE` = 64 MiB; past it the file stops growing, with one warning, and the process keeps its later records in memory up to the same limit. `python -m openconv.weights.solved` writes `solved.bin` from the shipped moments: 675 records, 252 kB, committed with the code. `FORMAT` of `_core/store.pyx` goes up with every change of a weight for an existing key. Mixed weights of absorbers are not stored. Pure mode (`OPENCONV_PURE=1`) solves every weight and stores none.

### 9.6 Validation

The tests regenerate every stored table (checks A, E and J; criterion 1):

- openConv's `coeffs_smooth`, and its byte copy `coeffs_smooth_halfShift`: the smooth end with $S_+$, stored mirrored and without the endpoint's $\tfrac12$;
- openAbel's `coeffs_inv_sqrt_sing`: the end of $x^{-1/2}$ with $S_-$;
- openAbel's `coeffs_inv_sqrt_nonsing_small` and `coeffs_inv_sqrt_nonsing_large`: a grid end $N$ steps from the point of $x^{-1/2}$, after the point's own universal correction (ordered sites, Section 9.1), stored as $\sqrt{N}\, d - \tfrac12 \delta_{j0}$ with $S_-$. The moments come from finite sums for $N \le 127$ and from the Euler-Maclaurin series of $(N + \xi)^{-1/2}$ at $N = 32512/i$; row 0 is the regular end;
- the three Abel families: `*_sing_small` at gaps $n = 0, \dots, 128$, `*_sing_small_half_shift` at gaps $n + \tfrac12$, and `*_sing_large` at $n = 32768/i$ from the large-$n$ series, with row 0 the limit $n \to \infty$.

Two parts of these tables come from other constructions, which the tests reproduce as they are:

- `coeffs_inv_sqrt_diff_sq_sing_small` for $n \le \lfloor k/2 \rfloor$: the notebook's minimum-norm weights for the basis $(r/h)^i$, $i = 1, \dots, k - 1$;
- row 0 of `coeffs_inv_sqrt_diff_sq_y2_over_r2_sing_small`: the limit row at $y = 0$, weight $1$ on the node at $y$ (Section 8, math item 8).

## 10. Planner

The planner runs once per `Conv`: in the compiled core for the plans of its slice and, since M7c1 to M7c3b, for difference kernels, kernels of several terms, kernels with a value, principal values, jumps and log factors (`docs/superpowers/specs/2026-11-01-compiled-core-design.md`, Section 7), else in Python, which is also the reference. It takes these steps:

1. **Check** the inputs and declarations (Section 13). A `Fitted` kernel is fitted between the two, and the plan takes the fit from then on (Section 6.3).
2. **Take parity** if it is set (Section 7): mirror the grid where its map is odd about $r = 0$, else fold the kernel and declare the mirrored points.
3. **Apply the forms.** Data factors join every term, and the result factor divides every coefficient.
4. **Map** every declared point of every output to $t$: $\tau = \varphi^{-1}(\sigma(y_i))$.
5. **List the sites** of each output. A site is one of:
   - a declared point in the grid's real range, or a complex point $\tau$ whose real part lies in the range of the integral, on Uniform grids at every distance from the axis and on mapped grids within $R$ (Section 9.1). The site of $\tau$ is the node of that range nearest $\operatorname{Re} \tau$, and it joins a real site on that node (check P). A complex point beyond the range acts as an outside point (Section 9.1);
   - a support boundary;
   - a grid end.

   Sites within reach of each other are corrected in order, each with its own local problem and stencil (Section 9.1). Points that coincide are one site.
6. **Correct each site.**
   - Split the factors into $W$ and $u$. $W$ holds the site's own factor, those of the earlier sites within reach and those of the outside points within reach. The later sites' factors, the coefficient, the far factors, the distortion and $\varphi'$ go into $u$, and so do the kinks that Section 9.1 leaves in $u$, the real points that range ends leave there past real reach, and the members of a split `Sampled` kernel that range ends and absorbers leave there past the reach of the split (Sections 6.4 and 9.4).
   - Join the sites of all terms at a data point or grid end into one site of the kernel where they agree: the same local problem and stencil, only data factors in $W$, and the stencil inside every support. Its $u$ takes the kernel as a whole, from `value` where given (Section 6.1). A range end that keeps a data point in one term keeps it in every term (Section 9.1, M5d), so past real reach of the kernel's points the sites of all terms at a range end can agree.
   - Take $\theta$ from the site's position relative to the nodes. At a complex point $\tau$ the offset is $\delta = (\operatorname{Re} \tau - t_j)/h$ and the distance $\lambda = \lvert \operatorname{Im} \tau \rvert / h$, with $t_j$ the site's node. Positions within $10^{-12}$ steps of each other coincide, or within the rounding that $t$, $t_0$ and the point $\sigma$ carry into them where that is larger: $16 \epsilon\, (\lvert t \rvert + \lvert t_0 \rvert + \lvert \sigma / \varphi'(t) \rvert) / h$ steps, with $\epsilon = 2^{-52}$. Without that term the point $r = y$ of an output missed its own node on Log grids of small steps by the rounding of $\log(y / r_0)$, and at $h = 10^{-5}$ the result lost $10^{-7}$. Those of complex points coincide only within $4 \epsilon$ times that sum over $h$, or $4 \epsilon$ steps where that is larger, since moving $\tau$ by $s$ steps changes the result by about $s/\lambda$. An output shift within $10^{-12}$ of a fraction with a denominator up to 1000 is that fraction, for the outputs, the output grid and the sites alike.
   - Choose the stencil and get the weights from the engine.
   - For each stencil node $t_j$, at offset $\ell$ from the site, add $h^{1 + p} d_\ell\, \tilde u_i(t_j)$ to $C_{ij}$. Here $\tilde u$ is $u$ without the data, and $d_\ell$ has the powers of $\log h$ summed in, with $h$ scaled at $t_j$ by the slope $\lvert \varphi(t_j) - \varphi(\tau_c) \rvert / \lvert t_j - \tau_c \rvert$ for the log at each point $\tau_c$ in $W$ (Section 4.1).
7. **Nodes on sites.** For output $i$, $T$ leaves out every node that lies on one of its sites (within the window of step 6), on a declared point, a support boundary or a grid end, and the node of each of its complex sites. $C$ carries the full weight there:
   - at one-sided sites, the weights include the node's share, as the $\tfrac12$ of the trapezoidal end weight;
   - at two-sided sites, $C$ adds $h$ times the terms without a factor at that point, or $h$ times the kernel as a whole where all terms leave the node to it with the same share and the node lies strictly inside every support;
   - at complex sites, the moments leave out the site's node, so $d_0$ carries its kernel value. With that node in $T$, the float64 rounding grows like $1/\lambda$, to $3 \times 10^{-12}$ at $\lambda = 10^{-4}$ steps from the axis (check L).
8. **Build $T$** on the backend. The planner hands it points, not a grid:
   - the targets $s_i$ and the sources $t_j$;
   - the quadrature weights $\omega_j = h\, \varphi'(t_j)\, S(r_j)$, and $0$ at nodes that every output leaves out (grid ends, nodes on constant points);
   - the scale $1/R(y_i)$ of each target;
   - the kernel at the points, $\tilde K(s, t) = K(\varphi(s), \varphi(t))$, from `value` or from the terms;
   - the pairs left out on sites;
   - the kernel's support where `value` is given, else the support that all the terms share, if they share one;
   - the declared curves $t = \tau(s)$ where the kernel is not smooth, which set admissibility: the point of each factor that is no polynomial, and $t = s$ where a support ends;
   - the layout: targets at $t_0 + (m + i + \theta) h$ and sources at $t_0 + j h$, where $m$ is $0$, or on the full line of parity the index of the grid's own first node (Section 7);
   - the Toeplitz form, where the terms are a function of $t - s$ (Section 11), which decides whether operators can be shared and whether the FFT applies.

   The backend sums $\omega_j \tilde K(s_i, t_j) f_j / R(y_i)$ over the remaining pairs, with the support applied: every backend takes the terms outside it as zero, whatever the kernel gives there.

**Plan time.** Planning takes $0.2$ to $0.3$ ms per output with the FMM: $20$ s at $n = 10^5$ for Abel's kernel on a Log grid and $32$ s on a Sinh grid, against $13$ and $15$ ms per execute, where M4g took $71$ and $129$ s with its moments in memory (M4h). Most of it goes to finding the sites, output by output. The planner holds each site as 8-byte numbers, in a group of the sites that share their term, stencil, problem or family of rows (Section 9.3), and their factors: $0.61$ kB per output for Abel's kernel at $k = 6$ on a Sinh grid, where Python objects took $8.2$ kB. It computes a group $2^{14}$ sites at a time, with the weights of a family from its rows in double: $0.12$ s at $n = 20000$, where interpolating the rows at 40 digits once per output took $18.8$ s. For Abel's kernel on a Sinh grid at $n = 10^6$ planning takes $5.4$ min and peaks at $2.0$ GB, where M4g took $25$ min and $11.7$ GB, and the process keeps $1.6$ GB after it. On mapped grids the complex points of kernels 2 and 3 add a problem per output within $R$ and per range end that holds them: at $k = 6$ and $h = 1/32$, 163 to 265 problems at $n = 141$ to $257$, which the prefetch computes in 1.6 to 2.5 s with 16 processes. A plan then takes 0.6 to 1.1 s, from memory or from the files alike (M4c).

$C$ is a `scipy.sparse` CSR matrix with about $k$ entries per site and a few sites per output.

A site is skipped only when its entries underflow. The per-output accuracy goal rules out dropping entries that are small but nonzero.

If a local problem diverges, for example when the exponents of points that coincide at an output add up to $-1$ or less, the planner raises (Section 13). It checks at every order, order 0 included, and counts the extra families of the data form. A term whose coefficient is zero at an output, on the nodes and midpoints of its range, adds nothing there and is left out, even where its exponents diverge (kernel 14 at $y = 0$, Section 6.5).

## 11. Backends and accuracy

**Accuracy goal.** Beside the error of the order (Section 9), the error of each output is about $\varepsilon \sum_j \lvert K_{ij} f_j \rvert$, plus the rounding of the points in the kernel (criterion 4).

- The dense sum and the corrections meet this by construction.
- The FMM is built for it.
- The FFT does not meet it, which is why it is only a comparison.

| backend | used for | time per execute | memory |
|---|---|---|---|
| dense | `"auto"` up to $n = 2000$; the reference in tests | $N^2$ | $N^2$ |
| FMM | `"auto"` above $n = 2000$ | $N p$ | shared operators: small; per pair: $15$ to $30\, N p$ bytes, and $0.5$ to $2$ kB per point for the near field and the leaves; a Gaussian up to $280\, N p$ bytes, and where it is narrower than two leaves up to $10.4$ kB per point on the grids of a plan and $27.8$ kB on random points, at $\varepsilon = u$ and at the default `eps`; more at larger `eps` (Section 11) |
| FFT | opt-in comparison for Toeplitz cases only | $N \log N$ | $N$ |

Core plans build T in the core: the dense matrix up to `CORE_DENSE_LIMIT` sources under `auto`, else the FMM of this section in C. Plans of the Python planner keep `DENSE_LIMIT`. `CORE_DENSE_LIMIT` is 400, where the core's FMM builds T and applies it once faster than its dense matrix (Abel transform of order 6, outputs at half a step). Since M7c1 the core's FMM shares operators on a Toeplitz form, one per level, rate and $b - a$, and takes far pairs at rates of their own, as the FMM below does.

**FMM.** It merges two existing codes:

- openAbel's `fmm.pyx`, the Chebyshev interpolation FMM of Tausch (2012) and Fong and Darve (2009) in 1D, with per-pair operators for kernels that are not translation invariant;
- the 2020 openConv `fmm.pyx`, with interactions on both sides, operators shared between boxes, and the exponential shift of `FMMEXP`.

The merged FMM works as follows:

- **Tree.** It is built on coordinates in $t$: the root interval is split into boxes of equal width, and points join boxes by coordinate. Source and target sets are separate, and a box may hold any number of points, including none. v1 builds trees of uniform depth $\lfloor \log_2 (N/p) \rfloor$.
  - On a layout (Section 10, step 8) every leaf holds the same whole number of steps, and the last leaves are padded beyond the grid. So the leaves share their pattern of points, and one interpolation matrix per rate serves them all.
  - Off a layout the root spans the targets and the sources, in leaves of equal width.
- **Expansions.** Chebyshev interpolation with $p$ nodes per box. The order $p$ comes from `eps`, as in openAbel: $p = \max(4, \lfloor 1 - 0.55 \ln(2 \varepsilon) \rfloor)$, $19$ at the default `eps`. Targets are the points the planner gives, in v1 the $\theta$-shifted grid points.
- **Exponential shift.** The far field interpolates $\tilde K(s, t)\, e^{\lambda (t - s)}$ with one rate $\lambda$ per side, where $\tilde K$ is the kernel at the points (Section 10, step 8). The separable factor $e^{-\lambda (t - s)}$ goes into the moments and local expansions. For every kernel the rates are estimated from kernel samples at plan time, as in 2020: a line fit of $\log \lvert \tilde K \rvert$ over the far half of each side, where the line fits within $1$, and $0$ elsewhere. They are clipped to $40$ over the leaf width. The Gaussian gets the rate $0$, and where operators are not shared its pairs far out take rates of their own (admissibility, below). A support that all the terms share takes the rate of its own side on both sides, since the kernel is zero on the other: such kernels have one far field.
- **Admissibility.** A pair of boxes $a$ (targets) and $b$ (sources) of width $w$ is far only if all of these hold. They are checked on samples at plan time:
  - every declared curve $t = \tau(s)$, real or complex, for $s$ over box $a$ widened by $w/2$, keeps outside the Bernstein ellipse of parameter $3.7$ around box $b$;
  - the pair holds no pair of points left out on a site;
  - the shift stays within float64: $\lvert \lambda \rvert w / 2 \le 20$, and the pair is not a box with itself where the two sides have different rates;
  - the kernel at the $p \times p$ nodes, shifted by its side's rate or by the pair's own two rates (below), is finite and resolved: its last two Chebyshev coefficients in each variable are at most the floor times a size $S$ of its entries $m$. Where all entries have one sign, $S$ is the least entry. Where they change sign, $S = \min\bigl(\max \lvert m \rvert,\ \max(R,\ \min (\lvert m \rvert + g/\text{floor}))\bigr)$, the inner minimum over the nodes. $R$ is the smallest row, where a row of one sign counts its least entry and other rows their largest. $g$ is the rounding term of criterion 4 at the node in the units of $m$: $u (\lvert s\, \partial_s K \rvert + \lvert t\, \partial_t K \rvert)$, or $u \lvert (t - s)\, \partial_t K \rvert$ on a Toeplitz form, with the derivatives of the interpolant through the nodes. A derivative that overflows leaves $S = R$. So $S$ lies between $R$ and the largest entry, the bar of standard FMMs, which breaks criterion 4 at the zeros of the outputs of the Cormack and multipole kernels.

  The floor is the largest of $\varepsilon$, $4u$ and the float64 noise of the samples. Samples of one sign whose logarithms spread over $S$ carry the noise $(c S + 1)\, u$, where $c$ is the size of the coordinates in box widths: $(\lvert b - a \rvert + 1)/2$ on a Toeplitz form, and the largest box centre plus $w$, over $w$, otherwise. Below that floor no split helps (check T).

  Where operators are not shared, a pair above the leaves that its side's rate leaves unresolved, but that meets the other conditions, tries a rate for each of its boxes: $\lambda_a$ and $\lambda_b$ from the least-squares plane $c + \lambda_a (s - s_a) - \lambda_b (t - t_b)$ through $\log \lvert \tilde K \rvert$ at its $p \times p$ nodes, with $s_a$ and $t_b$ the centres of its boxes. It takes them if one lies more than $2/w$ from its side's rate and both keep $\lvert \lambda \rvert w / 2 \le 20$, and it is far with them if $\tilde K\, e^{\lambda_b (t - t_b) - \lambda_a (s - s_a)}$ is resolved. Its far field cannot use the moments of its side, so the apply builds its expansions from the points of its boxes: $(n_a + n_b + p)\, p$ multiply-adds per column, for $n_a$ targets and $n_b$ sources. For a pair of leaves that costs more than its near block of $n_a n_b$ terms, so leaves take no rates of their own. For the Gaussian both rates come to about the distance between the boxes over $\sigma^2$.

  All other pairs are split down to the leaves and become near field. A pair drops out where its kernel times the largest factors of the terms, $\ell_i$ and $\rho_j$ on a Toeplitz form and $1/R(y_i)$ and $\omega_j$ otherwise, lies below the smallest normal float at the nodes and on a $3 \times 3$ grid over the pair, edges included. The terms it drops add at most that float times $\sum_j \lvert f_j \rvert$ to an output (criterion 4), and subnormal values hold too few digits to interpolate. This is how kernel values that underflow drop out, as in 2020, before the limit on the shift splits them. So does a pair whose points all lie outside a support that all the terms share, also when it holds left-out pairs, since their terms are zero there: the maps increase, so $r > y$ where $t > s$, and the least target and the largest source of the pair decide.
- **Far and near.** The far field and the near field apply separately, and each leaf lists its near zone as intervals in $t$. v1 uses their sum; v2 needs the far field first (Section 19). The near field is a block per offset of leaves on a Toeplitz form, less a sparse matrix of the terms at left-out pairs; a dense block per pair of leaves on a layout otherwise; and a sparse matrix off a layout.
- **Sharing.** Operators are shared on a Toeplitz form: the terms are $\ell_i\, c(t_j - s_i)\, \rho_j$ with $\rho_j = h\, S(r_j)$, and $0$ where the weight is $0$. Then one operator serves every far pair of a level with the same rate and offset $b - a$. There are two such forms:
  - difference kernels on Uniform grids, with $c(v) = K(0, v)$ and $\ell_i = 1/R(y_i)$;
  - homogeneous kernels of degree $q$ on Log grids, where $K(\varphi(s), \varphi(t))\, \varphi'(t)$ is $c(t - s) = e^{t - s} K(1, e^{t - s})$ times $y^{\,q + 1}$, so $\ell_i = y_i^{\,q + 1}/R(y_i)$. Each factor $e^v - \sigma$ comes from `expm1` so that $c$ keeps its digits where $t - s$ is small. Without it $e^v - 1$ cancelled, and on Log grids the FMM kept more pairs near as $N$ grew: 23 offsets of leaves at $N = 10^6$ instead of 4.

  A form also needs every curve at the same offset $\tau(s) - s$ at every target, no limit row of the result form, each $\ell_i$ a normal float, and $c$ finite at the lag of each pair that the sum keeps. On a Log grid it also needs $(n + 1) h$ below 709.78, the logarithm of the largest float, so that $e^{t - s}$ is finite at each lag. A subnormal $\ell_i$ keeps too few digits: where $y^{\,q + 1}$ was subnormal, as $y^{40}$ for the Erdélyi-Kober kernel of order 20 near $y = 10^{-8}$, the output lost up to 3 % without a warning. Where only a coefficient overflows, as $r^n$ of the Cormack kernel does at $y = 1$ past $r = 10^{308/n}$, $c$ at $u > 0$ is $e^{(q + 1) u} K(e^{-u}, 1)$ (v1 review). Where $c$ itself overflows at a kept pair but the kernel there is finite, as for the Erdélyi-Kober kernel of high order on Log grids, whose $c$ grows like $e^{2 \nu u}$, the plan takes the terms from the kernel at the points, and the FMM stores an operator per far pair. Where the kernel is not finite there either, the plan raises `ValueError` at that pair. Leaving out nodes on sites keeps these structures, because those nodes sit at fixed offsets (the kernel's own point, support boundaries) or at fixed nodes (grid ends, constant points). Under parity the forms hold where they held without it: the full line of a Uniform grid is a Uniform grid, and on a Log grid the fold of a homogeneous kernel is homogeneous of the same degree, with its mirrored points at fixed offsets in $t$, so the folded kernel shares operators as one kernel (M4f).

  All other kernels store an operator per far pair. At $N = 10^5$ with $p = 20$ they take $39$ to $61$ MB, $0.28$ to $0.43$ times $70\, N p$ bytes, and at $10^6$ $0.3$ to $0.5$ GB. With the rate $0$ alone the Gaussian's values spread over many orders across a box far out, and its pairs split down to boxes of about $\sigma^2$ over their distance: with $\sigma = 0.05$ on a Sinh grid its operators took $2.3$ times $70\, N p$ bytes at $N = 2 \times 10^4$ and $23$ times at $10^5$. With rates of their own they take $0.8$ and $0.64$ times, and at $10^5$ the FMM keeps $101$ MB instead of $4.5$ GB, its setup takes $0.9$ s instead of $35$ s and its apply $73$ ms instead of $371$ ms; at $10^6$ it keeps $127$ MB. With $p = 20$ the Gaussian's operators take most where it is about $1.8$ leaves of $p$ points wide: $3.4$ times $70\, N p$ bytes at $N = 10240$, the most of any width in scans from $30$ to $120$ steps at $N = 2560$ to $81920$ and from $10$ to $200$ steps at $10^5$. At the default `eps`, with $p = 19$, they take most at $2$ leaves: $3.9$ times at $N = 9728$, the most in scans of up to $114$ steps at $N = 9728$ to $77824$ and from $10$ to $200$ steps at $10^5$ (criterion 5). Where it is narrower than about two leaves, the limit on the shift and the leaves, which take no rates of their own, keep many of its pairs near: at $N = 10^4$ the FMM then keeps up to $10.4$ kB per point on the grids of a plan, a Sinh grid or a layout with an operator per pair, and on random points, which have no layout, up to $27.8$ kB at $\varepsilon = u$ and $17.2$ kB at the default `eps`, mostly in the near field (M4i). At larger `eps` the leaves shrink with $p$, while the drop rule, which keeps terms down to the smallest normal float, reaches as far in points, so more of the Gaussian's pairs fall on each leaf: from $10^{-12}$ to $10^{-6}$ its operators take up to about $8$ kB per point, $14$ times $70\, N p$ bytes at $10^{-6}$ and $N = 32768$. With $p = 4$, for `eps` above $3.5 \times 10^{-4}$, the FMM keeps far more, mostly in the near field, as before M4g: $56$ kB per point with $\sigma = 0.05$ on a Sinh grid at $N = 2 \times 10^4$, where the default `eps` keeps $3.9$ kB, and $126$ kB per point at $400$ steps on a layout at $N = 32768$.
- **Code.** Setup and apply are NumPy. The apply is batched matrix products over the pairs of each level: at $N = 10^6$ with $p = 20$ it takes $50$ to $220$ ns per point, and $525$ ns for the Gaussian on a Sinh grid, whose pairs with rates of their own start from the points of their boxes. The setup takes under $1$ s at $10^6$ with shared operators and up to $15$ s with an operator per pair, but a Gaussian narrower than two leaves on random points takes about $18$ s at $10^5$. Cython can follow where a benchmark shows it matters. Since M7a the package builds for free-threaded Python (3.14t) too, and M7d plans the outputs of a plan in parallel there.

**FFT.** It applies only to Toeplitz cases: difference kernels on Uniform and homogeneous kernels on Log. It uses `scipy.fft` and is never chosen by `"auto"`. $T$ is one circular convolution of $c$ at every lag with $\rho_j f_j$, at the length that `scipy.fft.next_fast_len` gives for $m + n - 1$, so that no term wraps around. The terms of the pairs that leave out nodes on sites come off as a sparse matrix, terms outside the support are zero, and a term that is not finite raises `NotFiniteError` at the pair that the dense backend names. The plan checks for a Toeplitz form before the weights (M6a). It raises `ValueError` where the kernel has none on the grid, as on a Log grid with $(n + 1) h$ above 709.78, and where the terms are not the same at every output: at a limit row of the result form, at a point of the kernel whose distance in $t$ from the output changes with the output, where $\ell_i$ is not a normal float, and where $c$ is not finite at a kept pair where the kernel is finite. The messages name the dense and FMM backends, which take these sums.

  Its error scales with the largest value of the convolution, not with the sum of each output. On a Log grid $\ell_i$ holds $y_i^{\,q+1}$, so the convolution grows like $y^{-(q+1)}$ toward the small outputs, and its error times $\ell_i$ swamps the large ones. So the FFT moves $y^{\,q+1}$ into the terms: it multiplies $\ell_i$ by $e^{-(q+1)h(i - i_0)}$, $\rho_j$ by $e^{(q+1)h(j - i_0)}$ and $c$ at the lag $i - j$ by $e^{(q+1)h(i - j)}$, with $i_0 = (n - 1)/2$, through logarithms, so that no factor overflows where a term is small. Each term stays the same, and $\ell_i$ becomes $1/R(y_i)$ times a constant. Where these factors leave the floats, it raises `ValueError` and names the dense and FMM backends. The FFT also sums outputs off the grid, in its rows from $m$ on, and drops them, but their error spreads to every output. So it raises `ValueError`, and names the dense and FMM backends, where these sums exceed 10 times the largest output on the grid: at plan time with $\lvert f \rvert = 1$, by one more circular convolution of $\lvert c \rvert$ with $\lvert \rho_j \rvert$, and at execute time in each column of the data. With $y^{\,q+1}$ in the terms, the core of a homogeneous kernel of degree $q > 0$ that is not zero at $r < y$ grows like $(y/r)^q$ with the lag, and meets the largest $\rho_j$ only off the grid: on the Log grid of the tests the bound is $3.0 \times 10^7$ for the Riemann-Liouville kernel of order 2.5 and $1.7 \times 10^9$ for $(y + r)^2$, which misses by 3 times the largest output on 20 e-folds, where the built-ins give at most 1. Data that fall like $r^{-3}$ under $r/y$ on $r > y$, whose core grows toward $r \gg y$, miss by $5 \times 10^4 u$ on the same grid, and raise at execute time (M6a review). On the 13 built-ins of the FMM tests that have a Toeplitz form, at $N = 3000$ with the result form $R = y + 4$, the error of each output is then at most $7.8u$ times the largest $\lvert g \rvert$, divided by $\lvert R \rvert$ at the output. The FFT and the dense backend differ by up to $26u$ of the largest output there, more than the FFT misses the exact sums, so the tests take the exact sums, with a bound of $100u$; without the tilt, the Abel, Cormack and Erdélyi-Kober kernels on their Log grids miss it (M6a). `summary()` states that the error scales with the largest output, and under a result form with the largest output times $R$, divided by $R$ at the output. The timing how-to plots the per-output error of the FFT against the dense and FMM backends (Section 15).

## 12. Execution

`g = conv.execute(f)` computes $T f + C f$.

- **Input.** `f` has shape `(n,)` or `(n, m)` and is real or complex. Other dtypes are converted to `float64` or `complex128`. Input that NumPy cannot read as a numeric array, such as a callable, raises `TypeError`, so that v2 can give it a meaning (Section 19).
- **Output.** The result has the shape of `f`.
- **Forms.** With a data form, `f` holds samples of $f/S$. With a result form, the result holds samples of $g/R$.
- **Cost.** `execute` calls no kernel. It applies $T$ on the backend and $C$ with `scipy.sparse`.
- **Threads.** A plan holds no state that `execute` changes, so one plan can run in several threads. `estimate_error` builds its coarse plans once, under a lock, and they hold none either (Section 13). `copy.deepcopy` copies a plan with its coarse plans, and gives the copy a lock of its own (M4j).

## 13. Errors and diagnostics

**Errors.** `Conv` raises at plan time (`ValueError`, or `NotImplementedError` for cases outside v1), with a message that says what to change. It checks:
- **Extra families.** At most 8 extra families per data form, their mirror images under parity included, and 8 per form of a `Sampled` kernel, since each adds rows to every absorber, and 8 per result form (v1 fix pass). A family at a complex point raises `NotImplementedError`, and so does an odd one, with the declaration that takes its place; a family that is a polynomial in $r$, or in $x$ for a `Sampled` kernel, raises `ValueError`, since the smooth part holds it; and an absorber that needs more free nodes than the grid has raises `ValueError`, naming the absorber, the fewest nodes that a width without room needs and those the grid has, also where a narrower width has room but only singular systems. A limit row with a family of the kernel among its nodes raises `NotImplementedError`, as for a family of the data, and names the family of the kernel. The weight engine keeps at most 64 factored systems and 256 sets of stored weights.

- **Inputs:**
  - order $k$ from 0 to 19, with $n \ge k + 2$;
  - `eps` between machine epsilon and $10^{-2}$;
  - $0 \le \theta < 1$;
  - the backend name, and `"fft"` only for Toeplitz cases with the same terms at every output (Section 11).
- **Declarations:**
  - the `difference` and `homogeneous` flags, on sample points, under parity on both sides of $r = 0$;
  - terms against `value` wherever the rule takes them one by one (rule 3 of Section 6.2), with the message naming the $(y, r)$, real reach in steps and the points that range ends leave past it (M5e); where a support ends at $r = y$, `value` can take either side;
  - terms that grow past 100 times `value` at the nodes of an output where the rule takes them one by one, since the errors of the rule grow with them, with the message naming the $y$ and suggesting a finer grid or a lower order, or, for a homogeneous kernel with log factors, units in which the grid ends near $r = 1$ (kernels 4 and 20, Section 6.5) or a finer grid, which puts the range ends past real reach, where the rule takes `value` (M5e), or, where the image of a folded kernel cancels the kernel, the full line on a Uniform or Sinh grid (Section 7). The planner checks the terms against `value` before it computes weights, so a rejected plan computes no moments;
  - a non-finite `value` away from the declared points, with the message naming the $(y, r)$ where it happened;
  - a `value` that returns complex numbers;
  - a kernel that is not finite where the rule evaluates it, with the message naming the $(y, r)$ and the cause: an undeclared point, an overflow of the coefficient or of a declared factor, a NaN, at $r < 0$ with the note that parity takes the kernel there, or a coefficient past its support where stencils reach (rule 4 of Section 6.2), or an output where the kernel has no value but has one a quarter step away, with the message suggesting the other output shift (kernels 18 and 19 at $y = 0$ under parity). Under parity the $r$ is the one where the plan takes the kernel, $r < 0$ included. The planner evaluates the kernel at the stencils of every site before it computes any weight, and names the first site in the order of the outputs where it is not finite. The FMM takes the kernel of a far pair at its Chebyshev nodes only, so it misses a kernel that is not finite only between them;
  - odd factors at complex points;
  - parity: a name other than `"even"` and `"odd"`, a grid that does not allow it, a data form on the full line that is not even or odd, and a full line past the node limit;
  - for `Sampled` (Section 6.4): `values` that are not one-dimensional, real and finite; the length of `values` against the offsets of the plan, with the message naming the count and the offsets it needs; $\theta$ against parity; the grid, Uniform for a difference kernel and Log for a homogeneous one; a factor or family of the form away from the kernel's point; parity of the data, which folds a homogeneous kernel; a limit row that reads a coefficient of the kernel that is not finite (Section 8); and for the split (M5e), a reach below $k + 2$ steps, with the message naming the member, the steps and the order, and noise or float32 rounding in the samples, which shortens the reach on finer grids;
  - for `Fitted`, at the fit (Section 6.3): a black box that is not finite on the offsets of the fit, or returns complex values or another shape; grid steps that round to $0$ in float64, with the message naming the $r$; a point where the panels do not resolve $s$ at $1/1024$ of the smallest grid step, with the message naming the $x$; an $s$ that is not smooth across $0$ on the scale of the grid steps, with a hint for each case: a kink at $0$, which `tail` declares, a smooth $s$ with `tail`, and an $s$ cut off at $0$ with a support on one side, and each message also names a singular factor at $r = y$, which `power` or `log` declares, and a finer grid for features narrower than a step; both messages name noise past `tol` relative to $s$, which reads as roughness, as an absolute error of the black box does where $s$ decays; a factor at $r = y$ with $\alpha \le -1$ with `tail`; a homogeneous kernel on a grid other than Log.
- **Divergent outputs.** An example is the inverse Abel kernel at $y = 0$ with $\theta = 0$, where the message suggests `output_shift=0.5`, or, if the data vanish there, a declared zero such as `data=oc.Form(oc.power(1, at=0))`. The message suggests another shift only where a shift helps: where points that converge alone meet at the output; where a principal value meets a grid end there, since it needs both sides of its point (kernels 10, 11 and 17 with $\theta = 0$); where the other shift leaves the points there out of the summed range (kernels 16, 18 and 19 at $y = 0$ on grids from $r = 0$). Under parity the message also says where the point comes from: the fold's mirror image of a kernel's point, or the full line, which takes the kernel at $r < 0$. A term on $r > y$ has no image under the fold, so its points keep the hint of the plan without parity, such as the pole of kernels 18 and 19 with $l = 0$ at $y = 0$ on Atomic grids. On the full line $r = 0$ is no grid end, so a principal value there converges. At the far end with $\theta = 0$ it needs the other shift or the zeros of the data at both ends, such as `data=oc.Form(oc.power(1, at=R), oc.power(1, at=-R))` (Section 7). Where only kernel points meet the output, it also suggests the zero of the lowest order that makes the exponents there add up to more than $-1$, except at a principal value, and on the full line as a pair at $\pm c$. Where the points meet at every output, as two points declared at $r = y$, no shift parts them, and the message says so.
- **Unmappable points:** a declared point that the map cannot send to $t$, and a real point that it sends off the axis within $R$ with log factors, an odd sign or an extra family (Sections 4.2, 9.1).

`execute` raises `ValueError` if the length of the data does not match the grid, for numbers beyond the range of float64, where a sample on the node of a family that needs no correction is not finite (Section 9.4), and where any other sample that the plan reads, on every node but the void ones, is not finite, with the message naming its $r$, its value and its column, and with a data form the limit of $f / S$ that the sample takes; and `TypeError` for input that is not a numeric array.

Grids and kernels check their own parameters when they are made, and every count has an upper limit:

- at most $10^{11}$ grid nodes, 800 GB for the nodes alone;
- at most 10 log factors at one point, also where the factors of several declarations meet. Kernels need 1 or 2, and the order test at an end holds up to 12;
- at most 16 factors in a term, a form or a `Fitted` kernel, and at most 1000 terms in a kernel, their mirror images under parity included. A factor at its own point is a site with moment problems of its own, and plan time grows steeply with their number: 1.7 s for one factor at a complex point off the nodes, 67.5 s for four (v1 fix pass);
- at most 121 sets of weights at one site, one for each tuple of log powers of the site and the points it holds: two points with 10 log factors. Each further such point takes 11 times the weight problems (4125 for three points on 41 nodes);
- $n \le 1000$ for `cormack`. Past about 1000, $r^n$ or $r^{1 - n}$ overflows on every grid that spans a factor of 4 in $r$.
- $l \le 1000$ for `multipole` and `screened_multipole`. Past about 1000, $y^l$ or $r^{-(l + 1)}$ overflows on every grid that spans a factor of 4 in $r$.
- $\nu \le 171$ for `riemann_liouville` and `erdelyi_kober`. Past 171.35, $1 / \Gamma(\nu)$ is subnormal in float64 and keeps too few digits; past 171.62, scipy's `rgamma` returns 0, and the kernel would be 0.
- at most $10^6$ panels in the fit of a `Fitted` kernel, 200 MB of coefficients.
- at most $3 \times 10^{11}$ values of a `Sampled` kernel, three times the node limit, since the full line takes up to $3n - 1$.

**Warnings.** `Conv` warns at plan time (`UserWarning`) where it plans but cannot vouch for the accuracy, with a message that says what to change. It warns for:
- **Mixed weights that lose digits.** Where the mixed weights amplify the rounding of the samples more than $10^9$ times (Section 9.4), the families lose about $\log_{10}$ of that in digits. The plan gives one warning, naming the absorber with the largest amplification, its $r$ and $y$, the digits lost and how many more absorbers pass $10^9$, and that a lower order loses fewer.

- **Grids that the accuracy tests do not cover.** A built-in on a grid that it does not support (Section 6.5) plans and warns, naming the grids it supports, and under parity also those its parity tests cover. No built-in supports Mapped grids. The warning comes before the plan, so it also comes before an error of the plan, as for kernel 20 on a grid from $r = 0$, and that error carries its text as a note.
- **Length scales that the steps do not resolve.** The corrections handle the points of a kernel, not its length scales. The Gaussian and kernels 4, 5, 18 and 19 warn past a bound on the largest step, and kernel 14 past a bound on the span of the last six steps, and the message names the bound, the step or span and where the grid takes it. The Lorentzian and the soft Coulomb kernel do not warn: math item 2 sets no bound on the distance of their points from the axis (check L). The accuracy tests at $k = 6$ set the bounds, at errors near the grid ends of about $10^{-3}$ or below: for kernels 1, 4 and 5 on a Uniform grid from 0 to 3 with $h = 1/16$ and $f = e^{-r^2}$, and for kernels 18 and 19 on the grids of their tests (M4i):
  - the Gaussian needs $h \le \sigma/2$: its errors near the ends are $4.5 \times 10^{-4}$ there, and $4.5$ to $4.7 \times 10^{-3}$ at $1.5$ times the bound;
  - kernel 4 needs $\kappa h \le 1/2$: $8.3 \times 10^{-4}$ with $\theta = 0$ and $1.4 \times 10^{-3}$ with $\theta = \tfrac12$, and $1.2$ and $2.5 \times 10^{-2}$ at $1.5$ times the bound (Section 6.5). At $\kappa h = 1$ its terms grow to 148 times the kernel, and the planner raises past 100 times;
  - kernel 5 needs $h \le \tau/2$: $1.9$ to $2.3 \times 10^{-4}$, and $6.2$ to $6.5 \times 10^{-3}$ at $1.5$ times the bound;
  - kernel 18 needs $l h \le 0.3$ on Log and Atomic grids, since $(r/y)^l$ changes by $e^{l h}$ per step. With $\theta = 0$, for $l = 5$, $10$ and $20$, its errors near the grid end on Log grids reach $1.0$ to $1.7 \times 10^{-4}$ at $l h = 0.31$ and $3.8$ to $7.7 \times 10^{-3}$ at $0.62$ (M4i), and $1.9$ to $3.0 \times 10^{-6}$ at $0.16$ (M4d); on Atomic grids from $r = 0$, $3.1$ to $4.1 \times 10^{-5}$ and $1.1$ to $1.7 \times 10^{-3}$, and from half a step, $1.1$ to $1.6 \times 10^{-4}$ and $4.1$ to $9.0 \times 10^{-3}$ (M4i);
  - kernel 19 needs the same $l h$, where it follows kernel 18 ($4.3 \times 10^{-5}$ and $1.7 \times 10^{-3}$ on Atomic grids, $1.7 \times 10^{-4}$ and $8.0 \times 10^{-3}$ on Log grids, for $l = 5$ and $\kappa = 1$), and $\kappa \Delta r \le 1/2$ for the largest step $\Delta r$, as kernel 4: with $l = 0$ its errors are $5.3$ and $6.5 \times 10^{-5}$ on Atomic and Log grids at $\kappa \Delta r = 0.48$, $1.3$ and $1.5 \times 10^{-3}$ at $0.96$, and above 2 at $1.9$ (M4i);
  - kernel 14 needs, for $n \ge 2$, the last six steps to span at most $\ln\cosh(6/n)$ in $\log r$, that is $n \operatorname{acosh}(r_{N-1}/r_{N-7}) \le 6$: next to $r = y$, $T_n(y/r)$ changes on about $1/(2n^2)$ in $\log r$, and data of order $n$, which vanish like $r^n$ at $r = 0$, put the largest errors at the outputs near the grid end. For $n = 3$ to 20 its errors relative to the largest value of the result are $1.1 \times 10^{-5}$ to $3.4 \times 10^{-3}$ at the bound and $1.8 \times 10^{-4}$ to $2.2 \times 10^{-2}$ at 1.5 times it, on Log grids from $0.8 e^{-8}$ to $0.8$ with $f = e^{-r^2}$, and on Atomic grids to $0.78$ and Uniform grids to 2, from $r = 0$ or half a step, with $f = r^n e^{-r^2}$ and its data form. The largest, above $10^{-3}$, come on grids of 9 to 21 nodes for $n = 3$ to 6, where kernel 12 gives up to $8.5 \times 10^{-4}$. A bound of $3/n^2$ on the last step alone gave up to $1.4 \times 10^{-2}$ for $n = 3$ (v1 fix pass).
- **`Fitted` kernels whose $s$ the steps do not resolve.** The plan interpolates the fit with degree 5 from samples a largest grid step apart, in $r$, or in $\log r$ for homogeneous kernels, and warns where it misses $s$ halfway between them by more than $10^{-3}$ of the largest value of $s$. For a Gaussian $s$ that happens just past the bound of the built-in: at $h = \sigma/2$ the measure is $8.8 \times 10^{-4}$, with errors near the grid ends up to $4.8 \times 10^{-4}$, and at $0.55\,\sigma$ it is $1.5 \times 10^{-3}$, with errors up to $8.8 \times 10^{-4}$ (M4i). A `tail` $\kappa$ warns past $\kappa h = 1/2$, with $h$ the largest step in the same variable, as kernel 4. The measure looks at $s$ alone, so it passes narrow features away from $0$: a Gaussian bump of width $\sigma = 3h$ at $x = 1$ measures $8.9 \times 10^{-5}$ and gives errors up to $1.0 \times 10^{-2}$ at the outputs near $y = 0$, which meet only its tail, and up to $1.8 \times 10^{-4}$ elsewhere (M4i).
- **`Sampled` kernels that the FMM cannot interpolate.** Where samples more than two leaves from the kernel's point, and 8 or more samples from the ends, are not held (Section 6.4), the plan on the FMM warns, naming their count and their offsets, that it sums those pairs directly, which takes more time and memory, that samples on a finer grid avoid it where the kernel is smooth, and that a larger eps lets the polynomials hold samples with noise, float32 rounding or a kink.
- **Shipped moments.** If the moments that ship with the package cannot be read, the engine warns once, naming the file and the error, and computes them at first use (Section 9.5).
- **`estimate_error`** repeats the warnings of its plan on every fourth node, at every call, and warns where it uses a leading part of the grid (below).

**`conv.summary()`** returns a text report of the plan:

- the kernel, the grid and the options of the plan;
- the backend and its parameters: $p$, levels, shared or per-pair operators, and the far pairs that take rates of their own (Section 11); for the FFT its length, and what its error scales with (M6a);
- the memory of $T$ and $C$, and under parity of the map onto the full line, as the bytes of their arrays;
- the sites in each weight class of Section 9.3, the absorbers of extra families as `mixed`, and where the weights that the plan reads came from, as `weights: a shipped, b cached, c computed`; the mixed weights of absorbers count as computed (M7b1);
- the meeting points of Section 8: a line for each, with the points that meet there, the exponents of the terms that the result can carry and the families that the result form declares there, or `warning: no family declared`; `none` where no declared points meet; and a line for each kind of point whose meetings it does not predict;
- plan timings: the fit of a `Fitted` kernel, the sites, the weights and $C$, and $T$;
- after a call of `estimate_error`, the grids of the plans it keeps and their memory (below).

The listing of the meeting points is text in the report, not a `UserWarning`: the prediction is a superset (Section 8), and in most plans with declared points a kernel point meets a grid end, where the plan declares no family (M5a).

**`conv.estimate_error(f)`** reruns the transform on every second and every fourth node and returns an error estimate and the observed order for each output the three grids share (every fourth output), as `Estimate(y, error, order)`: the outputs, and for data of shape $(n, m)$ a row per output and a column per data set.

- The coarse plans take the kernel and the options of the plan, with the output shifts $\theta/2$ and $\theta/4$, so their outputs coincide with the fine ones.
- It needs $n - 1$ divisible by 4. Otherwise it uses the largest leading part that is, and says so in a warning. It raises below $4k + 5$ nodes, where every fourth node leaves fewer than $k + 2$, and under parity on a grid that starts half a step from $r = 0$: on every second node that grid starts a quarter step from it, which parity does not take (Section 7).
- With $g_1$, $g_2$ and $g_4$ the outputs on the three grids, $d_1 = \lvert g_1 - g_2 \rvert$ and $d_2 = \lvert g_2 - g_4 \rvert$, the observed order is $\log_2(d_2/d_1)$, NaN where $d_1$ or $d_2$ is at most the floor $\varepsilon \max \lvert g_1 \rvert$, the largest over the outputs of each data set. The estimate is $d_1 / (2^q - 1)$, with $q$ the order clipped to $[1, k + 2]$ and 1 where it is NaN, and at least the floor: where only $d_2$ is at most the floor, the estimate is $d_1$.
- A wrong or missing declaration shows up as an order below the expected one: the running integral of $\sqrt{r}\, e^{-r}$ on a Uniform grid has the median order $1.5$ undeclared and $7.5$ with the point at $0$ declared, at $k = 6$ (M4i). Within a few coarse steps of a grid end or a meeting point the observed order can be as low as $k$ without a wrong declaration, and for the Lorentzian with $a < h$ and the outputs on nodes it is $k - 1$ at every output (criterion 3).
- **Measured** (M4i) against the true errors of kernels 1 and 4 to 10 on a Uniform grid from 0 to 3 with $h = 1/32$, and of kernels 16 to 20 on the grids of their tests:
  - At $k = 6$ with $\theta = 0$ the outputs lie on nodes of all three grids, and the estimate follows the error. Over the outputs, the median of estimate over error is $1.0$ to $1.6$ on the Uniform grid and $1.3$ to $1.8$ on the radial ones. The largest estimate is $0.9$ to $2.6$ times the largest error on the Uniform grid and $1.3$ to $5.4$ times on the radial ones, except kernel 18 with $l = 2$, whose largest error lies at the grid end, where the estimate falls to $0.26$ of it, and to $0.05$ a coarse step before. Single outputs can be off further where the leading error term changes sign.
  - At $k = 6$ with $\theta = \tfrac12$ the outputs lie $\tfrac12$, $\tfrac14$ and $\tfrac18$ of a step from the nodes of the three grids, where the rule's errors differ, so the estimate is a guide to the order of magnitude. The medians run from $0.18$ (kernel 8) to $12$ (kernel 10) on the Uniform grid and from $1.2$ to $1.8$ on the radial ones. The largest estimate reaches $20$ times the largest error for the Gaussian, and $16$ and $24$ times for kernels 17 and 19.
  - On the radial grids that start half a step from $r = 0$, every second and every fourth node start a quarter and an eighth of their step from it. At $k = 6$ the medians are $0.94$ to $1.8$ for kernels 16 to 18 and $0.06$ to $1.8$ for kernel 19, whose largest estimate is $1.5$ to $43$ times the largest error (the tests' cases of $l = 0$ and $1$ with $h = 1/16$ and $1/32$, v1 fix pass). For kernel 18 with $l = 2$ at $\theta = 0$ the largest estimate is $0.24$ of the largest error.
  - On the Uniform grid at $k = 2$ the medians are $0.94$ to $1.2$ with $\theta = 0$, and from $0.17$ (kernel 9) to $205$ (kernel 10) with $\theta = \tfrac12$. At $k = 10$ they are $1.4$ to $2.8$ for kernels 1, 4 and 5. The errors of kernels 6 to 10 lie at the rounding of double there, where the estimate is its floor: about half the error for kernel 6, and $14$ to $52$ times it in the median for kernels 7 to 10, since at the default `eps` the floor is ten times the unit roundoff of the largest output.
- The coarse plans warn as the plan does where every fourth node does not resolve the kernel (the warnings above), at every call: a grid that resolves the kernel can leave every fourth node short of it, and the estimate then does not hold.
- The coarse plans, and the plan on a leading part, are built on the first call and kept, threads share them, and `summary` lists their grids and memory. They can hold more than the plan: 10.3 MB against 3.5 MB for `gaussian(0.5)` on 4097 nodes, where the plan on every fourth node is dense (M4j). Where one of them raises a `ValueError` or `NotImplementedError`, `estimate_error` raises that class with a message that names its grid, such as every fourth node, and not the subclass, since an error class of the user can take other arguments (M5a).

## 14. Testing

**Tolerances and errors.** As in openAbel, tolerances are 5 times the measured error, rounded up to a power of ten. Those of the accuracy matrix are at least $10^{-14}$, since errors at the rounding level vary with the platform. Errors are measured per output, relative to the larger of the output and the sum of the absolute terms of the trapezoidal rule, which serves where the integrand changes sign, and divided by $\lvert \log h \rvert^{p}$ where the least regular site has $p$ log factors (criterion 2). So the tails are tested too.

**Layer tests:**

- grids: maps, inverses including complex ones, outputs;
- kernels: flags, terms against `value`, built-in formulas against the references, and one kernel object in plans on two grids, unchanged by planning; `Fitted` kernels against the built-ins they stand for, on the dense backend and the FMM, and with `tail` against a reference;
- forms: limit rows against closed forms, at outputs on nodes and between them, from one side and from both, on the dense backend and the FMM, and each of their errors; the listing of the meeting points for mode $-2$, Abel's kernel and the Hilbert kernel with complex data points, the Lorentzian, the logarithmic kernel, the fold and a point that is not affine;
- parity: the full line and the fold against references on each kind of grid, with even and odd data; the FMM on the full line against the dense backend; the flags at $r < 0$, data forms on the full line, the node limit and the errors;
- weight engine:
  - checks A to E and J as regression tests, with a sample in the default run and the full set in the slow job;
  - checks H, O and P as cross-checks of the routes: Abel-Plana, the large-$n$ series and the closed forms against each other;
  - the rows in $1/n$ in double, for all the gaps of a family at once, against the rows at 40 digits;
  - samples recomputed at 80 digits;
  - mixed families: their rows and right-hand sides, singular systems, and stored weights of earlier sites;
  - the shipped moments: their keys against the problems the built-ins need in the default run, every moment a finite number, every moment computed afresh in the slow workflow and before each release, and a package whose archive is missing or damaged, which warns once;
- planner: small cases against mpmath quadrature, including a complex site $10^{-4}$ steps from the axis, whose float64 rounding stays near machine precision (check L); the bytes it holds per output, the first site it names where the kernel is not finite, and the same $C$ at any chunk size;
- backends: the FMM against the exact sum of the terms it keeps (criterion 4) and the FFT against the exact sums, per output, on the built-ins with a Toeplitz form, with data in columns and complex data, and against the dense backend on the full line of parity (M6a), and its `ValueError` where the sums off the grid exceed 10 times the largest output, for two kernels and for data (M6a review); the FMM also on non-uniform source and target points with random quadrature weights, including targets outside the range of the sources, and its growth from $N = 10^4$ to $10^6$ (criterion 5, slow), with the Gaussian's per-pair operators at the width where they take most, at $\varepsilon = u$ and at the default `eps`; on every backend, zero terms outside the support even where the kernel is not zero;
- diagnostics: each warning of Section 13 at its bound and past it, a built-in on the grids its tests cover and on others, with parity, the warning before an error, and the line a warning names; `summary` on the dense backend, on the FMM, on the FFT with and without a result form, and under parity, with moments shipped, cached and computed; `estimate_error` against the true error of six built-ins with $\theta = 0$, of the Abel kernel on a Log grid and of kernel 5 under parity, with data sets in columns and complex data, a missing declaration, its leading part, its errors with the grid they name, its warnings, and its plans kept, shared by threads, copied with the plan and listed by `summary`;
- execute: shapes, dtypes, complex data.

**Warnings.** The tests turn every `UserWarning` they do not expect into an error (`filterwarnings` in `pyproject.toml`), so a plan that starts to warn fails the tests that make it. A test where a warning is due says so: with `pytest.warns` where the warning is the behavior under test, and with a `filterwarnings` mark where it checks something else on a grid that warns.

**Accuracy matrix.** Every built-in runs on every grid it supports, for $k \in \{2, 6, 10\}$ and $\theta \in \{0, \tfrac12\}$, against its reference. The default run covers each kernel on its natural grid. The full matrix is marked slow. Uniform accuracy (criterion 3) is tested as the largest error over the outputs within a fixed distance of each meeting point, at two step sizes. The coarse step lies past the data resolution and above rounding, where the orders have settled: for kernel 7 at $k = 6$ it is $1/8$ (criterion 2), and for kernels 10 and 11 at $k = 10$ it is $1/7$, since their errors at the fine step are about $5 \times 10^{-15}$ and their end orders scatter from $9.67$ to $10.08$ over nearby steps. At $k = 10$ on Log and Atomic grids, on Sinh grids that start at $r = 0$ or half a step from it, and for kernels 12 to 20 on Uniform grids, where rounding comes first, the largest errors near and far are held to tolerances at one step size instead. Complex points are tested from $10^{-4}$ to $10$ steps from the axis on a Uniform line and, in the slow job, on a Sinh line, and at $a = 10^{-3}$ with $f = 1$ on Log grids and on Atomic and Sinh grids from $r = 0$ and from half a step. With the output on a node, the Lorentzian's error is proportional to $\lambda = a/h$ for $\lambda < 1$, so at a fixed $a$ below $h$ its order is $k - 1$ (check L). Parity runs the Hilbert kernel and the Lorentzian on the full line, and these two and the causal exponential under the fold, with even and odd data. The fold is tested for order $k$ between two steps at $k = 2$ and $6$, and held to a tolerance at $k = 10$. The full line has no end at $r = 0$, so its errors fall to rounding, and they are held to tolerances at one step for every $k$ (Section 7).

**openAbel cross-check.** When openAbel is installed, an optional test dependency, the Abel kernels are compared with its transforms, including mode $-2$ with the outputs on the nodes, where $y = 0$ takes the limit row (M5a), and half a step off them.

**Math first.** Each item of Section 18 is first a check in the notes, then a test. If a check fails, the last column of Section 18 says what changes. No case ships with lower accuracy than its check shows.

**Examples.** The default run executes every example with the Agg backend, and checks that it saves its plot before it shows it and stays below an error of $10^{-8}$ against its reference, that a kernel example transforms the kernel it is named after, that every built-in has its example, and that the docs page of each embeds it. For chain example 1 they check criterion 6 (M5e): with exact data for each plan the chain stays within the largest of their errors, and on a Uniform grid from 0 to 16 with steps of $1/32$ the median order that `estimate_error` shows for plan 3 lies between 6 and 8 with both families declared, and between 1 and 3.5 without the family of the kernel or of the data. The tests skip the examples where matplotlib is missing, and an example that checks against openAbel skips where openAbel is missing, as the cross-check does (M5a). The source distribution carries the tests, the examples and the docs pages, so that its tests run them where matplotlib is installed (M6d).

**Docs pages.** The default run executes the code blocks of the README and of each page of the docs in order, as one script, with a `UserWarning` as an error. The numbers of the lines of output that give a largest error or estimate agree, in order, with the numbers of the paragraph after the block: a printed power of 10 within a factor of 3, zero only with zero, and an order within 0.3. Each line of a `text` block, but the plan time, is a line of the output of the code block before it. The pages on forms and chains and on backends and accuracy compute moments that the package does not ship, for about 40 and 30 s in the module run with an empty cache, where the backends page runs first; alone on an empty cache the forms page takes about 65 s (M6c).

**CI.** As in openAbel:

- a lint job: `ruff check --no-fix`, `ruff format --check`, `ty check src tests`, `mkdocs build --strict`;
- tests on Python 3.14, the only version supported, on Ubuntu and macOS, with the tests of the local problems and the plan digests run again in pure mode (`OPENCONV_PURE=1`); and on the free-threaded build 3.14t on Ubuntu, with the `dev` group alone (M7a);
- a separate workflow, started by hand, for the whole suite with the slow jobs, on Ubuntu and macOS, stopped after 300 and 120 minutes, above the 2 to 3 hours and 40 to 60 minutes estimated for a run there (M5a);
- in the publish workflow, the shipped moments computed afresh before the wheels are built; wheels for CPython 3.14 and 3.14t on Linux x86_64 and macOS arm64, built by cibuildwheel, which tests each one installed alone; and the sdist, with the tests of the package and of the shipped moments on a wheel built from it, and the tests that read the tables in `tests/data`, run from the unpacked sdist on that wheel (M6d, M7a).

## 15. Examples and docs

**Kernel examples, 20.** Each transforms the reference function of its kernel's default test on its natural grid, prints its largest error, and plots the result against the reference and the error against the outputs $y$. They take the kernel parameters of the default tests, except kernels 2 and 3 with $a = \varepsilon = 0.1$ on a line from $-6$ to $6$, so that the plot shows the peak, and kernel 3's reference is SciPy's quadrature. Their largest errors run from $9.8 \times 10^{-14}$ to $1.4 \times 10^{-9}$ (M4j). Examples 7, 8, 15 and 19 compute moments that the package does not ship, so their first run takes 28 to 52 s here, and longer on a busy machine (M5a).

**How-to examples, 6:**

- declaring your own kernel, `example101_declared_kernel`: the integral of $f(\sqrt{x^2 + y^2}) \cos(\omega x)$ over the line, with the kernel $2r \cos(\omega \sqrt{r^2 - y^2}) / \sqrt{r^2 - y^2}$ on $r > y$ declared as one term with a factor at each of the points $0$, $y$ and $-y$, at $\omega = 2$ for $e^{-r^2}$ on a Uniform grid from 0 to 6 with steps of $1/32$. It misses by $1.1 \times 10^{-9}$, and prints what the plan says to three declarations that each leave out one part: the point $y$, the zero at 0, and the continuation of the coefficient past the support (M6b);
- a `Fitted` kernel from a black-box function, `example102_fitted_black_box`: the solution of $u_t + u_{xxx} = 0$ at $t = 1/3$ from $u(x, 0) = e^{-x^2}$, its convolution with the Airy function of SciPy, on a Uniform grid from $-8$ to 8 with steps of $1/16$. The plan calls the function 8 times, at 2064 offsets, and the execute does not call it; the result misses by $1.3 \times 10^{-15}$ (M6b);
- the mixed grids, `example103_mixed_grids`: the potential of `multipole(0)` for half the 1s shells of the charges 1 and 30, whose scales are $1/2$ and $1/60$, on an Atomic grid with $r_0 = 1/64$ and $h = 1/32$ to 24, 236 points, and on a Log grid from $10^{-6}$ with the same $h$, 544 points. With the zero $r^2$ of the data declared the Atomic grid misses by $2.3 \times 10^{-10}$, and the Log grid by $1.8 \times 10^{-8}$, the potential of the charge that it leaves out below $r_0$. Its first run computes moments for about 50 s (M6b);
- parity, `example104_parity`: the Hilbert transform of the odd function $r e^{-r^2}$ from its samples on $r \ge 0$, half a step off the nodes. On a Uniform grid from 0 to 8 with steps of $1/16$ it misses by $2.4 \times 10^{-16}$ with `parity="odd"` and by 0.25 without parity, and on a Log grid from $10^{-9}$, which leaves out $[-r_0, r_0]$, by $7.3 \times 10^{-10}$ (M6b);
- backends and timing, `example105_backends`: the Gaussian of example 1 on Uniform grids from 0 to 8 with 257 to 4097 points, planned on each backend, with the time to plan and to execute, and the error of each backend at every output, divided by the result. The dense and FMM backends miss each output by less than $10^{-14}$ of it, and the FFT misses the outputs near $y = 8$, down to $3 \times 10^{-19}$, by up to about 200 times their size. It takes under 10 s (M6a);
- the error estimate, `example106_error_estimate`: the running integral of $\sqrt{r}\, e^{-r}$ on a Uniform grid from 0 to 16 with steps of $1/16$, with the zero $\sqrt{r}$ of the data declared and without it. Declared, it misses by $7.3 \times 10^{-12}$ against the estimate $5.4 \times 10^{-12}$, at the median order 7.1; undeclared, by $1.2 \times 10^{-3}$ against the estimate $1.2 \times 10^{-3}$, at the median order 1.5. Its first run computes moments for about 30 s (M6b).

**Chain examples, 2:**

- **2D radial convolution through projections**, `example201_plane_convolution`. The self-convolution of $e^{-r}$ in the plane, in four plans on a Uniform grid from 0 to 32 with steps of $1/32$ at $k = 6$:
  1. the Abel transform $P = 2yK_1(y)$, with the family $y^2 \log y$, on a grid to 65: plan 3 takes $P$ at the offsets of the full line, up to 64, and on a grid to 64 $P$ bends near the end, where $f$ stops, so the FMM polynomials do not hold its samples there and the plan warns;
  2. the derivative $P' = -2yK_0(y)$, from $2y \int_y^\infty f'(r)/\sqrt{r^2 - y^2}\,\mathrm{d}r$ with $f'$ supplied, with the result factor $1/y$ and the family $\log y$;
  3. the convolution $P' * P$ on the full line, with $P$ as an even `Sampled` kernel with its family, and the family $\log \lvert r \rvert$ of the data (Section 8, Chains);
  4. $-1/\pi$ times the inverse Abel kernel applied to the result, half a step off the nodes, with the family $\rho^4 \log \rho$ of the result.

  Each step declares its forms, and the reference is $\pi r^2 K_2(r)/4$. The largest error is $4.6 \times 10^{-9}$, and the four plans on exact data reach $6.2 \times 10^{-13}$, $3.4 \times 10^{-13}$, $1.7 \times 10^{-8}$ and $2.5 \times 10^{-10}$ (criterion 6). Without the family of the kernel in plan 3 the largest error is $8.9 \times 10^{-5}$, and without that of the data $3.7 \times 10^{-6}$. At $k = 8$ it is $2.1 \times 10^{-10}$, with a first run of 107 s. At $k = 6$ the first run takes about 90 s, 70 s of it in plan 3, for moments that the package does not ship, and 5 s from the cache (M5e).
- **openAbel's mode $-2$ for the field of a hydrogen atom**, `example202_screened_hydrogen`. It uses the forms of Section 8 on the field $h/r^2$ of a hydrogen atom in its ground state, where $h = e^{-2r} (1 + 2r + 2r^2)$ is the charge within $r$, on a Uniform grid from 0 to 20 with steps of $1/16$ at $k = 10$. It is checked against the closed form $H = 2x K_1(x) + x^2 K_0(x)$ with $x = 2y$, to $2.5 \times 10^{-11}$, and against openAbel's mode $-2$, to $6.7 \times 10^{-16}$. Its first run takes 35 s, for moments that the package does not ship (M5a).

**Layout.** As in openAbel: `examples/exampleNNN_name.py`, and a docs page for each that embeds the script and its plot. The page is `docs/examples/exampleNNN.md`, with the plot that the example saves kept beside it. Run from the root of the repository, an example saves its plot there, where git ignores it. The hundreds of NNN give the kind (M5a): 0NN for the kernel examples, with NN the kernel's number in the catalogue of Section 6.5 and `name` its constructor, 1NN for the how-to examples and 2NN for the chain examples, numbered in the order of their lists above. The tests tie only the kernel examples to the built-ins. The strict build of the docs fails on a page that the navigation leaves out (M4j).

**Docs.** mkdocs-material with mike, with these pages:

- getting started;
- the kernel catalogue: formula, singular points, structure, natural grid, reference and plot for each kernel;
- grids;
- declaring kernels;
- forms and chains;
- backends and accuracy;
- the math, taken from the notes;
- examples;
- the API reference;
- the changelog.

The home page is the README. The API reference is written by hand: the plan, the declarations, the grids and the kernels, with their parameters, defaults, errors, limits and warnings (M6c). `mkdocs.yml` excludes `superpowers/` with `exclude_docs`, and the strict build fails on a link to a missing heading too (M6c).

## 16. Repository and tooling

**The 2020 code.** The new core replaces the 2020 code on master: the package `openConv/` (its `.pyx` and `.pxd` modules, `coeffs.py` and `coeffsData/`), `setup.py`, `README.rst`, the Sphinx docs, and the 2020 example and tests.

- They stay in the git history.
- `add/` stays.
- The 2020 coefficient tables, including the halfShift ones, move to `tests/data/` as references for the table tests (Section 9.6).
- The openAbel tables that those tests use are copied to `tests/data/` too, so the table tests run without openAbel.

**Package.** It is `openconv` in `src/`, imported as `import openconv as oc`. The PyPI name `openconv` is free: a GET of `https://pypi.org/pypi/openconv/json` returned 404 on 2026-10-20 (M6d), and the author checks it again at release. The license stays GPL version 3, declared as `GPL-3.0-or-later` as in openAbel 0.7.0.

**Dependencies.**

- runtime: NumPy ($\ge 2.0$), SciPy ($\ge 1.13$), mpmath and platformdirs;
- build: setuptools ($\ge 77$), the first version that reads the license as an expression, and Cython ($\ge 3.1$, the first with critical sections for free-threaded Python), through a `setup.py` that lists the extension modules (M7a). cibuildwheel builds the wheels for CPython 3.14 and 3.14t on manylinux x86_64 and macOS arm64; other platforms build from the sdist, which needs GCC or Clang for the 128-bit integers of the C rationals. MSVC lacks them, so Windows is not supported;
- dependency groups, as in openAbel:
  - `dev`: pre-commit, pytest, ruff, ty;
  - `docs`: mike, mkdocs, mkdocs-material;
  - `examples`: matplotlib, a default group, since the tests run the examples.

  openAbel is an optional test dependency.

**Tooling.** As in openAbel 0.7.0:

- the src layout;
- `pyproject.toml` for uv, with a `setup.py` for the extension modules only (M7a);
- the workflows `ci`, `docs`, `publish` (the wheels by cibuildwheel and the sdist, M7a), `tag` and `dependabot-automerge`, plus the manual slow workflow.

**Design documents.** `docs/superpowers/` holds this spec and the implementation plans.

**Notes.** `notes/` stays local working material. Nothing in the package imports it, and its math becomes the docs' math page in M6.

## 17. Milestones

Each milestone gets its own implementation plan, written when it is next. M4 gets several: M4a, the built-ins 4, 7, 9, 10 and 11 on Uniform grids; M4b, the built-ins 2 and 3 on Uniform grids, with complex points in general and the guards of Section 9.1; M4c, complex points on mapped grids (item 6), with kernels 2 and 3 on Sinh, Log and Atomic grids, and kernels 12 to 15 on Atomic grids; M4d, the built-ins 16 to 20, kernel 16 on Atomic grids and the cases that Section 18 left to M4d; M4e, `Fitted`; M4f, parity; M4g, rates of their own for the FMM pairs of kernels that decay faster than any exponential, with the minor items M3 left; M4h, the rows in $1/n$ for all sites at once, the planner's sites in arrays and the shipped tables; M4i, `summary`, `estimate_error` and the remaining errors and warnings, with the minor items M4d to M4h left; M4j, one example per kernel and the slow matrix job, with the minor items M4i left. M5 gets several too: M5a, limit rows, the listing of the meeting points in `summary` and chain example 2, with the minor items M4j left; M5b, the extra families of data forms with mixed weights (Section 9.4), after checks U and V in the notes, which extend check R to $k = 11$ to $19$, with outside points and earlier sites, and place the absorbers; M5c, `Sampled` kernels with the FMM interpolation and the extra families of their forms, with the minor items M5b left; M5d, grid ends that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), with the minor items M5c left; M5e, chain example 1 and criterion 6, with the split of `Sampled` kernels with extra families (Section 6.4) and the minor items M5d left. M6 gets several: M6a, the FFT backend and how-to example 5, on the backends; M6b, the other how-to examples; M6c, the pages of the docs, with the math page from the notes, the API reference, the changelog and the README; M6d, the wheels and the sdist, ready for the release, which the author publishes. M7 moves planning to Cython on C data (Section 5.2, and the design of the compiled core in `docs/superpowers/specs/2026-11-01-compiled-core-design.md`): M7a, the local problems compiled, with the Cython build, wheels for 3.14 and 3.14t and the plan digests; M7b, a slice of plans (Uniform grids, real points affine in $y$, powers without logs) planned whole by a core in C, in four plans: M7b1, the keys of the core, the store of solved weights in memory and on disk and the shipped table of solved weights; M7b2, the analysis of the sites and the assembly of C in C; M7b3, the C backends, the built-ins' C kernels and `execute` in C; M7b4, the trims and the script that times openConv against openAbel; M7c, the rest of the real line on Uniform grids, in six plans: M7c1, difference kernels; M7c2, kernels of several terms and kernels with a value (4, 14 at $m \ge 2$, 18 and 19); M7c3a, principal values, jumps and later problems (10, 11 and 17); M7c3b, logs (9 and 20); M7c4, data and result forms with their extra families and limit rows; M7c5, parity, order 0, output shifts that do not snap and the rest on Uniform grids, with C values of the built-ins whose values dominate a plan; M7d, mapped grids, complex points, `Fitted` and `Sampled` kernels, after which the core plans every plan; M7e, moments and solves in C; M7f, the outputs of a plan in parallel under free-threaded Python. M7b2 is done (2026-11-02, `15b22a9`), with spec changes 1 to 7 of its plan: a store miss sends the whole plan to the Python planner, which stores the record for the next plan; the store holds the spacings of the rows; `summary()` names the planner from M7b2 on; the core covers kernels of one term, with the kinks that the plan holds in u (kernel 12 has one at $r = 0$) and without principal values or jumps; a core capacity falls back to Python; the core's work happens in the `CoreSites` constructor, so the lap "sites" holds it; and T stays in Python until M7b3. Its plans miss their target of 4.5 and 27 ms (Section 5.2), left to M7b4. M7b3 is done (2026-11-02, `d8eed03`), with spec changes 1 to 9 of its plan: core plans build $T$ in C, by a dense matrix up to `CORE_DENSE_LIMIT` = 400 sources under `auto` and the FMM above, and run `execute` in one core call; a $T$ that the core cannot build (a term that is not finite, a far pair at rates of its own, a point that is not affine in $y$) sends the whole plan to the Python planner. M7b4 is done (2026-11-02, `b63067c`), with spec changes 1 to 4 of its plan: the script `benchmarks/vs_openabel.py` times plans and `execute` against openAbel; the extensions compile with `-fno-math-errno`; the shipped table of solved weights is the file next to `stored.py`; and design Section 8.1 records the times. `execute` meets goal 2 and the later plans at $n = 10^4$ meet goal 1, but later plans at 2000 take 3.7 to 4.0 times openAbel's plan and first plans 3.5 to 5.5 times. The author accepted these results on 2026-11-03, and M7b closes. M7c1 is done (2026-11-03, `76524a1` with the gate lifted), with spec changes 1 to 6 of its plan: difference kernels of one term plan in the core, with T from their Toeplitz form, shared operators in the C FMM and far pairs at rates of their own, and design Section 8.2 records their times. M7c2 is done (2026-11-03, `01b5561` with the gate lifted), with spec changes 1 to 7 of its plan: kernels of several terms and kernels with a value plan in the core, which finds the sites of every term and joins them at the range ends as `Sites.merge` does, tests far pairs against the curves of every term and keeps values and callable coefficients as Python calls; both planners check that the terms add up to the value in `Sites.check_terms`; kernels 17 and 20 move to M7c3; and design Section 8.3 records their times. M7c3a is done (2026-11-04, `9930ce8` with the gate lifted), with spec changes 1 to 6 of its plan: principal values and jumps plan in the core; the core builds later problems, with the stencils and outside points of their earlier sites; the later checks stay Python's, since a store miss sends the plan to Python; a range end that carries falls back with that reason, until M7c5; logs move to M7c3b; and design Section 8.4 records their times. M7c3b is done (2026-11-05, `3e4b3cb` with the gate lifted), with spec changes 1 to 5 of its plan: kernels with log factors plan in the core; `tables.batch` takes the weights of a near reduced problem from its weight record in the store, and those records ship; the core writes the logs of every factor into its canon and keys, with one record per tuple of log powers of a group with rows; the core leaves logs past `MAX_LOGS` and sets past `MAX_LOG_SETS` to the errors of the Python planner; and design Section 8.5 records their times. M1 comes first and M0 second, since M0's checks read the reference tables that M1 puts in `tests/data/`.

| | milestone | contents | done when |
|---|---|---|---|
| M0 | Math checks | Items 1 to 6 and 8 to 10 of Section 18 as checks in `notes/checks.py`, with their numbers in the notes; the halfShift tables | every item has a verdict, and this spec is updated where the last column of Section 18 applies |
| M1 | Skeleton and tooling | src layout, `pyproject.toml`, `setup.py`, CI workflows, mkdocs with `exclude_docs`, the 2020 modules removed, the 2020 tables moved to `tests/data/` | the lint job and a placeholder test pass on the CI matrix |
| M2 | Core on the dense backend | grids and maps, `Kernel`, `Term` and factors, data and result factors, the weight engine (routes, classes, cache), the planner and the trapezoidal rule, the dense backend on points, `execute`, input checks, the built-ins 1, 5, 6, 8 and 12 to 15 | criterion 1; criteria 2 and 3 for kernels 1, 5, 6, 8 and 12 to 15 on their natural grids; the openAbel cross-check |
| M3 | FMM | the merged FMM in NumPy: the tree on coordinates, far and near fields apart, exponential shift, admissibility, shared and per-pair operators; math item 7 | criteria 4 and 5 |
| M4 | Catalogue | the other built-ins, `Fitted`, parity, the remaining errors and warnings, `summary`, `estimate_error`, moments at complex points by Euler-Maclaurin (Section 9.2), the shipped tables, FMM rates of their own for the pairs of kernels that decay faster than any exponential, the rows in $1/n$ for all sites at once and the planner's sites in arrays (Section 10), outside points on summed sides and within the stencils of range ends, and kinks within stencils (Section 9.1), one example per kernel, the slow matrix job | criteria 2 and 3 for every built-in on every grid it supports |
| M5 | Chains | extra families, `Sampled` kernels (with the FMM interpolation), limit rows, meeting-point prediction with its listing in `summary` (Section 13), range ends that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), the split of `Sampled` kernels with extra families, the chain examples | criterion 6 |
| M6 | Docs and release | how-to examples, the FFT comparison backend and its example, the docs site, the changelog, wheels, the release | criterion 8, and the release published |
| M7 | Compiled planning | the local problems; a core in Cython on C data that plans whole the plans it covers (sites, weights from a store of solved weights, C, T and `execute`), with the Python planner as the reference; the outputs of a plan in parallel | the plan digests pass and the plan hashes of the default suite agree with pure mode at each part; the first plan of a fresh process and later plans of kernels 12 and 13 of order 6, at $n = 2000$ and $10^4$, within 3 times openAbel's plan and `execute` (design Section 8) |

## 18. Math to check

| # | item | kernels and cases | check | if it fails |
|---|---|---|---|---|
| 1 | Two-sided points inside the interval: one local problem with both sides and a shared stencil | 4, 7, 9, 10, 17 to 20 | observed order and uniform accuracy against the references | that kernel leaves v1 |
| 2 | Complex points near the axis | 2, 3 (Wu 2024) | weights against Wu's digamma coefficients; accuracy uniform as the distance from the axis goes to 0 | the kernel is limited to distances above a stated bound |
| 3 | Points that meet a fixed end | 8, 11, 16, and data points | accuracy uniform in $n$ | that case leaves v1 |
| 4 | Non-integer gaps on Atomic grids | kernels with a point at $-y$ (12 to 17, 20) on Atomic grids | accuracy, and cost of per-site weights | Atomic support for those kernels leaves v1 |
| 5 | Reach | every table in $n$ | error of universal weights and of the large-$n$ series against distance, per $k$ | sets $R$, the table sizes and whether to interpolate in $1/n$ |
| 6 | Chebyshev in a parameter | complex points on mapped grids (2, 3 on Log, Sinh, Atomic) | interpolated moments against direct ones | those kernel and grid pairs leave v1 |
| 7 | Per-output error of the shifted FMM | Gaussian at long range; sign-changing kernels (Cormack, Hilbert); the `Sampled` far field | criterion 4 | smaller boxes; failing that, dense only for that kernel |
| 8 | Limit rows where a result factor is zero or infinite | mode $-2$ at $y = 0$, where $H(0) = 2h(0)$ | against closed forms | such result factors leave v1, and the user keeps $\theta = \tfrac12$ |
| 9 | Node count per order for extra families | Section 9.4 | square against minimum-norm weights under noise (checks I, R and U), and the absorbers end to end (check V) | sets the stencil width per family and order |
| 10 | Meeting-exponent rule | `summary`, chain examples | predicted exponents and logs against the closed forms of notes Section 10 | `summary` shows the leading exponent only |

**Verdicts.** M0 checked every item except 7, and M3 checked item 7, which M4g checked again (notes Section 12, checks K to T):

- **Item 1** passes for the order: every kernel reaches its predicted order for $k$ up to 10 at $y = 0.3$ and $1.7$, with the declarations of Section 6.5 (check K). Its uniform accuracy near grid ends passes for kernels 4, 7, 9, 10 and 11 (M4a, below) and for kernels 17 to 20 (M4d, below).
- **Item 2** passes for kernels 2 and 3, with no bound on the distance from the axis. The weights agree with Wu's coefficients, and the node on a complex site goes into $C$ (Section 10, step 7; check L). M4b ran it end to end on Uniform grids (below).
- **Item 3** passes with ordered sites (Section 9.1) for kernels 8, 11 and 16 and for data points. Criterion 3 is stated as an order (Section 3; check M). M4d ran kernel 16 end to end on Log and Atomic grids (below).
- **Item 4** passes for kernels 12 to 16, with per-site weights for $y < r_0$ and universal weights beyond. Kernels 17 and 20 were not run, so they do not support Atomic grids in v1 (check N). M4c ran kernels 12 to 15 on Atomic grids end to end, and M4d kernel 16 (below).
- **Item 5** sets the reach (Section 9.1) and the tables: tables in $n$ below 32, and 35 rows in $1/n$ beyond (Section 9.3; check O).
- **Item 6** passes, but v1 needs no table: per-site moments serve complex points on mapped grids, with nothing to build or ship (Sections 9.2 and 9.3; check P). Check P took closed forms at 10 to 170 ms per site. The Euler-Maclaurin route takes 30 to 150 ms per site on Uniform grids, and 64 to 75 ms per output on average on mapped grids, up to 134 ms (M4c).
- **Item 7** passes with criterion 4 as M3 amended it (Section 3). Every output is within $0.56$ of its bound at $\varepsilon = u$ and within $0.002$ at $10^{-8}$, the tails included: the Gaussian on Uniform and Sinh grids and on random points, `cormack(3)` on a Log grid, and $1/(t - s)$ on a Uniform grid and on random points (check T). With rates of their own (M4g) the margins hold, but more entries of the Gaussian, outputs times data columns, need the term in $\kappa$: at $\varepsilon = u$, 4682 on the Sinh grid and 2711 on random points, where 2635 and 406 did with the rate $0$. Smaller boxes are not needed as a fallback, since admissibility splits a pair until each target is resolved, with its side's rate or with rates of its own, or below the float64 noise (Section 11). The `Sampled` far field passes too (M5c): on a Gaussian and a Lorentzian in log scale, an oscillating kernel with both signs, a kernel with 8 samples a period, the Hilbert kernel and the Abel kernel on a Log grid, every output is within $0.68$ of its bound at $\varepsilon = u$ and within $0.063$ at $10^{-8}$. With 8 samples a period no sample is held at $u$ and 337 of 5999 are at $10^{-8}$, so the near field takes those pairs. Without the check of Section 6.4 these cases pass too, at $0.046$ of the bound for 8 samples a period and $0.71$ for the oscillating kernel at $10^{-8}$: admissibility reads the kernel at the Chebyshev nodes of each pair, and the check half a step to each side of every sample.
- **Item 8** passes: the limit row returns $H(0) = 2 h(0)$ exactly, and M5a builds limit rows (Section 8; check Q), which pass end to end (below).
- **Item 9** sets the stencil widths (Sections 4.3 and 9.4; check R).
- **Item 10** passes, with $\gamma$ read as the lowest exponent that can occur. A complex point counts $\alpha/2$, and factors in $y$ go into $R$ (Sections 4.3 and 8; check S). M5a lists the meeting points in `summary` by this rule, without the meetings that Section 8 leaves out.

**Run in M2.** Both cases that M0 left to M2 pass.

- Data points at gaps beyond 31 steps take the large-$n$ series on their unbounded sides, with finite sums between the sites. At gaps 32 and 64 it agrees with Abel-Plana to 40 digits (Section 9.3). The rows in $1/n$ agree with the direct weights at $\theta = \tfrac12$ as at $\theta = 0$.
- A grid end with an earlier site and an outside point, the far end of Abel's kernel with $k = 6$, keeps the order of a regular end with the outside point in $u$ (Section 9.1).

**Run in M4a.** Kernels 4, 7, 9, 10 and 11 pass criteria 2 and 3 on Uniform grids for $k = 2$, $6$ and $10$ (item 1).

- Kernel 4 reaches $k + 2$ at its kink on a line away from grid ends: $4.00$ for $k = 2$, and $7.91$ to $8.00$ for $k = 6$. With grid ends in the range, their order $k + 1$ holds at every output (Section 6.5).
- Kernel 7 approaches its far order slowly next to a grid end, and the tests take the steps where it holds (criterion 2).
- Kernels 10 and 11 run with $\theta = \tfrac12$: with $\theta = 0$ the outputs on the grid ends diverge (Section 13). With a data point other than at the right grid end, the guards of M4b make kernel 10 exact for polynomials of degree 4 (below). Kernels 7 and 9 with such a data point run with $\theta = 0$.

**Run in M4b.** Kernels 2 and 3 pass criteria 2 and 3 on Uniform grids for $k = 2$, $6$ and $10$, with $a = \varepsilon = 10^{-4}$ at $h = 1/8$ and $1/16$, the data $e^{-r^2}$ on $[-6, 6]$ and the outputs $\lvert y \rvert \le 1$ (item 2).

- The observed orders are $1.99$ to $2.17$, $5.95$ to $6.15$ and $9.87$ to $10.05$. With the outputs on nodes, the Lorentzian's are $1.00$, $4.98$ and $8.88$, order $k - 1$ as criterion 3 allows.
- From $10^{-4}$ to $10$ steps from the axis the relative errors at $h = 1/16$ are at most $9.7 \times 10^{-4}$, $5.4 \times 10^{-8}$ and $8.3 \times 10^{-12}$ for $k = 2$, $6$ and $10$, and $4.4 \times 10^{-16}$ at 10 steps.
- A pair left in $u$ at a grid end costs about $\lambda^{-(k + 1)}$ of the result, so every site holds every pair on Uniform grids (Section 9.1).
- The guards make the rule exact for polynomials of degree 4 at $k = 6$ to rounding, in cases where M4a raised: kernel 10 with a data point and $\theta = \tfrac12$, and kinks and points within stencils. A range end other than a guard that leaves an outside point in $u$ keeps order $k + 1$: $1.1 \times 10^{-9}$ and $1.3 \times 10^{-7}$ at $h = 0.05$ (Section 9.1).

**Run in M4c.** Complex points on mapped grids pass end to end (item 6), and so do kernels 12 to 15 on Atomic grids (item 4).

- Kernels 2 and 3 pass criteria 2 and 3 on a Sinh line with $r_0 = 1$ from about $-22$ to $22$, with the tests of M4b. The observed orders are $1.98$ to $2.13$, $5.74$ to $5.93$ and $9.88$ to $10.51$, and the Lorentzian's with the outputs on nodes $1.00$, $4.85$ and $8.99$. From $10^{-4}$ to $10$ steps from the axis the relative errors at $h = 1/16$ are at most $2.8 \times 10^{-3}$, $3.4 \times 10^{-7}$ and $9.8 \times 10^{-10}$ for $k = 2$, $6$ and $10$, since the step in $r$ grows to $\sqrt2\, h$ at $\lvert y \rvert = 1$.
- On a Log grid that ends at $r = 0.8$ and spans 8 in $t$, and on an Atomic grid with $r_0 = 0.01$ up to about $0.8$, kernels 2 and 3 with $a = \varepsilon = 10^{-3}$ and the data $f = 1$ pass criterion 3 near both ends and away from them for $k = 2$ and $6$, between $h = 1/8$ and $1/16$. The observed orders are $1.96$ to $3.04$ and $5.81$ to $7.50$, and the Lorentzian's near the end with the outputs on nodes $1.31$ and $5.25$. On the Log grid the pairs lie from $0.02$ to $21$ steps from the axis. At $k = 10$ the errors are at most $4.4 \times 10^{-13}$: rounding $t$ at the grid end costs $4.5 \times 10^{-13}$ of the result there.
- A pair $\rho$ steps from a range end that leaves it in $u$ costs $C_k \rho^{-(k + 1)}$ of the result there: for the Lorentzian on $[0, 1]$ with $h = 1/200$, $C_k$ is $0.05$ to $0.09$ at $k = 2$, $3.7$ to $7.4$ at $k = 6$ and $4.7 \times 10^3$ to $1.5 \times 10^4$ at $k = 10$. It stays below $10^{\max(0, k - 5)}$ for $k$ from 6 to 19, and reaches $1.3$ at $k = 5$. This sets the end reach for pairs of exponent $-2$ (Section 9.1). A pair 9 steps off the axis next to the ends of Log, Sinh and user-mapped grids then has errors up to $9.8 \times 10^{-9}$, against $1.2 \times 10^{-6}$ when the ends leave it in $u$. At support boundaries, data points and guards the errors are $4.1 \times 10^{-10}$ for Abel's kernel at $k = 6$, with a data pair $5.6$ steps off the axis, and at most $7.0 \times 10^{-10}$ at $k = 10$ with the Lorentzian $5.7$ steps off, against $8.0 \times 10^{-6}$ and $1.8 \times 10^{-7}$ to $6.3 \times 10^{-6}$ when they leave the pair in $u$.
- Range ends that held Abel's $-y$ on a Log grid, where the map sends it off the axis, changed the end errors at $k = 2$ and $h = 1/32$ by under 1 %, and planning at $n = 10001$ took $42.7$ s instead of $12.6$ s. It stayed in $u$ at range ends (Section 4.2); since M8e the other sites within reach hold it. M9d2 reversed this, for `stieltjes()`, whose errors near range ends fall 170 to 330 times: range ends and one-sided sites hold it within end reach. `abel()` on Log gains under 5 % there, loses a factor 2 on its first outputs at $k = 6$, and its cold first plans take 0.2 s instead of 4 ms at $n = 289$ and $k = 6$, and 1.6 s instead of 47 ms at $n = 2000$ and $k = 2$ (compiled-core spec Section 8.39). The weights at $y$ do not depend on the output, so a later plan with the same step reuses them: 13 ms at $n = 1153$. M9d3 is to hold the whole factor, every preimage at once (compiled-core spec Section 8.39).
- Kernels 12 to 15 pass criteria 2 and 3 on the Atomic grid for $k = 2$ and $6$, with the zeros of the data at $r = 0$ declared (Section 6.5). The observed orders near the start are $2.37$ to $3.52$ and $6.65$ to $7.43$, near the end $1.93$ to $2.48$ and $5.96$ to $7.93$, and away from both $2.27$ to $2.63$ and $6.06$ to $6.99$. At $k = 10$ and $h = 1/32$ the errors are at most $1.2 \times 10^{-11}$ near the ends and $1.9 \times 10^{-13}$ away from them, and they are held to tolerances.
- On these Log, Atomic and Sinh grids at $k = 6$ and $h = 1/32$, kernels 2 and 3 with $a = 10^{-3}$ plan 169, 163 and 265 problems with pairs: one per output within $R$, and the rest at range ends. A problem takes 64 to 75 ms on one thread on average, and at most 134 ms. Its file holds 4.8 to 5.5 kB and loads in about 0.06 ms. The prefetch takes 1.6 to 2.5 s with 16 processes, and a plan 0.6 to 1.1 s, from memory or from the files alike. So these moments go into the cache files like all others (Section 9.5).

**Run in M4d.** Kernels 16 to 20 pass criteria 2 and 3 on the grids they support for $k = 2$, $6$ and $10$ (items 1, 3 and 4), and the cases left to M4d ran.

- Kernels 16 to 20 run with the data $r e^{-r}$ (16, 17), $r^{l + 2} e^{-r^2}$ (18 with $l = 0$ and $2$, 19 with $l = 0$, $\kappa = 3$ and with $l = 1$, $\kappa = 1$) and $1$ (20). They run on the Log and Atomic grids of M4c, the Atomic grid from half a step, a Uniform grid on $[0, 2]$ and Sinh grids with $r_0 = 0.1$ over 3 in $t$ from $r = 0$ and from half a step, each on the grids it supports (Section 6.5). Kernel 17 runs with $\theta = \tfrac12$ (Section 13), and kernel 20's errors are divided by $\lvert \log h \rvert$ (Section 14). The observed orders near the start are $2.74$ to $3.33$ and $6.77$ to $7.92$ for $k = 2$ and $6$, near the end $2.15$ to $3.21$ and $5.97$ to $7.02$, and away from both $2.85$ to $3.36$ and $6.76$ to $7.69$. At $k = 10$ and $h = 1/32$ the errors are at most $9.5 \times 10^{-12}$ near the ends and $3.1 \times 10^{-13}$ away from them, and they are held to tolerances.
- Kernels 12 to 15 pass on the Uniform grid on $[0, 2]$ from $r = 0$ and from half a step and on the Atomic grid from half a step, with the zeros of the data declared (Section 6.5). The observed orders near the start are $2.13$ to $3.23$ and $5.95$ to $7.12$, near the end $1.77$ to $2.46$ and $5.79$ to $7.50$, and away from both $2.06$ to $2.71$ and $6.12$ to $6.87$. At $k = 10$ and $h = 1/32$ the errors are at most $6.6 \times 10^{-12}$ near the ends and $3.4 \times 10^{-13}$ away from them.
- Kernels 2 and 3 pass the tests of M4c on the Atomic grid from half a step and on Sinh grids with $r_0 = 0.01$ over $5.3$ in $t$ from $r = 0$ and from half a step. The observed orders near the start are $2.34$ to $3.08$ and $5.96$ to $7.00$, near the end $2.03$ to $2.25$ and $5.96$ to $6.14$, and away from both $2.03$ to $2.40$ and $6.02$ to $8.02$. With the outputs on nodes, the Lorentzian's are $1.27$ to $3.05$ and $5.23$ to $6.80$, lowest near the end, order $k - 1$ as criterion 3 allows. At $k = 10$ and $h = 1/16$ the errors are at most $7.5 \times 10^{-13}$ near the ends and $1.3 \times 10^{-14}$ away from them. On the Sinh grid with $r_0 = 0.1$ over 3 in $t$, the Lorentzian with the outputs on nodes needs finer steps near the far end: at $k = 6$ its order there is $3.90$ between $h = 1/8$ and $1/16$, and $4.96$ between $1/16$ and $1/32$. So these tests take the longer grid.
- On mapped grids the range ends keep the kinks of earlier sites and hold those beyond their summed range within 1 in $t$ (Section 9.1). Kernel 18 needs this for the zero $r^l$ at $r = 0$ of its inner piece: with $l = 2$ at $k = 6$ its errors near the start are $3.15$ to $3.30 \times 10^{-10}$ at $h = 1/32$ and $2.83$ to $2.93 \times 10^{-12}$ at $1/64$ on the Log grid and on the Atomic grids alike, orders $6.78$ to $6.82$. Range ends that held the kinks at every distance cost `cormack(3)` its order near the end of the Atomic grid at $k = 6$: $4.02$ between $h = 1/64$ and $1/128$.
- On Uniform grids the range ends keep the kinks of degree 2 and more whole (Section 9.1). Left in $u$, they cost `riemann_liouville(3)`, `(5)` and `(11)` $5 \times 10^{-8}$, $5 \times 10^{-6}$ and $10^{-2}$ of the result 6 steps from $r = 0$ on $[0, 2]$ with $h = 1/32$ at $k = 6$, `multipole(10)` $1.0$ at 3 steps, and `erdelyi_kober(11)` $10^{-2}$ 6 steps before the grid end. Kept, they cost $6 \times 10^{-10}$ to $2 \times 10^{-9}$ there, and `multipole(10)` $3 \times 10^{-11}$. A first plan then computes the moments of these kinks: `riemann_liouville` with $\nu = 3$ to $11$ takes 27 to 32 s, up from 3.4 to 6.2 s, and 36 to 44 s with $\nu = 2.5$ to $10.5$.
- `cormack(n)` with $n \ge 4$ behaves on the Atomic grid as on the Log grid: near the grid end its order approaches $k$ from below only at fine steps. For $n = 4$ at $k = 6$ the end orders are $4.74$ to $5.73$ on the Log grid between $h = 1/16$ and $1/128$, and $5.80$ with $\theta = 0$ and $5.85$ with $\theta = \tfrac12$ on the Atomic grid between $h = 1/128$ and $1/256$, where the errors reach $3.1$ and $5.7 \times 10^{-13}$. So it supports Atomic grids as it does Log grids. No test runs it, since planning at $h = 1/256$ takes 14 to 21 s. For $n \ge 2$ its pole at the grid start of Uniform grids passes with `cormack(3)` above.
- Kernels 12 to 15 do not pass criterion 3 near the far end of Sinh grids, from $r = 0$ and from half a step. At $k = 6$ their orders there are $4.6$ to $5.2$ on a grid with $r_0 = 0.1$ over 3 in $t$, also for Abel's kernel with $-y$ in its coefficient instead of declared ($3.91$ and $5.21$), and they scatter from $2.72$ to $8.94$ on a grid with $r_0 = 0.01$ over $5.3$ in $t$. At $k = 10$ and $h = 1/32$ the errors of `cormack(3)` there reach $2.0 \times 10^{-10}$. The cause is open, so these kernels do not support Sinh grids in v1.
- Kernel 20 supports Log grids only. On grids from $r = 0$ the planner raises, since its coefficient, which behaves like $r \log r$, evaluates to NaN at $r = 0$. From half a step it converges at order about 1 near the start: at $k = 6$ the errors there fall from $2.44 \times 10^{-4}$ to $3.08 \times 10^{-5}$ between $h = 1/8$ and $1/64$ on the Uniform grid from half a step.

**Run in M4f.** Parity passes on the grids of Section 7, and the case left to the milestone that builds parity ran.

- The Hilbert kernel and the Lorentzian with $a = 0.1$ run with the data $e^{-r^2}$ and $r e^{-r^2}$: on the full line of Uniform grids to $r = 6.5$ and of Sinh grids with $r_0 = 1$ over $2.5$ in $t$, from $r = 0$ and from half a step; and with the fold, together with the causal exponential, on Atomic grids with $r_0 = 1$ over 2 in $t$ from $r = 0$ and from half a step, a Log grid from $r_0 = 10^{-3}$ over 9 in $t$, and a grid with the map $\sinh$ over $2.5$ in $t$ from half a step. The Log grid leaves out $[-r_0, r_0]$, and so do the references.
- On the full line the errors at $h = 1/64$ are at most $8.9 \times 10^{-10}$, $6.6 \times 10^{-14}$ and $2.7 \times 10^{-14}$ for $k = 2$, $6$ and $10$, and those of the Hilbert kernel on Uniform grids at most $2.1 \times 10^{-15}$. The fold on the same grids reaches $3.4 \times 10^{-5}$ and $6.2 \times 10^{-11}$ at $k = 2$ and $6$, so these grids take the full line (Section 7).
- With the fold the observed orders between $h = 1/32$ and $1/64$, and $1/16$ and $1/32$ on the Log grid, are $1.94$ to $8.09$ for $k = 2$ and $5.99$ to $10.41$ for $k = 6$. At $k = 10$ the errors are at most $2.5 \times 10^{-13}$.
- On the full line the Hilbert kernel takes its principal value at $y = 0$ with nodes on both sides. With the data zero at both ends, as the form $\lvert r - R \rvert \lvert r + R \rvert$, its errors at $k = 6$ and $h = 1/16$ are $6.6 \times 10^{-8}$ and $1.2 \times 10^{-7}$ for even and odd data on the Uniform grid, and $5.6 \times 10^{-7}$ and $1.2 \times 10^{-6}$ on the Sinh grid, falling at order about 6.
- Kernels on $r > y$ only give the plan without parity, to the bit. Over the full line, Abel's kernel with openAbel's `shift=0.5` at $k = 6$ moves the first five outputs by $3.6 \times 10^{-11}$ from openAbel's, with errors against the exact transform of $2.3 \times 10^{-11}$ instead of $7.4 \times 10^{-11}$. Parity leaves these kernels as they are, so they keep openAbel's results there to $1.7 \times 10^{-13}$.
- At $n = 1001$ the FMM agrees with the dense backend to $3.3 \times 10^{-15}$, on the full line and with the fold. On Log grids the fold of a homogeneous kernel shares operators, as kernel 18 does for $l = 0$ to $2$ (Section 11).
- The case left to the milestone that builds parity, a complex site within reach of the mirror of a grid end, is the Lorentzian under the fold: near $r = 0$ its images $-y \pm \mathrm{i} a$ lie within reach of the grid start, and they pass with the orders above. On the full line $r = 0$ is no grid end.

**Run in M5a.** Mode $-2$ passes end to end with its limit row (item 8).

- On Uniform grids from 0 to 20 with the field of a hydrogen atom (Section 15), the largest errors against the closed form are $5.2 \times 10^{-6}$, $1.3 \times 10^{-7}$ and $2.5 \times 10^{-9}$ at $k = 6$, and $1.4 \times 10^{-8}$, $2.5 \times 10^{-11}$ and $3.4 \times 10^{-14}$ at $k = 10$, for steps of $1/8$, $1/16$ and $1/32$: orders $5.37$ and $5.68$, and $9.07$ and $9.52$, rising towards $k$. They lie at the first output past $y = 0$, next to the limit row, and openAbel's mode $-2$ has the same errors: the two differ by at most $1.1 \times 10^{-15}$. The limit row returns $H(0) = 2$ exactly.
- At $k = 10$ with steps of $1/16$ the plan needs 132 problems, 67 of which the package ships, and plans in 34 s at first use and in 1.1 s from the cache.

**Run in M5b.** The absorbers of item 9 pass end to end through `Conv`: the running integral of $f_0 + R f_1$, with $f_0$ of degree 5 and $f_1$ of degree 2, is exact at $k = 6$ to $2.3 \times 10^{-14}$ wherever one family lies, apart from $x^{1/2} \log x$ near a grid end (Section 9.4), and to $3.8 \times 10^{-13}$ with two on $n = 41$. Under parity it stays exact to $10^{-12}$ with a family on a node of the half line whose two images round apart on the full line (final review). Not run: mapped grids, the FMM, exponents near $-1$, two or more log powers, Atomic grids and complex points.

**Run in M5c.** The `Sampled` far field passes item 7 (above). A family of a `Sampled` kernel passes end to end through `Conv` where the absorbers resolve it: $\kappa = e^{-2x^2} (1 + x^2 \log \lvert x \rvert)$ with data $e^{-r} \cos r$ at $k = 6$ gains a factor of 3.4 to 10 on $n = 61$ and loses on $n = 31$ (Section 6.4). Not run: kernel families on the FMM, on Log grids and under parity, and two or more families of the kernel.

**Run in M5d.** Range ends leave far real points in $u$ past real reach, data points keep them at every distance (Section 9.1), and the plans keep their accuracy.

- Kernel 4 on $[0, 1]$ with 61 nodes, the data $\lvert r - \tfrac12 \rvert^{1/2}/(1 + r)$ and `eps` $= 10^{-6}$, where real reach is 12 steps: the data point lies 30 steps from the range ends, and the kink at $y$ keeps it at every distance, so the range ends keep it in both terms and the terms join there. Against mpmath the largest errors are $5.3 \times 10^{-11}$ at $\kappa = 2$ and $5.2 \times 10^{-8}$ at $\kappa = 10$, and $3.6 \times 10^{-11}$ and $5.7 \times 10^{-8}$ with every point held at every distance. For $\lvert r - y \rvert^{-1/2}$ with the same data the range ends leave $y$ in $u$ past real reach, and the largest error is $4.0 \times 10^{-8}$, against $5.0 \times 10^{-11}$ with $y$ held at every distance, below `eps` of $h \sum \lvert K D f \rvert$ as Section 9.1 bounds it.
- Kernel 20 on Log grids from $10^{-6}$ to $10^6$ with $h = 1/8$ and $1/16$: the terms reach 87 and 41 times `value` where the rule takes them one by one, below the limit of Section 13, and the errors are those with $y$ held at every distance (Section 6.5).
- Kernel 17 on Sinh grids from $r = 0$: a first plan computes the same 289 problems on 161 nodes, and 532 instead of 769 on 401 nodes (Section 6.5).
- The 20 kernel examples of Section 15 print the largest errors of M4j. Chain example 2, with the field of a hydrogen atom, plans the 132 problems of M5a and gives its errors and orders, and openAbel's mode $-2$ agrees to $1.1 \times 10^{-15}$: for kernels 12 to 15 the point $y$ ends the support $r > y$, a guard, so the range ends hold it at every distance.
- Not run: data points on mapped grids, under parity, on the FMM and next to complex points; and absorbers with points left in $u$.

**Run in M5e.** The split of `Sampled` kernels (Section 6.4) and chain example 1 pass end to end, and so does criterion 6.

- The kernel of M5c with the split misses by $1.2 \times 10^{-8}$ on $n = 61$ and by $1.0 \times 10^{-10}$ on $n = 121$, where the absorbers missed by $8.8 \times 10^{-6}$ and $1.6 \times 10^{-6}$ on $n = 61$ at $\theta = 0$ and $\tfrac12$. The members $\log \lvert x \rvert$ and $\lvert x \rvert^{1/2}$ converge at order 6 too (Section 6.4).
- Chain example 1 misses by $4.6 \times 10^{-9}$ on its grid, within the largest error of its plans on exact data, $1.7 \times 10^{-8}$ (Section 15). On a Uniform grid from 0 to 16 with steps of $1/32$, the median order that `estimate_error` shows for plan 3 is $6.58$ with both families declared, $1.96$ without the family of the kernel and $3.00$ without that of the data. Without the family of the kernel the coarse plans are not yet asymptotic: at $y = 1$ the errors are $1.0 \times 10^{-5}$, $-1.3 \times 10^{-5}$ and $-1.6 \times 10^{-6}$ at $h = 1/8$, $1/16$ and $1/32$, order 3 from $1/16$ on, on the dense backend and the FMM alike. On the full line $[-4, 4]$ the largest error of plan 3 is $6.0 \times 10^{-3}$, $5.4 \times 10^{-4}$ and $4.4 \times 10^{-5}$ at $h = 1/16$, $1/32$ and $1/64$ without the family of the kernel, and $3.0 \times 10^{-6}$ and $1.7 \times 10^{-8}$ at $1/16$ and $1/32$ with it.
- On the half line $[0, 4]$, with the family of the data at a range end, the errors fall more slowly (Section 6.4, Later), and the absorbers need the bound of $k + 2$ steps from $y$ (Section 9.4).
- Next to the data $r^{1/2} e^{-r} \cos r$, at $k = 15$, with three families and on 7 nodes, the kernel keeps the absorbers, and its errors are those of M5c (Section 6.4).
- Not run: two members.

## 19. After v1: quadrature on panels

v1 integrates samples on grids. The planned next step, v2, integrates data given as a function: a callable $f(r)$, or Chebyshev panels such as the result of an earlier plan. This section sketches v2 and lists what v1 keeps open for it. v2 gets its own spec. The reasoning is in notes Section 11.

**Why v1 stays on grids.** On samples, any rule integrates the kernel against an interpolant of the samples. Product integration on panels is then also a weighted sum of the samples, with weights fixed at plan time and an accuracy limited by the samples, as for the corrected trapezoidal rule. That rule has universal, cached weights, its error comes only from the sites, and each corrected site costs about $k$ multiply-adds per execute.

**What v2 adds.**

- **Panels.** Gauss-Legendre panels in $t$, on the maps of Section 7, adapted to the data and graded toward the points of its form. A chain can pass its results on as panels graded toward the meeting points (Section 8). This replaces the extra families on samples and their large weights.
- **Far field.** The FMM of Section 11 on the panel nodes, rebuilt when the panels change. Graded panels need trees of varying depth.
- **Near field.** Product integration near declared points: Gauss-Jacobi and log-weighted rules on panels that end at a point, and modified moments for points inside or near a panel (Helsing and Ojala 2008; Kolm and Rokhlin 2001). The weights are cached as in v1: one set per factor type and panel order at a panel end, and Chebyshev in a parameter (check P) for points inside or near a panel.
- **Kernels without full declarations.** An adaptive rule with extrapolation, as in QUADPACK, integrates the near field of each output to a tolerance.
- **Outputs** at arbitrary points.

**Early stopping.** For any split of the range into parts $P$,

$$
\sum_P \Bigl\lvert \int_P K f \,\mathrm{d}r \Bigr\rvert \le \int \lvert K f \rvert \,\mathrm{d}r .
$$

So $\varepsilon$ times the sum of the magnitudes of the parts already computed, starting with the FMM far field, is a safe absolute tolerance for the rest of an output's near field. The bound is tight where $K f$ keeps its sign on each part. Where the sign changes, it is too strict, which costs work but not accuracy. The saving is largest in tails, where the far field carries most of $\int \lvert K f \rvert$. Adaptive plans need $f$ at execute time, so their `execute` calls the kernel.

**What v1 keeps open.**

1. **Kernels and forms hold no grid**, and planning does not change them (Sections 6 and 8). `Sampled` kernels are the exception.
2. **Maps are objects.** A grid is a map plus a uniform layout, and `grid.map` serves other layouts (Section 7).
3. **The rule is a module.** `plan.py` checks, takes parity with `parity.py`, applies forms and maps points; `trapezoid.py` lists sites, builds $C$ and gives the points of $T$. v2 adds a panel rule beside it (Section 5).
4. **Backends take points.** A backend gets targets, sources with quadrature weights, the kernel in $t$, the declared curves and the layout, never a grid (Sections 10 and 11).
5. **The FMM tree is built on coordinates**, with separate source and target sets and boxes that may be empty. Its far field and near field apply separately (Section 11).
6. **Cache keys name the rule** and a format version (Section 9.5).
7. **`execute` takes arrays.** Other input raises `TypeError` (Section 12), so v2 can add functions and panels without changing what arrays mean.
8. **The accuracy goal** stays per output: $\varepsilon \sum_j \lvert K_{ij} f_j \rvert$, or $\varepsilon \int \lvert K f \rvert$ for functions (Section 1).

v2 adds arguments and input types, and no v1 argument changes its meaning. Tests guard items 1, 4 and 5: one kernel serves plans on two grids, and the FMM meets criterion 4 on non-uniform points (Section 14).

**First step of v2.** A check in the notes compares graded panels with the grid path on the first chain example of Section 15: the error per output, weight sizes, plan and execute times, and what early stopping saves.

## 20. References

- I. Navot, *An extension of the Euler-Maclaurin summation formula to functions with a branch singularity*, J. Math. and Phys. 40 (1961) 271-276. [doi:10.1002/sapm1961401271](https://onlinelibrary.wiley.com/doi/abs/10.1002/sapm1961401271)
- S. Kapur, V. Rokhlin, *High-order corrected trapezoidal quadrature rules for singular functions*, SIAM J. Numer. Anal. 34 (1997) 1331-1356. [doi:10.1137/S0036142995287847](https://dx.doi.org/10.1137/S0036142995287847)
- B. Wu, P.-G. Martinsson, *Zeta correction: a new approach to constructing corrected trapezoidal quadrature rules for singular integral operators*, Adv. Comput. Math. (2021). [doi:10.1007/s10444-021-09872-9](https://doi.org/10.1007/s10444-021-09872-9)
- B. Wu, *An extension of the Euler-Maclaurin summation formula to nearly singular functions*, [arXiv:2409.19192](https://arxiv.org/abs/2409.19192).
- W. Fong, E. Darve, *The black-box fast multipole method*, J. Comput. Phys. 228 (2009) 8712-8725.
- J. Tausch, *Fast Nyström methods for parabolic boundary integral equations*, in: Fast Boundary Element Methods in Engineering and Industrial Applications, Lecture Notes in Applied and Computational Mechanics 63, Springer (2012) 185-219. [doi:10.1007/978-3-642-25670-7_6](https://doi.org/10.1007/978-3-642-25670-7_6). The Chebyshev interpolation FMM that openAbel and the 2020 openConv adapted.
- J. Helsing, R. Ojala, *On the evaluation of layer potentials close to their sources*, J. Comput. Phys. 227 (2008) 2899-2921. [doi:10.1016/j.jcp.2007.11.024](https://doi.org/10.1016/j.jcp.2007.11.024). Product integration on panels near singular points.
- P. Kolm, V. Rokhlin, *Numerical quadratures for singular and hypersingular integrals*, Comput. Math. Appl. 41 (2001) 327-352. [doi:10.1016/S0898-1221(00)00277-7](https://doi.org/10.1016/S0898-1221%2800%2900277-7).
- R. Piessens, E. de Doncker-Kapenga, C. W. Überhuber, D. K. Kahaner, *QUADPACK: a subroutine package for automatic integration*, Springer (1983). [doi:10.1007/978-3-642-61786-7](https://doi.org/10.1007/978-3-642-61786-7).
- The 2020 openConv docs, `docs/convolutionMethods.rst` (in the git history after M1), on the FFT's loss of small values and the exponential shift.
