# M4a: Uniform Built-ins Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the built-ins 4, 7, 9, 10 and 11 of spec Section 6.5 on Uniform grids, the first part of milestone M4 (spec Section 17). Each meets criteria 2 and 3 for $k \in \{2, 6, 10\}$, and math item 1 passes near grid ends for these kernels.

**Architecture:** These kernels need four things that M3 left out: log factors at sites (kernel 9), principal values and logs next to other points (kernels 9 and 10 next to data points and grid ends), `value` (kernel 4) and kinks (kernel 4). Tasks 1 and 2 extend the weight engine, Tasks 3 to 6 add the kernels with the planner changes each needs, and Task 7 puts the measurements into the spec. By module:

- `weights/routes.py` and `weights/kinds.py`: logs and principal values next to other points (Task 1), and far logs in the rows (Task 2);
- `weights/problem.py`: a bare log is singular at its point (Task 1), the unit of a log and the log powers of a problem (Task 2), and the summed range (Task 6);
- `weights/tables.py`: the weights keyed by log powers (Task 2);
- `kernels/builtin.py` and `kernels/__init__.py`: the built-ins 7 and 9 (Task 3), 10 and 11 (Task 4), and 4 (Task 6);
- `kernels/terms.py`: a log below a positive power (Task 3), and `value` (Task 5);
- `trapezoid.py`: the weight sets (Task 2), log weights at sites (Task 3), the hint for principal values at grid ends (Task 4), `value` at merged sites and plain nodes (Task 5), and kinks (Task 6);
- `plan.py`: accepts kernels with `value` (Task 5).

**Tech Stack:** Python 3.14, NumPy, SciPy, mpmath (the weight engine, and the references in the tests), pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, Sections 3 (criteria 2 and 3), 4.1, 6.1, 6.2 (rules 3 and 5), 6.5, 9.1, 9.3, 10, 13, 14, 17 and 18 (item 1).

**Paths.** The repository is `/home/ohaas/phd/openConv`, and every command runs there. The code in this plan was run task by task, as written, in a scratch clone of master `fbef306` with Python 3.14.2 and the repository's pre-commit hooks installed. The Expected lines come from that run, and `ruff format --check`, `ruff check --no-fix` and `ty check src tests` passed after every task. Tests run throttled with `nice --adjustment=19 taskset -c 8-15,24-31`, because the machine is shared (a hook blocks `nice -n`). The timings in the Expected lines are throttled and were taken with other work on the machine, so they can differ by a factor of 2. The runs that must fail pass `--continue-on-collection-errors`, because some test files fail to import until the task adds a name. Without it, pytest stops after collecting and runs no test.

**Terms.**
- $g = Tf + Cf$: $T$ is the plain trapezoidal rule and $C$ the sparse corrections (spec Section 10). $T$ calls the kernel: `value` within the kernel's support where it is given, else the sum of the terms (`Kernel.by_terms`, from Task 5).
- A site is a place where $C$ corrects, with a local problem and weights on a stencil. Sites rank as kernel points (`KERNEL`), data points (`DATA`), kinks (`KINK`, from Task 6) and range ends (`END`), and are corrected in that order (Section 9.1). $W$ is the product of the factors that a site holds. $u$ is the smooth rest: the coefficient, the later sites, the far points and the map's slope.
- A kink is a factor $\lvert r - \sigma \rvert^{\alpha}$ with a positive integer $\alpha$ and no log: a polynomial on each side of its point (rule 5). A principal value is the odd factor with $\alpha = -1$. Its integral over both sides is a finite part.
- Log weights: the engine gives one weight set per tuple $p$ of log powers, in the order of `Problem.logged`. The planner adds $\prod_c \ell_c^{p_c}$ times set $p$, with $\ell_c = \log(h \lvert r - \sigma_c \rvert / \lvert t - \tau_c \rvert)$ at each node, which is $\log h$ on a Uniform grid.
- Rows in $1/n$: from 32 steps to the nearest far point on, the weights are interpolated in $x = 1/\text{gap}$ from rows at $x = i/1024$ (Section 9.3). There a far log takes the moved distance as its unit.
- An outside point is the point of a factor outside the range of the integral, such as the kink of an output past the grid end.
- A merged site is one site of the kernel for all its terms at a data point or range end, where their sites agree. Its $u$ takes the kernel as a whole. A plain node is a node that every term leaves to the plain rule with one share, strictly inside every support. There $C$ takes the kernel as a whole.
- The error measure of the tests: the error relative to the larger of $\lvert \text{exact} \rvert$ and $h \sum_j \lvert K_{ij} f_j \rvert$, divided by $\lvert \log h \rvert^{p}$ where the least regular site has $p$ log factors.

## Global Constraints

- Criterion 2 (Section 3): "**Order.** For every built-in kernel on every grid it supports, with smooth reference data, the observed order between $h$ and $h/2$, at the outputs a fixed distance from every meeting point (Section 8), is at most $0.3$ below the order the rule predicts for the least regular site ($k + 1 + \alpha$, with the error divided by $\lvert \log h \rvert^{p}$ at sites with $p$ log factors), until the data resolution or rounding limits it." Task 7 adds kernel 7 as an example of an order that approaches the prediction slowly (see Spec changes for review).
- Criterion 3 (Section 3): "**Uniform accuracy.** Near merging points, grid ends and declared points the accuracy is uniform in the number of steps $n$ to the meeting: the largest error over the outputs within a fixed distance of it has an observed order of at least $k - 0.3$ between $h$ and $h/2$ (check M), until the data resolution or rounding limits it."
- The built-ins (Section 6.5): "| 4 | `exponential(kappa)` | $e^{-\kappa \lvert y - r \rvert}$ | kink at $y$ | difference | `Uniform` | erfc |", "| 7 | `riesz(alpha)` | $\lvert y - r \rvert^{-\alpha}$, $0 < \alpha < 1$ | power at $y$ | difference | `Uniform` | ${}_1F_1$ |", "| 9 | `logarithmic()` | $\log \lvert y - r \rvert$ | log at $y$ | difference | `Uniform` | mpmath |", "| 10 | `hilbert()` | $\frac{1}{\pi (y - r)}$ | principal value at $y$ | difference | `Uniform` | Dawson |" and "| 11 | `finite_hilbert()` | $\frac{1}{\pi (y - r)}$ on $[-1, 1]$ | principal value at $y$, meets the ends | difference | `Uniform` | log formula |". The tests take the references of kernels 9 to 11 in exponential integrals, and Task 7 says so.
- Declarations (Section 6.5): "Kernel 4 is declared as a kink (rule 5): `value` gives the kernel, and the term $-\sinh(\kappa (r - y))/(r - y)$ times `power(1, at=y)` carries the kink, which gives order $k + 2$; as two pieces it would give $k + 1$." "Kernels 7, 9, 10, 17 and 20 are declared by their factor at $y$". Task 6 measures that grid ends give $k + 1$ at every output, and Task 7 says so.
- `value` (Section 6.1): "**`value`.** An optional vectorized callable that gives the full kernel. $T$ sums `value` when it is given, and the terms otherwise."
- Rules 3 and 5 (Section 6.2): "3. **Terms near the points.** The terms add up to the kernel near every declared point. When they hold only near the points, pass `value`." "5. **Kinks.** A declared kink is a factor with $\alpha = 1$, when the kernel splits into smooth parts: $e^{-\kappa \lvert x \rvert} = \cosh(\kappa x) - \lvert x \rvert \sinh(\kappa x)/x$."
- Weights (Section 9.1): "The engine returns the weights: one set per power of $\log h$, and for mixed weights the $e_j$ of Section 4.3." "**Ordered sites.** Sites within reach of each other are corrected in order: kernel points first, then data points, then grid ends and support boundaries. Points that coincide are one site, with their exponents added." Task 2 extends the first to tuples of powers, and Task 6 puts kinks after data points.
- Errors (Section 13): "`Conv` raises at plan time (`ValueError`, or `NotImplementedError` for cases outside v1), with a message that says what to change." It checks "terms against `value`, near each declared point;" and "a non-finite `value` away from the declared points, with the message naming the $(y, r)$ where it happened;". "**Divergent outputs.** An example is the inverse Abel kernel at $y = 0$ with $\theta = 0$, where the message suggests `output_shift=0.5`. The message suggests another shift only where a shift helps: where points that converge alone meet at the output."
- Tests (Section 14): "tolerances are 5 times the measured error, rounded up to a power of ten. Errors are measured per output, relative to the output, or to $\sum_j \lvert K_{ij} f_j \rvert$ where the integrand changes sign. So the tails are tested too." "Uniform accuracy (criterion 3) is tested as the largest error over the outputs within a fixed distance of each meeting point, at two step sizes."
- M4 (Section 17): "| M4 | Catalogue | the other built-ins, `Fitted`, parity, the remaining errors and warnings, `summary`, `estimate_error`, ... | criteria 2 and 3 for every built-in on every grid it supports |". M4a is its first part (see Spec changes for review).
- Item 1 (Section 18): "| 1 | Two-sided points inside the interval: one local problem with both sides and a shared stencil | 4, 7, 9, 10, 17 to 20 | observed order and uniform accuracy against the references | that kernel leaves v1 |", and under Not run: "Uniform accuracy near grid ends for kernels 4, 7, 9, 10 and 17 to 20 (item 1), since check K ran the outputs $y = 0.3$ and $1.7$ only (M4)." M4a runs it for kernels 4, 7, 9, 10 and 11.
- Scope: what lies beyond M4a still raises `NotImplementedError` naming its milestone: complex points within reach and parity (M4); outside points on summed sides other than kinks, and kinks within stencils (M4); extra families of the data and limit rows (M5); the FFT backend (M6).
- Tooling (M1): ruff selects ALL except COM812, CPY, D, E501, EM and TRY003, with line length 120; tests also ignore ANN, INP001, PLR2004, PT011 and S101. CI runs `ruff check --no-fix`, `ruff format --check` and `ty check src tests`. pytest runs with `-m 'not slow' --strict-markers`, and the slow workflow with `-m ""`. Commits run the pre-commit hooks of M1, among them add-trailing-comma and ruff format. The code in this plan is already in the form they leave, so a hook that changes a file points to a slip in copying it. The project supports Python 3.14 only.
- Git: the branch `m4a-built-ins` from an up-to-date master, with one commit per task and no attribution lines in commit messages. Prose and comments use no en or em dashes. Docstrings have at most 3 non-blank lines (a hook enforces it).

## Review Focus

1. **Terms that cancel.** For kernel 4 at large $\kappa$, $\cosh$ and $\sinh$ grow like $e^{\kappa \lvert r - y \rvert}$ and cancel to $e^{-\kappa \lvert r - y \rvert}$. The rule must take `value` away from the kink, or the result loses every digit. Pinned in Task 6, Step 1 (`test_exponential_keeps_its_digits_where_its_terms_cancel`) and Task 5, Step 1 (`test_value_is_the_kernel_that_the_rule_sums`).
2. **`value` where the supports of the terms meet at $r = y$, and a `value` that disagrees with its terms.** At $r = y$ each term counts from its own side, so `value` can take either side there. Elsewhere a `value` that the terms do not add up to must raise a `ValueError` that names the $(y, r)$. Pinned in Task 5, Step 1 (`test_value_can_take_either_side_where_the_supports_of_the_terms_meet`, and the `[value]` case of `test_conv_rejects`).
3. **A `value` that returns complex or non-finite values.** It must raise, never drop the imaginary part or sum infinities. Pinned in Task 5, Step 1 (`test_value_must_return_real_values`, and the `[value-not-finite]` case of `test_conv_rejects`).
4. **A principal value at a grid end with $\theta = 0$.** The output on the end diverges, since a principal value needs both sides of its point. The message must say so and suggest `output_shift=0.5`. Pinned in Task 4, Step 1 (the `[principal-value-at-an-end]` case of `test_conv_rejects`).
5. **Kinks outside the range, within a stencil, or on a data point.** A kink past the grid end goes into $u$. A kink within a stencil raises `NotImplementedError` naming M4, and never gives silent errors. A data point on the kink ranks with it, and the output there keeps its accuracy. Pinned in Task 6, Step 1 (`test_kink_past_the_grid_end_goes_into_u`, the `[kink-in-a-data-stencil]` and `[kink-in-a-range-end-stencil]` cases of `test_planner_rejects`, and `test_exponential_meets_a_data_point_at_the_output`).

## Spec changes for review

Task 7 puts these changes into the spec, as blocks you can read there. Each follows from a measurement in this plan's scratch run. The first four need your decision.

1. **The steps where the criteria hold.** For kernel 7 with $\alpha = \tfrac12$, $\theta = \tfrac12$ and $k = 6$, the order at the distance $0.5$ from the grid end is $6.07$ between $h = 1/16$ and $1/32$, and $6.20$ between $1/32$ and $1/64$, against the predicted $6.5$. The end's error term, of order $k + 1$, is not yet small against the power's and partly cancels it. On a line with no grid end near, the order is $6.50$ at every step. So the tests take $h = 1/8$, where the far order is $6.99$. For kernels 10 and 11 at $k = 10$, the errors at the fine step are about $5 \times 10^{-15}$, and the end orders scatter from $9.67$ to $10.08$ over nearby steps, so the tests take $h = 1/7$. Criterion 2 gains kernel 7 as its example, and Section 14 the steps. **I recommend** accepting this. The alternative is to measure "far" farther from the ends, on longer grids.
2. **Rule 3 at grid ends and data points.** Grid ends and data points hold the kernel's points at every distance, so they take the terms one by one on their stencils, and the planner checks the terms against `value` there. A series that serves only near $y$, such as kernel 20's, fails that check far from $y$. **I recommend** that M4, with kernel 20, lets these sites leave far points in $u$ and take `value`, and that rule 3 says so meanwhile. The alternative is to require terms that add up to `value` on the whole range.
3. **Outside points on summed sides other than kinks, and kinks within stencils,** raise `NotImplementedError` (M4). No built-in of M4a reaches them: the kink of kernel 4 past the grid end lies off every stencil. **I recommend** deferring them within M4. The alternative is a task in M4a.
4. **M4 in several plans, M4a first** (the sentence of Section 17, and the M4 row). **I recommend** these next plans:
   - M4b: complex points (per-site moments, kernel 2's digamma forms, kernel 3's Legendre series);
   - M4c: the built-ins 16 to 20, kernels 12 to 16 on Atomic grids, and `Fitted`, with the decision of item 2 (kernel 20);
   - M4d: parity;
   - M4e: FMM rates that grow with the distance, and the minor findings of M3;
   - M4f: the rows in $1/n$ for all sites at once, and the shipped tables;
   - M4g: `summary`, `estimate_error`, the warnings, one example per kernel, and the slow matrix job;
   - item 3 where a built-in needs it.

   The alternative is one plan for the rest of M4.
5. **Descriptive changes:**
   - 4.1: the weights per tuple of log powers, and the slope of the map in the log of a point;
   - 6.1: `value`;
   - 6.2: rule 5 (every positive integer power without log is a kink);
   - 6.5: kernel 4's declaration, with $1.4 \times 10^{-7}$ against $0.31$ from the terms alone; kernel 11 as kernel 10 on $[-1, 1]$; the references in exponential integrals;
   - 9.1: the rank of kinks, kinks at grid ends, and outside points on summed sides;
   - 9.3: the unit of a far log in the rows;
   - 10: kinks in $u$, merged sites, the slope in $d_\ell$, plain nodes, and the support where `value` is given;
   - 13: the checks of `value`, and the hint for a principal value at a grid end;
   - 14: the error measure and the steps;
   - 18: item 1 run for kernels 4, 7, 9, 10 and 11, with kernel 4's orders $4.00$ and $7.91$ to $8.00$ at its kink.

---

### Task 1: Logs and principal values next to other points

**Files:**
- Modify: `src/openconv/weights/kinds.py`, `src/openconv/weights/problem.py`, `src/openconv/weights/routes.py`
- Test: `tests/weights/test_cache.py`, `tests/weights/test_later.py`, `tests/weights/test_routes.py`
- Add to git: `docs/superpowers/plans/2026-10-01-m4a-uniform-built-ins.md`

**Interfaces:**
- Consumes, from M2b: `Factor(alpha, at=0, logs=0, *, odd=False)` with `trivial` and `singular`; `Earlier(factor, sides, stencil, k=0)`; `Problem(factor=None, theta=0, sides=(1, -1), earlier=(), outside=())`; in `openconv.weights.routes`, `CTX`, `num(x)`, `hurwitz(s, a, logs)`, `COUNT` ($20$), `SERIES_TERMS` ($200$), `value`, `series` and `side`; in `openconv.weights.kinds`, `later`, `integral` and `half`.
- Produces, in `openconv.weights.routes`:
  - `value(factors, x) -> Mp`: the product of the factors at `x`, with their logs. It is 0 at the point of a factor with a positive exponent, and raises `ValueError` "a node at {x} lies on a point with exponent {alpha}, where the weight is infinite" at the point of a singular factor.
  - `product(a, b) -> list[Mp]`: the first `SERIES_TERMS` coefficients of the product of two power series. `expansion(f: Factor, d: Fraction) -> list[Mp]`: the Taylor coefficients in $x$ of $(x + d)^{\alpha} (\log(x + d))^{\text{logs}} / d^{\alpha}$, for $d > 0$.
  - `series(own, far, a, sgn)` takes the logs of the far factors and its own, through `hurwitz(-alpha - i - r, a, own.logs)`.
  - `abel_plana(g, a, alpha, logs=0) -> Mp`: `g` is the smooth part, without $x^{\alpha} (\log x)^{\text{logs}}$. At $\alpha = -1$ it is the finite part.
  - `side` takes logs and principal values next to other points.
- Produces, in `openconv.weights.kinds`: `later` takes principal values and logs. `integral` takes Beta functions only where the ends hold no logs and no principal value, and `half` from each end otherwise. `half(factors, end, s, length)` gives the finite part at a principal value.
- Produces, in `openconv.weights.problem`: `Factor.singular` is true also for a log without a power ($\alpha = 0$ and `logs > 0`).

**Decisions.**
- Kernels 9 and 10 put a log and a principal value at $y$. Next to a data point or a grid end, the site there holds them as earlier sites or outside points, and the site at $y$ is next to another point. So the engine now takes logs and principal values next to other points, and at later sites.
- `abel_plana` adds the power and the logs itself, so `g` is smooth at 0. At $\alpha = -1$ its finite part drops the powers of $\log \varepsilon$, as the Stieltjes constants in `hurwitz` do, so the two routes agree where the series takes over.
- `value` is 0 at the point of a factor with a positive exponent, also with logs, and a bare log is singular at its point.
- The test of a log data point starts at 128 steps. The log's own term $h^{k+1} \log h$ fades slowly: from 32 steps the orders are $5.21$, $6.12$ and $6.31$, against the predicted $6.5$.
- `test_prefetch_keeps_what_it_found_before_a_failure` needs a problem that fails. A principal value next to another point no longer fails, so the test takes a stencil of 21 nodes, which `COUNT` moments cannot serve ("k must lie in 1..20"). It passes before and after this task.

- [ ] **Step 1: Check the starting state and create the branch**

Run:
```bash
cd /home/ohaas/phd/openConv
git switch master && git pull --ff-only
git status --short --branch
git log --oneline -1
```
Expected: `Already on 'master'`, `Your branch is up to date with 'origin/master'.` and `Already up to date.` (or a fast-forward over Dependabot merges); then `## master...origin/master` and `?? docs/superpowers/plans/2026-10-01-m4a-uniform-built-ins.md` only; then the last commit `fbef306 docs(spec): note left-out pairs in dropped pairs and the memory of planning` or a later Dependabot merge. If anything else shows up, stop and ask the user.

Run: `git switch -c m4a-built-ins`
Expected: `Switched to a new branch 'm4a-built-ins'`

- [ ] **Step 2: Commit the plan**

Run:
```bash
git add docs/superpowers/plans/2026-10-01-m4a-uniform-built-ins.md
git commit -q -m "docs: add the M4a plan (Uniform built-ins)"
git log --oneline -1
```
Expected: the new commit `docs: add the M4a plan (Uniform built-ins)`.

- [ ] **Step 3: Write the failing tests**

In `tests/weights/test_cache.py`, replace:
```python
    bad = Problem(Factor(-1, odd=True), earlier=(Earlier(Factor(Fraction(-1, 2), -10), (1, -1), range(-2, 4)),))
    with pytest.raises(NotImplementedError):  # a principal value next to another point arrives in M4
```
with:
```python
    wide = Earlier(Factor(Fraction(-1, 2), -30), (1, -1), range(-10, 11))  # 21 nodes, but COUNT moments
    bad = Problem(Factor(Fraction(-1, 2)), earlier=(wide,))
    with pytest.raises(ValueError, match=r"k must lie in 1\.\.20"):
```

In `tests/weights/test_later.py`, replace:
```python
def test_later_site_with_a_principal_value_is_not_implemented():
    earlier = (Earlier(Factor(-HALF, -10), (1, -1), s_plus(K)),)
    with pytest.raises(NotImplementedError):
        compute(Problem(Factor(-1, odd=True), 0, (1, -1), earlier=earlier))
```
with:
```python
def principal_value(gap):
    """The principal value 1 / (r - c) at a later site, gap steps right of the kernel point |xi|^(-1/2)."""
    return Problem(
        Factor(-1, odd=True),
        0,
        (1, -1),
        earlier=(Earlier(Factor(-HALF, -gap), (1, -1), y_stencil(gap, -1)),),
    )


def hilbert_data_error(gap, h):
    """PV int |y - r|^(-1/2) e^(-r^2) / (r - c) dr with c = 1/2 and y = c - gap h: relative error of the rule."""
    c = CTX.mpf(1) / 2
    y = c - gap * h

    def u(x):
        return CTX.exp(-((c + x * h) ** 2))

    def g(r):
        return abs(y - r) ** -HALF * CTX.exp(-(r**2))

    span = int(12 / h)
    t = CTX.fsum(u(x) / x / CTX.sqrt(abs(x + gap)) for x in range(-span, span) if x not in (0, -gap))
    sty = y_stencil(gap, -1)
    dy = solve(moments(Problem(Factor(-HALF))), sty, 0)
    dc = solve(moments(principal_value(gap)), s_plus(K), 0)
    corrections = CTX.fsum(d * u(j - gap) / (j - gap) for d, j in zip(dy, sty, strict=True))
    corrections += CTX.fsum(d * u(j) for d, j in zip(dc, s_plus(K), strict=True))
    rule = h**-HALF * (t + corrections)
    d = (c - y) / 2  # the principal value pairs r = c - s and c + s
    exact = CTX.quad(lambda r: g(r) / (r - c), [-CTX.inf, y, c - d]) + CTX.quad(
        lambda r: g(r) / (r - c),
        [c + d, CTX.inf],
    )
    exact += CTX.quad(lambda s: (g(c + s) - g(c - s)) / s, [0, d])
    return abs(rule / exact - 1)


def test_later_principal_value_reaches_its_order():
    """A principal value after a kernel point, its finite parts from both sides adding up: order k + 1 + alpha = k."""
    prefetch([principal_value(6), principal_value(12)])
    errors = [hilbert_data_error(gap, CTX.mpf(1) / steps) for gap, steps in ((6, 64), (12, 128))]
    assert order(*errors) >= K - 0.3


def log_point(gap, logs=1):
    """The data point log|xi|, or 1 for logs=0, gap steps right of the kernel point |xi|^(-1/2)."""
    return Problem(
        Factor(0, logs=logs),
        0,
        (1, -1),
        earlier=(Earlier(Factor(-HALF, -gap), (1, -1), y_stencil(gap, -1)),),
    )


def log_data_error(gap, h):
    """int |y - r|^(-1/2) log|r - c| e^(-r^2) dr with c = 1/2 and y = c - gap h: relative error of the rule.

    In steps from c, log|r - c| = log|xi| + log h: the site at c takes the weights of both parts.
    """
    c = CTX.mpf(1) / 2
    y = c - gap * h
    lh = CTX.log(h)

    def u(x):
        return CTX.exp(-((c + x * h) ** 2))

    span = int(12 / h)
    t = CTX.fsum(
        (CTX.log(abs(x)) + lh) * u(x) / CTX.sqrt(abs(x + gap)) for x in range(-span, span) if x not in (0, -gap)
    )
    sty = y_stencil(gap, -1)
    dy = solve(moments(Problem(Factor(-HALF))), sty, 0)
    d1, d0 = (solve(moments(log_point(gap, logs)), s_plus(K), 0) for logs in (1, 0))
    corrections = CTX.fsum(d * (CTX.log(abs(j - gap)) + lh) * u(j - gap) for d, j in zip(dy, sty, strict=True))
    corrections += CTX.fsum((a + lh * b) * u(j) for a, b, j in zip(d1, d0, s_plus(K), strict=True))
    rule = h**HALF * (t + corrections)
    exact = CTX.quad(lambda r: abs(y - r) ** -HALF * CTX.log(abs(r - c)) * CTX.exp(-(r**2)), [-CTX.inf, y, c, CTX.inf])
    return abs(rule / exact - 1)


def test_log_data_point_reaches_the_order_of_the_kernel_point():
    """The log's own term h^(k + 1) log h fades slowly (orders 5.2, 6.1, 6.3 from 32 steps): the test starts at 128."""
    prefetch([log_point(gap, logs) for gap in (12, 24) for logs in (1, 0)])
    errors = [log_data_error(gap, CTX.mpf(1) / steps) for gap, steps in ((12, 128), (24, 256))]
    assert order(*errors) >= K + HALF - 0.3
```

In `tests/weights/test_routes.py`, replace:
```python
    "end": lambda g, t: Problem(Factor(0), t, (-1,), earlier=(Earlier(Factor(-HALF, -g), (1,), s_plus(6)),)),
}
```
with:
```python
    "end": lambda g, t: Problem(Factor(0), t, (-1,), earlier=(Earlier(Factor(-HALF, -g), (1,), s_plus(6)),)),
    "logs": lambda g, t: Problem(Factor(-HALF, logs=1), t, (1,), outside=(Factor(-HALF, -g, logs=2),)),
    "principal value": lambda g, t: Problem(
        Factor(-1, odd=True),
        t,
        (1, -1),
        earlier=(Earlier(Factor(-HALF, -g), (1, -1), s_plus(6)),),
    ),
}
```

In `tests/weights/test_routes.py`, replace:
```python
    plana = [abel_plana(lambda x, m=m: x ** (al + m), a, alpha) for m in range(COUNT)]
```
with:
```python
    plana = [abel_plana(lambda x, m=m: x**m, a, alpha) for m in range(COUNT)]
```

In `tests/weights/test_routes.py`, replace:
```python
    both(("lin", HALF), ("end", 0), ("lin", 0), ("plain", 0), ("plain", HALF), ("y2", 0), ("y2", HALF), ("end", HALF)),
```
with:
```python
    [
        *both(("lin", HALF), ("end", 0), ("lin", 0), ("plain", 0), ("plain", HALF), ("y2", 0), ("y2", HALF)),
        *both(("logs", HALF), ("principal value", 0), ("end", HALF), ("logs", 0), ("principal value", HALF)),
    ],
```

In `tests/weights/test_routes.py`, replace:
```python
    assert worst(series, compute(problem)) < 1e-36


SAMPLES = {
```
with:
```python
    assert worst(series, compute(problem)) < 1e-36


def test_value_holds_the_logs():
    """W at a node: the power times its logs, 0 on a point with a positive exponent, refused on a bare log."""
    assert routes.value([Factor(HALF, logs=2)], num(4)) == 2 * CTX.log(4) ** 2
    assert routes.value([Factor(HALF, logs=2)], CTX.zero) == 0
    with pytest.raises(ValueError, match="lies on a point with exponent 0, where the weight is infinite"):
        routes.value([Factor(0, logs=1)], CTX.zero)


SAMPLES = {
```

- [ ] **Step 4: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --continue-on-collection-errors tests/weights/test_cache.py tests/weights/test_later.py tests/weights/test_routes.py`
Expected: `7 failed, 30 passed, 16 deselected`:
- `test_later_principal_value_reaches_its_order`, `test_log_data_point_reaches_the_order_of_the_kernel_point` and `test_series_matches_abel_plana_where_it_takes_over[principal value-0]` fail with `NotImplementedError: principal values and log factors at later sites arrive in M4`;
- `test_series_matches_abel_plana_where_it_takes_over[logs-theta7]` fails with `NotImplementedError: log factors next to other points arrive in M4`;
- `test_abel_plana_matches_hurwitz[alpha0-theta0]` and `[alpha1-theta1]` fail with `assert mpf('1.47547...') < 1e-38` and `assert mpf('1.47513...') < 1e-38`;
- `test_value_holds_the_logs` fails with `assert mpf('2.0') == (2 * (mpf('1.38629...') ** 2))`.

- [ ] **Step 5: Take logs and principal values next to other points**

In `src/openconv/weights/kinds.py`, delete these lines:
```python
    if any(f.alpha <= -1 for f in sites.values()) or any(f.logs for f in factors):
        raise NotImplementedError("principal values and log factors at later sites arrive in M4")
```

In `src/openconv/weights/kinds.py`, replace:
```python
    """int_b0^b1 W xi^m: Beta functions if only the ends hold factors, else tanh-sinh from each end to the middle."""
    ends = [next((f for f in factors if f.at == b), Factor(0, b)) for b in (b0, b1)]
    if all(f.at in (b0, b1) for f in factors):
```
with:
```python
    """int_b0^b1 W xi^m: Beta functions if only the ends hold factors, without logs or principal values, else
    tanh-sinh from each end to the middle."""
    ends = [next((f for f in factors if f.at == b), Factor(0, b)) for b in (b0, b1)]
    if all(f.at in (b0, b1) for f in factors) and not any(f.logs or f.alpha == -1 for f in ends):
```

In `src/openconv/weights/kinds.py`, replace:
```python
    """int W xi^m over length steps from the end's point in direction s, with xi = at + s v^q so the end is smooth."""
    q = 1 / (1 + min(num(end.alpha), 0))
    others = [f for f in factors if f.at != end.at]
    sgn, e, a = -1 if end.odd and s < 0 else 1, num(end.at), num(end.alpha)

    def f(v: Mp, m: int) -> Mp:
        x = e + s * v**q
        return q * v ** (q * (1 + a) - 1) * value(others, x) * x**m

    return [sgn * CTX.quad(lambda v, m=m: f(v, m), [0, num(length) ** (1 / q)]) for m in range(COUNT)]
```
with:
```python
    """int W xi^m over length steps from the end's point in direction s, with xi = at + s v^q so the end is smooth.

    At a principal value it is the finite part, which drops the powers of log eps as side() does.
    """
    others = [f for f in factors if f.at != end.at]
    sgn, e, a, logs, ln = -1 if end.odd and s < 0 else 1, num(end.at), num(end.alpha), end.logs, num(length)
    if end.alpha == -1:

        def g(v: Mp, m: int) -> Mp:
            x = e + s * v
            return value(others, x) * x**m

        out = []
        for m in range(COUNT):
            g0 = g(CTX.zero, m)
            head = g0 * CTX.log(ln) ** (logs + 1) / (logs + 1)
            rest = CTX.quad(lambda v, m=m, g0=g0: (CTX.log(v) ** logs if logs else 1) * (g(v, m) - g0) / v, [0, ln])
            out.append(sgn * (head + rest))
        return out
    q = 1 / (1 + min(a, 0))

    def f(v: Mp, m: int) -> Mp:
        x = e + s * v**q
        w = q * v ** (q * (1 + a) - 1) * value(others, x) * x**m
        return w * (q * CTX.log(v)) ** logs if logs else w

    return [sgn * CTX.quad(lambda v, m=m: f(v, m), [0, ln ** (1 / q)]) for m in range(COUNT)]
```

In `src/openconv/weights/problem.py`, replace:
```python
        """No finite value at its point: a negative exponent, or a jump."""
        return self.alpha < 0 or (self.alpha == 0 and self.odd)
```
with:
```python
        """No finite value at its point: a negative exponent, a jump or a log without a power that cancels it."""
        return self.alpha < 0 or (self.alpha == 0 and (self.odd or self.logs > 0))
```

In `src/openconv/weights/routes.py`, replace:
```python
    """The product of the factors at x, without their logs."""
    v = CTX.one
    for f in factors:
        d = x - num(f.at)
        if d == 0 and f.singular:
            raise ValueError(f"a node at {x} lies on a point with exponent {f.alpha}, where the weight is infinite")
        v *= abs(d) ** num(f.alpha) * (CTX.sign(d) if f.odd else 1)
```
with:
```python
    """The product of the factors at x, with their logs; a factor with a positive exponent is 0 at its point."""
    v = CTX.one
    for f in factors:
        d = x - num(f.at)
        if d == 0:
            if f.singular:
                raise ValueError(f"a node at {x} lies on a point with exponent {f.alpha}, where the weight is infinite")
            if f.alpha > 0:
                return CTX.zero
            continue
        v *= abs(d) ** num(f.alpha) * (CTX.sign(d) if f.odd else 1)
        if f.logs:
            v *= CTX.log(abs(d)) ** f.logs
```

In `src/openconv/weights/routes.py`, replace:
```python
def series(own: Factor, far: Sequence[tuple[Fraction, Factor]], a: Fraction, sgn: int) -> list[Mp]:
    """T_l, l < COUNT, of sgn x^alpha prod (x + d)^alpha_d x^l from the Taylor series of the far factors at x = 0."""
    c = [CTX.one] + [CTX.zero] * (SERIES_TERMS - 1)
    scale = CTX.one
    for d, f in far:
        dd, al = num(d), num(f.alpha)
        b = [CTX.binomial(al, r) / dd**r for r in range(SERIES_TERMS)]
        c = [CTX.fsum(c[i] * b[r - i] for i in range(r + 1)) for r in range(SERIES_TERMS)]
        scale *= dd**al
```
with:
```python
def product(a: Sequence[Mp], b: Sequence[Mp]) -> list[Mp]:
    """The first SERIES_TERMS coefficients of the product of two power series."""
    return [CTX.fsum(a[i] * b[r - i] for i in range(r + 1)) for r in range(SERIES_TERMS)]


def expansion(f: Factor, d: Fraction) -> list[Mp]:
    """The Taylor coefficients in x of (x + d)^alpha (log(x + d))^logs / d^alpha, d > 0."""
    dd, al = num(d), num(f.alpha)
    c = [CTX.binomial(al, r) for r in range(SERIES_TERMS)]
    if f.logs:
        log = [CTX.log(dd)] + [CTX.mpf((-1) ** (r + 1)) / r for r in range(1, SERIES_TERMS)]
        for _ in range(f.logs):
            c = product(c, log)
    return [x / dd**r for r, x in enumerate(c)]


def series(own: Factor, far: Sequence[tuple[Fraction, Factor]], a: Fraction, sgn: int) -> list[Mp]:
    """T_l, l < COUNT, of sgn x^alpha (log x)^logs prod F_d(x) x^l from the Taylor series of the far factors at 0."""
    c = [CTX.one] + [CTX.zero] * (SERIES_TERMS - 1)
    scale = CTX.one
    for d, f in far:
        c = product(c, expansion(f, d))
        scale *= num(d) ** num(f.alpha)
```

In `src/openconv/weights/routes.py`, replace:
```python
            zeta[i + r] = CTX.zeta(-al - i - r, aa)
```
with:
```python
            zeta[i + r] = hurwitz(-al - i - r, aa, own.logs)
```

In `src/openconv/weights/routes.py`, replace:
```python
def abel_plana(f: Callable[[Mp], Mp], a: Fraction, alpha: Fraction) -> Mp:
    """reg[sum_{i >= 0} f(a + i) - int_0^inf f] for f analytic for Re x >= a and f ~ x^alpha at 0.

    The head integral substitutes x = v^q, q = 1/(1 + alpha), since tanh-sinh keeps few digits on x^alpha.
    """
    aa, q = num(a), 1 / (1 + num(alpha))
    head = CTX.quad(lambda v: f(v**q) * q * v ** (q - 1), [0, aa ** (1 / q)])
```
with:
```python
def abel_plana(g: Callable[[Mp], Mp], a: Fraction, alpha: Fraction, logs: int = 0) -> Mp:
    """reg[sum_{i >= 0} f(a + i) - int_0^inf f] for f = x^alpha (log x)^logs g, g analytic for Re x >= 0.

    The head integral substitutes x = v^q, q = 1/(1 + alpha), since tanh-sinh keeps few digits on x^alpha. At
    alpha = -1 it is the finite part, which drops the powers of log eps as the Stieltjes constants do.
    """
    aa, al = num(a), num(alpha)

    def f(x: Mp) -> Mp:
        return x**al * (CTX.log(x) ** logs if logs else 1) * g(x)

    if alpha == -1:
        g0 = g(CTX.zero)
        head = g0 * CTX.log(aa) ** (logs + 1) / (logs + 1)
        head += CTX.quad(lambda x: (CTX.log(x) ** logs if logs else 1) * (g(x) - g0) / x, [0, aa])
    else:
        q = 1 / (1 + al)
        head = CTX.quad(lambda v: q * ((q * CTX.log(v)) ** logs if logs else 1) * g(v**q), [0, aa ** (1 / q)])
```

In `src/openconv/weights/routes.py`, delete these lines:
```python
    if any(f.logs for _, f in far) or (far and own.logs):
        raise NotImplementedError("log factors next to other points arrive in M4")
```

In `src/openconv/weights/routes.py`, replace:
```python
    if own.alpha <= -1:
        raise NotImplementedError("principal values next to other points arrive in M4")
    o, al = num(origin), num(own.alpha)
    powers = [(num(d), num(f.alpha)) for d, f in far]

    def w(x: Mp) -> Mp:
        v = sgn * x**al
        for d, e in powers:
            v *= (x + d) ** e
        return v

    return [abel_plana(lambda x, m=m: w(x) * (o + s * x) ** m, a, own.alpha) for m in range(COUNT)]
```
with:
```python
    o = num(origin)
    parts = [(num(d), num(f.alpha), f.logs) for d, f in far]

    def g(x: Mp) -> Mp:
        v = CTX.mpf(sgn)
        for d, e, logs in parts:
            v *= (x + d) ** e
            if logs:
                v *= CTX.log(x + d) ** logs
        return v

    return [abel_plana(lambda x, m=m: g(x) * (o + s * x) ** m, a, own.alpha, own.logs) for m in range(COUNT)]
```

- [ ] **Step 6: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_cache.py tests/weights/test_later.py tests/weights/test_routes.py`
Expected: `37 passed, 16 deselected`, in about 68 s.

- [ ] **Step 7: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `785 passed, 44 deselected`, in about 202 s.

- [ ] **Step 8: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/weights/kinds.py src/openconv/weights/problem.py src/openconv/weights/routes.py tests/weights/test_cache.py tests/weights/test_later.py tests/weights/test_routes.py
git commit -q -m "feat(weights): logs and principal values next to other points"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 2: Far logs in the rows and weights keyed by log powers

**Files:**
- Modify: `src/openconv/trapezoid.py`, `src/openconv/weights/problem.py`, `src/openconv/weights/routes.py`, `src/openconv/weights/tables.py`
- Test: `tests/weights/test_orders.py`, `tests/weights/test_problem.py`, `tests/weights/test_rows.py`

**Interfaces:**
- Consumes, from Task 1: `routes.value`, `expansion`, `product` and `series`. From M2b: in `openconv.weights.tables`, `far_points`, `row`, `row_weights`, `interpolated(problem, stencil, k, gap)`, `needed`, `weights`, `ROWS` ($35$), `REFERENCE` ($1024$), `DEGREE` ($5$) and `FIRST_ROW_GAP` ($32$); `solve` of `openconv.weights.solve` and `moments` of `openconv.weights.cache`; `Sites.rule` in `openconv.trapezoid`.
- Produces, in `openconv.weights.problem`:
  - `Factor(alpha, at=0, logs=0, *, odd=False, unit=1)`: the log is $\log(\lvert \xi - a \rvert / \text{unit})$. The unit must be positive (`ValueError` "the unit of a log must be positive, got {unit}"), and is 1 without logs. `Factor.merged` raises `ValueError` "logs with the units {a} and {b} at one point do not merge". `Factor.canon()` adds `str(unit)` only where the unit is not 1, so the keys of M3 stay.
  - `Problem.logged -> tuple[Factor, ...]`: the factors with logs, in the order of the tuples of log powers. `Problem.reduced(logs: Sequence[int]) -> Problem`: the problem with these log powers (`ValueError` "expected {n} log powers, got {m}").
- Produces, in `openconv.weights.routes`: `cut_sum(terms, length=SERIES_TERMS)`. `value` and `expansion` take the unit.
- Produces, in `openconv.weights.tables`:
  - `gap(problem) -> Fraction`, `first_row(problem) -> int`, `scale(problem) -> Mp`, and `interpolated(problem, stencil, k) -> list[Mp]`, without the gap argument;
  - `powers(problem) -> list[tuple[int, ...]]`, `by_rows(problem, reduced) -> bool`, `to_unit_one(problem, sets) -> dict[tuple[int, ...], list[Mp]]` and `by_powers(problem, stencil, k) -> dict[tuple[int, ...], list[Mp]]`;
  - `weights(problem, stencil, k=None) -> dict[tuple[int, ...], np.ndarray]`: one set per tuple $p$ of log powers, which the planner multiplies by $\prod_c \ell_c^{p_c}$. A problem without logs has the one key `()`.
- Produces, in `openconv.trapezoid`: `Sites.rule` takes the one set of a problem without logs as `(solved[key],) = tables.weights(...).values()`.

**Decisions.**
- A log at a far point with the unit 1 is not smooth in $x = 1/\text{gap}$: it grows like $\log(1/x)$, which no polynomial in $x$ interpolates. With the moved distance as its unit it is smooth, and 0 at the site as $x \to 0$. So the rows of such a problem start at `first_row` = 1, with the row 0 zero, and `to_unit_one` turns the interpolated sets back into the unit 1 with $(\log\lvert\xi - a\rvert)^i = \sum_j \binom{i}{j} (\log\lvert a\rvert)^{i-j} (\log(\lvert\xi - a\rvert/\lvert a\rvert))^j$.
- `Factor.canon` keeps the keys of M3, so the moments in the cache stay valid.
- The series of a far log with its distance as unit starts at $x^{\text{logs}}$, so `series` starts `cut_sum` at its lead coefficient: the stop rule must see the terms that count.
- `interpolated` takes the gap from the problem, since `gap` is now a function of its own.
- The planner of this task still takes one weight set per site, through `.values()`. Task 3 takes the sets with logs.

- [ ] **Step 1: Write the failing tests**

In `tests/weights/test_orders.py`, replace:
```python
    """sum_j (sum_p (log h)^p set[p][j]) u(j): the weights in double, as the engine returns them."""
    return CTX.fsum(
        sum(CTX.log(h) ** p * CTX.mpf(s[i]) for p, s in enumerate(sets)) * u(j) for i, j in enumerate(stencil)
```
with:
```python
    """sum_j (sum_p (log h)^p set[p][j]) u(j): the weights in double, as the engine returns them, at the site's log."""
    return CTX.fsum(
        sum(CTX.log(h) ** sum(p) * CTX.mpf(s[i]) for p, s in sets.items()) * u(j) for i, j in enumerate(stencil)
```

In `tests/weights/test_orders.py`, replace:
```python
    (d,) = weights(Problem(Factor(-HALF), 0, (1,)), s_plus(k))
```
with:
```python
    d = weights(Problem(Factor(-HALF), 0, (1,)), s_plus(k))[()]
```

In `tests/weights/test_orders.py`, replace:
```python
    (d,) = weights(problem, s_plus(K))
```
with:
```python
    d = weights(problem, s_plus(K))[()]
```

In `tests/weights/test_problem.py`, replace:
```python
        Factor(0, logs=logs)


@pytest.mark.parametrize(
```
with:
```python
        Factor(0, logs=logs)


def test_a_log_takes_a_positive_unit_which_is_1_without_logs():
    with pytest.raises(ValueError, match="the unit of a log must be positive, got 0"):
        Factor(0, logs=1, unit=0)
    assert Factor(HALF, unit=2).unit == 1


def test_logs_merge_only_with_the_same_unit():
    with pytest.raises(ValueError, match="logs with the units 2 and 1 at one point do not merge"):
        Factor(0, logs=1, unit=2).merged(Factor(-HALF, logs=1))
    assert Factor(HALF).merged(Factor(0, logs=1, unit=2)) == Factor(HALF, logs=1, unit=2)


def test_a_unit_of_1_keeps_the_keys_of_m3():
    assert Factor(-HALF, 2, logs=1).canon() == ("-1/2", "2", 1, False)
    assert Factor(-HALF, 2, logs=1, unit=3).canon() == ("-1/2", "2", 1, False, "3")


def test_logged_orders_the_log_powers_of_the_weights():
    """The site, the earlier sites and the outside points; a grid end sorts its earlier sites by position."""
    a, b = Earlier(Factor(-HALF, -3, logs=1), (1, -1), [0]), Earlier(Factor(0, -5, logs=2), (1,), [0])
    later = Problem(Factor(0, logs=1), 0, (-1,), earlier=(a,), outside=(Factor(HALF, 4, logs=3),))
    assert [f.at for f in later.logged] == [0, -3, 4]
    assert [f.at for f in Problem(Factor(0), 0, (-1,), earlier=(a, b)).logged] == [-5, -3]
    reduced = later.reduced((1, 0, 2))
    assert (reduced.factor.logs, reduced.earlier[0].factor.logs, reduced.outside[0].logs) == (1, 0, 2)
    with pytest.raises(ValueError, match="expected 3 log powers, got 2"):
        later.reduced((1, 0))


@pytest.mark.parametrize(
```

In `tests/weights/test_rows.py`, replace:
```python
from openconv.weights.tables import REFERENCE, ROWS, far_points, interpolated, needed, row
```
with:
```python
from openconv.weights.tables import REFERENCE, ROWS, by_powers, far_points, interpolated, needed, powers, row
```

In `tests/weights/test_rows.py`, replace:
```python
        gap = min(abs(f.at) for f in far)
        for k in ks:
            direct = solve(moments(p), stencil(k), theta, k)
            unit = max(value(far, CTX.zero), *(abs(d) for d in direct))
            got = interpolated(p, tuple(stencil(k)), k, gap)
```
with:
```python
        for k in ks:
            direct = solve(moments(p), stencil(k), theta, k)
            unit = max(value(far, CTX.zero), *(abs(d) for d in direct))
            got = interpolated(p, tuple(stencil(k)), k)
```

In `tests/weights/test_rows.py`, replace:
```python
@pytest.mark.parametrize(
    "problem",
    [FAMILIES["lin"][0](40, HALF), Problem(Factor(-HALF, logs=1), HALF), FAMILIES["end"][0](3, 0)],
    ids=["rows", "logs", "solved"],
```
with:
```python
LOGS = {  # far logs, which take their distance as unit in the rows: the problem, the stencil and the tolerance
    "outside": (
        lambda n, t: Problem(Factor(-HALF, logs=1), t, (1,), outside=(Factor(-HALF, -2 * n, logs=2),)),
        s_plus,
        1e-19,
    ),
    "end": (
        lambda n, t: Problem(Factor(0), t, (-1,), earlier=(Earlier(Factor(-HALF, -n, logs=2), (1,), s_plus(6)),)),
        lambda k: list(range(1 - k, 1)),
        1e-18,
    ),
}


@pytest.mark.parametrize("theta", [0, HALF])
@pytest.mark.parametrize("family", LOGS)
def test_rows_with_far_logs_match_the_solved_weights(family, theta):
    """Every tuple of log powers, turned from the distance as unit into unit 1 (spec 9.3)."""
    make, stencil, tolerance = LOGS[family]
    problems = [make(n, theta) for n in SAMPLE[1]]
    prefetch([q for p in problems for q in needed(p)] + [p.reduced(w) for p in problems for w in powers(p)])
    for p in problems:
        for k in SAMPLE[0]:
            got = by_powers(p, tuple(stencil(k)), k)
            direct = {w: solve(moments(p.reduced(w)), stencil(k), theta, k) for w in powers(p)}
            unit = max(abs(value(far_points(p), CTX.zero)), *(abs(d) for ds in direct.values() for d in ds))
            assert max(abs(a - b) for w in direct for a, b in zip(got[w], direct[w], strict=True)) / unit < tolerance


@pytest.mark.parametrize(
    "problem",
    [
        FAMILIES["lin"][0](40, HALF),
        Problem(Factor(-HALF, logs=1), HALF),
        FAMILIES["end"][0](3, 0),
        LOGS["outside"][0](40, HALF),
        LOGS["end"][0](40, 0),
    ],
    ids=["rows", "logs", "solved", "far logs", "far logs at an end"],
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --continue-on-collection-errors tests/weights/test_orders.py tests/weights/test_problem.py tests/weights/test_rows.py`
Expected: `20 failed, 31 passed, 1 error`:
- collecting `tests/weights/test_rows.py` fails with `ImportError: cannot import name 'by_powers' from 'openconv.weights.tables'`;
- in `tests/weights/test_orders.py`, the 7 cases of `test_order_at_an_end_with_logs`, `test_a_mapped_grid_keeps_the_order[4]` and `[8]`, the 6 cases of `test_universal_weights_fail_near_the_second_singularity` and `test_tables_in_n_keep_the_accuracy_uniform` fail with `TypeError: list indices must be integers or slices, not tuple` (9) or `AttributeError: 'list' object has no attribute 'items'` (7);
- in `tests/weights/test_problem.py`, 3 tests fail with `TypeError: Factor.__init__() got an unexpected keyword argument 'unit'`, and `test_logged_orders_the_log_powers_of_the_weights` with `AttributeError: 'Problem' object has no attribute 'logged'`.

- [ ] **Step 3: Give far logs a unit and key the weights by log powers**

In `src/openconv/trapezoid.py`, replace:
```python
                (solved[key],) = tables.weights(site.problem, site.offsets, self.order)
```
with:
```python
                (solved[key],) = tables.weights(site.problem, site.offsets, self.order).values()
```

In `src/openconv/weights/problem.py`, replace:
```python
    """|xi - at|^alpha (log |xi - at|)^logs sign(xi - at)^odd, with xi in steps from the site."""
```
with:
```python
    """|xi - at|^alpha (log(|xi - at| / unit))^logs sign(xi - at)^odd, with xi in steps from the site.

    The unit is 1 but in the rows in 1/n, whose far logs take the gap as unit so that they are smooth in 1/n.
    """
```

In `src/openconv/weights/problem.py`, replace:
```python

    def __init__(self, alpha: Number, at: Number = 0, logs: int = 0, *, odd: bool = False) -> None:
        object.__setattr__(self, "alpha", exact(alpha))
        object.__setattr__(self, "at", exact(at))
        object.__setattr__(self, "logs", count("logs", logs, 0, MAX_LOGS))
        object.__setattr__(self, "odd", bool(odd))
```
with:
```python
    unit: Fraction

    def __init__(self, alpha: Number, at: Number = 0, logs: int = 0, *, odd: bool = False, unit: Number = 1) -> None:
        object.__setattr__(self, "alpha", exact(alpha))
        object.__setattr__(self, "at", exact(at))
        object.__setattr__(self, "logs", count("logs", logs, 0, MAX_LOGS))
        object.__setattr__(self, "odd", bool(odd))
        unit = exact(unit)
        if unit <= 0:
            raise ValueError(f"the unit of a log must be positive, got {unit}")
        object.__setattr__(self, "unit", unit if self.logs else Fraction(1))
```

In `src/openconv/weights/problem.py`, replace:
```python
        return Factor(self.alpha, self.at - shift, self.logs, odd=self.odd)

    def merged(self, other: Factor) -> Factor:
        """The product with a factor at the same point."""
        return Factor(self.alpha + other.alpha, self.at, self.logs + other.logs, odd=self.odd != other.odd)

    def canon(self) -> tuple[str, str, int, bool]:
        return (str(self.alpha), str(self.at), self.logs, self.odd)
```
with:
```python
        return Factor(self.alpha, self.at - shift, self.logs, odd=self.odd, unit=self.unit)

    def merged(self, other: Factor) -> Factor:
        """The product with a factor at the same point, whose logs have the same unit."""
        if self.logs and other.logs and self.unit != other.unit:
            raise ValueError(f"logs with the units {self.unit} and {other.unit} at one point do not merge")
        unit = self.unit if self.logs else other.unit
        return Factor(self.alpha + other.alpha, self.at, self.logs + other.logs, odd=self.odd != other.odd, unit=unit)

    def canon(self) -> tuple[object, ...]:
        """The parts the moments depend on; the unit only where it is not 1, so that older keys stay."""
        out: tuple[object, ...] = (str(self.alpha), str(self.at), self.logs, self.odd)
        return out if self.unit == 1 else (*out, str(self.unit))
```

In `src/openconv/weights/problem.py`, replace:
```python
    @property
    def kind(self) -> str:
```
with:
```python
    @property
    def logged(self) -> tuple[Factor, ...]:
        """The factors with logs in the order of the canon, which orders the tuples of log powers of the weights."""
        if self.kind == "boundary":
            factors = sorted((e.factor for e in self.earlier), key=lambda f: f.at)
        else:
            factors = [self.factor, *(e.factor for e in self.earlier), *self.outside]
        return tuple(f for f in factors if f.logs)

    def reduced(self, logs: Sequence[int]) -> Problem:
        """The problem with the log powers of its logged factors set to logs, in the order of logged."""
        if len(logs) != len(self.logged):
            raise ValueError(f"expected {len(self.logged)} log powers, got {len(logs)}")
        power = {f.at: q for f, q in zip(self.logged, logs, strict=True)}

        def put(f: Factor) -> Factor:
            return Factor(f.alpha, f.at, power[f.at], odd=f.odd, unit=f.unit) if f.logs else f

        own = put(self.factor)
        earlier = tuple(Earlier(put(e.factor), e.sides, e.stencil, e.k) for e in self.earlier)
        return Problem(own, self.theta, self.sides, earlier, tuple(put(f) for f in self.outside))

    @property
    def kind(self) -> str:
```

In `src/openconv/weights/routes.py`, replace:
```python
            v *= CTX.log(abs(d)) ** f.logs
```
with:
```python
            v *= CTX.log(abs(d) / num(f.unit)) ** f.logs
```

In `src/openconv/weights/routes.py`, replace:
```python
def cut_sum(terms: Callable[[int], Mp]) -> Mp:
    """Sum of an asymptotic series, stopped when the envelope of term pairs grows or falls below eps of the sum."""
    total, last, envelope = CTX.zero, CTX.zero, CTX.inf
    for r in range(SERIES_TERMS):
```
with:
```python
def cut_sum(terms: Callable[[int], Mp], length: int = SERIES_TERMS) -> Mp:
    """Sum of an asymptotic series, stopped when the envelope of term pairs grows or falls below eps of the sum."""
    total, last, envelope = CTX.zero, CTX.zero, CTX.inf
    for r in range(length):
```

In `src/openconv/weights/routes.py`, replace:
```python
    """The Taylor coefficients in x of (x + d)^alpha (log(x + d))^logs / d^alpha, d > 0."""
    dd, al = num(d), num(f.alpha)
    c = [CTX.binomial(al, r) for r in range(SERIES_TERMS)]
    if f.logs:
        log = [CTX.log(dd)] + [CTX.mpf((-1) ** (r + 1)) / r for r in range(1, SERIES_TERMS)]
```
with:
```python
    """The Taylor coefficients in x of (x + d)^alpha (log((x + d) / unit))^logs / d^alpha, d > 0."""
    dd, al = num(d), num(f.alpha)
    c = [CTX.binomial(al, r) for r in range(SERIES_TERMS)]
    if f.logs:
        log = [CTX.log(dd / num(f.unit))] + [CTX.mpf((-1) ** (r + 1)) / r for r in range(1, SERIES_TERMS)]
```

In `src/openconv/weights/routes.py`, replace:
```python
    aa, al = num(a), num(own.alpha)
    zeta: dict[int, Mp] = {}
```
with:
```python
    aa, al = num(a), num(own.alpha)
    lead = next(r for r, x in enumerate(c) if x != 0)  # far logs with their gap as unit start at x^logs
    zeta: dict[int, Mp] = {}
```

In `src/openconv/weights/routes.py`, replace:
```python
    return [sgn * scale * cut_sum(lambda r, i=i: term(i, r)) for i in range(COUNT)]
```
with:
```python
    return [sgn * scale * cut_sum(lambda r, i=i: term(i, lead + r), SERIES_TERMS - lead) for i in range(COUNT)]
```

In `src/openconv/weights/routes.py`, replace:
```python
    parts = [(num(d), num(f.alpha), f.logs) for d, f in far]

    def g(x: Mp) -> Mp:
        v = CTX.mpf(sgn)
        for d, e, logs in parts:
            v *= (x + d) ** e
            if logs:
                v *= CTX.log(x + d) ** logs
```
with:
```python
    parts = [(num(d), num(f.alpha), f.logs, num(f.unit)) for d, f in far]

    def g(x: Mp) -> Mp:
        v = CTX.mpf(sgn)
        for d, e, logs, unit in parts:
            v *= (x + d) ** e
            if logs:
                v *= CTX.log((x + d) / unit) ** logs
```

In `src/openconv/weights/tables.py`, replace:
```python
"""Weights of a local problem (spec Section 9.3): solved from its moments, or from rows in 1/n beyond 31 steps."""

import math
```
with:
```python
"""Weights of a local problem (spec Section 9.3): solved from its moments, or from rows in 1/n beyond 31 steps."""

import itertools
import math
```

In `src/openconv/weights/tables.py`, replace:
```python
def row(problem: Problem, x: Fraction) -> Problem:
    """The problem with its far points moved to the gap 1/x; at x = 0 the universal one (spec 9.3)."""
    far = far_points(problem)
    shape = min(abs(f.at) for f in far)
    moved = tuple(replace(f, at=f.at / shape / x) for f in far) if x else ()
```
with:
```python
def gap(problem: Problem) -> Fraction:
    """Steps to the nearest far point, 0 without far points."""
    return min((abs(f.at) for f in far_points(problem)), default=Fraction(0))


def row(problem: Problem, x: Fraction) -> Problem:
    """The problem with its far points moved to the gap 1/x; at x = 0 the universal one (spec 9.3).

    Their logs take the moved distance as unit, so that the moments are smooth in x.
    """
    shape = gap(problem)
    moved = tuple(replace(f, at=f.at / shape / x, unit=abs(f.at / shape / x)) for f in far_points(problem)) if x else ()
```

In `src/openconv/weights/tables.py`, replace:
```python
def row_weights(problem: Problem, stencil: tuple[int, ...], k: int) -> list[list[Mp]]:
    """The weights of the rows, scaled by the far factors at the site so that row 0 holds the universal ones."""
    key = (row(problem, Fraction(1, REFERENCE)).key, stencil, k)
    if key not in _ROWS:
        rows = [row(problem, Fraction(i, REFERENCE)) for i in range(ROWS)]
        scales = [value(far_points(p), CTX.zero) for p in rows]
        _ROWS[key] = [
            solve([z / s for z in moments(p)], stencil, problem.theta, k) for p, s in zip(rows, scales, strict=True)
        ]
    return _ROWS[key]


def interpolated(problem: Problem, stencil: tuple[int, ...], k: int, gap: Fraction) -> list[Mp]:
    """Lagrange interpolation of degree 5 in x = 1/gap on the six rows around x, times the far factors at the site."""
    x = 1 / gap
    start = min(max(math.floor(REFERENCE * x) - 2, 0), ROWS - 1 - DEGREE)
    nodes = [Fraction(start + i, REFERENCE) for i in range(DEGREE + 1)]
    basis = [num(math.prod((x - b) / (a - b) for b in nodes if b != a)) for a in nodes]
    rows = row_weights(problem, stencil, k)[start : start + DEGREE + 1]
    scale = value(far_points(problem), CTX.zero)
    return [scale * CTX.fsum(c * r[j] for c, r in zip(basis, rows, strict=True)) for j in range(len(stencil))]


def needed(problem: Problem) -> list[Problem]:
    """The problems whose moments weights() loads: the rows beyond 31 steps, else one per power of log h."""
    far = far_points(problem)
    if min((abs(f.at) for f in far), default=Fraction(0)) >= FIRST_ROW_GAP:
        return [row(problem, Fraction(i, REFERENCE)) for i in range(ROWS)]
    return [replace(problem, factor=replace(problem.factor, logs=j)) for j in range(problem.factor.logs + 1)]


def weights(problem: Problem, stencil: Sequence[int], k: int | None = None) -> list[np.ndarray]:
    """The weights rounded to double, one set per power of log h: sum_p (log h)^p set[p] (spec Section 9.1)."""
    stencil = tuple(int(j) for j in stencil)
    k = len(stencil) if k is None else k
    far = far_points(problem)
    gap = min((abs(f.at) for f in far), default=Fraction(0))
    if gap >= FIRST_ROW_GAP:
        return [np.array([float(d) for d in interpolated(problem, stencil, k, gap)])]
    q = problem.factor.logs
    sets = [
        solve(moments(replace(problem, factor=replace(problem.factor, logs=j))), stencil, problem.theta, k)
        for j in range(q + 1)
    ]
    return [np.array([float(math.comb(q, p) * d) for d in sets[q - p]]) for p in range(q + 1)]
```
with:
```python
def first_row(problem: Problem) -> int:
    """1 with a log at a far point, which is 0 at the site in the units of the rows, so that row 0 is 0; else 0."""
    return 1 if any(f.logs for f in far_points(problem)) else 0


def scale(problem: Problem) -> Mp:
    """The far factors at the site without their logs, by which the rows are divided."""
    return value([replace(f, logs=0) for f in far_points(problem)], CTX.zero)


def row_weights(problem: Problem, stencil: tuple[int, ...], k: int) -> list[list[Mp]]:
    """The weights of the rows, scaled by the far factors at the site so that row 0 holds the universal ones."""
    key = (row(problem, Fraction(1, REFERENCE)).key, stencil, k)
    if key not in _ROWS:
        rows = [row(problem, Fraction(i, REFERENCE)) for i in range(first_row(problem), ROWS)]
        _ROWS[key] = [[CTX.zero] * len(stencil)] * first_row(problem) + [
            solve([z / scale(p) for z in moments(p)], stencil, problem.theta, k) for p in rows
        ]
    return _ROWS[key]


def interpolated(problem: Problem, stencil: tuple[int, ...], k: int) -> list[Mp]:
    """Lagrange interpolation of degree 5 in x = 1/gap on the six rows around x, times the far factors at the site.

    The logs at the far points take their distance as unit, as in the rows.
    """
    x = 1 / gap(problem)
    start = min(max(math.floor(REFERENCE * x) - 2, 0), ROWS - 1 - DEGREE)
    nodes = [Fraction(start + i, REFERENCE) for i in range(DEGREE + 1)]
    basis = [num(math.prod((x - b) / (a - b) for b in nodes if b != a)) for a in nodes]
    rows = row_weights(problem, stencil, k)[start : start + DEGREE + 1]
    size = scale(problem)
    return [size * CTX.fsum(c * r[j] for c, r in zip(basis, rows, strict=True)) for j in range(len(stencil))]


def powers(problem: Problem) -> list[tuple[int, ...]]:
    """Every tuple of log powers up to those of the logged factors, in the order of Problem.logged."""
    return list(itertools.product(*(range(f.logs + 1) for f in problem.logged)))


def by_rows(problem: Problem, reduced: Problem) -> bool:
    """Rows beyond 31 steps, decided on the full problem, for the reduced problems that keep far points."""
    return gap(problem) >= FIRST_ROW_GAP and bool(far_points(reduced))


def needed(problem: Problem) -> list[Problem]:
    """The problems whose moments weights() loads: the rows beyond 31 steps, else one per tuple of log powers."""
    out = []
    for q in map(problem.reduced, powers(problem)):
        out += [row(q, Fraction(i, REFERENCE)) for i in range(first_row(q), ROWS)] if by_rows(problem, q) else [q]
    return out


def to_unit_one(problem: Problem, sets: dict[tuple[int, ...], list[Mp]]) -> dict[tuple[int, ...], list[Mp]]:
    """Sets whose far logs take the distance |a| as unit turned into sets with unit 1:

    (log|xi - a|)^i = sum_j binom(i, j) (log|a|)^(i - j) (log(|xi - a| / |a|))^j.
    """
    shift = [CTX.log(abs(num(f.at))) if f.at else None for f in problem.logged]
    out = {}
    for p, own in sets.items():
        total = [CTX.zero] * len(own)
        ranges = (range(i + 1) if s is not None else (i,) for i, s in zip(p, shift, strict=True))
        for j in itertools.product(*ranges):
            c = math.prod(math.comb(i, b) * s ** (i - b) for i, b, s in zip(p, j, shift, strict=True) if s is not None)
            total = [t + c * w for t, w in zip(total, sets[j], strict=True)]
        out[p] = total
    return out


def by_powers(problem: Problem, stencil: tuple[int, ...], k: int) -> dict[tuple[int, ...], list[Mp]]:
    """The weights of the reduced problems, keyed by their log powers, with logs in unit 1: rows beyond 31 steps."""
    out = {}
    for p in powers(problem):
        q = problem.reduced(p)
        out[p] = interpolated(q, stencil, k) if by_rows(problem, q) else solve(moments(q), stencil, problem.theta, k)
    return to_unit_one(problem, out) if gap(problem) >= FIRST_ROW_GAP else out


def weights(problem: Problem, stencil: Sequence[int], k: int | None = None) -> dict[tuple[int, ...], np.ndarray]:
    """The weights rounded to double, one set per tuple p of powers of the logged factors (spec Section 9.1).

    The planner adds prod_c ell_c^p_c set[p], with ell_c = log(h |r - sigma_c| / |t - tau_c|) per node (Section 10).
    """
    stencil = tuple(int(j) for j in stencil)
    k = len(stencil) if k is None else k
    sets = by_powers(problem, stencil, k)
    top = tuple(f.logs for f in problem.logged)
    out = {}
    for p in powers(problem):
        c = math.prod(map(math.comb, top, p, strict=True))
        out[p] = np.array([float(c * d) for d in sets[tuple(a - b for a, b in zip(top, p, strict=True))]])
    return out
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/weights/test_orders.py tests/weights/test_problem.py tests/weights/test_rows.py`
Expected: `62 passed, 8 deselected`, in about 58 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `795 passed, 44 deselected`, in about 254 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/trapezoid.py src/openconv/weights/problem.py src/openconv/weights/routes.py src/openconv/weights/tables.py tests/weights/test_orders.py tests/weights/test_problem.py tests/weights/test_rows.py
git commit -q -m "feat(weights): far logs in the rows and weights keyed by log powers"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 3: Kernels 7 and 9, with log weights at sites

**Files:**
- Modify: `src/openconv/kernels/__init__.py`, `src/openconv/kernels/builtin.py`, `src/openconv/kernels/terms.py`, `src/openconv/trapezoid.py`
- Test: `tests/test_builtins.py`, `tests/test_kernels.py`, `tests/test_trapezoid.py`

**Interfaces:**
- Consumes, from Task 2: `tables.weights(...) -> dict[tuple[int, ...], np.ndarray]` and `Problem.logged`. From M2b and M3: `Power`, `power(alpha, at, *, odd=False, logs=0)`, `log(at)`, `Term`, `Kernel`; `Sites`, `Site.held` (places with `x` and `tau`), `Site.problem`; `Grid.t`, `Grid.h` and `Map.ratio(t, tau)`, which is $(\varphi(t) - \varphi(\tau)) / (t - \tau)$; `as_float`, `real` and `positive` of `openconv.checks`.
- Produces, in `openconv.kernels` (and `openconv.kernels.builtin`):
  - `riesz(alpha: float) -> Kernel`: kernel 7, `Term(1.0, power(-alpha, at=y))` with `difference=True`. It raises `ValueError` "alpha must be a number between 0 and 1, got {alpha!r}".
  - `logarithmic() -> Kernel`: kernel 9, `Term(1.0, log(at=y))` with `difference=True`.
- Produces, in `openconv.kernels.terms`: `Power.of(d)` is 0 where `d == 0` for a positive exponent with logs.
- Produces, in `openconv.trapezoid`: `Sites.logs(site, sets, nodes) -> np.ndarray`: the weights of a site at its nodes, $\sum_p \prod_c \ell_c^{p_c}$ times set $p$, with $\ell_c$ = `log(h * map.ratio(t, tau_c))` for each factor with logs, in the order of `Problem.logged`. `Sites.rule` takes its weights from it. The `NotImplementedError` "log factors at sites arrive in M4" is gone.

**Decisions.**
- $\ell_c$ comes from `Map.ratio`, so the same code serves mapped grids (Section 4.1). On a Uniform grid $\ell_c = \log h$.
- At the point of a positive power with logs, NumPy computes $0 \cdot \infty$, which is NaN. `Power.of` gives the limit 0 there. Without it, the data $\sqrt{r} \log r$ stops the planner with "the kernel is not finite at y = 0.05, r = 0, away from its declared points".
- Kernel 9 changes sign at $\lvert r - y \rvert = 1$, so `errors` in `tests/test_builtins.py` now measures every error relative to the larger of $\lvert \text{exact} \rvert$ and $h \sum_j \lvert K_{ij} f_j \rvert$, divided by $\lvert \log h \rvert$ to the power of `Case.logs`.
- The references: kernel 7 in a lower incomplete gamma function and a Kummer function, and kernel 9 in exponential integrals. `test_reference_agrees_with_quadrature` checks both against mpmath's quadrature.
- The coarse steps: kernel 7 takes $\{2: 1/16, 6: 1/8, 10: 1/6\}$, since at $h = 1/16$ its far order at $k = 6$ is still $6.07$ (see Spec changes for review, item 1). Kernel 9 takes $\{2: 1/32, 6: 1/32, 10: 1/6\}$, with `logs=1`.
- `test_log_data_point_on_the_stencil_of_the_output_is_exact_for_polynomials` runs with $\theta = 0$ only. With $\theta = \tfrac12$ the last output $y = 1.025$ lies past the grid end, and the data site at $r = 0$ would sum over its point, which arrives in M4.

- [ ] **Step 1: Write the failing tests**

In `tests/test_builtins.py`, replace:
```python
"""The built-in kernels 1, 5, 6 and 8 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform."""
```
with:
```python
"""The built-in kernels 1 and 5 to 9 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform."""
```

In `tests/test_builtins.py`, replace:
```python
SIGMA = TAU = NU = 0.5
```
with:
```python
SIGMA = TAU = NU = ALPHA = 0.5
```

In `tests/test_builtins.py`, replace:
```python
    steps: dict[int, float]  # the coarse step for each order, past the data resolution and above rounding


def gaussian_reference(y):
```
with:
```python
    steps: dict[int, float]  # the coarse step for each order, past the data resolution and above rounding
    logs: int = 0  # the log factors at the least regular site, whose power of |log h| divides the error


def gaussian_reference(y):
```

In `tests/test_builtins.py`, replace:
```python
    return mp.exp(s**2 - y / TAU) * mp.sqrt(mp.pi) / 2 * (mp.erf(y - s) + mp.erf(s))


CASES = {
```
with:
```python
    return mp.exp(s**2 - y / TAU) * mp.sqrt(mp.pi) / 2 * (mp.erf(y - s) + mp.erf(s))


def riesz_reference(y):
    """The integral of |y - r|^(-alpha) e^r over r from 0 to L: a lower incomplete gamma and a Kummer function."""
    a, x = 1 - ALPHA, L - y
    return mp.exp(y) * (mp.gammainc(a, 0, y) + x**a / a * mp.hyp1f1(a, a + 1, x))


def logarithmic_reference(y):
    """The integral of log|y - r| e^r over r from 0 to L, in exponential integrals."""
    return mp.e**L * mp.log(L - y) - mp.exp(y) * mp.ei(L - y) - mp.log(y) + mp.exp(y) * mp.ei(-y)


CASES = {
```

In `tests/test_builtins.py`, replace:
```python
    ),
    "riemann_liouville": Case(
```
with:
```python
    ),
    "riesz": Case(
        oc.kernels.riesz(ALPHA),
        np.exp,
        lambda y, r: abs(y - r) ** -ALPHA * mp.exp(r),
        riesz_reference,
        -ALPHA,
        {2: 1 / 16, 6: 1 / 8, 10: 1 / 6},  # at h = 1/16 the far order at k = 6 is still 6.07 (spec Section 14)
    ),
    "riemann_liouville": Case(
```

In `tests/test_builtins.py`, replace:
```python
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 4},
    ),
```
with:
```python
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 4},
    ),
    "logarithmic": Case(
        oc.kernels.logarithmic(),
        np.exp,
        lambda y, r: mp.log(abs(y - r)) * mp.exp(r),
        logarithmic_reference,
        0.0,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 6},
        logs=1,
    ),
```

In `tests/test_builtins.py`, replace:
```python
        (oc.kernels.running_integral(), lambda y, r: np.where(r < y, 1.0, 0.0)),
        (
```
with:
```python
        (oc.kernels.running_integral(), lambda y, r: np.where(r < y, 1.0, 0.0)),
        (oc.kernels.riesz(0.5), lambda y, r: np.abs(y - r) ** -0.5),
        (
```

In `tests/test_builtins.py`, replace:
```python
    ],
    ids=["gaussian", "causal_exponential", "running_integral", "riemann_liouville", "riemann_liouville-2.5"],
)
def test_builtins_are_their_formulas(kernel, formula):
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = formula(Y, R)
    assert np.allclose(kernel(Y, R), expected, rtol=1e-15, atol=0)
```
with:
```python
        (oc.kernels.logarithmic(), lambda y, r: np.log(np.abs(y - r))),
    ],
    ids=[
        "gaussian",
        "causal_exponential",
        "running_integral",
        "riesz",
        "riemann_liouville",
        "riemann_liouville-2.5",
        "logarithmic",
    ],
)
def test_builtins_are_their_formulas(kernel, formula):
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = formula(Y, R)
        got = kernel(Y, R)
    assert np.allclose(got, expected, rtol=1e-15, atol=0)
```

In `tests/test_builtins.py`, replace:
```python
        (oc.kernels.causal_exponential, -1.0, "tau must be a positive finite number, got -1.0"),
        (oc.kernels.riemann_liouville, np.nan, "nu must be a positive finite number, got nan"),
```
with:
```python
        (oc.kernels.causal_exponential, -1.0, "tau must be a positive finite number, got -1.0"),
        (oc.kernels.riesz, 0, "alpha must be a number between 0 and 1, got 0"),
        (oc.kernels.riesz, 1.0, "alpha must be a number between 0 and 1, got 1.0"),
        (oc.kernels.riesz, "x", "alpha must be a number between 0 and 1, got 'x'"),
        (oc.kernels.riemann_liouville, np.nan, "nu must be a positive finite number, got nan"),
```

In `tests/test_builtins.py`, replace:
```python
        quad = mp.quad(lambda r: case.integrand(v, r), [0, v, L] if name == "gaussian" else [0, v])
        assert abs(case.reference(v) / quad - 1) < 1e-31  # 9.1e-33 for kernel 8 at y = 1.7


def errors(case, h, k, theta):
    """The largest errors relative to the outputs near the grid start, near its end, and away from both."""
    grid = uniform(h)
    conv = oc.Conv(case.kernel, grid, order=k, output_shift=theta)
    inside = (conv.y > 0) & (conv.y <= L)
    y = conv.y[inside]
    with mp.workdps(30):
        exact = np.array([float(case.reference(mp.mpf(v))) for v in y])
    error = np.abs(conv.execute(case.data(grid.r))[inside] / exact - 1)
```
with:
```python
        quad = mp.quad(lambda r: case.integrand(v, r), [0, v] if case.kernel.support == "r < y" else [0, v, L])
        assert abs(case.reference(v) / quad - 1) < 1e-31  # 9.1e-33 for kernel 8 at y = 1.7


def errors(case, h, k, theta):
    """The largest errors near the grid start, near its end and away from both (spec Section 14).

    Each is relative to the larger of |exact| and h sum |K f|, over |log h| to the power of the logs.
    """
    grid = uniform(h)
    conv = oc.Conv(case.kernel, grid, order=k, output_shift=theta)
    inside = (conv.y > 0) & (conv.y < L)
    y, f = conv.y[inside], case.data(grid.r)
    with mp.workdps(30):
        exact = np.array([float(case.reference(mp.mpf(v))) for v in y])
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = case.kernel(y[:, None], grid.r[None, :]) * f
    size = h * np.abs(np.where(np.isfinite(terms), terms, 0.0)).sum(axis=1)
    error = np.abs(conv.execute(f)[inside] - exact) / np.maximum(np.abs(exact), size) / abs(math.log(h)) ** case.logs
```

In `tests/test_kernels.py`, replace:
```python
    assert np.allclose(log(at=0.5)(Y, R), np.log(np.abs(R - 0.5)), rtol=1e-15, atol=0)


def test_odd_factor_carries_the_sign():
```
with:
```python
    assert np.allclose(log(at=0.5)(Y, R), np.log(np.abs(R - 0.5)), rtol=1e-15, atol=0)


def test_log_factor_below_a_positive_power_is_0_at_its_point():
    """|d| log^2|d| tends to 0 at d = 0, where the floats give 0 times infinity."""
    r = np.array([[0.1, 0.5, 1.1]])
    expected = np.array([[0.4 * np.log(0.4) ** 2, 0.0, 0.6 * np.log(0.6) ** 2]])
    assert np.allclose(power(1, at=0.5, logs=2)(Y, r), expected, rtol=1e-14, atol=0)


def test_odd_factor_carries_the_sign():
```

In `tests/test_trapezoid.py`, replace:
```python
        assert abs(got[i] - exact) < 1e-14


def test_data_point_is_a_site_of_every_output():
```
with:
```python
        assert abs(got[i] - exact) < 1e-14


@pytest.mark.parametrize("theta", [0.0, 0.5])
def test_log_point_is_exact_for_polynomials(theta):
    """Kernel 9: the weights of the log at y are sets in the powers of log h (spec 10)."""
    kernel = Kernel(Term(1.0, log(at=lambda y: y)))
    y = GRID.shifted(theta).r
    got = apply(planned(kernel, GRID, theta=theta), poly(GRID.r))
    for i in np.flatnonzero(y <= GRID.r[-1]):
        exact = quad(lambda r, v=y[i]: mp.log(abs(r - v)) * poly(r), 0, y[i], 1)
        assert abs(got[i] - exact) < 1e-14


def test_data_point_is_a_site_of_every_output():
```

In `tests/test_trapezoid.py`, replace:
```python
        assert abs(got[i] - exact) < 1e-16


@pytest.mark.parametrize("start", [0.0, 0.05])
```
with:
```python
        assert abs(got[i] - exact) < 1e-16


def test_log_data_point_on_the_stencil_of_the_output_is_exact_for_polynomials():
    """The data sqrt(r) log r is 0 at the node r = 0 on the stencil of the site at y, not 0 times infinity."""
    kernel = Kernel(Term(1.0, power(-0.5, at=lambda y: y)))
    got = apply(planned(kernel, GRID, data=Form(power(0.5, at=0, logs=1))), poly(GRID.r))
    for i, v in enumerate(GRID.r):
        exact = quad(lambda r, v=v: abs(r - v) ** -0.5 * mp.sqrt(r) * mp.log(r) * poly(r), 0, v, 1)
        assert abs(got[i] - exact) < 1e-14


@pytest.mark.parametrize("start", [0.0, 0.05])
```

In `tests/test_trapezoid.py`, delete these lines:
```python
        (Kernel(Term(1.0, log(at=lambda y: y))), GRID, {}, NotImplementedError, "log factors at sites arrive in M4"),
```

In `tests/test_trapezoid.py`, delete these lines:
```python
        "log",
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --continue-on-collection-errors tests/test_builtins.py tests/test_kernels.py tests/test_trapezoid.py`
Expected: `4 failed, 92 passed, 1 deselected, 1 error`:
- collecting `tests/test_builtins.py` fails with `AttributeError: module 'openconv.kernels' has no attribute 'riesz'`;
- `test_log_point_is_exact_for_polynomials[0.0]` and `[0.5]`, and `test_log_data_point_on_the_stencil_of_the_output_is_exact_for_polynomials` fail with `NotImplementedError: log factors at sites arrive in M4`;
- `test_log_factor_below_a_positive_power_is_0_at_its_point` fails with `assert False`, since `allclose` finds a NaN at the point.

- [ ] **Step 3: Add the kernels and the log weights at sites**

In `src/openconv/kernels/__init__.py`, replace:
```python
    riemann_liouville,
```
with:
```python
    logarithmic,
    riemann_liouville,
    riesz,
```

In `src/openconv/kernels/__init__.py`, replace:
```python
    "power",
    "riemann_liouville",
```
with:
```python
    "logarithmic",
    "power",
    "riemann_liouville",
    "riesz",
```

In `src/openconv/kernels/builtin.py`, replace:
```python

import numpy as np
from scipy.special import rgamma

from openconv.checks import count, positive
from openconv.kernels.terms import Kernel, Term, power
```
with:
```python

import math

import numpy as np
from scipy.special import rgamma

from openconv.checks import as_float, count, positive, real
from openconv.kernels.terms import Kernel, Term, log, power
```

In `src/openconv/kernels/builtin.py`, replace:
```python
    return Kernel(Term(float(rgamma(v)), power(v - 1, at=lambda y: y)), support="r < y", difference=True)


def abel() -> Kernel:
```
with:
```python
    return Kernel(Term(float(rgamma(v)), power(v - 1, at=lambda y: y)), support="r < y", difference=True)


def riesz(alpha: float) -> Kernel:
    """Kernel 7: |y - r|^(-alpha) for 0 < alpha < 1, a power at y."""
    a = as_float("alpha", alpha) if real(alpha) else math.nan
    if not 0 < a < 1:
        raise ValueError(f"alpha must be a number between 0 and 1, got {alpha!r}")
    return Kernel(Term(1.0, power(-a, at=lambda y: y)), difference=True)


def logarithmic() -> Kernel:
    """Kernel 9: log|y - r|, a log at y."""
    return Kernel(Term(1.0, log(at=lambda y: y)), difference=True)


def abel() -> Kernel:
```

In `src/openconv/kernels/terms.py`, replace:
```python
                out = out * np.log(size) ** self.logs
        return out
```
with:
```python
                out = out * np.log(size) ** self.logs
                if self.alpha > 0:
                    out = np.where(size == 0, 0.0, out)
        return out
```

In `src/openconv/trapezoid.py`, delete these lines:
```python
            if any(q.factor.logs for q in (place, *held)):
                raise NotImplementedError("log factors at sites arrive in M4")
```

In `src/openconv/trapezoid.py`, replace:
```python
        return u

    def not_finite(self, i: int, j: int, term: Term | None = None) -> ValueError:
```
with:
```python
        return u

    def logs(self, site: Site, sets: dict[tuple[int, ...], np.ndarray], nodes: np.ndarray) -> np.ndarray:
        """The weight sets times the powers of ell_c = log(h |r - sigma_c| / |t - tau_c|) at the nodes (spec 10).

        log|r - sigma_c| = ell_c + log|xi - a_c|, with xi - a_c in steps, at each held point with logs.
        """
        t = self.grid.t[nodes]
        tau = {q.x: q.tau for q in site.held}
        ell = [
            np.log(self.grid.h * self.grid.map.ratio(t, np.array(tau[site.held[0].x + f.at])))
            for f in site.problem.logged
        ]
        return sum(
            (w * math.prod(e**k for e, k in zip(ell, p, strict=True)) for p, w in sets.items()),
            np.zeros(len(t)),
        )

    def not_finite(self, i: int, j: int, term: Term | None = None) -> ValueError:
```

In `src/openconv/trapezoid.py`, replace:
```python
        solved: dict[tuple[str, tuple[int, ...]], np.ndarray] = {}
        for site in self.sites:
            key = (site.problem.key, site.offsets)
            if key not in solved:
                (solved[key],) = tables.weights(site.problem, site.offsets, self.order).values()
            nodes = site.base + np.array(site.offsets)
            p = sum(float(q.factor.alpha) for q in site.held)
            rows.append(np.full(len(nodes), site.output))
            cols.append(nodes)
            vals.append(h ** (1 + p) * solved[key] * self.smooth(site, nodes))
```
with:
```python
        solved: dict[tuple[str, tuple[int, ...]], dict[tuple[int, ...], np.ndarray]] = {}
        for site in self.sites:
            key = (site.problem.key, site.offsets)
            if key not in solved:
                solved[key] = tables.weights(site.problem, site.offsets, self.order)
            nodes = site.base + np.array(site.offsets)
            p = sum(float(q.factor.alpha) for q in site.held)
            rows.append(np.full(len(nodes), site.output))
            cols.append(nodes)
            vals.append(h ** (1 + p) * self.logs(site, solved[key], nodes) * self.smooth(site, nodes))
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_builtins.py tests/test_kernels.py tests/test_trapezoid.py`
Expected: `160 passed, 1 deselected`, in about 84 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `819 passed, 44 deselected`, in about 305 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/kernels/__init__.py src/openconv/kernels/builtin.py src/openconv/kernels/terms.py src/openconv/trapezoid.py tests/test_builtins.py tests/test_kernels.py tests/test_trapezoid.py
git commit -q -m "feat(kernels): add the built-ins 7 and 9, with log weights at sites"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 4: Kernels 10 and 11, with a hint for principal values at grid ends

**Files:**
- Modify: `src/openconv/kernels/__init__.py`, `src/openconv/kernels/builtin.py`, `src/openconv/trapezoid.py`
- Test: `tests/test_builtins.py`, `tests/test_plan.py`

**Interfaces:**
- Consumes, from Task 3: `Case.logs` and the cases of kernels 7 and 9. From M2b: `Case`, `errors`, `uniform(h)` and `_moments` of `tests/test_builtins.py`; `power(-1, at=y, odd=True)`; `converges(factor, on)`, `Sites.other` (the suggested output shift) and the divergence message of `Sites.skips`; `Kernel.support_of`.
- Produces, in `openconv.kernels` (and `openconv.kernels.builtin`):
  - `hilbert() -> Kernel`: kernel 10, `Term(-1 / math.pi, power(-1, at=y, odd=True))` with `difference=True`.
  - `finite_hilbert() -> Kernel`: kernel 11, which is `hilbert()`; the grid from $-1$ to $1$ carries the interval.
- Produces, in `openconv.trapezoid`: `Sites.at_end(index, x) -> bool`: whether `x` is a grid end that bounds the range of a term with the support "all". Where a principal value meets a grid end at the output, the divergence message adds ": a principal value needs both sides of its point, and an output_shift such as output_shift={other} moves the outputs off the grid ends".
- Produces, in `tests/test_builtins.py`: `Case.lo`, `Case.hi` (the grid runs from `lo` to `hi`) and `Case.thetas`; `uniform(case, h)`; `quadrature(case, y)`; `hilbert_reference(y, lo=0, hi=L)`.

**Decisions.**
- The odd power $-1$ at $y$ is $\operatorname{sign}(r - y) \lvert r - y \rvert^{-1} = 1/(r - y)$, so kernel 10 is $-1/\pi$ times it.
- Kernel 11 is kernel 10 on a grid from $-1$ to $1$, where the principal value meets the ends. So `finite_hilbert()` returns `hilbert()`, and its tests take that grid.
- With $\theta = 0$ the output on a grid end holds a principal value with one side, which diverges. The message already names the divergence, and now says why and which shift helps (Section 13).
- Kernels 10 and 11 are tested with $\theta = \tfrac12$ only, through `Case.thetas`. `quadrature` puts the pieces at equal distances on both sides of $y$ into one integrand, which makes the principal value an ordinary integral for mpmath.
- The reference for the data $e^r$: $-e^y/\pi\, (\mathrm{Ei}(hi - y) - \mathrm{Ei}(lo - y))$.
- The coarse steps $\{2: 1/32, 6: 1/32, 10: 1/7\}$: at $k = 10$ the errors at the fine step are about $5 \times 10^{-15}$, and the end orders scatter from $9.67$ to $10.08$ over nearby steps (see Spec changes for review, item 1).

- [ ] **Step 1: Write the failing tests**

In `tests/test_builtins.py`, replace:
```python
"""The built-in kernels 1 and 5 to 9 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform."""
```
with:
```python
"""The built-in kernels 1 and 5 to 11 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform."""
```

In `tests/test_builtins.py`, replace:
```python
    logs: int = 0  # the log factors at the least regular site, whose power of |log h| divides the error
```
with:
```python
    lo: float = 0.0  # the grid runs from lo to hi
    hi: float = L
    logs: int = 0  # the log factors at the least regular site, whose power of |log h| divides the error
    thetas: tuple[float, ...] = THETAS  # a principal value takes the outputs off the nodes
```

In `tests/test_builtins.py`, replace:
```python
    return mp.e**L * mp.log(L - y) - mp.exp(y) * mp.ei(L - y) - mp.log(y) + mp.exp(y) * mp.ei(-y)


CASES = {
```
with:
```python
    return mp.e**L * mp.log(L - y) - mp.exp(y) * mp.ei(L - y) - mp.log(y) + mp.exp(y) * mp.ei(-y)


def hilbert_reference(y, lo=0, hi=L):
    """The principal value of the integral of e^r / (pi (y - r)) over r from lo to hi, in exponential integrals."""
    return -mp.exp(y) / mp.pi * (mp.ei(hi - y) - mp.ei(lo - y))


CASES = {
```

In `tests/test_builtins.py`, replace:
```python
}


def uniform(h):
    return oc.grids.Uniform(h=h, n=round(L / h) + 1)
```
with:
```python
    "hilbert": Case(
        oc.kernels.hilbert(),
        np.exp,
        lambda y, r: mp.exp(r) / (mp.pi * (y - r)),
        hilbert_reference,
        -1.0,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 7},
        thetas=(0.5,),
    ),
    "finite_hilbert": Case(
        oc.kernels.finite_hilbert(),
        np.exp,
        lambda y, r: mp.exp(r) / (mp.pi * (y - r)),
        lambda y: hilbert_reference(y, -1, 1),
        -1.0,
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 7},
        lo=-1.0,
        hi=1.0,
        thetas=(0.5,),
    ),
}


def uniform(case, h):
    return oc.grids.Uniform(h=h, n=round((case.hi - case.lo) / h) + 1, start=case.lo)
```

In `tests/test_builtins.py`, replace:
```python
            for theta in THETAS
            for p in Sites(case.kernel, uniform(step), order=k, theta=theta).needed()
```
with:
```python
            for theta in case.thetas
            for p in Sites(case.kernel, uniform(case, step), order=k, theta=theta).needed()
```

In `tests/test_builtins.py`, replace:
```python
    return math.log2(coarse / fine)


@pytest.mark.parametrize(
```
with:
```python
    return math.log2(coarse / fine)


def pole(y, r):
    return np.where(y == r, np.nan, 1 / (np.pi * (y - r)))


@pytest.mark.parametrize(
```

In `tests/test_builtins.py`, replace:
```python
        (oc.kernels.logarithmic(), lambda y, r: np.log(np.abs(y - r))),
    ],
```
with:
```python
        (oc.kernels.logarithmic(), lambda y, r: np.log(np.abs(y - r))),
        (oc.kernels.hilbert(), pole),
        (oc.kernels.finite_hilbert(), pole),
    ],
```

In `tests/test_builtins.py`, replace:
```python
        "logarithmic",
    ],
```
with:
```python
        "logarithmic",
        "hilbert",
        "finite_hilbert",
    ],
```

In `tests/test_builtins.py`, replace:
```python
    assert np.allclose(got, expected, rtol=1e-15, atol=0)
```
with:
```python
    assert np.allclose(got, expected, rtol=1e-15, atol=0, equal_nan=True)
```

In `tests/test_builtins.py`, replace:
```python
        make(value)


@pytest.mark.parametrize("y", [0.3, 1.7])
```
with:
```python
        make(value)


def quadrature(case, y):
    """mpmath's integral of K f over the grid; the pieces at equal distances on both sides of y go in one integrand.

    That makes the principal value of the Hilbert kernels an ordinary integral.
    """

    def g(r):
        return case.integrand(y, r)

    if case.kernel.support == "r < y":
        return mp.quad(g, [case.lo, y])
    d = min(y - case.lo, case.hi - y)
    return mp.quad(g, [case.lo, y - d]) + mp.quad(g, [y + d, case.hi]) + mp.quad(lambda s: g(y - s) + g(y + s), [0, d])


@pytest.mark.parametrize("y", [0.3, 1.7])
```

In `tests/test_builtins.py`, replace:
```python
        v = mp.mpf(y)
        quad = mp.quad(lambda r: case.integrand(v, r), [0, v] if case.kernel.support == "r < y" else [0, v, L])
        assert abs(case.reference(v) / quad - 1) < 1e-31  # 9.1e-33 for kernel 8 at y = 1.7
```
with:
```python
        v = case.lo + mp.mpf(y) / L * (case.hi - case.lo)
        assert abs(case.reference(v) / quadrature(case, v) - 1) < 1e-31  # 9.1e-33 for kernel 8 at y = 1.7
```

In `tests/test_builtins.py`, replace:
```python
    grid = uniform(h)
    conv = oc.Conv(case.kernel, grid, order=k, output_shift=theta)
    inside = (conv.y > 0) & (conv.y < L)
```
with:
```python
    grid = uniform(case, h)
    conv = oc.Conv(case.kernel, grid, order=k, output_shift=theta)
    inside = (conv.y > case.lo) & (conv.y < case.hi)
```

In `tests/test_builtins.py`, replace:
```python
    start, end = y <= D, y >= L - D
    return error[start].max(), error[end].max(), error[~(start | end)].max()


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", [2, 6, 10])
@pytest.mark.parametrize("name", CASES)
```
with:
```python
    start, end = y <= case.lo + D, y >= case.hi - D
    return error[start].max(), error[end].max(), error[~(start | end)].max()


@pytest.mark.parametrize(("name", "theta"), [(name, theta) for name, case in CASES.items() for theta in case.thetas])
@pytest.mark.parametrize("k", [2, 6, 10])
```

In `tests/test_plan.py`, replace:
```python
        (
            (oc.Kernel(oc.Term(overflowing)), GRID),
```
with:
```python
        (
            (oc.kernels.hilbert(), GRID),
            {},
            ValueError,
            (
                r"the integral diverges at y = 0: the exponents at r = 0 add up to -1: a principal value needs both"
                r" sides of its point, and an output_shift such as output_shift=0\.5 moves the outputs off the grid ends$"
            ),
        ),
        (
            (oc.Kernel(oc.Term(overflowing)), GRID),
```

In `tests/test_plan.py`, replace:
```python
        "not-finite",
        "overflow",
```
with:
```python
        "not-finite",
        "principal-value-at-an-end",
        "overflow",
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --continue-on-collection-errors tests/test_builtins.py tests/test_plan.py`
Expected: `2 errors`: collecting each file fails with `AttributeError: module 'openconv.kernels' has no attribute 'hilbert'`.

- [ ] **Step 3: Add the kernels**

In `src/openconv/kernels/__init__.py`, replace:
```python
    gaussian,
```
with:
```python
    finite_hilbert,
    gaussian,
    hilbert,
```

In `src/openconv/kernels/__init__.py`, replace:
```python
    "gaussian",
```
with:
```python
    "finite_hilbert",
    "gaussian",
    "hilbert",
```

In `src/openconv/kernels/builtin.py`, replace:
```python
    return Kernel(Term(1.0, log(at=lambda y: y)), difference=True)


def abel() -> Kernel:
```
with:
```python
    return Kernel(Term(1.0, log(at=lambda y: y)), difference=True)


def hilbert() -> Kernel:
    """Kernel 10: 1 / (pi (y - r)), a principal value at y."""
    return Kernel(Term(-1 / math.pi, power(-1, at=lambda y: y, odd=True)), difference=True)


def finite_hilbert() -> Kernel:
    """Kernel 11: 1 / (pi (y - r)) on a grid from -1 to 1, where the principal value meets the ends."""
    return hilbert()


def abel() -> Kernel:
```

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_builtins.py tests/test_plan.py`
Expected: `1 failed, 131 passed`: `test_conv_rejects[principal-value-at-an-end]` fails with `AssertionError: Regex pattern did not match.`, since the message ends after 'the integral diverges at y = 0: the exponents at r = 0 add up to -1'.

- [ ] **Step 4: Add the hint for a principal value at a grid end**

In `src/openconv/trapezoid.py`, replace:
```python
                hint = f": an output_shift such as output_shift={self.other} moves the outputs off the points"
            raise ValueError(
```
with:
```python
                hint = f": an output_shift such as output_shift={self.other} moves the outputs off the points"
            elif x == i + self.shift and self.at_end(index, x) and converges(place.factor, (1, -1)):
                hint = (
                    ": a principal value needs both sides of its point, and an output_shift such as"
                    f" output_shift={self.other} moves the outputs off the grid ends"
                )
            raise ValueError(
```

In `src/openconv/trapezoid.py`, replace:
```python
        return False

    def vanishes(self, i: int, index: int, span: tuple[Fraction, Fraction]) -> bool:
```
with:
```python
        return False

    def at_end(self, index: int, x: Fraction) -> bool:
        """Whether x is a grid end that bounds the range of a term with support everywhere."""
        return self.kernel.support_of(self.kernel.terms[index]) == "all" and x in (0, self.grid.n - 1)

    def vanishes(self, i: int, index: int, span: tuple[Fraction, Fraction]) -> bool:
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_builtins.py tests/test_plan.py`
Expected: `132 passed`, in about 60 s.

- [ ] **Step 6: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `832 passed, 44 deselected`, in about 315 s.

- [ ] **Step 7: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/kernels/__init__.py src/openconv/kernels/builtin.py src/openconv/trapezoid.py tests/test_builtins.py tests/test_plan.py
git commit -q -m "feat(kernels): add the built-ins 10 and 11, with a hint for principal values at grid ends"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 5: The kernel as `value` in T, at merged sites and at plain nodes

**Files:**
- Modify: `src/openconv/kernels/terms.py`, `src/openconv/plan.py`, `src/openconv/trapezoid.py`
- Test: `tests/test_kernels.py`, `tests/test_plan.py`, `tests/test_trapezoid.py`

**Interfaces:**
- Consumes, from M2b and M3: `Kernel.value`, `Kernel.support`, `Kernel.support_of`, `inside(support, y, r)`, `Term.__call__` and `TOLERANCE` ($10^{-6}$) in `openconv.kernels.terms`; in `openconv.trapezoid`, `Place`, `Site`, `Sites.sites`, `Sites.nodes` (the left-out nodes as `(output, node, term, share)`), `Sites.not_finite`, `Sites.rule` and `homogeneous_core`.
- Produces, in `openconv.kernels.terms`:
  - `Kernel.value: Callable[[np.ndarray, np.ndarray], np.ndarray | float] | None`.
  - `Kernel.__call__(y, r)`: `value` within `Kernel.support` where it is given, else `by_terms`. A `value` with complex values raises `ValueError` "value returned complex values, but kernels are real".
  - `Kernel.by_terms(y, r) -> np.ndarray`: the sum of the terms, each zero outside its support.
- Produces, in `openconv.trapezoid`:
  - `Place.data: Factor`, the product of the data factors among a place's factors, and `Place.power(factor=None) -> Power`.
  - `Site.term: int | None`, where `None` is the kernel as a whole, and `Site.data: tuple[Power, ...]`, the data factors in $u$, which a merged site takes.
  - `Sites.merge(i, start)`: joins the sites of all terms at a data point or range end into one site with `term=None` and `loose=first.data`, where they agree (`shape(site) -> tuple[object, ...]`), hold only data factors, and have their stencil strictly inside every support (`Sites.within(i, nodes) -> bool`).
  - `Sites.plain() -> list[tuple[Term | None, tuple[np.ndarray, np.ndarray, np.ndarray]]]`: the left-out nodes as outputs, nodes and shares, per term or for the kernel as a whole (`None`).
  - `Sites.check_value(i, j)`: raises `ValueError` "the terms add up to {total} but value is {k} at y = {y}, r = {r}: the terms must add up to value near their points and at the ends of the range, where the rule takes them one by one (rule 3)".
  - `grouped(declared, at) -> tuple[dict[Fraction, list[Declared]], list[Declared]]` and `product(group, x, *, data=False) -> Factor`, as module functions.
  - With `value`, `homogeneous_core` is $e^u$ `value(1, e^u)` within the kernel's support, and the rule's supports are `{kernel.support}`.
- Produces, in `openconv.plan`: `Conv` accepts kernels with `value`. The `NotImplementedError` "kernels with value arrive in M4" is gone.

**Decisions.**
- $T$ sums `value` within the kernel's support. The corrections take the terms one by one at the sites of kernel points, whose $u$ holds each term's coefficient, and the kernel as a whole at merged sites and plain nodes. So the terms reach the rule only near their points (Section 6.1 as Task 7 amends it).
- `check_value` runs wherever the rule takes the terms one by one, and compares them with `value` relative to the larger of $\lvert \text{value} \rvert$ and the sum of the absolute terms, with `TOLERANCE`. It leaves out $r = y$ where a support ends, since each term counts from its own side there and `value` can take either. Without that, `test_value_can_take_either_side_where_the_supports_of_the_terms_meet[0.0]` fails.
- A `value` that is not finite away from the declared points raises with its own message: "value is not finite at {where}, away from the declared points: declare the point with power or log, or make value finite there". Complex values raise, and never lose their imaginary part.
- With `value`, the Toeplitz core of a homogeneous kernel on a Log grid is $e^u$ `value(1, e^u)`.
- `ty` needs the type of `value` widened to `np.ndarray | float`, since a constant `value` returns a float.
- Measured: `test_value_is_the_kernel_that_the_rule_sums` is exact to $2.8 \times 10^{-17}$, and with `order=0` the rule equals `np.trapezoid`. The shifts 0 and $\tfrac12$ of the kernel with two supports give $1.24 \times 10^{-10}$ and $1.10 \times 10^{-10}$.
- The `[value]` case of `test_conv_rejects`, which expected the `NotImplementedError` of M2b, now checks `value` against the terms: "the terms add up to 4.47214 but value is 8.94427 at y = 0, r = 0.05".

- [ ] **Step 1: Write the failing tests**

In `tests/test_kernels.py`, replace:
```python
    assert np.array_equal(below(Y, R), np.where(R < Y, 1.0, 0.0))


def test_true_flags_pass_on_samples():
```
with:
```python
    assert np.array_equal(below(Y, R), np.where(R < Y, 1.0, 0.0))


def test_kernel_is_value_within_its_support():
    """value gives the kernel, and by_terms the sum of the terms, which T and the sites use near the points."""
    kernel = Kernel(Term(1.0), value=lambda y, r: (r - y) ** 2, support="r < y")
    assert np.allclose(kernel(Y, R), np.where(R < Y, (R - Y) ** 2, 0.0), rtol=1e-15, atol=0)
    assert np.array_equal(kernel.by_terms(Y, R), np.where(R < Y, 1.0, 0.0))
    assert np.array_equal(Kernel(Term(1.0), value=lambda _y, _r: 2.0)(Y, R), np.full((3, 5), 2.0))


def test_true_flags_pass_on_samples():
```

In `tests/test_kernels.py`, replace:
```python
        Term(lambda y, _r: 1j * y)(Y, R)
```
with:
```python
        Term(lambda y, _r: 1j * y)(Y, R)


def test_value_must_return_real_values():
    with pytest.raises(ValueError, match="value returned complex values, but kernels are real"):
        Kernel(Term(1.0), value=lambda y, r: (r - y) * 1j)(Y, R)
```

In `tests/test_plan.py`, replace:
```python
    assert np.max(np.abs(other - exact)) < 1e-6  # 8.9e-8 at the last output


def infinite_at_half(_y, r):
```
with:
```python
    assert np.max(np.abs(other - exact)) < 1e-6  # 8.9e-8 at the last output


def test_value_is_the_kernel_that_the_rule_sums():
    """T sums value, and so do the sites at the grid ends, where the sites of all terms merge (spec 6.1 and 9.1).

    The one term, 1, has no points, so the rule never takes it: value (r - y)^2 is the kernel.
    """
    grid = oc.grids.Uniform(h=1 / 16, n=17)
    kernel = oc.Kernel(oc.Term(1.0), value=lambda y, r: (r - y) ** 2)
    got = oc.Conv(kernel, grid).execute(np.ones(grid.n))
    assert np.max(np.abs(got - ((1 - grid.r) ** 3 + grid.r**3) / 3)) < 1e-15
    plain = oc.Conv(kernel, grid, order=0).execute(np.ones(grid.n))
    assert np.allclose(plain, [np.trapezoid((grid.r - v) ** 2, grid.r) for v in grid.r], rtol=1e-14, atol=0)


@pytest.mark.parametrize("shift", [0.0, 0.5])
def test_value_can_take_either_side_where_the_supports_of_the_terms_meet(shift):
    """At r = y each term counts from its own side, so the check of value against the terms leaves r = y out."""
    grid = oc.grids.Uniform(h=1 / 16, n=17)
    kernel = oc.Kernel(
        oc.Term(lambda y, r: np.exp(r - y), support="r < y"),
        oc.Term(lambda y, r: 2 * np.exp(y - r), support="r > y"),
        value=lambda y, r: np.where(r < y, np.exp(r - y), 2 * np.exp(y - r)),
    )
    got = oc.Conv(kernel, grid, output_shift=shift).execute(np.ones(grid.n))
    y = grid.shifted(shift).r
    exact = 1 - np.exp(-y) + 2 * (1 - np.exp(y - 1))
    assert np.max(np.abs(got - exact)[y <= 1]) < 1e-9  # 1.2e-10


def infinite_at_half(_y, r):
```

In `tests/test_plan.py`, replace:
```python
        return np.sqrt(r - 0.5)


@pytest.mark.parametrize(
```
with:
```python
        return np.sqrt(r - 0.5)


def twice_the_pole(y, r):
    return 2 * np.abs(r - y) ** -0.5


@pytest.mark.parametrize(
```

In `tests/test_plan.py`, replace:
```python
            (oc.Kernel(oc.Term(1.0), value=lambda y, r: y + r), GRID),
            {},
            NotImplementedError,
            "kernels with value arrive in M4",
```
with:
```python
            (oc.Kernel(oc.Term(1.0, oc.power(-0.5, at=lambda y: y)), value=twice_the_pole), GRID),
            {},
            ValueError,
            r"the terms add up to 4\.47214 but value is 8\.94427 at y = 0, r = 0\.05: the terms must add up to value",
```

In `tests/test_plan.py`, replace:
```python
            r"not finite at y = 0, r = 0\.5, away from its declared points: declare the point with power or log$",
        ),
```
with:
```python
            r"not finite at y = 0, r = 0\.5, away from its declared points: declare the point with power or log$",
        ),
        (
            (oc.Kernel(oc.Term(1.0), value=infinite_at_half), GRID),
            {},
            ValueError,
            (
                r"value is not finite at y = 0, r = 0\.5, away from the declared points: declare the point with power"
                r" or log, or make value finite there$"
            ),
        ),
```

In `tests/test_plan.py`, replace:
```python
        "not-finite",
        "principal-value-at-an-end",
```
with:
```python
        "not-finite",
        "value-not-finite",
        "principal-value-at-an-end",
```

In `tests/test_trapezoid.py`, replace:
```python
    assert np.allclose(toeplitz.core(u), 2 * np.exp(2 * u) / np.sqrt(np.expm1(2 * u)), rtol=1e-14, atol=0)


@pytest.mark.parametrize(
```
with:
```python
    assert np.allclose(toeplitz.core(u), 2 * np.exp(2 * u) / np.sqrt(np.expm1(2 * u)), rtol=1e-14, atol=0)


def test_homogeneous_core_takes_value():
    """With value, the core is e^u value(1, e^u) = e^u (1 / e^u)^2 = e^(-u); the term 1 would give e^u."""
    kernel = Kernel(Term(1.0), value=lambda y, r: (y / r) ** 2, homogeneous=0)
    toeplitz = Sites(kernel, LOG, order=0).rule().points.toeplitz
    assert toeplitz is not None
    u = np.linspace(-1.0, 1.0, 21)
    assert np.allclose(toeplitz.core(u), np.exp(-u), rtol=1e-14, atol=0)


@pytest.mark.parametrize(
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --continue-on-collection-errors tests/test_kernels.py tests/test_plan.py tests/test_trapezoid.py`
Expected: `8 failed, 151 passed, 1 deselected`:
- `test_value_is_the_kernel_that_the_rule_sums`, both cases of `test_value_can_take_either_side_where_the_supports_of_the_terms_meet`, and `test_conv_rejects[value]` and `[value-not-finite]` fail with `NotImplementedError: kernels with value arrive in M4: declare the kernel by its terms meanwhile`;
- `test_kernel_is_value_within_its_support` fails with `AssertionError: assert False`, since the term 1 is used within the support;
- `test_homogeneous_core_takes_value` fails with `assert False`, since the core gives $e^u$;
- `test_value_must_return_real_values` fails with `Failed: DID NOT RAISE ValueError`.

- [ ] **Step 3: Take value for the kernel**

In `src/openconv/kernels/terms.py`, replace:
```python
    terms: tuple[Term, ...]
    value: Callable[[np.ndarray, np.ndarray], np.ndarray] | None
```
with:
```python
    terms: tuple[Term, ...]
    value: Callable[[np.ndarray, np.ndarray], np.ndarray | float] | None
```

In `src/openconv/kernels/terms.py`, replace:
```python
        value: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
```
with:
```python
        value: Callable[[np.ndarray, np.ndarray], np.ndarray | float] | None = None,
```

In `src/openconv/kernels/terms.py`, replace:
```python
    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        """The sum of the terms, each zero outside its support."""
```
with:
```python
    def __call__(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        """value within the kernel's support if given, else the sum of the terms (spec 6.1)."""
        y, r = np.asarray(y, float), np.asarray(r, float)
        if self.value is None:
            return self.by_terms(y, r)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            v = np.asarray(self.value(y, r))
        if np.iscomplexobj(v):
            raise ValueError("value returned complex values, but kernels are real")
        v = np.broadcast_to(v.astype(float), np.broadcast_shapes(y.shape, r.shape))
        return np.where(inside(self.support, y, r), v, 0.0)

    def by_terms(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        """The sum of the terms, each zero outside its support."""
```

In `src/openconv/plan.py`, delete these lines:
```python
        if kernel.value is not None:
            raise NotImplementedError("kernels with value arrive in M4: declare the kernel by its terms meanwhile")
```

In `src/openconv/trapezoid.py`, replace:
```python
from dataclasses import dataclass
```
with:
```python
from dataclasses import dataclass, replace
```

In `src/openconv/trapezoid.py`, replace:
```python
from openconv.kernels.terms import Kernel, Power, Term, inside
```
with:
```python
from openconv.kernels.terms import TOLERANCE, Kernel, Power, Term, inside
```

In `src/openconv/trapezoid.py`, replace:
```python
    rank: int

    def power(self) -> Power:
        """The product of the factors as one power, to evaluate in u."""
        f = self.factor
```
with:
```python
    data: Factor  # the product of the data factors among them
    rank: int

    def power(self, factor: Factor | None = None) -> Power:
        """A product of the factors here, by default all of them, as one power to evaluate in u."""
        f = self.factor if factor is None else factor
```

In `src/openconv/trapezoid.py`, replace:
```python
    term: int
```
with:
```python
    term: int | None  # None: every term at once, from the kernel
```

In `src/openconv/trapezoid.py`, replace:
```python
    loose: tuple[Power, ...]  # in u: the later sites, the other outside points and the far points


class Sites:
```
with:
```python
    loose: tuple[Power, ...]  # in u: the later sites, the other outside points and the far points
    data: tuple[Power, ...]  # the data factors in u, which a site of every term takes


class Sites:
```

In `src/openconv/trapezoid.py`, replace:
```python
        for index, declared in enumerate(self.declared):
            self.term(i, index, declared, at, left)
```
with:
```python
        start = len(self.sites)
        for index, declared in enumerate(self.declared):
            self.term(i, index, declared, at, left)
        self.merge(i, start)
```

In `src/openconv/trapezoid.py`, delete these lines:
```python
        alpha = sum((Fraction(p.alpha) for p, _ in group), Fraction(0))
        odd = sum(p.odd for p, _ in group) % 2 == 1
```

In `src/openconv/trapezoid.py`, replace:
```python
        factor = Factor(alpha, x, logs, odd=odd)
        rank = END if factor.trivial else KERNEL if any(kernel for _, kernel in group) else DATA
        return Place(x, where, r, factor, rank)
```
with:
```python
        factor = product(group, x)
        rank = END if factor.trivial else KERNEL if any(kernel for _, kernel in group) else DATA
        return Place(x, where, r, factor, product(group, x, data=True), rank)
```

In `src/openconv/trapezoid.py`, replace:
```python
        groups: dict[Fraction, list[Declared]] = {}
        far: list[Power] = []
        for d in declared:
            x = at[d[0]]
            if x is None:
                far.append(d[0])
            else:
                groups.setdefault(x, []).append(d)
```
with:
```python
        groups, far = grouped(declared, at)
```

In `src/openconv/trapezoid.py`, replace:
```python
        far: tuple[Power, ...],
```
with:
```python
        far: tuple[Declared, ...],
```

In `src/openconv/trapezoid.py`, replace:
```python
            self.sites.append(Site(i, index, problem, base, offsets, mine, (*(q.power() for q in loose), *far)))
```
with:
```python
            data = [q.power(q.data) for q in places.values() if q not in mine and not q.data.trivial]
            data += [p for p, kernel in far if not kernel]
            loose_powers = (*(q.power() for q in loose), *(p for p, _ in far))
            self.sites.append(Site(i, index, problem, base, offsets, mine, loose_powers, tuple(data)))

    def merge(self, i: int, start: int) -> None:
        """The sites of every term at a data point or range end as one site of the kernel, where they agree (spec 10).

        They agree in problem, stencil and held points (data factors only), and the stencil lies inside every support.
        Then u takes the kernel as a whole, from value where given, so terms that cancel (kernel 4) lose no digits.
        """
        count = len(self.kernel.terms)
        if count == 1 and self.kernel.value is None:
            return
        groups: dict[Fraction, list[int]] = {}
        for number in range(start, len(self.sites)):
            place = self.sites[number].held[0]
            if place.rank in (DATA, END):
                groups.setdefault(place.x, []).append(number)
        gone: set[int] = set()
        joined: list[Site] = []
        for group in groups.values():
            first, *rest = (self.sites[n] for n in group)
            if len(group) != count or any(shape(s) != shape(first) for s in rest):
                continue
            if any(q.factor != q.data for q in first.held) or not self.within(i, first.base + np.array(first.offsets)):
                continue
            gone.update(group)
            joined.append(replace(first, term=None, loose=first.data))
        self.sites[start:] = [s for n, s in enumerate(self.sites[start:], start) if n not in gone] + joined

    def within(self, i: int, nodes: np.ndarray) -> bool:
        """Whether the nodes lie strictly inside the support of the kernel and of every term, at output i."""
        y, r = self.y[i], self.grid.r[nodes]
        supports = {self.kernel.support, *(self.kernel.support_of(t) for t in self.kernel.terms)}
        return all(bool(np.all(inside(s, y, r))) for s in supports)
```

In `src/openconv/trapezoid.py`, replace:
```python
        u = self.kernel.terms[site.term].coefficient_at(y, r) * grid.map.dphi(t) * self.scale[i]
```
with:
```python
        term = None if site.term is None else self.kernel.terms[site.term]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            k = self.kernel(y, r) if term is None else term.coefficient_at(y, r)
        u = k * grid.map.dphi(t) * self.scale[i]
```

In `src/openconv/trapezoid.py`, replace:
```python
            raise self.not_finite(i, int(nodes[bad][0]), self.kernel.terms[site.term])
```
with:
```python
            raise self.not_finite(i, int(nodes[bad][0]), term)
```

In `src/openconv/trapezoid.py`, replace:
```python
        where = f"y = {y:.6g}, r = {r:.6g}"
        support = "all" if term is None else self.kernel.support_of(term)
```
with:
```python
        where = f"y = {y:.6g}, r = {r:.6g}"
        if term is None and self.kernel.value is not None and not np.isfinite(here):
            return ValueError(
                f"value is not finite at {where}, away from the declared points: declare the point with power or"
                " log, or make value finite there",
            )
        support = "all" if term is None else self.kernel.support_of(term)
```

In `src/openconv/trapezoid.py`, replace:
```python
        solved: dict[tuple[str, tuple[int, ...]], dict[tuple[int, ...], np.ndarray]] = {}
        for site in self.sites:
```
with:
```python
        solved: dict[tuple[str, tuple[int, ...]], dict[tuple[int, ...], np.ndarray]] = {}
        used = [(np.zeros(0, int), np.zeros(0, int))]  # the outputs and nodes where the terms count one by one
        for site in self.sites:
```

In `src/openconv/trapezoid.py`, replace:
```python
        for index, term in enumerate(self.kernel.terms):
            mine = [(i, j, share) for i, j, k, share in self.nodes if k == index]
            if not mine:
                continue
            i, j, share = (np.array(v) for v in zip(*mine, strict=True))
            y, r = self.y[i], grid.r[j]
            with np.errstate(divide="ignore", invalid="ignore"):
                v = term(y, r) * self.data(r) * grid.map.dphi(grid.t[j]) * self.scale[i]
```
with:
```python
            if site.term is not None:
                used.append((np.full(len(nodes), site.output), nodes))
        for term, (i, j, share) in self.plain():
            y, r = self.y[i], grid.r[j]
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                v = (self.kernel(y, r) if term is None else term(y, r)) * self.data(r) * grid.map.dphi(grid.t[j])
            v = v * self.scale[i]
```

In `src/openconv/trapezoid.py`, replace:
```python
            vals.append(h * share * v)
        corrections = sparse.coo_array(
```
with:
```python
            vals.append(h * share * v)
            if term is not None:
                used.append((i, j))
        if self.kernel.value is not None:
            self.check_value(np.concatenate([u[0] for u in used]), np.concatenate([u[1] for u in used]))
        corrections = sparse.coo_array(
```

In `src/openconv/trapezoid.py`, replace:
```python
        supports = {self.kernel.support_of(term) for term in self.kernel.terms}
        points = Points(
```
with:
```python
        supports = {self.kernel.support_of(term) for term in self.kernel.terms}
        if self.kernel.value is not None:
            supports = {self.kernel.support}
        points = Points(
```

In `src/openconv/trapezoid.py`, replace:
```python

def polynomial(p: Power) -> bool:
    """Whether a factor is a polynomial in r, smooth everywhere: no logs, an integer power, odd with odd powers."""
    return p.logs == 0 and p.alpha >= 0 and float(p.alpha).is_integer() and (int(p.alpha) % 2 == 1) == p.odd
```
with:
```python
    def plain(self) -> list[tuple[Term | None, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """The left-out nodes where C adds the plain rule: outputs, nodes and shares, per term or for all at once.

        A node that every term leaves to the plain rule with one share, strictly inside every support, takes the
        kernel as a whole, as a site of every term does.
        """
        shares: dict[tuple[int, int], dict[int, float]] = {}
        for i, j, index, share in self.nodes:
            shares.setdefault((i, j), {})[index] = share
        count, whole = len(self.kernel.terms), len(self.kernel.terms) > 1 or self.kernel.value is not None
        groups: dict[int | None, list[tuple[int, int, float]]] = {}
        for (i, j), by_term in shares.items():
            one = set(by_term.values())
            if whole and len(by_term) == count and len(one) == 1 and self.within(i, np.array([j])):
                groups.setdefault(None, []).append((i, j, one.pop()))
            else:
                for index, share in by_term.items():
                    groups.setdefault(index, []).append((i, j, share))
        out = []
        for index, entries in groups.items():
            i, j, share = (np.array(v) for v in zip(*entries, strict=True))
            out.append((None if index is None else self.kernel.terms[index], (i, j, share)))
        return out

    def check_value(self, i: np.ndarray, j: np.ndarray) -> None:
        """The terms must add up to value wherever the rule takes them one by one (spec 6.2, rule 3).

        Where a support ends, at r = y, each term counts from its own side, and value can jump there.
        """
        y, r = self.y[i], self.grid.r[j]
        supports = {self.kernel.support, *(self.kernel.support_of(t) for t in self.kernel.terms)}
        ends = (r == y) & (supports != {"all"})
        with np.errstate(all="ignore"):
            k = self.kernel(y, r)
            parts = [np.where(inside(self.kernel.support_of(t), y, r), t(y, r), 0.0) for t in self.kernel.terms]
            total = np.sum(parts, axis=0)
            size = np.maximum(np.abs(k), np.sum(np.abs(parts), axis=0))
            bad = np.isfinite(k) & np.isfinite(size) & (np.abs(k - total) > TOLERANCE * size) & ~ends
        if bad.any():
            m = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"the terms add up to {total[m]:.6g} but value is {k[m]:.6g} at y = {y[m]:.6g}, r = {r[m]:.6g}:"
                " the terms must add up to value near their points and at the ends of the range, where the rule"
                " takes them one by one (rule 3)",
            )


def polynomial(p: Power) -> bool:
    """Whether a factor is a polynomial in r, smooth everywhere: no logs, an integer power, odd with odd powers."""
    return p.logs == 0 and p.alpha >= 0 and float(p.alpha).is_integer() and (int(p.alpha) % 2 == 1) == p.odd


def grouped(
    declared: list[Declared],
    at: dict[Power, Fraction | None],
) -> tuple[dict[Fraction, list[Declared]], list[Declared]]:
    """The factors of a term by their position in steps, and the far ones."""
    groups: dict[Fraction, list[Declared]] = {}
    far: list[Declared] = []
    for d in declared:
        x = at[d[0]]
        if x is None:
            far.append(d)
        else:
            groups.setdefault(x, []).append(d)
    return groups, far


def product(group: list[Declared], x: Fraction, *, data: bool = False) -> Factor:
    """The factors of group multiplied, as one factor at x, or only the data factors."""
    group = [(p, kernel) for p, kernel in group if not (data and kernel)]
    alpha = sum((Fraction(p.alpha) for p, _ in group), Fraction(0))
    odd = sum(p.odd for p, _ in group) % 2 == 1
    return Factor(alpha, x, sum(p.logs for p, _ in group), odd=odd)


def shape(site: Site) -> tuple[object, ...]:
    """What the sites of the terms at one place share when they merge: problem, stencil and the points they hold."""
    return (site.problem.key, site.base, site.offsets, tuple((q.x, q.factor, q.data, q.rank) for q in site.held))
```

In `src/openconv/trapezoid.py`, replace:
```python
    e, one = np.exp(u), np.ones(u.shape)
    out = np.zeros(u.shape)
```
with:
```python
    e, one = np.exp(u), np.ones(u.shape)
    if kernel.value is not None:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return e * np.where(inside(kernel.support, np.zeros(u.shape), u), kernel.value(one, e), 0.0)
    out = np.zeros(u.shape)
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_kernels.py tests/test_plan.py tests/test_trapezoid.py`
Expected: `159 passed, 1 deselected`, in about 94 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `839 passed, 44 deselected`, in about 317 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/kernels/terms.py src/openconv/plan.py src/openconv/trapezoid.py tests/test_kernels.py tests/test_plan.py tests/test_trapezoid.py
git commit -q -m "feat(kernels): take value for the kernel in T, at merged sites and at plain nodes"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 6: Kernel 4, with kinks as sites and in u

**Files:**
- Modify: `src/openconv/kernels/__init__.py`, `src/openconv/kernels/builtin.py`, `src/openconv/trapezoid.py`, `src/openconv/weights/problem.py`
- Test: `tests/test_builtins.py`, `tests/test_fmm.py`, `tests/test_trapezoid.py`

**Interfaces:**
- Consumes, from Task 5: `Place.data`, `Site.term` (`None` at merged sites), `Sites.merge`, `Sites.within`, `Sites.check_value`, `grouped` and `product`. From Task 4: `Case` with `lo`, `hi` and `thetas`, and `uniform(case, h)`. From M2b: `Sites.place`, `Sites.term`, `Sites.correct`, `Sites.stencil`, `sides(x, lo, hi)`, `Problem.range` and `Earlier`; `BUILT_INS` and `test_every_output_meets_criterion_4_on_the_built_ins` of `tests/test_fmm.py` (M3).
- Produces, in `openconv.kernels` (and `openconv.kernels.builtin`): `exponential(kappa: float) -> Kernel`: kernel 4, `Term(cosh(kappa (r - y)))` plus `Term(-kappa sinh(x) / x, power(1, at=y))` with $x = \kappa (r - y)$, `value` $e^{-\kappa \lvert r - y \rvert}$ and `difference=True`. `kappa` must be positive.
- Produces, in `openconv.weights.problem`: `summed(sides, earlier) -> tuple[float | Fraction, float | Fraction]`: the range that a site with these sides sums over, cut at the one-sided earlier sites, given as `(position, sides)`. `Problem.range` uses it.
- Produces, in `openconv.trapezoid`:
  - `KERNEL, DATA, KINK, END = 0, 1, 2, 3`: the ranks of sites.
  - `Place.kernel -> Factor`: the kernel's factors at a place, without the data factors. `Place.kink -> bool`: whether they are a kink.
  - `Sites.place(i, x, group, *, kink=False) -> Place`: a data point on a kink of any term ranks `KINK`.
  - `Sites.term(i, index, at, kinks, left)`: `kinks` holds the positions of the kinks of all terms.
  - `Sites.crossed(i, ordered, outer, span) -> list[Place]`: the outside points on a side that a site other than a range end sums over. Kinks among them go into $u$ at every site. Any other point raises `NotImplementedError` "the point r = {point} lies outside the range of the integral but on a side that the site at r = {site} sums over (y = {y}): such points arrive in M4", and a crossed kink within the hull of any stencil raises `NotImplementedError` "the kink at r = {point} lies outside the range of the integral but within the stencil of a site (y = {y}): such points arrive in M4".
  - `kernel_power(group) -> tuple[Fraction, int]` and `kinked(alpha, logs) -> bool`.
  - `Sites.held` is gone; `crossed` and `summed` take its place.

**Decisions.**
- With `value`, the kink gives $k + 2$ away from grid ends: on the line from $-6$ to $6$ the orders are $4.00$ for $k = 2$, and $7.91$ to $8.00$ for $k = 6$. Grid ends give $k + 1$ at every output, so the case of kernel 4 on the natural grid predicts with `alpha` $0.0$.
- The terms grow like $e^{\kappa \lvert r - y \rvert}$ and cancel. At $\kappa = 10$ and $h = 1/64$ on $[0, 3]$ the largest error is $1.38 \times 10^{-7}$ with `value`, against $0.306$ from the terms alone.
- Kinks rank after data points. A data point on a kink ranks `KINK` in every term, also in the terms without the kink, so all terms order their sites alike and their sites at the point can merge.
- A grid end keeps the data factors in $W$, and puts the kinks off the hull of its stencil into $u$. On its stencil a kink is a polynomial, and a grid end is no earlier site of any other site.
- An outside kink on a summed side goes into $u$ at every site: in `test_kink_past_the_grid_end_goes_into_u` the error is $1.1 \times 10^{-16}$. A crossed kink within the hull of any stencil raises. A first version checked only the stencil of the site itself, and gave silent errors of $7.5 \times 10^{-6}$ and $3.9 \times 10^{-5}$ in the two cases of `test_planner_rejects`.
- The test constants: $\kappa = 2$ and the coarse steps $\{2: 1/32, 6: 1/32, 10: 1/4\}$ on the natural grid; `LINE` $= \{2: 1/16, 6: 1/16\}$ on the line. The data point $\sqrt{r}$ at the kink of the output $y = 0$ gives $1.6 \times 10^{-13}$ at $\kappa = 2$ and $1.2 \times 10^{-6}$ at $\kappa = 20$.
- `BUILT_INS` of `tests/test_fmm.py` gains the five kernels of this plan. Kernels 7, 9, 10 and 11 pass there since Tasks 3 and 4, and kernel 4 needs this task.

- [ ] **Step 1: Write the failing tests**

In `tests/test_builtins.py`, replace:
```python
"""The built-in kernels 1 and 5 to 11 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform."""
```
with:
```python
"""The built-in kernels 1 and 4 to 11 (spec Sections 3, 6.5 and 14): formulas, references and orders on Uniform."""
```

In `tests/test_builtins.py`, replace:
```python
SIGMA = TAU = NU = ALPHA = 0.5
L, D = 3.0, 0.5  # the grid runs from 0 to L, and outputs within D of an end are near it
```
with:
```python
SIGMA = TAU = NU = ALPHA = 0.5
KAPPA = 2.0
L, D = 3.0, 0.5  # the grid runs from 0 to L, and outputs within D of an end are near it
```

In `tests/test_builtins.py`, replace:
```python
    return mp.exp(-c * m * (y - m)) * mp.sqrt(mp.pi / c) / 2 * (mp.erf(mp.sqrt(c) * (L - m)) + mp.erf(mp.sqrt(c) * m))


def causal_reference(y):
```
with:
```python
    return mp.exp(-c * m * (y - m)) * mp.sqrt(mp.pi / c) / 2 * (mp.erf(mp.sqrt(c) * (L - m)) + mp.erf(mp.sqrt(c) * m))


def exponential_reference(y, kappa=KAPPA, lo=0, hi=L):
    """The integral of exp(-kappa |y - r| - r^2) over r from lo to hi, in erfc, which keeps its digits at large kappa."""
    below = mp.exp(-kappa * y) * (mp.erfc(kappa / 2 - min(y, hi)) - mp.erfc(kappa / 2 - lo)) if y > lo else 0
    above = mp.exp(kappa * y) * (mp.erfc(max(y, lo) + kappa / 2) - mp.erfc(hi + kappa / 2)) if y < hi else 0
    return mp.sqrt(mp.pi) / 2 * mp.exp(kappa**2 / 4) * (below + above)


def causal_reference(y):
```

In `tests/test_builtins.py`, replace:
```python
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 8},
    ),
    "causal_exponential": Case(
```
with:
```python
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 8},
    ),
    "exponential": Case(
        oc.kernels.exponential(KAPPA),
        lambda r: np.exp(-(r**2)),
        lambda y, r: mp.exp(-KAPPA * abs(y - r) - r**2),
        exponential_reference,
        0.0,  # the kink gives k + 2 (rule 5), but the grid ends give k + 1 at every output
        {2: 1 / 32, 6: 1 / 32, 10: 1 / 4},
    ),
    "causal_exponential": Case(
```

In `tests/test_builtins.py`, replace:
```python
@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of every plan below, computed in parallel: Conv computes what is missing one by one."""
    prefetch(
        [
            p
            for case in CASES.values()
            for k, h in case.steps.items()
            for step in (h, h / 2)
            for theta in case.thetas
            for p in Sites(case.kernel, uniform(case, step), order=k, theta=theta).needed()
```
with:
```python
def line(h):
    """The grid from -6 to 6, on which exp(-r^2) is below rounding at the ends."""
    return oc.grids.Uniform(h=h, n=round(12 / h) + 1, start=-6.0)


LINE = {2: 1 / 16, 6: 1 / 16}  # the coarse steps of kernel 4 on the line
POINT = oc.Form(oc.power(0.5, at=0))  # the data sqrt(r) exp(-r^2)


@pytest.fixture(autouse=True, scope="module")
def _moments():
    """The moments of every plan below, computed in parallel: Conv computes what is missing one by one."""
    plans = [
        (case.kernel, uniform(case, step), k, theta, None)
        for case in CASES.values()
        for k, h in case.steps.items()
        for step in (h, h / 2)
        for theta in case.thetas
    ]
    plans += [
        (CASES["exponential"].kernel, line(s), k, t, None) for k, h in LINE.items() for s in (h, h / 2) for t in THETAS
    ]
    plans += [(CASES["exponential"].kernel, uniform(CASES["exponential"], 1 / 64), 6, 0.0, POINT)]
    prefetch(
        [
            p
            for kernel, grid, k, theta, data in plans
            for p in Sites(kernel, grid, order=k, theta=theta, data=data).needed()
```

In `tests/test_builtins.py`, replace:
```python
        (oc.kernels.gaussian(0.5), lambda y, r: np.exp(-2 * (y - r) ** 2)),
        (oc.kernels.causal_exponential(0.5), lambda y, r: np.where(r < y, np.exp(2 * (r - y)), 0.0)),
```
with:
```python
        (oc.kernels.gaussian(0.5), lambda y, r: np.exp(-2 * (y - r) ** 2)),
        (oc.kernels.exponential(2.0), lambda y, r: np.exp(-2 * np.abs(y - r))),
        (oc.kernels.causal_exponential(0.5), lambda y, r: np.where(r < y, np.exp(2 * (r - y)), 0.0)),
```

In `tests/test_builtins.py`, replace:
```python
        "gaussian",
        "causal_exponential",
```
with:
```python
        "gaussian",
        "exponential",
        "causal_exponential",
```

In `tests/test_builtins.py`, replace:
```python
        (oc.kernels.gaussian, "1", "sigma must be a positive finite number, got '1'"),
        (oc.kernels.causal_exponential, -1.0, "tau must be a positive finite number, got -1.0"),
```
with:
```python
        (oc.kernels.gaussian, "1", "sigma must be a positive finite number, got '1'"),
        (oc.kernels.exponential, 0.0, "kappa must be a positive finite number, got 0.0"),
        (oc.kernels.causal_exponential, -1.0, "tau must be a positive finite number, got -1.0"),
```

In `tests/test_builtins.py`, replace:
```python
    assert order(far, far_fine) >= k + 1 + case.alpha - 0.3
```
with:
```python
    assert order(far, far_fine) >= k + 1 + case.alpha - 0.3


@pytest.mark.parametrize("theta", THETAS)
@pytest.mark.parametrize("k", LINE)
def test_exponential_reaches_k_plus_2_at_its_kink(k, theta):
    """Rule 5: away from grid ends the kink of kernel 4 gives the order k + 2, here with the data exp(-r^2)."""
    errors = []
    for h in (LINE[k], LINE[k] / 2):
        grid = line(h)
        conv = oc.Conv(CASES["exponential"].kernel, grid, order=k, output_shift=theta)
        near = np.abs(conv.y) <= 1
        with mp.workdps(30):
            exact = np.array([float(exponential_reference(mp.mpf(v), lo=-mp.inf, hi=mp.inf)) for v in conv.y[near]])
        errors.append(np.max(np.abs(conv.execute(np.exp(-(grid.r**2)))[near] / exact - 1)))
    assert order(*errors) >= k + 2 - 0.3


def test_exponential_keeps_its_digits_where_its_terms_cancel():
    """At kappa L = 30 the terms of kernel 4 reach cosh(30) and cancel to exp(-30), so the rule takes value there."""
    kernel, grid = oc.kernels.exponential(10.0), oc.grids.Uniform(h=1 / 64, n=193)
    f = np.exp(-(grid.r**2))
    with mp.workdps(30):
        exact = np.array([float(exponential_reference(mp.mpf(v), 10)) for v in grid.r])
    size = np.abs(kernel(grid.r[:, None], grid.r[None, :]) * f).sum(axis=1) / 64
    by_terms = oc.Kernel(*kernel.terms, difference=True)
    got = {k: oc.Conv(k, grid).execute(f) for k in (kernel, by_terms)}
    assert np.max(np.abs(got[kernel] - exact) / np.maximum(np.abs(exact), size)) < 1e-6
    assert np.max(np.abs(got[by_terms] - exact) / np.maximum(np.abs(exact), size)) > 0.1


@pytest.mark.parametrize("kappa", [2.0, 20.0])
def test_exponential_meets_a_data_point_at_the_output(kappa):
    """At y = 0 the data point sqrt(r) lies on the kink: the site there ranks with the kink, and each term keeps its own."""
    grid = uniform(CASES["exponential"], 1 / 64)
    got = oc.Conv(oc.kernels.exponential(kappa), grid, data=POINT).execute(np.exp(-(grid.r**2)))[0]
    with mp.workdps(30):
        exact = mp.quad(lambda r: mp.exp(-kappa * r - r**2) * mp.sqrt(r), [0, L])
    assert abs(got / float(exact) - 1) < 1e-5
```

In `tests/test_fmm.py`, replace:
```python
    "causal-exponential": (builtin.causal_exponential(0.01), UNIFORM, 0.0),
    "running-integral": (builtin.running_integral(), UNIFORM, 0.5),
    "riemann-liouville": (builtin.riemann_liouville(0.25), UNIFORM, 0.0),
```
with:
```python
    "exponential": (builtin.exponential(20.0), UNIFORM, 0.0),
    "causal-exponential": (builtin.causal_exponential(0.01), UNIFORM, 0.0),
    "running-integral": (builtin.running_integral(), UNIFORM, 0.5),
    "riesz": (builtin.riesz(0.5), UNIFORM, 0.25),
    "riemann-liouville": (builtin.riemann_liouville(0.25), UNIFORM, 0.0),
    "logarithmic": (builtin.logarithmic(), UNIFORM, 0.0),
    "hilbert": (builtin.hilbert(), UNIFORM, 0.5),
    "finite-hilbert": (builtin.finite_hilbert(), grids.Uniform(h=2 / N, n=N, start=-1.0), 0.5),
```

In `tests/test_trapezoid.py`, replace:
```python
        exact = quad(lambda r, v=v: abs(r - v) ** -0.5 * mp.sqrt(r) * mp.log(r) * poly(r), 0, v, 1)
        assert abs(got[i] - exact) < 1e-14
```
with:
```python
        exact = quad(lambda r, v=v: abs(r - v) ** -0.5 * mp.sqrt(r) * mp.log(r) * poly(r), 0, v, 1)
        assert abs(got[i] - exact) < 1e-14


def test_kink_past_the_grid_end_goes_into_u():
    """At theta = 1/2 the last output and its kink lie past the grid end: every site takes the kink in u (spec 9.1)."""
    kernel = Kernel(Term(1.0, power(1, at=lambda y: y)))
    y = GRID.shifted(0.5).r
    got = apply(planned(kernel, GRID, theta=0.5, data=Form(power(0.5, at=0))), poly(GRID.r, POLY[:5]))
    for i, v in enumerate(y):
        exact = quad(lambda r, v=v: abs(r - v) * mp.sqrt(r) * poly(r, POLY[:5]), *sorted({0.0, min(v, 1.0), 1.0}))
        assert abs(got[i] - exact) < 1e-14
```

In `tests/test_trapezoid.py`, replace:
```python
        ),
    ],
```
with:
```python
        ),
        (
            Kernel(Term(1.0, power(1, at=0.2)), support="r < y"),
            GRID,
            {"data": Form(power(0.5, at=0))},
            NotImplementedError,
            r"the kink at r = 0\.2 lies outside the range of the integral but within the stencil of a site \(y = 0\.05\): such points arrive in M4$",
        ),
        (
            Kernel(Term(1.0, power(1, at=0.75)), support="r < y"),
            GRID,
            {"data": Form(power(0.5, at=0))},
            NotImplementedError,
            r"the kink at r = 0\.75 lies outside the range of the integral but within the stencil of a site \(y = 0\.65\): such points arrive in M4$",
        ),
    ],
```

In `tests/test_trapezoid.py`, replace:
```python
        "past-the-end-outside",
    ],
```
with:
```python
        "past-the-end-outside",
        "kink-in-a-data-stencil",
        "kink-in-a-range-end-stencil",
    ],
```

In `tests/test_trapezoid.py`, replace:
```python
    assert mapped[0] < 20 * grid.n


UNIFORM = grids.Uniform(h=0.05, n=40, start=-1.0)
```
with:
```python
    assert mapped[0] < 20 * grid.n


def sites_at(sites, i):
    """The places and terms of the sites of output i."""
    return {(s.held[0].x, s.term) for s in sites if s.output == i}


def test_range_ends_of_every_term_merge_into_one_site():
    """Kernel 4's terms meet at each grid end in one site of the kernel, whose u takes value (spec 9.1 and 10).

    Where the kink lies in the stencil of a grid end, the terms hold different points there and keep their sites.
    """
    sites = Sites(builtin.exponential(2.0), GRID).sites
    assert sites_at(sites, 10) == {(0, None), (10, 1), (20, None)}
    assert sites_at(sites, 2) == {(0, 0), (0, 1), (2, 1), (20, None)}


def test_data_points_of_every_term_merge_into_one_site():
    """A data point merges like a grid end; on the kink at the output it ranks with the kink, so the terms keep theirs."""
    sites = Sites(builtin.exponential(2.0), GRID, data=Form(power(0.5, at=0.0))).sites
    assert sites_at(sites, 2) == {(0, None), (2, 1), (20, None)}
    assert sites_at(sites, 0) == {(0, 0), (0, 1), (20, None)}


UNIFORM = grids.Uniform(h=0.05, n=40, start=-1.0)
```

- [ ] **Step 2: Run them to see them fail**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q --continue-on-collection-errors tests/test_builtins.py tests/test_fmm.py tests/test_trapezoid.py`
Expected: `5 failed, 57 passed, 1 deselected, 2 errors`:
- collecting `tests/test_builtins.py` fails with `AttributeError: module 'openconv.kernels' has no attribute 'exponential'`, and `tests/test_fmm.py` with `AttributeError: module 'openconv.kernels.builtin' has no attribute 'exponential'`;
- `test_kink_past_the_grid_end_goes_into_u` fails with `NotImplementedError: the point r = 1.025 lies outside the range of the integral but on a side that the site at r = 0 sums over (y = 1.025): such points arrive in M4, and output_shift=0 keeps the outputs on the grid`;
- `test_planner_rejects[kink-in-a-data-stencil]` and `[kink-in-a-range-end-stencil]` fail with `AssertionError: Regex pattern did not match.`, since the messages begin 'the point r = 0.2' and 'the point r = 0.75', both with '(y = 0.05)';
- `test_range_ends_of_every_term_merge_into_one_site` and `test_data_points_of_every_term_merge_into_one_site` fail with `AttributeError: module 'openconv.kernels.builtin' has no attribute 'exponential'`.

- [ ] **Step 3: Add the kernel and the kinks**

In `src/openconv/kernels/__init__.py`, replace:
```python
    erdelyi_kober,
    finite_hilbert,
```
with:
```python
    erdelyi_kober,
    exponential,
    finite_hilbert,
```

In `src/openconv/kernels/__init__.py`, replace:
```python
    "erdelyi_kober",
    "finite_hilbert",
```
with:
```python
    "erdelyi_kober",
    "exponential",
    "finite_hilbert",
```

In `src/openconv/kernels/builtin.py`, replace:
```python
    return Kernel(Term(lambda y, r: np.exp(-((y - r) ** 2) / (2 * s**2))), difference=True)


def causal_exponential(tau: float) -> Kernel:
```
with:
```python
    return Kernel(Term(lambda y, r: np.exp(-((y - r) ** 2) / (2 * s**2))), difference=True)


def exponential(kappa: float) -> Kernel:
    """Kernel 4: exp(-kappa |y - r|), a kink at y (rule 5): cosh(kappa (r - y)) - |r - y| sinh(kappa (r - y)) / (r - y).

    value gives the kernel, which the rule takes wherever the terms would cancel.
    """
    k = positive("kappa", kappa)

    def even(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            return np.cosh(k * (r - y))

    def kink(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        x = k * (r - y)
        with np.errstate(over="ignore", invalid="ignore"):
            return -k * np.where(x == 0, 1.0, np.sinh(x) / np.where(x == 0, 1.0, x))

    def value(y: np.ndarray, r: np.ndarray) -> np.ndarray:
        return np.exp(-k * np.abs(r - y))

    return Kernel(Term(even), Term(kink, power(1, at=lambda y: y)), value=value, difference=True)


def causal_exponential(tau: float) -> Kernel:
```

In `src/openconv/trapezoid.py`, replace:
```python
from openconv.weights.problem import MAX_LOGS, Earlier, Factor, Problem, check_convergent
```
with:
```python
from openconv.weights.problem import MAX_LOGS, Earlier, Factor, Problem, check_convergent, summed
```

In `src/openconv/trapezoid.py`, replace:
```python
KERNEL, DATA, END = 0, 1, 2  # the ranks of sites: kernel points, data points, then range ends (spec 9.1)
```
with:
```python
KERNEL, DATA, KINK, END = 0, 1, 2, 3  # the ranks of sites: kernel points, data points, kinks, range ends (spec 9.1)
```

In `src/openconv/trapezoid.py`, replace:
```python
        return Power(float(f.alpha), self.sigma, f.odd, f.logs)


@dataclass(frozen=True)
```
with:
```python
        return Power(float(f.alpha), self.sigma, f.odd, f.logs)

    @property
    def kernel(self) -> Factor:
        """The product of the kernel's factors here: the factors without the data factors."""
        f, d = self.factor, self.data
        return Factor(f.alpha - d.alpha, self.x, f.logs - d.logs, odd=f.odd != d.odd)

    @property
    def kink(self) -> bool:
        """Whether the kernel's factors here are a polynomial on each side of the point (spec 6.2, rule 5)."""
        return kinked(self.kernel.alpha, self.kernel.logs)


@dataclass(frozen=True)
```

In `src/openconv/trapezoid.py`, replace:
```python
        start = len(self.sites)
        for index, declared in enumerate(self.declared):
            self.term(i, index, declared, at, left)
```
with:
```python
        groups = [grouped(d, at)[0] for d in self.declared]
        kinks = {x for g in groups for x, group in g.items() if kinked(*kernel_power(group))}
        start = len(self.sites)
        for index in range(len(self.declared)):
            self.term(i, index, at, kinks, left)
```

In `src/openconv/trapezoid.py`, replace:
```python
    def place(self, i: int, x: Fraction, group: list[Declared]) -> Place:
        """The place of the factors in group at x, or a range end if group is empty."""
```
with:
```python
    def place(self, i: int, x: Fraction, group: list[Declared], *, kink: bool = False) -> Place:
        """The place of the factors in group at x, or a range end if group is empty.

        Data points rank with kinks where a term has a kink, so that every term orders its sites alike (spec 9.1).
        """
```

In `src/openconv/trapezoid.py`, replace:
```python
        factor = product(group, x)
        rank = END if factor.trivial else KERNEL if any(kernel for _, kernel in group) else DATA
        return Place(x, where, r, factor, product(group, x, data=True), rank)
```
with:
```python
        place = Place(x, where, r, product(group, x), product(group, x, data=True), DATA)
        if place.factor.trivial:
            return replace(place, rank=END)
        if any(kernel for _, kernel in group):
            return replace(place, rank=KINK if place.kink else KERNEL)
        return replace(place, rank=KINK) if kink else place
```

In `src/openconv/trapezoid.py`, replace:
```python
        declared: list[Declared],
        at: dict[Power, Fraction | None],
```
with:
```python
        at: dict[Power, Fraction | None],
        kinks: set[Fraction],
```

In `src/openconv/trapezoid.py`, replace:
```python
        groups, far = grouped(declared, at)
        places = {x: self.place(i, x, group) for x, group in groups.items()}
```
with:
```python
        groups, far = grouped(self.declared[index], at)
        places = {x: self.place(i, x, group, kink=x in kinks) for x, group in groups.items()}
```

In `src/openconv/trapezoid.py`, replace:
```python
        done: list[tuple[Place, tuple[int, ...], tuple[int, ...]]] = []  # place, sides and stencil offsets
        for number, place in enumerate(ordered):
            on = sides(place.x, lo, hi)
            own = place.factor.moved(place.x)
            earlier = [d for d in done if not d[0].factor.trivial]
            before = [Earlier(q.factor.moved(place.x), s, o) for q, s, o in earlier]
            theta = (-place.x) % 1
            held = self.held(i, Problem(own, theta, on, before), place, outer, after=bool(earlier))
            problem = Problem(own, theta, on, before, [q.factor.moved(place.x) for q in held])
            loose = [q for q in outer if q not in held] + [q for q in ordered[number + 1 :] if not q.factor.trivial]
            bad = {int(q.x) for q in loose if q.x.denominator == 1 and q.factor.singular}
            base, offsets = self.stencil(i, place, bad)
            done.append((place, on, offsets))
            mine = (place, *(q for q, _, _ in earlier), *held)
            data = [q.power(q.data) for q in places.values() if q not in mine and not q.data.trivial]
            data += [p for p, kernel in far if not kernel]
            loose_powers = (*(q.power() for q in loose), *(p for p, _ in far))
            self.sites.append(Site(i, index, problem, base, offsets, mine, loose_powers, tuple(data)))
```
with:
```python
        crossed = self.crossed(i, ordered, outer, span)
        done: list[tuple[Place, tuple[int, ...], tuple[int, ...]]] = []  # place, sides and stencil offsets
        hulls: list[tuple[int, int]] = []
        for number, place in enumerate(ordered):
            on = sides(place.x, lo, hi)
            earlier = [d for d in done if not d[0].factor.trivial]
            if place.rank != END:
                held = [q for q in outer if q not in crossed]
            elif earlier:
                held = []
            else:
                a, b = summed(on, [])
                held = [q for q in outer if not a <= q.x - place.x <= b]
            loose = [q for q in outer if q not in held] + [q for q in ordered[number + 1 :] if not q.factor.trivial]
            bad = {int(q.x) for q in loose if q.x.denominator == 1 and q.factor.singular}
            base, offsets = self.stencil(i, place, bad)
            hull = (base + offsets[0], base + offsets[-1])
            hulls.append(hull)
            kept: dict[Place, Place] = {}  # places whose kink goes into u, and their data factors, which stay in W
            if place.rank == END:  # a range end is no earlier site of any other, so kinks off its stencil go into u
                pairs = (*(d[0] for d in earlier), *held)
                kept = {q: replace(q, factor=q.data) for q in pairs if q.kink and not hull[0] <= q.x <= hull[1]}
                earlier = [(kept.get(q, q), s, o) for q, s, o in earlier if not kept.get(q, q).factor.trivial]
                held = [kept.get(q, q) for q in held if not kept.get(q, q).factor.trivial]
                loose += [replace(q, factor=q.kernel, data=Factor(0, q.x)) for q in kept]
            before = [Earlier(q.factor.moved(place.x), s, o) for q, s, o in earlier]
            own = place.factor.moved(place.x)
            problem = Problem(own, (-place.x) % 1, on, before, [q.factor.moved(place.x) for q in held])
            done.append((place, on, offsets))
            mine = (place, *(q for q, _, _ in earlier), *held)
            data = [q.power(q.data) for q in places.values() if q not in (*mine, *kept) and not q.data.trivial]
            data += [p for p, kernel in far if not kernel]
            loose_powers = (*(q.power() for q in loose), *(p for p, _ in far))
            self.sites.append(Site(i, index, problem, base, offsets, mine, loose_powers, tuple(data)))
        for q in crossed:
            if any(a < q.x < b for a, b in hulls):
                raise NotImplementedError(
                    f"the kink at r = {q.sigma:.6g} lies outside the range of the integral but within the stencil"
                    f" of a site (y = {self.y[i]:.6g}): such points arrive in M4",
                )

    def crossed(
        self,
        i: int,
        ordered: list[Place],
        outer: list[Place],
        span: tuple[Fraction, Fraction],
    ) -> list[Place]:
        """The outside points on a side that a site other than a range end sums over (spec 9.1).

        They go into u at every such site, since later sites rebuild the earlier ones with their own outside points;
        only kinks can, being polynomials on the range.
        """
        lo, hi = span
        cuts: list[tuple[Fraction, tuple[int, ...]]] = []
        out: list[Place] = []
        for place in ordered:
            on = sides(place.x, lo, hi)
            if place.rank != END:
                a, b = summed(on, [(x - place.x, s) for x, s in cuts])
                for q in outer:
                    if a <= q.x - place.x <= b and q not in out:
                        if not kinked(q.factor.alpha, q.factor.logs):
                            hint = ", and output_shift=0 keeps the outputs on the grid" if q.x == i + self.shift else ""
                            raise NotImplementedError(
                                f"the point r = {q.sigma:.6g} lies outside the range of the integral but on a side"
                                f" that the site at r = {place.sigma:.6g} sums over (y = {self.y[i]:.6g}): such"
                                f" points arrive in M4{hint}",
                            )
                        out.append(q)
            if not place.factor.trivial:
                cuts.append((place.x, on))
        return out
```

In `src/openconv/trapezoid.py`, delete these lines:
```python

    def held(self, i: int, problem: Problem, place: Place, outer: list[Place], *, after: bool) -> list[Place]:
        """The outside points a site holds (spec 9.1): all of them at a declared point, none at an end after sites."""
        lo, hi = problem.range
        beyond = [q for q in outer if not lo <= q.x - place.x <= hi]
        if place.rank == END:
            return [] if after else beyond
        if len(beyond) < len(outer):
            q = next(q for q in outer if q not in beyond)
            hint = ", and output_shift=0 keeps the outputs on the grid" if q.x == i + self.shift else ""
            raise NotImplementedError(
                f"the point r = {q.sigma:.6g} lies outside the range of the integral but on a side that the site"
                f" at r = {place.sigma:.6g} sums over (y = {self.y[i]:.6g}): such points arrive in M4{hint}",
            )
        return outer
```

In `src/openconv/trapezoid.py`, replace:
```python
    return Factor(alpha, x, sum(p.logs for p, _ in group), odd=odd)


def shape(site: Site) -> tuple[object, ...]:
```
with:
```python
    return Factor(alpha, x, sum(p.logs for p, _ in group), odd=odd)


def kernel_power(group: list[Declared]) -> tuple[Fraction, int]:
    """The exponent and the log power of the kernel's factors in group."""
    kernel = [p for p, k in group if k]
    return sum((Fraction(p.alpha) for p in kernel), Fraction(0)), sum(p.logs for p in kernel)


def kinked(alpha: Fraction, logs: int) -> bool:
    """Whether |xi|^alpha (log|xi|)^logs is a polynomial on each side of its point: a positive integer power, no logs."""
    return logs == 0 and alpha > 0 and alpha.denominator == 1


def shape(site: Site) -> tuple[object, ...]:
```

In `src/openconv/weights/problem.py`, replace:
```python
        return Earlier(self.factor.moved(shift), self.sides, self.stencil, self.k)


def merge(factors: Sequence[Factor]) -> tuple[Factor, ...]:
```
with:
```python
        return Earlier(self.factor.moved(shift), self.sides, self.stencil, self.k)


def summed(
    sides: Sequence[int],
    earlier: Sequence[tuple[Fraction, Sequence[int]]],
) -> tuple[float | Fraction, float | Fraction]:
    """The range that a site with these sides sums over, cut at the one-sided earlier sites (position, sides)."""
    lo: float | Fraction = -float("inf") if -1 in sides else Fraction(0)
    hi: float | Fraction = float("inf") if 1 in sides else Fraction(0)
    for at, on in earlier:
        if len(on) == 1:
            lo, hi = (max(lo, at), hi) if at < 0 else (lo, min(hi, at))
    return lo, hi


def merge(factors: Sequence[Factor]) -> tuple[Factor, ...]:
```

In `src/openconv/weights/problem.py`, replace:
```python
        lo: float | Fraction = -float("inf") if -1 in self.sides else Fraction(0)
        hi: float | Fraction = float("inf") if 1 in self.sides else Fraction(0)
        for e in self.earlier:
            if len(e.sides) == 1:
                lo, hi = (max(lo, e.factor.at), hi) if e.factor.at < 0 else (lo, min(hi, e.factor.at))
        return lo, hi
```
with:
```python
        return summed(self.sides, [(e.factor.at, e.sides) for e in self.earlier])
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q tests/test_builtins.py tests/test_fmm.py tests/test_trapezoid.py`
Expected: `208 passed, 12 deselected`, in about 166 s.

- [ ] **Step 5: Run the whole suite**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q`
Expected: `866 passed, 44 deselected`, in about 350 s.

- [ ] **Step 6: Lint and commit**

Run:
```bash
uv run ruff format --check src tests && uv run ruff check --no-fix src tests && uv run ty check src tests
git add src/openconv/kernels/__init__.py src/openconv/kernels/builtin.py src/openconv/trapezoid.py src/openconv/weights/problem.py tests/test_builtins.py tests/test_fmm.py tests/test_trapezoid.py
git commit -q -m "feat(kernels): add the built-in 4, with kinks as sites and in u"
git log --oneline -1
```
Expected: `41 files already formatted`, then `All checks passed!` twice; the commit hooks pass or skip, and the new commit.

---

### Task 7: The spec

**Files:**
- Modify: `docs/superpowers/specs/2026-09-28-openconv-core-design.md`

**Interfaces:**
- Consumes: the measurements of Tasks 1 to 6.
- Produces: the spec as the user approved it with this plan (see Spec changes for review).

**Decisions.**
- The spec edits come last, so they record what Tasks 1 to 6 measured.

- [ ] **Step 1: Amend the spec**

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
where the rule predicts $k + \tfrac12$ (check M). Near meeting points criterion 3 applies
```
with:
```markdown
where the rule predicts $k + \tfrac12$ (check M). It can also approach the prediction slowly. For kernel 7 with $\alpha = \tfrac12$, $\theta = \tfrac12$ and $k = 6$ the rule predicts $6.5$. At the distance $0.5$ from the grid end, the end's error term, of order $k + 1$, is not yet small against the power's and partly cancels it, so the order there is $6.07$ between $h = 1/16$ and $1/32$ and $6.20$ between $1/32$ and $1/64$. On a line with no grid end near, it is $6.50$ at every step. The tests take $h = 1/8$, where the far order is $6.99$ (Section 14). Near meeting points criterion 3 applies
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- **Log factors.** They make $h^p$ a polynomial in $\log h$, and the weights come as one set per power of $\log h$. For a single log this is $d_j \log h + e_j$ with $\sum_j e_j (j + \theta)^m = \zeta'(-\alpha - m, a)$.
```
with:
```markdown
- **Log factors.** They make $h^p$ a polynomial in $\log h$, and the weights come as one set per power of $\log h$, or per tuple of powers where logs sit at several points. For a single log this is $d_j \log h + e_j$ with $\sum_j e_j (j + \theta)^m = \zeta'(-\alpha - m, a)$. On a mapped grid the log of a point $\tau$ scales $h$ at each node $t$ by the slope $\lvert \varphi(t) - \varphi(\tau) \rvert / \lvert t - \tau \rvert$, which is smooth (Section 10, step 6).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**`value`.** An optional vectorized callable that gives the full kernel. $T$ sums `value` when it is given, and the terms otherwise.
```
with:
```markdown
**`value`.** An optional vectorized callable that gives the full kernel, as a real array or a scalar. $T$ sums `value` within the kernel's support when it is given, and the terms otherwise. The corrections take the terms one by one at the sites that hold a point of the kernel, and the kernel as a whole elsewhere: at data points and grid ends where the sites of all terms agree, and at nodes that every term leaves to the plain rule (Section 10). So parts that cancel, such as the $\cosh$ and $\sinh$ of kernel 4, reach the rule only near their points.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
An example is the thin disc, $A \log \lvert r - y \rvert + B$ from a series.
```
with:
```markdown
An example is the thin disc, $A \log \lvert r - y \rvert + B$ from a series. The rule takes the terms one by one wherever a site holds a point of the kernel, and the planner checks there that they add up to `value` (Section 13). Grid ends and data points hold the kernel's real points other than kinks at every distance (Section 9.1). So until they can leave far points in $u$ and take `value` (M4, Section 17), the terms must also add up to `value` on their stencils.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
For $r_<^l / r_>^{l+1}$ both parts of the split have a pole at $r = 0$, which the kernel itself does not have.
```
with:
```markdown
For $r_<^l / r_>^{l+1}$ both parts of the split have a pole at $r = 0$, which the kernel itself does not have. The planner treats every factor $\lvert r - \sigma \rvert^{\alpha}$ with a positive integer $\alpha$ and no log as a kink: a polynomial on each side of its point. Kinks are corrected after data points, and grid ends leave the kinks outside their stencils in $u$ (Section 9.1). When the parts grow apart from the kink and cancel, as $\cosh$ and $\sinh$ do for large $\kappa$, pass `value` too (Section 6.1).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| log at $y$ | difference | `Uniform` | mpmath |
```
with:
```markdown
| log at $y$ | difference | `Uniform` | Ei |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| principal value at $y$ | difference | `Uniform` | Dawson |
```
with:
```markdown
| principal value at $y$ | difference | `Uniform` | Ei |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
| principal value at $y$, meets the ends | difference | `Uniform` | log formula |
```
with:
```markdown
| principal value at $y$, meets the ends | difference | `Uniform` | Ei |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Kernel 4 is declared as a kink (rule 5): `value` gives the kernel, and the term $-\sinh(\kappa (r - y))/(r - y)$ times `power(1, at=y)` carries the kink, which gives order $k + 2$; as two pieces it would give $k + 1$.
```
with:
```markdown
Kernel 4 is declared as a kink (rule 5): the terms $\cosh(\kappa (r - y))$ and $-\sinh(\kappa (r - y))/(r - y)$ times `power(1, at=y)`, and `value` for the kernel. The kink gives order $k + 2$ away from grid ends, where two pieces would give $k + 1$; grid ends give $k + 1$ at every output. The terms grow like $e^{\kappa \lvert r - y \rvert}$ and cancel, so the rule takes them only near the kink: at $\kappa = 10$ on $[0, 3]$ with $h = 1/64$ the largest error is $1.4 \times 10^{-7}$, against $0.31$ from the terms alone. Kernel 11 is kernel 10 on a grid from $-1$ to $1$.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
The engine returns the weights: one set per power of $\log h$, and for mixed weights the $e_j$ of Section 4.3.
```
with:
```markdown
The engine returns the weights: one set per power of $\log h$, or per tuple of powers where $w$ has logs at several points (Section 4.1), and for mixed weights the $e_j$ of Section 4.3.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
corrected in order: kernel points first, then data points, then grid ends and support boundaries. Points that coincide are one site, with their exponents added.
```
with:
```markdown
corrected in order: kernel points first, then data points, then kinks (rule 5 of Section 6.2), then grid ends and support boundaries. Points that coincide are one site, with their exponents added. A data point on a kink ranks with the kink, also in the terms without the kink, so that all terms order their sites alike.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- Points outside the summed range, such as Abel's $-y$ and the pole of kernel 16, need no stencil. Their factors join $w$ at every site within reach.
```
with:
```markdown
- Points outside the summed range, such as Abel's $-y$ and the pole of kernel 16, need no stencil. Their factors join $w$ at every site within reach.
- A grid end leaves the kinks outside its stencil in $u$, earlier sites among them, and keeps their data factors in $w$. On its stencil a kink is a polynomial.
- A point outside the range of the integral can lie on a side that a kernel or data site sums over, such as the kink of an output past the grid end. A kink there goes into $u$ at every site, since it is a polynomial on the range. A kink within a stencil, and any other such point, raises `NotImplementedError` (M4).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
so that the row $x = 0$ holds the moments of the universal weights.
```
with:
```markdown
so that the row $x = 0$ holds the moments of the universal weights. A log at a far point takes the point's distance as its unit in the rows, which keeps them smooth in $x$. The row $x = 0$ is then zero, and the interpolated weights go back to the unit $1$.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
The later sites' factors, the coefficient, the far factors, the distortion and $\varphi'$ go into $u$.
```
with:
```markdown
The later sites' factors, the coefficient, the far factors, the distortion and $\varphi'$ go into $u$, and so do the kinks that Section 9.1 leaves in $u$.
   - Join the sites of all terms at a data point or grid end into one site of the kernel where they agree: the same local problem and stencil, only data factors in $W$, and the stencil inside every support. Its $u$ takes the kernel as a whole, from `value` where given (Section 6.1).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Here $\tilde u$ is $u$ without the data, and $d_\ell$ has the powers of $\log h$ summed in.
```
with:
```markdown
Here $\tilde u$ is $u$ without the data, and $d_\ell$ has the powers of $\log h$ summed in, with $h$ scaled at $t_j$ by the slope $\lvert \varphi(t_j) - \varphi(\tau_c) \rvert / \lvert t_j - \tau_c \rvert$ for the log at each point $\tau_c$ in $W$ (Section 4.1).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
   - at two-sided sites, $C$ adds $h$ times the terms without a factor at that point;
```
with:
```markdown
   - at two-sided sites, $C$ adds $h$ times the terms without a factor at that point, or $h$ times the kernel as a whole where all terms leave the node to it with the same share and the node lies strictly inside every support;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
   - the support that all the terms share, if they share one;
```
with:
```markdown
   - the kernel's support where `value` is given, else the support that all the terms share, if they share one;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
  - terms against `value`, near each declared point;
  - a non-finite `value` away from the declared points, with the message naming the $(y, r)$ where it happened;
```
with:
```markdown
  - terms against `value` wherever the rule takes them one by one (rule 3 of Section 6.2), with the message naming the $(y, r)$; where a support ends at $r = y$, `value` can take either side;
  - a non-finite `value` away from the declared points, with the message naming the $(y, r)$ where it happened;
  - a `value` that returns complex numbers;
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
The message suggests another shift only where a shift helps: where points that converge alone meet at the output.
```
with:
```markdown
The message suggests another shift only where a shift helps: where points that converge alone meet at the output, and where a principal value meets a grid end at the output, since it needs both sides of its point (kernels 10 and 11 with $\theta = 0$).
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Errors are measured per output, relative to the output, or to $\sum_j \lvert K_{ij} f_j \rvert$ where the integrand changes sign. So the tails are tested too.
```
with:
```markdown
Errors are measured per output, relative to the larger of the output and the sum of the absolute terms of the trapezoidal rule, which serves where the integrand changes sign, and divided by $\lvert \log h \rvert^{p}$ where the least regular site has $p$ log factors (criterion 2). So the tails are tested too.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Uniform accuracy (criterion 3) is tested as the largest error over the outputs within a fixed distance of each meeting point, at two step sizes.
```
with:
```markdown
Uniform accuracy (criterion 3) is tested as the largest error over the outputs within a fixed distance of each meeting point, at two step sizes. The coarse step lies past the data resolution and above rounding, where the orders have settled: for kernel 7 at $k = 6$ it is $1/8$ (criterion 2), and for kernels 10 and 11 at $k = 10$ it is $1/7$, since their errors at the fine step are about $5 \times 10^{-15}$ and their end orders scatter from $9.67$ to $10.08$ over nearby steps.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Each milestone gets its own implementation plan, written when it is next.
```
with:
```markdown
Each milestone gets its own implementation plan, written when it is next. M4 gets several, M4a first: the built-ins 4, 7, 9, 10 and 11 on Uniform grids.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
the rows in $1/n$ for all sites at once, one example per kernel, the slow matrix job |
```
with:
```markdown
the rows in $1/n$ for all sites at once, outside points on summed sides and kinks within stencils (Section 9.1), grid ends and data points that leave far points of the kernel in $u$ and take `value` (rule 3 of Section 6.2), one example per kernel, the slow matrix job |
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
Its uniform accuracy near grid ends was not run (below).
```
with:
```markdown
Its uniform accuracy near grid ends passes for kernels 4, 7, 9, 10 and 11 (M4, below) and was not run for kernels 17 to 20.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
**Not run.** The milestone named with each case checks it before it builds the case.
```
with:
```markdown
**Run in M4.** Kernels 4, 7, 9, 10 and 11 pass criteria 2 and 3 on Uniform grids for $k = 2$, $6$ and $10$ (item 1).

- Kernel 4 reaches $k + 2$ at its kink on a line away from grid ends: $4.00$ for $k = 2$, and $7.91$ to $8.00$ for $k = 6$. With grid ends in the range, their order $k + 1$ holds at every output (Section 6.5).
- Kernel 7 approaches its far order slowly next to a grid end, and the tests take the steps where it holds (criterion 2).
- Kernels 10 and 11 run with $\theta = \tfrac12$: with $\theta = 0$ the outputs on the grid ends diverge (Section 13).

**Not run.** The milestone named with each case checks it before it builds the case.
```

In `docs/superpowers/specs/2026-09-28-openconv-core-design.md`, replace:
```markdown
- Uniform accuracy near grid ends for kernels 4, 7, 9, 10 and 17 to 20 (item 1),
```
with:
```markdown
- Uniform accuracy near grid ends for kernels 17 to 20 (item 1),
```

- [ ] **Step 2: Run every test**

Run: `nice --adjustment=19 taskset -c 8-15,24-31 uv run pytest -q -m ""`
Expected: `909 passed, 1 xfailed`, in about 14 min. It runs the slow tests too, among them the FMMs at $n = 10^6$.

- [ ] **Step 3: Commit the spec**

Run:
```bash
git add docs/superpowers/specs/2026-09-28-openconv-core-design.md
git commit -q -m "docs(spec): describe value, kinks and log weights, and the built-ins of M4a" \
  -m "Item 1 passes near grid ends for kernels 4, 7, 9, 10 and 11. M4 takes outside points on summed sides, kinks within stencils, and grid ends that take value far from the points."
git log --oneline -1
git status --short
```
Expected: the commit hooks pass or skip, and the new commit; `git status --short` prints nothing. This ends M4a.
